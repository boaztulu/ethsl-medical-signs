"""Web app: try the trained models on held-out clips and compare their results.

    python webapp/server.py [--host 127.0.0.1] [--port 0] [--tag v0.1] [--seed 0] [--threads 4] [--no-video] [--minutes N]

One page (webapp/static) and a small JSON interface, written with the standard library only.
It serves the models saved by scripts/export_serving.py: for every configuration one model
per signer, trained without that signer. A clip of the dataset is always scored by the model
that never saw its signer, so every test made in the app is a held-out test. An uploaded
video is scored by the average of a configuration's saved models.

The page shows recordings of people, so nothing is served without a secret token. At start
the server writes an address that contains the token to a file only the owner can read
(logs/webapp_address.txt). Opening that address once sets a session cookie. The token is
never written to the job log. Do not paste the address into a command on a shared machine:
other users can see the arguments of running programs.
On a cluster, run the server inside a job (slurm/webapp.sbatch) and reach it through an SSH
tunnel; the address file gives the command.

--no-video switches the recordings off altogether: the page then shows keypoint drawings only,
which is the right setting when the page is shown to an audience. --minutes N makes the server
stop by itself after N minutes.
"""
import argparse
import collections
import hmac
import html
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
import summarize  # noqa: E402

from ethsl import data, datasets, folds, keypoints, manifest, metrics, models, paths, registry, train  # noqa: E402

SERVING = paths.ROOT / "serving"
STATIC = Path(__file__).resolve().parent / "static"
COOKIE = "ethsl_session"
COOKIE_DAYS = 14
MAX_UPLOAD = 80 * 2 ** 20          # bytes
MAX_UPLOAD_FRAMES = 600            # an isolated sign lasts a few seconds
MAX_UPLOAD_SIDE = 3840             # pixels, longer side of a frame
HANDS_SEEN = 0.2                   # share of frames in which a hand must be found before a model is asked
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
ESCAPES = {c: f"\\x{c:02x}" for c in (*range(0x20), 0x7f)}

# What the page calls each configuration, in the order it lists them. A configuration that
# is not named here is still shown, under its own name.
CATALOG = collections.OrderedDict([
    ("kp_s_hm_wlasl_aslc_autsl", ("Keypoint transformer, pretrained", "proposed",
                                  "Whole-body keypoints into a small transformer. Its encoder was first trained on three public "
                                  "sign-language datasets and then fine-tuned here, with mirrored copies of the training clips and "
                                  "with the head described by its movement only.")),
    ("kp_transformer_rtmw", ("Keypoint transformer, from scratch", "reference",
                             "An earlier version of that transformer, trained on this dataset only. It also has no mirrored clips "
                             "and reads the full head keypoints, so the difference between the two rows is not the effect of "
                             "pretraining alone.")),
    ("conv_bigru_tuned", ("Conv2D + BiGRU baseline, tuned", "baseline",
                          "The earlier convolutional-recurrent model on hand, body and face landmarks, with a tuned training recipe.")),
    ("conv_bigru_as_described", ("Conv2D + BiGRU baseline, as described", "baseline",
                                 "The same earlier model, trained as originally described.")),
    ("gonfa_gru_tuned", ("Stacked GRU baseline, tuned", "baseline",
                         "A published nine-layer GRU on raw landmarks, trained with a lower learning rate, three times as many "
                         "epochs, gradient clipping and a random frame phase per clip.")),
    ("gonfa_gru_as_published", ("Stacked GRU baseline, as published", "baseline",
                                "The same published model with the recipe its source states, as far as that source states it.")),
])
INPUTS = {"rtmw": "RTMW whole-body keypoints", "mediapipe_holistic": "MediaPipe Holistic landmarks"}


def softmax(logits):
    z = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def plain(obj):
    """The same structure with every not-a-number replaced by None, which JSON can carry."""
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return None if isinstance(obj, float) and obj != obj else obj


def printable(text):
    """Text for the log: plain ASCII, with control characters and everything else written as escapes."""
    return str(text).translate(ESCAPES).encode("ascii", "backslashreplace").decode("ascii")


def same(given, expected):
    """Constant-time comparison that accepts any text."""
    return hmac.compare_digest(given.encode("utf-8", "replace"), expected.encode("utf-8", "replace"))


def sources_of(cfg):
    return [cfg["source"]] if isinstance(cfg["source"], str) else list(cfg["source"])


def skeleton(lm):
    """Keypoints of a clip for drawing: positions as thousandths of the frame, scores times ten."""
    size = np.asarray(lm["size"], np.float32)
    points = np.clip(np.round(lm["kpts"] / size * 1000), -500, 1500).astype(int)
    return {"frames": int(len(points)), "aspect": float(size[0] / size[1]), "points": points.tolist(),
            "scores": np.round(lm["scores"] * 10).astype(int).tolist()}


def hands_seen(source, lm):
    """Share of frames in which a hand was found, by the same flags the features use."""
    if source == "rtmw":
        parts = keypoints.parts_from_rtmw(lm)
        return float((parts["lh_found"] | parts["rh_found"]).mean())
    return float((lm["present"][:, 2] | lm["present"][:, 3]).mean())


def copies_summary(folds_, stored, seed):
    """How a configuration's saved models relate to the stored run they repeat, from the
    descriptions written when they were exported."""
    if not folds_:
        return None
    metas = list(folds_.values())
    return {"saved": len(metas),
            "accuracy": float(np.mean([m["test_top1"] for m in metas])),
            "stored_same_seed": float(np.mean([m["stored_test_top1"] for m in metas])),
            "exact": all(m["same_prediction_share"] == 1.0 and m["largest_logit_difference"] == 0.0 for m in metas),
            "of_stored_run": bool(stored and f"seed{seed}" in stored["seed_names"] and all(m["repeats_run"] == stored["run"] for m in metas))}


class Bench:
    """Everything the page needs: clips, features, saved models and stored results."""

    def __init__(self, tag, seed, threads, video=True):
        self.tag, self.seed, self.threads, self.video = tag, seed, threads, video
        self.spec = datasets.ETHSL
        self.lock = threading.Lock()            # one inference at a time
        self.served = {}                        # configuration -> {held-out signer: description of the saved model}
        for meta_file in sorted(SERVING.glob(f"*/{tag}/seed{seed}/fold*.json")):
            meta = json.loads(meta_file.read_text())
            if meta["held_out_signer"] in meta["training_signers"]:
                sys.exit(f"{meta_file}: the model is described as trained on the signer it is meant to be tested on")
            if meta_file.with_suffix(".pt").exists():
                self.served.setdefault(meta["name"], {})[meta["held_out_signer"]] = {**meta, "weights": meta_file.with_suffix(".pt")}
        if not self.served:
            sys.exit(f"no saved models under {SERVING.name}/*/{tag}/seed{seed}: run scripts/export_serving.py first")
        class_lists = {tuple(m["classes"]) for folds_ in self.served.values() for m in folds_.values()}
        if len(class_lists) != 1:
            sys.exit("the saved models were trained on different class lists")
        self.classes = list(class_lists.pop())
        self.position = {c: i for i, c in enumerate(self.classes)}
        everything = manifest.load(self.spec.manifest)
        self.classes_annotated = len({r["class_idx"] for r in everything})
        rows = folds.select(everything, self.spec.main_signers, self.classes)
        self.clips = {r["clip_id"]: r for r in sorted(rows, key=lambda r: (r["signer_id"], self.position[r["class_idx"]], r["clip_id"]))}
        self.features, self.loaded = {}, {}
        self.class_info = self._class_info()
        self.stored = {name: self._stored(name) for name in list(CATALOG) + [n for n in self.served if n not in CATALOG]}
        self.extractors = None

    # ---- data ----------------------------------------------------------------------------
    def _class_info(self):
        table = {}
        gloss_file = paths.METADATA / "glosses.tsv"
        if gloss_file.exists():
            import csv
            with open(gloss_file, encoding="utf-8", newline="") as f:
                table = {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}
        gloss = {r["class_idx"]: r["gloss"] for r in self.clips.values()}
        return [{"position": i, "id": c, "name": table.get(c, {}).get("english") or f"class {c}", "gloss": gloss.get(c, ""),
                 "type": table.get(c, {}).get("type", ""), "domain": table.get(c, {}).get("clinical_domain", ""),
                 "urgent": table.get(c, {}).get("red_flag") == "yes"} for i, c in enumerate(self.classes)]

    def landmarks(self, cfg):
        """Features of every clip for one configuration (loaded on first use)."""
        key = tuple(sources_of(cfg))
        if key not in self.features:
            self.features[key] = data.load_landmarks(list(self.clips.values()), [self.spec.features / s for s in key])
        return self.features[key]

    def model(self, name, fold):
        if (name, fold) not in self.loaded:
            meta = self.served[name][fold]
            net = models.build(meta["config"]["model"], len(self.classes), **meta["config"]["model_args"])
            net.load_state_dict(torch.load(meta["weights"], map_location="cpu", weights_only=True))
            self.loaded[(name, fold)] = net.eval()
        return self.loaded[(name, fold)], self.served[name][fold]["config"]

    def _stored(self, name):
        """Results of the configuration's registered leave-one-signer-out run, from its stored
        predictions: the run its saved models repeat, or else its newest registered run."""
        base = paths.RUNS / name / self.tag
        repeated = {m["repeats_run"] for m in self.served.get(name, {}).values()}
        if len(repeated) > 1:
            sys.exit(f"{name}: the saved models repeat different runs ({', '.join(sorted(repeated))}); export the configuration again")
        if repeated:
            run_id = repeated.pop()
        else:
            known = [i for i, e in registry.registered().items() if e["name"] == name and (base / i).is_dir()]
            run_id = max(known, key=lambda i: max((f.stat().st_mtime for f in (base / i).glob("seed*/identity.json")), default=0), default=None)
        run = summarize.load(name, self.tag, run_id) if run_id and (base / run_id).is_dir() else None
        if run is None or run["classes"] != self.classes:
            return None
        correct = summarize.correct_table(run)
        macro = metrics.signer_macro(correct)
        n = len(self.classes)
        confusion, top3, f1 = np.zeros((n, n)), [], []
        for per_signer in run["seeds"].values():
            for d in per_signer.values():
                np.add.at(confusion, (d["y"], d["logits"].argmax(1)), 1)
                top3.append(metrics.topk_correct(d["logits"], d["y"], 3).mean())
                f1.append(metrics.macro_f1(d["logits"].argmax(1), d["y"], n))
        split = [json.loads(p.read_text()) for p in (paths.RUNS / name / f"{self.tag}_randomsplit").glob("*/seed*/result.json")]
        return {"run": run["id"], "seeds": len(run["seeds"]), "seed_names": sorted(run["seeds"]), "trained": bool(run["trained"]),
                "accuracy": macro["signer_macro"], "per_signer": {str(s): v for s, v in sorted(macro["per_signer"].items())},
                "worst_signer": macro["worst_signer"], "top3": float(np.mean(top3)), "macro_f1": float(np.mean(f1)),
                "confusion": (confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)).round(4).tolist(),
                "random_split": float(np.mean([r["test_top1"] for r in split])) if split and all(r["trained"] for r in split) else None}

    # ---- what the page asks for ------------------------------------------------------------
    def overview(self):
        signer_clips = collections.Counter(r["signer_id"] for r in self.clips.values())
        listed = []
        for name in self.stored:
            folds_ = self.served.get(name, {})
            if not folds_ and self.stored[name] is None:
                continue
            label, role, text = CATALOG.get(name, (name, "other", ""))
            cfg = next(iter(folds_.values()))["config"] if folds_ else None
            listed.append({
                "name": name, "label": label, "role": role, "description": text,
                "input": ", ".join(INPUTS.get(s, s) for s in sources_of(cfg)) if cfg else "",
                "folds": sorted(folds_), "complete": sorted(folds_) == sorted(self.spec.main_signers),
                "saved": {str(t): {"accuracy": m["test_top1"], "epochs": m["epochs"]} for t, m in sorted(folds_.items())},
                "copies": copies_summary(folds_, self.stored[name], self.seed), "stored": self.stored[name]})
        return {"dataset": {"tag": self.tag, "classes": len(self.classes), "clips": len(self.clips), "signers": len(signer_clips),
                            "chance": 1 / len(self.classes), "seed": self.seed, "classes_annotated": self.classes_annotated},
                "classes": self.class_info,
                "signers": [{"id": s, "label": f"Signer {i + 1}", "clips": signer_clips[s]} for i, s in enumerate(sorted(signer_clips))],
                "models": listed, "video": self.video, "upload": {"max_megabytes": MAX_UPLOAD // 2 ** 20}}

    def warm_up(self):
        """Load every saved model and its features once, so that the first request is not slow."""
        for name, folds_ in self.served.items():
            for t in sorted(folds_):
                with self.lock:
                    _, cfg = self.model(name, t)
                    self.landmarks(cfg)
        with self.lock:
            self.landmarks({"source": "rtmw"})

    def clip_list(self):
        return [{"id": r["clip_id"], "signer": r["signer_id"], "class": self.position[r["class_idx"]], "frames": r["n_frames"],
                 "seconds": round(r["n_frames"] / r["fps"], 2) if r["fps"] else None} for r in self.clips.values()]

    def clip_skeleton(self, clip_id):
        with self.lock:
            lm = self.landmarks({"source": "rtmw"})[clip_id]
        return {**skeleton(lm), "fps": self.clips[clip_id]["fps"] or 30.0}

    def score(self, name, rows, fold):
        with self.lock:
            net, cfg = self.model(name, fold)
            started = time.perf_counter()
            logits = train.predict_rows(net, cfg, rows, self.landmarks(cfg))
            took = 1000 * (time.perf_counter() - started)
        return softmax(logits), took

    @staticmethod
    def top(probabilities):
        """Every class, most probable first."""
        order = np.argsort(-probabilities)
        return [{"class": int(c), "p": float(probabilities[c])} for c in order]

    def predict(self, name, clip_id):
        row = self.clips[clip_id]
        fold = row["signer_id"]            # the model used is always the one that never saw this clip's signer
        if fold not in self.served.get(name, {}):
            raise LookupError("no saved copy of this model was trained without this clip's signer")
        p, took = self.score(name, [row], fold)
        truth = self.position[row["class_idx"]]
        return {"model": name, "clip": clip_id, "held_out_signer": fold, "true": truth, "top": self.top(p[0]),
                "correct": bool(p[0].argmax() == truth), "ms": round(took, 1)}

    def evaluate(self, name, signer):
        if signer not in self.served.get(name, {}):
            raise LookupError("no saved copy of this model was trained without that signer")
        rows = [r for r in self.clips.values() if r["signer_id"] == signer]
        p, took = self.score(name, rows, signer)
        truth = np.array([self.position[r["class_idx"]] for r in rows])
        pred = p.argmax(axis=1)
        n = len(self.classes)
        confusion = np.zeros((n, n), int)
        np.add.at(confusion, (truth, pred), 1)
        return {"model": name, "signer": signer, "clips": len(rows), "correct": int((pred == truth).sum()),
                "accuracy": float((pred == truth).mean()), "top3": float(metrics.topk_correct(np.log(p + 1e-12), truth, 3).mean()),
                "ms": round(took, 1), "confusion": confusion.tolist(),
                "results": [{"id": r["clip_id"], "true": int(t), "predicted": int(q), "p": float(p[i, q]), "correct": bool(t == q)}
                            for i, (r, t, q) in enumerate(zip(rows, truth, pred))]}

    # ---- uploaded videos -----------------------------------------------------------------
    def _rtmw(self, path):
        """The same keypoints as scripts/extract_rtmw.py extract(), read frame by frame so that
        memory does not grow with the length or the size of the video."""
        import cv2
        if self.extractors is None:
            import extract_rtmw as ex          # heavy: only loaded when a video is uploaded
            from rtmlib import RTMPose, YOLOX
            detector = YOLOX(ex.MODELS["det"], model_input_size=ex.MODELS["det_input_size"], backend="onnxruntime", device="cpu")
            pose = RTMPose(ex.MODELS["pose"], model_input_size=ex.MODELS["pose_input_size"], backend="onnxruntime", device="cpu")
            ex.limit_threads(detector, ex.MODELS["det"], self.threads)
            ex.limit_threads(pose, ex.MODELS["pose"], self.threads)
            self.extractors = (ex, detector, pose)
        ex, detector, pose = self.extractors

        def frames():
            cap = cv2.VideoCapture(str(path))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
            cap.release()

        count = sum(1 for _ in frames())
        if not count:
            return None
        wanted = {0, count // 2, count - 1}
        probes = {i: f for i, f in enumerate(frames()) if i in wanted}
        height, width = probes[0].shape[:2]
        box = ex.person_box(detector, [probes[0], probes[count // 2], probes[count - 1]], width, height)
        kpts, scores = [], []
        for frame in frames():
            k, s = pose(frame, bboxes=[box])
            kpts.append(k[0])
            scores.append(s[0])
        return dict(kpts=np.stack(kpts).astype(np.float32), scores=np.stack(scores).astype(np.float32),
                    bbox=box, size=np.array([width, height], np.int32))

    @staticmethod
    def _mediapipe(path, folder):
        python = os.environ.get("ETHSL_MP_PYTHON")
        if not python:
            raise RuntimeError("the MediaPipe environment is not configured")
        out = Path(folder) / "mediapipe.npz"
        code = ("import sys, numpy as np; sys.path.insert(0, sys.argv[1]); import extract_mediapipe as e; "
                "a = e.extract(sys.argv[2], 1); sys.exit(3) if a is None else np.savez(sys.argv[3], **a)")
        done = subprocess.run([python, "-c", code, str(CODE / "scripts"), str(path), str(out)], capture_output=True, timeout=900,
                              env={**os.environ, "PYTHONNOUSERSITE": "1"})
        if done.returncode != 0 or not out.exists():
            raise RuntimeError("MediaPipe could not read the video")
        with np.load(out) as z:
            return {k: z[k] for k in z.files}

    def upload(self, blob, names):
        import cv2
        names = [n for n in names if n in self.served] or list(self.served)
        timing, errors, extracted = {}, {}, {}
        with self.lock, tempfile.TemporaryDirectory(prefix="ethsl_upload_") as folder:   # the video is deleted afterwards
            path = Path(folder) / "video"
            path.write_bytes(blob)
            del blob
            cap = cv2.VideoCapture(str(path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            side = max(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            frames = 0
            while frames <= MAX_UPLOAD_FRAMES and cap.grab():      # counted by decoding: the header can be wrong
                frames += 1
            cap.release()
            if frames == 0:
                raise ValueError("this file could not be read as a video")
            if frames > MAX_UPLOAD_FRAMES:
                raise ValueError(f"the video is too long: upload one sign of a few seconds (at most {MAX_UPLOAD_FRAMES} frames)")
            if side > MAX_UPLOAD_SIDE:
                raise ValueError(f"the frames are too large ({side} pixels): at most {MAX_UPLOAD_SIDE}")
            for source, extract in (("rtmw", self._rtmw), ("mediapipe_holistic", lambda p: self._mediapipe(p, folder))):
                if source == "rtmw" or any(source in sources_of(next(iter(self.served[n].values()))["config"]) for n in names):
                    started = time.perf_counter()
                    try:
                        extracted[source] = extract(path)
                        if extracted[source] is None:
                            raise RuntimeError("no frame could be decoded")
                    except Exception as e:      # one extractor failing must not hide the other models' answers
                        errors[source] = str(e)
                        extracted.pop(source, None)
                    timing[source] = round(time.perf_counter() - started, 2)
            seen = {s: hands_seen(s, lm) for s, lm in extracted.items()}
            row = {"clip_id": "upload", "class_idx": self.classes[0], "signer_id": -1}
            results = []
            started = time.perf_counter()
            for name in names:
                cfg = next(iter(self.served[name].values()))["config"]
                missing = [s for s in sources_of(cfg) if s not in extracted]
                if missing:
                    results.append({"model": name, "error": f"no features: {errors.get(missing[0], 'not extracted')}"})
                    continue
                if min(seen[s] for s in sources_of(cfg)) < HANDS_SEEN:
                    results.append({"model": name, "error": "no hands were found in this video, so there is nothing to recognise"})
                    continue
                lm = {}
                for s in sources_of(cfg):
                    lm.update(extracted[s])
                p = np.mean([softmax(train.predict_rows(self.model(name, t)[0], cfg, [row], {"upload": lm})) for t in sorted(self.served[name])], axis=0)
                results.append({"model": name, "models_averaged": len(self.served[name]), "top": self.top(p[0])})
            timing["models"] = round(time.perf_counter() - started, 2)
        out = {"frames": frames, "seconds": round(frames / fps, 2) if fps else None, "results": results, "timing": timing}
        if seen.get("rtmw", 0.0) < HANDS_SEEN:
            out["warning"] = "No person with visible hands was found in this video (too dark, too far away, or not a video of a signer)."
        elif "rtmw" in extracted:
            out["skeleton"] = {**skeleton(extracted["rtmw"]), "fps": fps or 30.0}
        return out


class Handler(BaseHTTPRequestHandler):
    server_version = "ethsl-bench"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    bench = None
    token = None
    timeout = 120                                # a request that never arrives must not hold a thread for ever

    def log_request(self, code="-", size="-"):
        # One line per reply: time, method, path, status. The query string may hold the token, so it is left out.
        try:
            path = urlsplit(self.path).path if getattr(self, "command", None) else "-"   # after a bad request line there is no path
        except ValueError:
            path = "?"
        code = code.value if isinstance(code, HTTPStatus) else code
        sys.stderr.write(f"{self.log_date_time_string()} {printable(getattr(self, 'command', None) or '-')} {printable(path)} {printable(code)}\n")

    def log_error(self, fmt, *args):
        # The standard library's error messages quote the request line, token included; the reply itself is logged above.
        pass

    # ---- plumbing --------------------------------------------------------------------------
    def send(self, status, body=b"", kind="application/json", extra=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, obj, status=HTTPStatus.OK):
        self.send(status, json.dumps(plain(obj), allow_nan=False).encode("ascii"))

    def fail(self, status, message):
        self.json({"error": message}, status)

    def allowed(self, query):
        """True if the request carries the token: in the session cookie, or in the address."""
        for part in self.headers.get("Cookie", "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == COOKIE and same(v, self.token):
                return True
        given = query.get("token", [""])[0]
        return bool(given) and same(given, self.token)

    def body(self, limit):
        declared = (self.headers.get("Content-Length") or "0").strip()
        if self.headers.get("Transfer-Encoding") or not (declared.isascii() and declared.isdigit()) or int(declared) > limit:
            self.close_connection = True         # the body is not read
            raise ValueError(f"send a body of at most {max(1, limit // 2 ** 20)} MB with its length declared")
        return self.rfile.read(int(declared))

    # ---- routes ----------------------------------------------------------------------------
    def do_GET(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/health":
            return self.json({"ok": True})
        if not self.allowed(query):
            return self.send(HTTPStatus.FORBIDDEN, b"This page needs the address with the access token that the server wrote when it started.\n",
                             "text/plain; charset=utf-8")
        if url.path == "/" and "token" in query:     # set the cookie and take the token out of the address
            rest = urlencode({k: v[0] for k, v in query.items() if k != "token"})
            where = html.escape("/" + ("?" + rest if rest else ""))
            page = ('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=%s">'
                    '<title>opening</title><a href="%s">continue</a>' % (where, where)).encode("ascii")
            # A page and not a redirect: after a redirect a browser withholds a SameSite=Strict cookie
            # when the visit was started from another site (a link in a mail, a notebook, a chat).
            return self.send(HTTPStatus.OK, page, "text/html; charset=utf-8",
                             [("Set-Cookie", f"{COOKIE}={self.token}; Max-Age={COOKIE_DAYS * 86400}; HttpOnly; SameSite=Strict; Path=/")])
        try:
            if url.path in ("/", "/index.html"):
                return self.static("index.html")
            if url.path.startswith("/static/"):
                return self.static(url.path[len("/static/"):])
            if url.path == "/api/overview":
                return self.json(self.bench.overview())
            if url.path == "/api/clips":
                return self.json(self.bench.clip_list())
            parts = url.path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "clip"] and parts[2] in self.bench.clips:
                if parts[3] == "skeleton":
                    return self.json(self.bench.clip_skeleton(parts[2]))
                if parts[3] == "video" and self.bench.video:
                    return self.video(self.bench.spec.video_root / self.bench.clips[parts[2]]["rel_path"])
            return self.fail(HTTPStatus.NOT_FOUND, "no such page")
        except Exception as e:                       # never let a request take the server down
            return self.fail(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    do_HEAD = do_GET

    def do_POST(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        origin = self.headers.get("Origin")
        if not self.allowed(query) or (origin and urlsplit(origin).netloc != self.headers.get("Host")):
            self.close_connection = True         # the request body is not read
            return self.fail(HTTPStatus.FORBIDDEN, "access token missing, or the request comes from another site")
        try:
            if url.path == "/api/upload":
                blob = self.body(MAX_UPLOAD)
                return self.json(self.bench.upload(blob, [n for n in query.get("models", [""])[0].split(",") if n]))
            asked = json.loads(self.body(2 ** 16) or b"{}")
            if url.path == "/api/predict":
                if asked.get("clip") not in self.bench.clips:
                    return self.fail(HTTPStatus.NOT_FOUND, "no such clip")
                return self.json(self.bench.predict(str(asked.get("model")), asked["clip"]))
            if url.path == "/api/evaluate":
                signer = asked.get("signer")
                if isinstance(signer, bool) or not isinstance(signer, int):
                    return self.fail(HTTPStatus.BAD_REQUEST, "signer must be a number")
                return self.json(self.bench.evaluate(str(asked.get("model")), signer))
            return self.fail(HTTPStatus.NOT_FOUND, "no such page")
        except (LookupError, ValueError) as e:
            return self.fail(HTTPStatus.BAD_REQUEST, str(e))
        except Exception as e:
            return self.fail(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def static(self, name):
        files = {p.name: p for p in STATIC.iterdir() if p.is_file() and p.suffix in TYPES}   # names only: no path can escape the folder
        if name not in files:
            return self.fail(HTTPStatus.NOT_FOUND, "no such file")
        self.send(HTTPStatus.OK, files[name].read_bytes(), TYPES[files[name].suffix])

    def video(self, path):
        size = path.stat().st_size
        start, end, partial = 0, size - 1, False
        span = self.headers.get("Range", "")
        if span.startswith("bytes=") and "," not in span:
            first, _, last = span[len("bytes="):].strip().partition("-")
            if (first == "" or first.isdigit()) and (last == "" or last.isdigit()) and (first or last):
                partial = True
                if first:
                    start, end = int(first), min(int(last), size - 1) if last else size - 1
                else:
                    start = max(0, size - int(last))
                if start > end or start >= size:
                    return self.send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, extra=[("Content-Range", f"bytes */{size}")])
        with open(path, "rb") as f:
            f.seek(start)
            chunk = f.read(end - start + 1)
        self.send(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK, chunk, "video/mp4",
                  [("Accept-Ranges", "bytes")] + ([("Content-Range", f"bytes {start}-{end}/{size}")] if partial else []))


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A browser that closes a connection early (it does so when seeking in a video) is not worth a
        # traceback, and a traceback could carry text sent by the client into the log.
        kind = sys.exc_info()[0]
        if kind is None or not issubclass(kind, (ConnectionError, TimeoutError)):
            sys.stderr.write(f"a request failed: {printable(kind.__name__ if kind else 'unknown error')}\n")


def alarm_seconds(minutes):
    """Whole seconds after which the server stops; refuses values that would mean never, at once, or nonsense."""
    if not (1 / 60 <= minutes <= 30_000_000):         # not-a-number fails this comparison as well
        raise ValueError("--minutes must be a positive number of minutes")
    return int(round(minutes * 60))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 inside a cluster job, so that the login node can reach it")
    ap.add_argument("--port", type=int, default=0, help="0 picks a free port")
    ap.add_argument("--tag", default="v0.1", help="dataset version of the saved models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    ap.add_argument("--address-file", default="webapp_address.txt", help="name of the file in the logs folder that receives the address")
    ap.add_argument("--no-video", action="store_true", help="never serve the recordings, only keypoint drawings")
    ap.add_argument("--minutes", type=float, help="stop by itself after this many minutes")
    args = ap.parse_args()
    try:
        stop_after = alarm_seconds(args.minutes) if args.minutes is not None else None
    except ValueError as e:
        ap.error(str(e))
    address_file = paths.LOGS / Path(args.address_file).name

    torch.set_num_threads(args.threads)
    Handler.bench = Bench(args.tag, args.seed, args.threads, video=not args.no_video)
    Handler.token = secrets.token_urlsafe(24)
    server = Server((args.host, args.port), Handler)
    port = server.server_address[1]
    node = socket.gethostname()
    # Numbers, not the name "localhost": a browser may try that name on another loopback address first,
    # where on a shared machine another user's program could be listening.
    local = f"http://127.0.0.1:{port}/?token={Handler.token}"
    lines = [f"address (this machine):  http://{'127.0.0.1' if args.host == '127.0.0.1' else node}:{port}/?token={Handler.token}"]
    if args.host != "127.0.0.1":
        login = os.environ.get("ETHSL_LOGIN_HOST", "<login host of the cluster>")
        lines += ["from your own computer, first open a tunnel:",
                  f"    ssh -N -L 127.0.0.1:{port}:{node}:{port} {os.environ.get('USER', '<user>')}@{login}",
                  f"then open:               {local}"]
    lines.append("Open the address in a browser. Do not paste it into a command on a shared machine: other users can see program arguments.")
    address_file.parent.mkdir(exist_ok=True)
    address_file.unlink(missing_ok=True)                 # never write through a file left with other permissions
    fd = os.open(address_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines) + "\n")
    served = Handler.bench.served
    print(f"serving {len(served)} configurations ({sum(len(v) for v in served.values())} saved models), {len(Handler.bench.clips)} clips, "
          f"{len(Handler.bench.classes)} classes; the address is in {address_file.name} in the logs folder"
          + (f"; stops by itself after {stop_after} seconds" if stop_after else ""), flush=True)
    threading.Thread(target=Handler.bench.warm_up, daemon=True).start()

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)                  # a cancelled job should also remove its address file
    if stop_after:
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(stop_after)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        address_file.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        server.socket.close()                            # no new requests
        Handler.bench.lock.acquire(timeout=60)           # a model that is running finishes first: leaving in the middle of it aborts the process


if __name__ == "__main__":
    main()
