"""Clip manifest: one row per annotated clip, whether or not the video is on disk.

The manifest is the only place the rest of the code learns which clips exist, who signed
them and under which condition. Labels are the original folder strings (`gloss`) and the
class index is their order of first appearance in CSVNEW.csv, so later corrections to
spelling, translation or class merges never change what a model was trained on.
"""
import csv
import hashlib
import json
import struct
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool

import cv2
import numpy as np

from . import paths

# Whole-frame brightness of the middle frame separates the two backdrops of the main
# signers with a clear gap on the clips audited so far. A fold-texture score (how much the
# column-wise brightness profile of the top of the frame oscillates) is an independent
# cross-check: a clip whose brightness is near the threshold or whose texture contradicts
# it is flagged for a human look. Re-check both thresholds whenever clips are added.
FRAME_LUMA_THRESHOLD = 135.0
FRAME_LUMA_MARGIN = 4.0
FOLD_ENERGY_WALL_MAX = 6.0      # a "wall" clip with more fold texture than this is suspect
FOLD_ENERGY_CURTAIN_MIN = 3.0   # a "curtain" clip with less than this is suspect
# A gap longer than this between consecutive export timestamps starts a new sitting.
SITTING_GAP_MINUTES = 30.0
# A gap longer than this starts a new session: one stretch of work, which may run past
# midnight and may hold several sittings. Used to group glosses that share a recording set-up.
SESSION_GAP_HOURS = 6.0

FIELDS = [
    "clip_id", "gloss", "class_idx", "signer_id", "variation_id", "split_shipped",
    "rel_path", "on_disk", "usable", "n_frames", "fps", "width", "height", "file_bytes",
    "sha256", "content_hash", "dup_of", "creation_time", "export_date", "export_sitting", "export_session",
    "fold_energy", "frame_luma", "backdrop", "backdrop_check", "backdrop_expected", "variation_mismatch",
]


def load_annotations():
    """Rows of CSVNEW.csv joined with the shipped split, in CSV order."""
    with open(paths.ANNOT_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(paths.SPLIT_JSON, encoding="utf-8") as f:
        split = {i["video_id"]: i["split"] for g in json.load(f) for i in g["instances"]}
    class_idx = {}
    out = []
    for r in rows:
        class_idx.setdefault(r["gloss"], len(class_idx))
        out.append({
            "clip_id": r["video_id"].rsplit(".", 1)[0],
            "gloss": r["gloss"],
            "class_idx": class_idx[r["gloss"]],
            "signer_id": int(r["signer_id"]),
            "variation_id": int(r["variation_id"]),
            "split_shipped": split.get(r["video_id"], ""),
            "rel_path": f"{r['gloss']}/{r['video_id']}",
        })
    return out


def _creation_time(path):
    """Creation time stored in the MP4 movie header (the editing app's export time), as ISO text."""
    try:
        with open(path, "rb") as f:
            end = path.stat().st_size
            pos = 0
            while pos < end:                       # walk the top-level boxes to 'moov'
                f.seek(pos)
                size, kind = struct.unpack(">I4s", f.read(8))
                header = 8
                if size == 1:
                    size, header = struct.unpack(">Q", f.read(8))[0], 16
                if kind == b"moov":
                    body = f.read(min(size - header, 1 << 16))
                    i = body.find(b"mvhd")
                    if i < 0:
                        return ""
                    version = body[i + 4]
                    raw = body[i + 8:i + 16] if version == 1 else body[i + 8:i + 12]
                    seconds = int.from_bytes(raw, "big")
                    return (datetime(1904, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)).isoformat()
                if size < header:
                    return ""
                pos += size
    except (OSError, struct.error):
        pass
    return ""


def _gray(frame, size):
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)


def _probe(rel_path):
    """Technical fields of one clip. Runs in a worker process."""
    path = paths.DATASET / rel_path
    if not path.exists():
        return rel_path, None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = {}
    for q in (0.0, 0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * q))
        ok, frame = cap.read()
        if ok:
            frames[q] = frame
    cap.release()
    if n <= 0 or len(frames) < 4:
        return rel_path, {"n_frames": 0}
    # Two exports of the same take differ in container bytes but not in pixels, so the
    # duplicate check hashes decoded content: frame count plus three coarse thumbnails.
    coarse = np.stack([_gray(frames[q], (16, 16)) // 8 for q in (0.25, 0.5, 0.75)])
    content = hashlib.md5(np.int64(n).tobytes() + coarse.tobytes()).hexdigest()
    top_band = _gray(frames[0.0], (480, 270))[5:60].astype(np.float32)
    fold_energy = float(np.std(np.diff(top_band.mean(axis=0))))
    frame_luma = float(_gray(frames[0.5], (160, 90)).mean())
    return rel_path, {
        "n_frames": n, "fps": round(fps, 3), "width": width, "height": height,
        "file_bytes": path.stat().st_size, "sha256": h.hexdigest(), "content_hash": content,
        "creation_time": _creation_time(path), "fold_energy": round(fold_energy, 3), "frame_luma": round(frame_luma, 2),
    }


def _assign_sittings(rows):
    """Number export sittings and sessions from the editing app's timestamps (not recording times)."""
    timed = []
    for r in rows:
        try:
            timed.append((datetime.fromisoformat(r["creation_time"].replace("Z", "+00:00")), r))
        except (ValueError, AttributeError):
            r["export_date"] = r["export_sitting"] = r["export_session"] = ""
    timed.sort(key=lambda x: x[0])
    sitting, session, prev = 0, 0, None
    for t, r in timed:
        if prev is not None:
            gap = (t - prev).total_seconds()
            sitting += gap > SITTING_GAP_MINUTES * 60
            session += gap > SESSION_GAP_HOURS * 3600
        prev = t
        r["export_date"] = t.date().isoformat()
        r["export_sitting"], r["export_session"] = sitting, session


PROBE_CACHE = paths.METADATA / "probe_cache.json"


def _stamp(rel_path):
    st = (paths.DATASET / rel_path).stat()
    return [st.st_size, int(st.st_mtime)]


def build(workers=8):
    rows = load_annotations()
    cache = json.loads(PROBE_CACHE.read_text(encoding="utf-8")) if PROBE_CACHE.exists() else {}
    present = [r["rel_path"] for r in rows if (paths.DATASET / r["rel_path"]).exists()]
    stamps = {p: _stamp(p) for p in present}
    todo = [p for p in present if cache.get(p, {}).get("stamp") != stamps[p]]
    if todo:
        with Pool(workers) as pool:
            for rel_path, fields in pool.imap_unordered(_probe, todo, chunksize=8):
                cache[rel_path] = {"stamp": stamps[rel_path], "fields": fields}
        paths.METADATA.mkdir(exist_ok=True)
        PROBE_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    probed = {r["rel_path"]: cache[r["rel_path"]]["fields"] if r["rel_path"] in stamps else None for r in rows}
    first_with_content = {}
    for r in sorted(rows, key=lambda r: int(r["clip_id"])):
        p = probed[r["rel_path"]]
        r["on_disk"] = int(bool(p) and p.get("n_frames", 0) > 0)
        for k in ("n_frames", "fps", "width", "height", "file_bytes", "sha256", "content_hash", "creation_time", "fold_energy", "frame_luma"):
            r[k] = p.get(k, "") if p else ""
        r["dup_of"] = ""
        if r["on_disk"]:
            # Only clips of the same signer and gloss can be the same take.
            key = (r["content_hash"], r["signer_id"], r["gloss"])
            if key in first_with_content:
                r["dup_of"] = first_with_content[key]
            else:
                first_with_content[key] = r["clip_id"]
        r["usable"] = int(r["on_disk"] and not r["dup_of"])
        r["backdrop_expected"] = "wall" if r["variation_id"] <= 2 else "curtain"
        if not r["on_disk"]:
            r["backdrop"] = r["backdrop_check"] = r["variation_mismatch"] = ""
        elif r["signer_id"] in paths.PROBE_SIGNERS:
            r["backdrop"], r["backdrop_check"], r["variation_mismatch"] = "room5", 0, 0
        else:
            curtain = r["frame_luma"] < FRAME_LUMA_THRESHOLD
            r["backdrop"] = "curtain" if curtain else "wall"
            near = abs(r["frame_luma"] - FRAME_LUMA_THRESHOLD) < FRAME_LUMA_MARGIN
            odd_texture = r["fold_energy"] < FOLD_ENERGY_CURTAIN_MIN if curtain else r["fold_energy"] > FOLD_ENERGY_WALL_MAX
            r["backdrop_check"] = int(near or odd_texture)
            r["variation_mismatch"] = int(r["backdrop"] != r["backdrop_expected"])
    _assign_sittings([r for r in rows if r["on_disk"]])
    for r in rows:
        for k in ("export_date", "export_sitting", "export_session"):
            r.setdefault(k, "")
    return rows


def save(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)


_INT = ("class_idx", "signer_id", "variation_id", "on_disk", "usable", "n_frames", "width", "height",
        "backdrop_check", "variation_mismatch", "export_sitting", "export_session")
_FLOAT = ("fps", "fold_energy", "frame_luma")


def load(path=None):
    """Manifest rows as dicts with numeric fields converted (empty values stay None)."""
    path = path or paths.METADATA / "manifest.tsv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for keys, cast in ((_INT, int), (_FLOAT, float)):
            for k in keys:
                if k in r:
                    r[k] = cast(float(r[k])) if r[k] != "" else None
        for k in ("on_disk", "usable", "n_frames"):
            r[k] = r[k] or 0
    return rows
