"""RTMW whole-body keypoints (133 points, COCO-WholeBody order) for every usable clip.

    python scripts/extract_rtmw.py --shard 0 --num-shards 8          (run in the `ethsl` environment)
    python scripts/extract_rtmw.py --download-only                   (once, on a node with internet)

Writes features/rtmw/<clip_id>.npz with
    kpts (T,133,2) pixel coordinates   scores (T,133)   bbox (4,) person box used   size (2,) frame width, height
Keypoint order: 0-16 body, 17-22 feet, 23-90 face, 91-111 left hand, 112-132 right hand.
The signer sits alone in front of a fixed camera, so the person box is found once per clip
(union of detections on three frames, widened, full frame height so raised and lowered
hands stay inside) instead of once per frame; this also keeps the crop steady over time.
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rtmlib import RTMPose, YOLOX
from rtmlib.tools.file import download_checkpoint
from rtmlib.tools.solution.wholebody import Wholebody

ROOT = Path(__file__).resolve().parents[2]
MODELS = Wholebody.MODE["performance"]  # YOLOX-m person detector + RTMW-l (distilled from x) at 384x288


def limit_threads(tool, url, threads):
    """Rebuild a tool's inference session with a fixed thread count.

    rtmlib opens its sessions with onnxruntime's default of one thread per core of the
    machine, which oversubscribes badly inside a job that was given only a few cores.
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    tool.session = ort.InferenceSession(download_checkpoint(url), sess_options=options, providers=tool.session.get_providers())


def person_box(detector, frames, width, height, widen=0.15):
    boxes = []
    for f in frames:
        found = np.asarray(detector(f)).reshape(-1, 4)
        if len(found):
            areas = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
            boxes.append(found[areas.argmax()])
    if not boxes:
        return np.array([0, 0, width, height], np.float32)
    boxes = np.stack(boxes)
    x0, x1 = boxes[:, 0].min(), boxes[:, 2].max()
    pad = widen * (x1 - x0)
    return np.array([max(0, x0 - pad), 0, min(width, x1 + pad), height], np.float32)


def extract(path, detector, pose, stride=1):
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frames.append(frame)
        i += 1
    cap.release()
    if not frames:
        return None
    height, width = frames[0].shape[:2]
    box = person_box(detector, [frames[0], frames[len(frames) // 2], frames[-1]], width, height)
    kpts, scores = [], []
    for f in frames:
        k, s = pose(f, bboxes=[box])
        kpts.append(k[0])
        scores.append(s[0])
    return dict(kpts=np.stack(kpts).astype(np.float32), scores=np.stack(scores).astype(np.float32),
                bbox=box, size=np.array([width, height], np.int32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "manifest.tsv"))
    ap.add_argument("--video-root", default=str(ROOT / "dataset"), help="folder the manifest's rel_path is relative to")
    ap.add_argument("--out", default=str(ROOT / "features" / "rtmw"))
    ap.add_argument("--classes-file", help="text file of class ids; only clips of these classes are processed")
    ap.add_argument("--splits", nargs="*", help="only clips whose split_shipped is one of these")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th frame (for large pretraining sets)")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)), help="CPU threads for inference")
    ap.add_argument("--download-only", action="store_true", help="fetch the model files into the cache and exit")
    args = ap.parse_args()

    detector = YOLOX(MODELS["det"], model_input_size=MODELS["det_input_size"], backend="onnxruntime", device=args.device)
    pose = RTMPose(MODELS["pose"], model_input_size=MODELS["pose_input_size"], backend="onnxruntime", device=args.device)
    if args.download_only:
        print("models are in the cache")
        return
    limit_threads(detector, MODELS["det"], args.threads)
    limit_threads(pose, MODELS["pose"], args.threads)
    cv2.setNumThreads(args.threads)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["usable"] == "1"]
    if args.classes_file:
        keep = set(Path(args.classes_file).read_text().split())
        rows = [r for r in rows if r["class_idx"] in keep]
    if args.splits:
        rows = [r for r in rows if r["split_shipped"] in args.splits]
    rows = rows[args.shard::args.num_shards]
    done = 0
    for r in rows:
        target = out / f"{r['clip_id']}.npz"
        if target.exists():
            continue
        arrays = extract(Path(args.video_root) / r["rel_path"], detector, pose, args.stride)
        if arrays is None:
            print(f"WARNING {r['clip_id']}: no frame could be decoded; skipped", flush=True)
            continue
        tmp = out / f".{r['clip_id']}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.rename(target)
        done += 1
        if done % 20 == 0:
            print(f"shard {args.shard}: {done} clips written", flush=True)
    print(f"shard {args.shard}: finished, {done} new clips of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
