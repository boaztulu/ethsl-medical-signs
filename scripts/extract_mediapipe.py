"""MediaPipe Holistic landmarks for every usable clip (run in the `ethsl-mp` environment).

    python scripts/extract_mediapipe.py --shard 0 --num-shards 8

Writes features/mediapipe_holistic/<clip_id>.npz with
    pose (T,33,4: x, y, z, visibility)   face (T,468,3)   lh, rh (T,21,3)
    present (T,4 bool: pose, face, left hand, right hand)   size (2,: frame width, height)
Coordinates are MediaPipe's normalised image coordinates. Parts that were not detected in
a frame are zeros (what the two earlier baselines feed their models) and are
marked absent in `present`, so newer models can treat them as missing instead.
Existing outputs are skipped, so the job can be re-run after clips are added.
"""
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def landmarks(lms, n, dims):
    if lms is None:
        return np.zeros((n, dims), np.float32), False
    pts = lms.landmark
    if dims == 4:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in pts], np.float32), True
    return np.array([[p.x, p.y, p.z] for p in pts], np.float32), True


def extract(path, complexity):
    cap = cv2.VideoCapture(str(path))
    size = np.array([int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))], np.int32)
    pose, face, lh, rh, present = [], [], [], [], []
    # A fresh tracker per clip: tracking state must not carry over between clips.
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=complexity,
                                        smooth_landmarks=True, refine_face_landmarks=False) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            p, has_p = landmarks(res.pose_landmarks, 33, 4)
            f, has_f = landmarks(res.face_landmarks, 468, 3)
            left, has_l = landmarks(res.left_hand_landmarks, 21, 3)
            right, has_r = landmarks(res.right_hand_landmarks, 21, 3)
            pose.append(p); face.append(f[:468]); lh.append(left); rh.append(right)
            present.append([has_p, has_f, has_l, has_r])
    cap.release()
    if not pose:
        return None
    return dict(pose=np.stack(pose), face=np.stack(face), lh=np.stack(lh), rh=np.stack(rh),
                present=np.array(present, bool), size=size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "manifest.tsv"))
    ap.add_argument("--video-root", default=str(ROOT / "dataset"), help="folder the manifest's rel_path is relative to")
    ap.add_argument("--out", default=str(ROOT / "features" / "mediapipe_holistic"))
    ap.add_argument("--classes-file", help="text file of class ids; only clips of these classes are processed")
    ap.add_argument("--splits", nargs="*", help="only clips whose split_shipped is one of these")
    ap.add_argument("--complexity", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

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
        arrays = extract(Path(args.video_root) / r["rel_path"], args.complexity)
        if arrays is None:
            print(f"WARNING {r['clip_id']}: no frame could be decoded; skipped", flush=True)
            continue
        if len(arrays["pose"]) != int(r["n_frames"]):
            print(f"WARNING {r['clip_id']}: decoded {len(arrays['pose'])} frames, manifest says {r['n_frames']}", flush=True)
        tmp = out / f".{r['clip_id']}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.rename(target)
        done += 1
        if done % 20 == 0:
            print(f"shard {args.shard}: {done} clips written", flush=True)
    print(f"shard {args.shard}: finished, {done} new clips of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
