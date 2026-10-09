"""DINOv2 features of hand and face crops for every usable clip (run in the `ethsl` environment).

    python scripts/extract_crops_dino.py --shard 0 --num-shards 8
    python scripts/extract_crops_dino.py --download-only          (once, on a node with internet)

Keypoints say where the hands are but lose most of the handshape; a frozen image encoder on
a native-resolution crop of each hand keeps it. For every frame this script cuts three
square crops (left hand, right hand, face) located with the cached RTMW keypoints, runs a
frozen DINOv2 ViT-S/14 on them and stores the class-token feature of each.

Writes <out>/<clip_id>.npz with
    feats       (T, 3, 384) float16   parts in the order left hand, right hand, face
    feats_flip  (T, 3, 384) float16   the same crops flipped left-right (for mirrored signing)
Crops never contain the backdrop beyond a hand's surroundings, so this stream does not see
the recording set-up the way a whole-frame model would. Existing outputs are skipped.
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[2]
MODEL = "facebook/dinov2-small"
PARTS = {"lh": (slice(91, 112), 1.6), "rh": (slice(112, 133), 1.6), "face": (slice(23, 91), 1.4)}  # keypoints, box scale
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def smooth(a, k=5):
    """Moving median over time, to keep the crop window from jittering with the keypoints."""
    pad = k // 2
    padded = np.concatenate([np.repeat(a[:1], pad, 0), a, np.repeat(a[-1:], pad, 0)])
    return np.median(np.stack([padded[i:i + len(a)] for i in range(k)]), axis=0)


def crop_windows(kpts, height):
    """Per part, the centre (T,2) and side (T,) of a square window around its keypoints."""
    out = {}
    for name, (idx, scale) in PARTS.items():
        pts = kpts[:, idx]
        centre = smooth((pts.max(1) + pts.min(1)) / 2)
        side = smooth(np.maximum((pts.max(1) - pts.min(1)).max(1) * scale, 0.10 * height))
        out[name] = (centre, side)
    return out


def clip_crops(path, kpts, size=224):
    """(T, 3, size, size, 3) uint8 RGB crops of one clip."""
    cap = cv2.VideoCapture(str(path))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    windows = crop_windows(kpts, height)
    crops = []
    for t in range(len(kpts)):
        ok, frame = cap.read()
        if not ok:
            break
        row = []
        for name in PARTS:
            centre, side = windows[name]
            s = max(8, int(round(side[t])))
            patch = cv2.getRectSubPix(frame, (s, s), (float(centre[t, 0]), float(centre[t, 1])))   # replicates the border
            row.append(cv2.cvtColor(cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        crops.append(row)
    cap.release()
    return np.array(crops, np.uint8)


@torch.inference_mode()
def encode(model, images, batch=96):
    """Class-token features of uint8 RGB images (N, H, W, 3)."""
    out = []
    for i in range(0, len(images), batch):
        x = (images[i:i + batch].astype(np.float32) / 255 - MEAN) / STD
        out.append(model(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2)).last_hidden_state[:, 0].numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "metadata" / "manifest.tsv"))
    ap.add_argument("--video-root", default=str(ROOT / "dataset"), help="folder the manifest's rel_path is relative to")
    ap.add_argument("--keypoints", default=str(ROOT / "features" / "rtmw"), help="folder of RTMW keypoint files")
    ap.add_argument("--out", default=str(ROOT / "features" / "dino_s"))
    ap.add_argument("--classes-file", help="text file of class ids; only clips of these classes are processed")
    ap.add_argument("--splits", nargs="*", help="only clips whose split_shipped is one of these")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--download-only", action="store_true", help="fetch the model into the cache and exit")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    model = AutoModel.from_pretrained(MODEL, local_files_only=not args.download_only).eval()
    if args.download_only:
        print("model is in the cache")
        return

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
        with np.load(Path(args.keypoints) / f"{r['clip_id']}.npz") as z:
            kpts = z["kpts"]
        crops = clip_crops(Path(args.video_root) / r["rel_path"], kpts)
        if len(crops) != len(kpts):
            print(f"WARNING {r['clip_id']}: decoded {len(crops)} frames, keypoints have {len(kpts)}", flush=True)
        flat = crops.reshape((-1,) + crops.shape[2:])
        feats = encode(model, flat).reshape(len(crops), len(PARTS), -1)
        feats_flip = encode(model, flat[:, :, ::-1].copy()).reshape(len(crops), len(PARTS), -1)
        tmp = out / f".{r['clip_id']}.tmp.npz"
        np.savez(tmp, feats=feats.astype(np.float16), feats_flip=feats_flip.astype(np.float16))
        tmp.rename(target)
        done += 1
        if done % 20 == 0:
            print(f"shard {args.shard}: {done} clips written", flush=True)
    print(f"shard {args.shard}: finished, {done} new clips of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
