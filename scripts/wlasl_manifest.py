"""Manifest for WLASL (American Sign Language, 2,000 glosses), in the project manifest format.

    python scripts/wlasl_manifest.py

Reads external/wlasl/WLASL_v0.3.json and the clips under external/wlasl/video_format/
(named <video id>-wlasl-<gloss>.mp4 in train/, dev/ and test/) and writes
external/wlasl/manifest.tsv. WLASL is used here only to pretrain encoders.
"""
import collections
import csv
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
WLASL = ROOT / "external" / "wlasl"
FIELDS = ["clip_id", "gloss", "class_idx", "signer_id", "variation_id", "split_shipped", "rel_path",
          "on_disk", "usable", "n_frames", "fps", "width", "height"]


def main():
    files = {p.name.split("-wlasl-")[0]: p for p in (WLASL / "video_format").glob("*/*.mp4")}
    with open(WLASL / "WLASL_v0.3.json", encoding="utf-8") as f:
        glosses = json.load(f)
    rows = []
    for class_idx, g in enumerate(glosses):
        for inst in g["instances"]:
            path = files.get(inst["video_id"])
            row = {"clip_id": inst["video_id"], "gloss": g["gloss"], "class_idx": class_idx, "signer_id": inst["signer_id"],
                   "variation_id": inst["variation_id"], "split_shipped": inst["split"],
                   "rel_path": str(path.relative_to(WLASL)) if path else "", "on_disk": int(path is not None),
                   "n_frames": "", "fps": "", "width": "", "height": ""}
            if path:
                cap = cv2.VideoCapture(str(path))
                row["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                row["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 2)
                row["width"], row["height"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
            row["usable"] = int(bool(path) and row["n_frames"] >= 8)
            rows.append(row)
    with open(WLASL / "manifest.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    usable = [r for r in rows if r["usable"]]
    frames = sorted(r["n_frames"] for r in usable)
    print(f"clips: {len(rows)} | on disk: {sum(r['on_disk'] for r in rows)} | usable: {len(usable)} | classes: {len(glosses)}")
    print("by split:", dict(collections.Counter(r["split_shipped"] for r in usable)))
    print(f"frames per clip: min {frames[0]}, median {frames[len(frames) // 2]}, max {frames[-1]}; total {sum(frames)}")


if __name__ == "__main__":
    main()
