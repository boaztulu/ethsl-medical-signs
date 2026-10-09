"""Manifest for ASL Citizen (American Sign Language, 2,731 signs, 52 signers), in the project format.

    python scripts/aslcitizen_manifest.py

Reads external/aslcitizen/ASL_Citizen/splits/{train,val,test}.csv and writes
external/aslcitizen/manifest.tsv. ASL Citizen's split is by signer (35 / 6 / 11). It is used
here to pretrain encoders, on its train and validation signers only, so that its test
signers stay untouched in case a benchmark number on it is wanted later.
Licence (use.txt in the archive): non-commercial research only, no redistribution.
"""
import collections
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "external" / "aslcitizen"
FIELDS = ["clip_id", "gloss", "class_idx", "signer_id", "variation_id", "split_shipped", "rel_path",
          "on_disk", "usable", "n_frames", "fps", "width", "height"]


def main():
    raw = []
    for split in ("train", "val", "test"):
        with open(BASE / "ASL_Citizen" / "splits" / f"{split}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                raw.append((split, r))
    class_idx = {g: i for i, g in enumerate(sorted({r["Gloss"] for _, r in raw}))}
    rows = []
    for split, r in raw:
        rel = f"ASL_Citizen/videos/{r['Video file']}"
        row = {"clip_id": r["Video file"][:-4], "gloss": r["Gloss"], "class_idx": class_idx[r["Gloss"]],
               "signer_id": int(r["Participant ID"][1:]), "variation_id": 0, "split_shipped": split, "rel_path": rel,
               "on_disk": int((BASE / rel).exists()), "n_frames": "", "fps": "", "width": "", "height": ""}
        if row["on_disk"]:
            cap = cv2.VideoCapture(str(BASE / rel))
            row["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            row["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 2)
            row["width"], row["height"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        row["usable"] = int(bool(row["on_disk"]) and row["n_frames"] >= 8)
        rows.append(row)
    with open(BASE / "manifest.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    usable = [r for r in rows if r["usable"]]
    frames = sorted(r["n_frames"] for r in usable)
    C = collections.Counter
    print(f"clips: {len(rows)} | usable: {len(usable)} | classes: {len(class_idx)} | signers: {len({r['signer_id'] for r in rows})}")
    print("by split:", dict(C(r["split_shipped"] for r in usable)), "| signers by split:",
          {s: len({r['signer_id'] for r in usable if r['split_shipped'] == s}) for s in ('train', 'val', 'test')})
    print(f"frames per clip: min {frames[0]}, median {frames[len(frames) // 2]}, max {frames[-1]}; total {sum(frames)}")
    print("resolutions:", C((r["width"], r["height"]) for r in usable).most_common(4), "| fps:", C(r["fps"] for r in usable).most_common(3))


if __name__ == "__main__":
    main()
