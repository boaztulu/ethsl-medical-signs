"""Manifest for the AUTSL public benchmark, in the same format as the project manifest.

    python scripts/autsl_manifest.py

Reads external/autsl/AUTSL/{train,val,test}_labels.csv and the clip files next to them and
writes external/autsl/manifest.tsv. AUTSL names clips signer<S>_sample<N>_color.mp4, so
the signer of every clip is known; the official split is by signer (31 / 6 / 6).

It also writes external/autsl/fewsigner_classes.txt: the 100 classes used for the
few-signer simulation. The simulation trains on 4 of the 7 signers who recorded many clips
per sign (0, 1, 2, 7, 8, 12, 13) and tests on signers it has not seen, which imitates the
regime of the Ethiopian dataset. A class qualifies if each of those 7 signers has at least
6 clips of it and every other train or validation signer has at least one; the first 100
qualifying class ids are taken. The official test signers are not used in the simulation.
"""
import collections
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
AUTSL = ROOT / "external" / "autsl"
HEAVY_SIGNERS = (0, 1, 2, 7, 8, 12, 13)
FIELDS = ["clip_id", "gloss", "class_idx", "signer_id", "variation_id", "split_shipped", "rel_path",
          "on_disk", "usable", "n_frames", "fps", "width", "height"]


def main():
    base = AUTSL / "AUTSL"
    names = {}
    with open(base / "SignList_ClassId_TR_EN.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            names[int(r["ClassId"])] = r["EN"]
    rows = []
    for split, label_file in (("train", "train_labels.csv"), ("val", "val_labels.csv"), ("test", "test_labels.csv")):
        path = base / label_file
        if not path.exists() and split == "val":
            path = base / "validation_labels.csv"
        with open(path, encoding="utf-8") as f:
            for stem, cls in csv.reader(f):
                signer = int(stem.split("_")[0].replace("signer", ""))
                rel = f"AUTSL/{split}/{stem}_color.mp4"
                rows.append({"clip_id": stem, "gloss": names[int(cls)], "class_idx": int(cls), "signer_id": signer,
                             "variation_id": 0, "split_shipped": split, "rel_path": rel,
                             "on_disk": int((AUTSL / rel).exists())})
    for r in rows:
        r["usable"] = r["on_disk"]
        r["n_frames"] = r["fps"] = r["width"] = r["height"] = ""
        if r["on_disk"]:
            cap = cv2.VideoCapture(str(AUTSL / r["rel_path"]))
            r["n_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            r["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 2)
            r["width"], r["height"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
    with open(AUTSL / "manifest.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    dev = [r for r in rows if r["split_shipped"] != "test" and r["usable"]]
    cell = collections.Counter((r["class_idx"], r["signer_id"]) for r in dev)
    dev_signers = sorted({r["signer_id"] for r in dev})
    qualifying = [c for c in sorted(names) if all(cell[(c, s)] >= 6 for s in HEAVY_SIGNERS)
                  and all(cell[(c, s)] >= 1 for s in dev_signers)]
    chosen = qualifying[:100]
    (AUTSL / "fewsigner_classes.txt").write_text("\n".join(map(str, chosen)) + "\n")

    C = collections.Counter
    print(f"clips: {len(rows)} | on disk: {sum(r['on_disk'] for r in rows)} | by split: {dict(C(r['split_shipped'] for r in rows))}")
    print(f"signers by split: " + ", ".join(f"{s}: {len({r['signer_id'] for r in rows if r['split_shipped'] == s})}" for s in ('train', 'val', 'test')))
    print(f"classes qualifying for the few-signer simulation: {len(qualifying)}; using the first {len(chosen)}")
    sub = [r for r in dev if r["class_idx"] in set(chosen)]
    print(f"clips needed for the simulation (train+val signers, {len(chosen)} classes): {len(sub)}; frames: {sum(r['n_frames'] for r in sub)}")
    if len(chosen) < 100:
        sys.exit("fewer than 100 classes qualify: check the download")


if __name__ == "__main__":
    main()
