"""Write the public keypoint release of the Ethiopian medical-sign clips.

    python scripts/export_keypoints.py --out ../release/ethsl_medical_keypoints_v1

For every usable clip that has RTMW keypoints, the release keeps only what the models of the
paper read: the 11 upper-body points (nose, eyes, ears, shoulders, elbows, wrists), the 21
points of each hand and the 20 mouth points of the COCO-WholeBody layout, with their scores
and the frame size. Nothing else of the face, no hips or feet, no person box and no image is
written. It also writes

    metadata.csv              one row per clip: sign, English working label, signer (S1 to S6),
                              take condition, recording session, frames, frame rate
    recording_properties.csv  the per-clip recording properties of scripts/shortcut_baselines.py
                              (computed from MediaPipe landmarks, which are not released)
    keypoints.npz             arrays <clip id>__kpts (frames, 73, 2), <clip id>__scores (frames, 73),
                              <clip id>__size (width, height)
    POINTS.txt                which COCO-WholeBody index each of the 73 points is

Signers 1 to 5 of the paper are signers 0 to 4 of the manifest; signer 6 (the sixth signer,
recorded in another room) is signer 5.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shortcut_baselines import recording_features  # noqa: E402

from ethsl import data, datasets, manifest, paths  # noqa: E402

KEEP = list(range(11)) + list(range(91, 133)) + list(range(71, 91))     # body, left hand, right hand, mouth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = datasets.ETHSL
    rows = [r for r in manifest.load(spec.manifest) if r["usable"]]
    with open(paths.METADATA / "glosses.tsv", encoding="utf-8", newline="") as f:
        english = {int(r["index"]): r["english"] for r in csv.DictReader(f, delimiter="\t")}
    rtmw = data.load_landmarks(rows, spec.features / "rtmw")
    mp = data.load_landmarks(rows, spec.features / "mediapipe_holistic")
    arrays, meta, props = {}, [], []
    for r in rows:
        lm = rtmw[r["clip_id"]]
        arrays[f"{r['clip_id']}__kpts"] = lm["kpts"][:, KEEP].astype(np.float32)
        arrays[f"{r['clip_id']}__scores"] = lm["scores"][:, KEEP].astype(np.float32)
        arrays[f"{r['clip_id']}__size"] = np.asarray(lm["size"], np.int32)
        meta.append({"clip_id": r["clip_id"], "sign": r["gloss"], "class_index": r["class_idx"],
                     "english_working_label": english.get(r["class_idx"], ""), "signer": f"S{r['signer_id'] + 1}",
                     "take_condition": r["variation_id"], "recording_session": r["export_session"],
                     "frames": r["n_frames"], "fps": r["fps"]})
        f = recording_features(r, mp[r["clip_id"]])
        props.append({"clip_id": r["clip_id"], "frames": f["length"][0], "frame_brightness": f["backdrop"][0],
                      "backdrop_texture": f["backdrop"][1], "body_centre_x": round(float(f["camera"][0]), 5),
                      "body_centre_y": round(float(f["camera"][1]), 5), "shoulder_width": round(float(f["camera"][2]), 5),
                      **{k: round(float(v), 5) for k, v in zip(("visibility_left_hip", "visibility_right_hip", "visibility_left_shoulder",
                                                               "visibility_right_shoulder", "visibility_nose"), f["visibility"])},
                      "share_left_hand_found": round(float(f["hands_found"][0]), 5),
                      "share_right_hand_found": round(float(f["hands_found"][1]), 5)})
    np.savez_compressed(out / "keypoints.npz", **arrays)
    for name, table in (("metadata.csv", meta), ("recording_properties.csv", props)):
        with open(out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    labels = (["nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder", "left elbow",
               "right elbow", "left wrist", "right wrist"] + [f"left hand {i}" for i in range(21)]
              + [f"right hand {i}" for i in range(21)] + [f"mouth {i}" for i in range(20)])
    (out / "POINTS.txt").write_text("\n".join(f"{i}\t{k}\t{name}" for i, (k, name) in enumerate(zip(KEEP, labels))) + "\n",
                                    encoding="utf-8")
    summary = {"clips": len(rows), "signers": sorted({m["signer"] for m in meta}), "signs": len({m["sign"] for m in meta}),
               "points": len(KEEP)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
