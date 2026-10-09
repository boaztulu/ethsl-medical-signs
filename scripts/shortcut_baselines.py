"""How well can the gloss be predicted without looking at the sign?

    python scripts/shortcut_baselines.py [--min-clips 6]

When glosses are recorded in separate sittings, properties of the recording can carry
class information that survives leave-one-signer-out. This script fits
a logistic regression on such properties alone, with the same outer folds as the models.
Its accuracy is the floor every model result has to be read against.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, folds, keypoints, manifest  # noqa: E402


def recording_features(row, lm):
    """Per-clip quantities that the sign does not determine."""
    width, height = lm.get("size", keypoints.DEFAULT_SIZE)
    body = lm["pose"][:, :, :2] * np.array([width / height, 1.0], np.float32)
    mid = np.median((body[:, 11] + body[:, 12]) / 2, axis=0)
    width = np.median(np.linalg.norm(body[:, 11] - body[:, 12], axis=-1))
    vis = lm["pose"][:, :, 3].mean(axis=0)
    return {
        "length": [row["n_frames"]],
        "backdrop": [row["frame_luma"], row["fold_energy"]],
        "camera": [mid[0], mid[1], width],                       # where and how large the signer is in the frame
        "visibility": [vis[23], vis[24], vis[11], vis[12], vis[0]],   # hips, shoulders, nose: what the framing shows
        "hands_found": [lm["present"][:, 2].mean(), lm["present"][:, 3].mean()],
    }


FEATURE_SETS = {
    "clip length": ["length"],
    "backdrop brightness and texture": ["backdrop"],
    "camera placement": ["camera"],
    "body visibility": ["visibility"],
    "share of frames with each hand found": ["hands_found"],
    "all of the above": ["length", "backdrop", "camera", "visibility", "hands_found"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-clips", type=int, default=4)
    args = ap.parse_args()
    spec = datasets.ETHSL
    rows = manifest.load(spec.manifest)
    classes = folds.complete_classes(rows, spec.main_signers, args.min_clips)
    label = {c: i for i, c in enumerate(classes)}
    rows = folds.select(rows, spec.main_signers, classes)
    landmarks = data.load_landmarks(rows, spec.features / "mediapipe_holistic")
    feats = {r["clip_id"]: recording_features(r, landmarks[r["clip_id"]]) for r in rows}
    print(f"{len(classes)} classes, {len(rows)} clips, chance {100 / len(classes):.1f}%")
    for name, groups in FEATURE_SETS.items():
        per_signer = {}
        for fold in folds.nested_loso(spec.main_signers):
            train, test = folds.select(rows, fold["dev"]), folds.select(rows, [fold["test"]])
            folds.check_disjoint(train, test, spec.probe_signers)

            def xy(part):
                x = np.array([np.concatenate([feats[r["clip_id"]][g] for g in groups]) for r in part], float)
                return x, np.array([label[r["class_idx"]] for r in part])

            (xtr, ytr), (xte, yte) = xy(train), xy(test)
            scaler = StandardScaler().fit(xtr)
            clf = LogisticRegression(max_iter=5000).fit(scaler.transform(xtr), ytr)
            per_signer[fold["test"]] = float((clf.predict(scaler.transform(xte)) == yte).mean())
        vals = list(per_signer.values())
        print(f"  {name:38s} signer-macro {100 * np.mean(vals):5.1f}%   per signer " + "  ".join(f"s{s}: {100 * v:.0f}" for s, v in per_signer.items()))


if __name__ == "__main__":
    main()
