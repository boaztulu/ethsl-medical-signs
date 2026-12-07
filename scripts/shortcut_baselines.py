"""How well can the gloss be predicted without looking at the sign?

    python scripts/shortcut_baselines.py [--min-clips 4] [--save runs/shortcut_baselines.npz]

When glosses are recorded in separate sittings, properties of the recording can carry
class information that survives leave-one-signer-out. This script fits
a logistic regression on such properties alone, with the same outer folds as the models.
Its accuracy is the floor every model result has to be read against.

With --save it also stores, for every clip of a held-out signer, the class probabilities of
each feature set (so that model errors can be compared with the answers the recording alone
suggests), and the answers of a regression fitted on all five main signers for the clips of
the probe signer, who was recorded in another room.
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
    "without clip length and hand visibility": ["backdrop", "camera", "visibility"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-clips", type=int, default=4)
    ap.add_argument("--save", help="write per-clip probabilities of held-out signers and of the probe signer to this .npz")
    args = ap.parse_args()
    spec = datasets.ETHSL
    all_rows = manifest.load(spec.manifest)
    classes = folds.complete_classes(all_rows, spec.main_signers, args.min_clips)
    label = {c: i for i, c in enumerate(classes)}
    rows = folds.select(all_rows, spec.main_signers, classes)
    probe = folds.select(all_rows, spec.probe_signers, classes)
    landmarks = data.load_landmarks(rows + probe, spec.features / "mediapipe_holistic")
    feats = {r["clip_id"]: recording_features(r, landmarks[r["clip_id"]]) for r in rows + probe}
    print(f"{len(classes)} classes, {len(rows)} clips, chance {100 / len(classes):.1f}%; probe signer: {len(probe)} clips")
    saved = {}

    def xy(part, groups):
        x = np.array([np.concatenate([feats[r["clip_id"]][g] for g in groups]) for r in part], float)
        return x, np.array([label[r["class_idx"]] for r in part])

    def fitted(train, groups):
        xtr, ytr = xy(train, groups)
        scaler = StandardScaler().fit(xtr)
        return scaler, LogisticRegression(max_iter=5000).fit(scaler.transform(xtr), ytr)

    for name, groups in FEATURE_SETS.items():
        per_signer, probs, ids = {}, [], []
        for fold in folds.nested_loso(spec.main_signers):
            train, test = folds.select(rows, fold["dev"]), folds.select(rows, [fold["test"]])
            folds.check_disjoint(train, test, spec.probe_signers)
            scaler, clf = fitted(train, groups)
            xte, yte = xy(test, groups)
            p = np.zeros((len(test), len(classes)))
            p[:, clf.classes_] = clf.predict_proba(scaler.transform(xte))
            per_signer[fold["test"]] = float((p.argmax(1) == yte).mean())
            probs.append(p)
            ids += [r["clip_id"] for r in test]
        vals = list(per_signer.values())
        line = f"  {name:42s} signer-macro {100 * np.mean(vals):5.1f}%   per signer " + "  ".join(f"s{s}: {100 * v:.0f}" for s, v in per_signer.items())
        # the probe signer: a regression fitted on all five main signers
        folds.check_disjoint(rows, probe, ())
        scaler, clf = fitted(rows, groups)
        xp, yp = xy(probe, groups)
        pp = np.zeros((len(probe), len(classes)))
        pp[:, clf.classes_] = clf.predict_proba(scaler.transform(xp))
        line += f"   probe signer: {int((pp.argmax(1) == yp).sum())} of {len(probe)}"
        print(line, flush=True)
        key = name.replace(" ", "_")
        saved[f"{key}__probs"] = np.concatenate(probs)
        saved[f"{key}__clip_ids"] = np.array(ids)
        saved[f"{key}__probe_probs"] = pp
        saved[f"{key}__probe_clip_ids"] = np.array([r["clip_id"] for r in probe])
    if args.save:
        np.savez(args.save, classes=np.array(classes), **saved)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
