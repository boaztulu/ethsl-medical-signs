"""Few-signer simulation on AUTSL: train on 4 signers, test on signers never seen.

    python scripts/run_fewsigner.py --config configs/kp_transformer_rtmw.yaml --seed 0 --draws 0 5 12

The Ethiopian dataset has five signers, so every design choice tuned on it is tuned on the
people it is tested on. This simulation reproduces its regime on a public dataset where
many more signers exist: 100 classes, 4 training signers with a fixed number of clips per
class each, and the remaining 33 train/validation signers of AUTSL as unseen test signers.
Methods are developed here. For each draw of 4 training signers the script runs the same
nested procedure as on the Ethiopian data (each training signer is the validation signer
once, the epoch count comes from those inner curves, the model is refit on all four) and
then scores the unseen signers, so it also shows whether a ranking of methods obtained
from four signers' inner validation holds on new people.

The official AUTSL test signers are never loaded here. Draws are the 35 four-signer subsets
of the seven signers who recorded many clips per sign, in lexicographic order. Development
uses the seven draws 2 8 10 18 22 26 33: a balanced design in which every one of the seven
signers trains in four draws and every pair of them trains together in exactly two.
Results go to runs/<config name>/autsl-fs/<run id>/seed<k>/draw<i>/.
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, experiment, manifest, paths, train  # noqa: E402

SPEC = datasets.AUTSL
DRAWS = list(itertools.combinations(SPEC.main_signers, 4))


def capped(rows, signers, cap):
    """At most `cap` clips per class for each given signer, spread over that signer's
    recordings of the class (they span several clothes and backgrounds) rather than the first few."""
    keep = []
    for s in signers:
        by_class = {}
        for r in rows:
            if r["signer_id"] == s:
                by_class.setdefault(r["class_idx"], []).append(r)
        for clips in by_class.values():
            clips.sort(key=lambda r: int(r["clip_id"].split("sample")[1]))
            picks = sorted({int(round(i)) for i in np.linspace(0, len(clips) - 1, min(cap, len(clips)))})
            keep += [clips[i] for i in picks]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, nargs="+", required=True, help=f"indices 0..{len(DRAWS) - 1} of the training-signer draws")
    ap.add_argument("--clips-per-signer", type=int, default=6, help="training clips per class from each training signer")
    ap.add_argument("--inner-only", action="store_true", help="skip the refit and the unseen-signer test")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    classes = [int(c) for c in (SPEC.video_root / "fewsigner_classes.txt").read_text().split()]
    label_map = {c: i for i, c in enumerate(classes)}
    pool = [r for r in manifest.load(SPEC.manifest)
            if r["usable"] and r["split_shipped"] in ("train", "val") and r["class_idx"] in label_map]
    landmarks = data.load_landmarks(pool, experiment.feature_folders(SPEC, cfg))
    all_signers = sorted({r["signer_id"] for r in pool})

    for i in args.draws:
        dev = list(DRAWS[i])
        test = [s for s in all_signers if s not in dev]
        rows = capped(pool, dev, args.clips_per_signer) + [r for r in pool if r["signer_id"] in test]
        identity = train.run_identity(cfg, f"autsl-fs:cap{args.clips_per_signer}:draw{i}", [r["clip_id"] for r in rows], classes)
        out = experiment.run_dir(paths.RUNS, identity, "autsl-fs", args.seed)
        n_dev = sum(r["signer_id"] in dev for r in rows)
        print(f"{cfg['name']} [{identity['id']}] seed {args.seed} draw {i}: train signers {dev}, {n_dev} training clips, "
              f"{len(test)} unseen signers with {len(rows) - n_dev} clips", flush=True)
        experiment.run_fold(cfg, rows, landmarks, label_map, dev, test, args.seed, out / f"draw{i}", identity,
                            confirm=not args.inner_only, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
