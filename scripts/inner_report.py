"""Inner-validation results on the Ethiopian dataset (no test signer is involved).

    python scripts/inner_report.py kp_transformer_rtmw_flip crop_transformer_dino [--tag v0.1] [--fuse 0.6]

For each configuration and each outer fold: accuracy of the out-of-fold predictions on the
four development signers (each clip scored by a model that never saw its signer), averaged
over seeds. The fold whose test signer is s never involves s, so these numbers may be used
to develop a configuration. With --fuse W and two configurations, also the accuracy of the
weighted average of their class log-probabilities, with weight W on the first; W is given,
not fitted here, so it should come from the public-benchmark simulation.
"""
import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import paths  # noqa: E402


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def load(name, tag):
    """(outer fold, seed) -> out-of-fold predictions sorted by clip, from the newest run."""
    base = paths.RUNS / name / tag
    ids = sorted((p for p in base.glob("*") if any(p.glob("seed*/outer*/inner_preds.npz"))),
                 key=lambda p: max(f.stat().st_mtime for f in p.glob("seed*/outer*/inner_preds.npz")))
    if not ids:
        return {}
    out = {}
    for f in ids[-1].glob("seed*/outer*/inner_preds.npz"):
        z = np.load(f)
        order = np.argsort(z["clip_ids"])
        key = (int(f.parent.name.replace("outer", "")), int(f.parent.parent.name.replace("seed", "")))
        out[key] = {"logp": log_softmax(z["logits"][order].astype(np.float64)), "y": z["y"][order], "clip_ids": z["clip_ids"][order]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--tag", default="v0.1")
    ap.add_argument("--fuse", type=float, help="weight on the first configuration when two are given")
    args = ap.parse_args()
    runs = {n: load(n, args.tag) for n in args.names}
    for name, run in runs.items():
        if not run:
            print(f"{name}: no out-of-fold predictions under tag {args.tag}")
            continue
        per_fold = collections.defaultdict(list)
        for (fold, _), d in run.items():
            per_fold[fold].append((d["logp"].argmax(1) == d["y"]).mean())
        seeds = len({s for _, s in run})
        print(f"{name:28s} [{seeds} seeds]  mean {100 * np.mean([np.mean(v) for v in per_fold.values()]):.1f}%   by outer fold "
              + "  ".join(f"s{f}: {100 * np.mean(v):.1f}" for f, v in sorted(per_fold.items())))
    if args.fuse is not None and len(args.names) == 2 and all(runs.values()):
        a, b = runs[args.names[0]], runs[args.names[1]]
        per_fold = collections.defaultdict(list)
        for key in sorted(set(a) & set(b)):
            if not np.array_equal(a[key]["clip_ids"], b[key]["clip_ids"]):
                sys.exit("the two configurations did not score the same clips")
            fused = args.fuse * a[key]["logp"] + (1 - args.fuse) * b[key]["logp"]
            per_fold[key[0]].append((fused.argmax(1) == a[key]["y"]).mean())
        print(f"{'fusion, weight ' + str(args.fuse) + ' on the first':28s}             mean {100 * np.mean([np.mean(v) for v in per_fold.values()]):.1f}%   by outer fold "
              + "  ".join(f"s{f}: {100 * np.mean(v):.1f}" for f, v in sorted(per_fold.items())))


if __name__ == "__main__":
    main()
