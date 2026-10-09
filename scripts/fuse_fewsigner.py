"""Late fusion of two streams in the few-signer simulation on AUTSL.

    python scripts/fuse_fewsigner.py kp_transformer_rtmw_flip crop_transformer_dino

For every draw both configurations have finished (same seed), the two streams' class
log-probabilities are averaged with a weight w for the first stream. The weight is chosen
per draw on the out-of-fold predictions of the four training signers (each clip scored by
a model that never saw its signer), never on the unseen signers, and then applied to the
unseen signers' predictions. Reports each stream alone and the fusion.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import paths  # noqa: E402

WEIGHTS = np.linspace(0, 1, 11)


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def load(name):
    """(draw, seed) -> dict of aligned inner and test predictions, newest run of each."""
    out = {}
    for res_file in sorted((paths.RUNS / name / "autsl-fs").glob("*/seed*/draw*/result.json"), key=lambda p: p.stat().st_mtime):
        d = res_file.parent
        if not ((d / "inner_preds.npz").exists() and (d / "test_preds.npz").exists()):
            continue
        res = json.loads(res_file.read_text())
        entry = {}
        for part in ("inner", "test"):
            z = np.load(d / f"{part}_preds.npz")
            order = np.argsort(z["clip_ids"])
            entry[part] = {k: z[k][order] for k in z.files if k != "run_id"}
            entry[part]["logp"] = log_softmax(entry[part]["logits"].astype(np.float64))
            if "logits_mirrored" in entry[part]:
                entry[part]["logp_mirrored"] = log_softmax(entry[part]["logits_mirrored"].astype(np.float64))
        out[(int(d.name.replace("draw", "")), res["seed"])] = entry   # later files overwrite earlier ones
    return out


def signer_macro(pred, y, signers):
    return float(np.mean([(pred[signers == s] == y[signers == s]).mean() for s in np.unique(signers)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    common = sorted(set(A) & set(B))
    if not common:
        sys.exit("no draw has out-of-fold and test predictions for both configurations")
    print(f"fusion of {args.a} (weight w) and {args.b} (weight 1 - w), {len(common)} draws")
    print("  draw seed   first alone   second alone   fused    w    fused on mirrored test")
    rows = []
    for key in common:
        a, b = A[key], B[key]
        for part in ("inner", "test"):
            if not np.array_equal(a[part]["clip_ids"], b[part]["clip_ids"]):
                sys.exit(f"draw {key[0]}: the two configurations did not score the same clips")
        y_in = a["inner"]["y"]
        oof = [((w * a["inner"]["logp"] + (1 - w) * b["inner"]["logp"]).argmax(1) == y_in).mean() for w in WEIGHTS]
        best = max(oof)
        w = min((x for x, v in zip(WEIGHTS, oof) if v >= best - 1e-12), key=lambda x: abs(x - 0.5))   # ties: nearest to equal weights
        y, s = a["test"]["y"], a["test"]["signer_ids"]
        ua, ub = signer_macro(a["test"]["logp"].argmax(1), y, s), signer_macro(b["test"]["logp"].argmax(1), y, s)
        uf = signer_macro((w * a["test"]["logp"] + (1 - w) * b["test"]["logp"]).argmax(1), y, s)
        um = float("nan")
        if "logp_mirrored" in a["test"] and "logp_mirrored" in b["test"]:
            um = signer_macro((w * a["test"]["logp_mirrored"] + (1 - w) * b["test"]["logp_mirrored"]).argmax(1), y, s)
        rows.append((ua, ub, uf, w, um))
        print(f"  {key[0]:4d} {key[1]:4d}   {100 * ua:5.1f}%        {100 * ub:5.1f}%         {100 * uf:5.1f}%  {w:.1f}   "
              + (f"{100 * um:5.1f}%" if um == um else "n/a"))
    r = np.array(rows)
    print(f"  mean        {100 * r[:, 0].mean():5.1f}%        {100 * r[:, 1].mean():5.1f}%         {100 * r[:, 2].mean():5.1f}%  {r[:, 3].mean():.2f}  "
          + (f"{100 * np.nanmean(r[:, 4]):5.1f}%" if not np.all(np.isnan(r[:, 4])) else "n/a"))
    gain = r[:, 2] - np.maximum(r[:, 0], r[:, 1])
    print(f"  fusion minus the better single stream: {100 * gain.mean():+.1f} points on average, positive in {int((gain > 0).sum())} of {len(gain)} draws")


if __name__ == "__main__":
    main()
