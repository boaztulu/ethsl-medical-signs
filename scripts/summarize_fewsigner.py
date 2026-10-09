"""Results of the few-signer simulation on AUTSL for one or more configurations.

    python scripts/summarize_fewsigner.py kp_transformer_rtmw kp_transformer_mediapipe

For each configuration and each draw of four training signers: accuracy on the unseen
signers (mean over those signers of per-signer accuracy), the weakest unseen signer, and the
inner-validation accuracy among the four training signers. Then the mean and spread over
draws. When several configurations are given, it also reports, draw by draw, whether the
ranking by inner validation agrees with the ranking on unseen signers, which is the
question the Ethiopian data cannot answer with five signers.
Only the newest code version of each configuration is shown.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import paths  # noqa: E402


def load(name):
    """draw -> seed -> result dict, for the newest code version of a configuration."""
    by_code = collections.defaultdict(dict)
    for ident in (paths.RUNS / name / "autsl-fs").glob("*/seed*/identity.json"):
        meta = json.loads(ident.read_text())
        for res_file in ident.parent.glob("draw*/result.json"):
            preds = res_file.parent / "test_preds.npz"
            if not preds.exists():
                continue
            res = json.loads(res_file.read_text())
            try:
                z = np.load(preds)
            except (EOFError, ValueError, OSError):
                continue
            correct = z["logits"].argmax(1) == z["y"]
            per_signer = {int(s): float(correct[z["signer_ids"] == s].mean()) for s in np.unique(z["signer_ids"])}
            mirrored = float("nan")   # the same model on left-right mirrored test clips, if it was scored on them
            if "logits_mirrored" in z.files:
                ok = z["logits_mirrored"].argmax(1) == z["y"]
                mirrored = float(np.mean([ok[z["signer_ids"] == s].mean() for s in np.unique(z["signer_ids"])]))
            draw = int(res_file.parent.name.replace("draw", ""))
            key = (meta["code"], json.dumps(meta["config"], sort_keys=True))
            by_code[key].setdefault(draw, {})[res["seed"]] = {
                "unseen": float(np.mean(list(per_signer.values()))), "worst": min(per_signer.values()), "mirrored": mirrored,
                "per_signer": per_signer, "inner": res["inner_val_acc"], "epochs": res["selected_epochs"],
                "trained": res["trained"], "train_signers": res["dev_signers"], "mtime": res_file.stat().st_mtime}
    if not by_code:
        return None
    newest = max(by_code, key=lambda k: max(r["mtime"] for d in by_code[k].values() for r in d.values()))
    return by_code[newest], len(by_code) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    table = {}
    for name in args.names:
        loaded = load(name)
        if loaded is None:
            print(f"\n{name}: no finished draw")
            continue
        runs, older = loaded
        table[name] = runs
        print(f"\n{name}  [{len(runs)} draws" + (f"; {older} older version(s) not shown" if older else "") + "]")
        print("  draw  train signers        unseen-signer top-1   weakest unseen   mirrored test   inner validation   epochs")
        unseen, inner, mirr = [], [], []
        for draw in sorted(runs):
            seeds = runs[draw].values()
            u, w, i, m = (np.mean([r[k] for r in seeds]) for k in ("unseen", "worst", "inner", "mirrored"))
            flag = "" if all(r["trained"] for r in seeds) else "   DID NOT TRAIN"
            first = next(iter(seeds))
            print(f"  {draw:4d}  {str(first['train_signers']):18s}   {100 * u:5.1f}%               {100 * w:5.1f}%           "
                  + (f"{100 * m:5.1f}%" if m == m else "   n/a") + f"          {100 * i:5.1f}%"
                  f"            {'/'.join(str(r['epochs']) for r in seeds)}{flag}")
            unseen.append(u)
            inner.append(i)
            mirr.append(m)
        sd = np.std(unseen, ddof=1) if len(unseen) > 1 else float("nan")
        print(f"  mean over draws: unseen signers {100 * np.mean(unseen):.1f}% (SD over draws {100 * sd:.1f}, range "
              f"{100 * min(unseen):.1f}-{100 * max(unseen):.1f}); inner validation {100 * np.mean(inner):.1f}%"
              + (f"; mirrored test clips {100 * np.nanmean(mirr):.1f}%" if not np.all(np.isnan(mirr)) else ""))
        print("  note: the draws share training signers, so their spread understates the variation between signer sets")

    names = list(table)
    for a, b in ((x, y) for i, x in enumerate(names) for y in names[i + 1:]):
        common = sorted(set(table[a]) & set(table[b]))
        if not common:
            continue
        agree, lines = 0, []
        for d in common:
            du = np.mean([r["unseen"] for r in table[a][d].values()]) - np.mean([r["unseen"] for r in table[b][d].values()])
            di = np.mean([r["inner"] for r in table[a][d].values()]) - np.mean([r["inner"] for r in table[b][d].values()])
            agree += (du > 0) == (di > 0)
            lines.append(f"draw {d}: unseen {100 * du:+.1f}, inner {100 * di:+.1f}")
        du_all = [np.mean([r["unseen"] for r in table[a][d].values()]) - np.mean([r["unseen"] for r in table[b][d].values()]) for d in common]
        print(f"\n{a} minus {b} over {len(common)} common draws: unseen signers {100 * np.mean(du_all):+.1f} points on average "
              f"(better in {sum(x > 0 for x in du_all)} of {len(common)} draws)")
        print(f"  inner validation picked the same winner as the unseen signers in {agree} of {len(common)} draws")
        print("  " + "; ".join(lines))


if __name__ == "__main__":
    main()
