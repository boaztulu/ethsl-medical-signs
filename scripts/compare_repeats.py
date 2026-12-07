"""Does a repeated fold reproduce the stored one?

    python scripts/compare_repeats.py [--tag r1]

For every fold trained again with `run_nested_loso.py --repeat` (runs/<name>/<tag>_repeat/),
compares its stored selection (learning rate, epochs) and test logits with those of the
original run (runs/<name>/<tag>/), and prints the largest absolute logit difference and the
share of clips with the same answer.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()
    rows = []
    for rep in sorted(paths.RUNS.glob(f"*/{args.tag}_repeat/*/seed*/*/test_preds.npz")):
        rel = rep.relative_to(paths.RUNS).parts          # name, tag_repeat, id, seed, fold, file
        orig = paths.RUNS / rel[0] / args.tag / rel[2] / rel[3] / rel[4] / "test_preds.npz"
        if not orig.exists():
            print(f"{rep}: no stored original")
            continue
        a, b = np.load(orig), np.load(rep)
        ra = json.loads((orig.parent / "result.json").read_text())
        rb = json.loads((rep.parent / "result.json").read_text())
        same_clips = np.array_equal(a["clip_ids"], b["clip_ids"])
        gap = float(np.abs(a["logits"] - b["logits"]).max()) if same_clips else float("nan")
        agree = float((a["logits"].argmax(1) == b["logits"].argmax(1)).mean()) if same_clips else float("nan")
        rows.append((rel[0], rel[3], rel[4], ra.get("selected_lr"), rb.get("selected_lr"), ra["selected_epochs"], rb["selected_epochs"], gap, agree))
        print(f"{rel[0]:28s} {rel[3]} {rel[4]:7s} lr {ra.get('selected_lr')} / {rb.get('selected_lr')}  epochs {ra['selected_epochs']} / {rb['selected_epochs']}"
              f"  largest logit difference {gap:.2e}  same answer on {100 * agree:.1f}% of clips")
    exact = sum(r[7] == 0.0 for r in rows)
    print(f"\n{len(rows)} repeated folds; {exact} reproduce the stored logits exactly")


if __name__ == "__main__":
    main()
