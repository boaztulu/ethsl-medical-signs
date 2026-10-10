"""Where a model's errors fall, for leave-one-signer-out results on the target data.

    python scripts/analyze_errors.py conv_bigru_tuned kp_transformer_rtmw [--tag v0.1] [--urgent yes possible]

Reads the stored test predictions of each configuration (as scripts/summarize.py does) and a
table of class attributes, metadata/glosses.tsv, with one row per class and at least the
columns `index` (class index), `english`, `type`, `clinical_domain` and `red_flag`. Reports
accuracy by sign type and by clinical domain, the most frequent confusions, how many errors
stay within a clinical domain, and how urgent symptoms are handled: an urgent symptom
recognised as a different urgent symptom is reported separately and never counted as a success.
Numbers are means over seeds (each seed is one model); group accuracies are means over signers
of per-signer accuracy, like the primary metric. This file is deliberately outside the package:
adding analysis code must not change the identity of training runs.
"""
import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load  # noqa: E402

from ethsl import paths  # noqa: E402


def group_accuracy(pred, y, signers, group_of_class):
    """Accuracy on the clips of each group of classes: {group: (signer-macro accuracy, clips)}."""
    group = np.asarray(group_of_class)[y]
    out = {}
    for g in sorted(set(group.tolist())):
        m = group == g
        per_signer = [(pred[m & (signers == s)] == y[m & (signers == s)]).mean() for s in np.unique(signers[m])]
        out[g] = (float(np.mean(per_signer)), int(m.sum()))
    return out


def confusion_pairs(pred, y, top=15):
    """The most frequent errors: [(true class, predicted class, count, share of that true class's clips)]."""
    wrong = pred != y
    pairs, counts = np.unique(np.stack([y[wrong], pred[wrong]], axis=1), axis=0, return_counts=True)
    order = np.argsort(-counts)[:top]
    return [(int(pairs[i, 0]), int(pairs[i, 1]), int(counts[i]), float(counts[i] / (y == pairs[i, 0]).sum())) for i in order]


def error_locality(pred, y, group_of_class):
    """Of all errors, the share whose predicted class is in the same group as the true class."""
    group = np.asarray(group_of_class)
    wrong = pred != y
    return float((group[pred[wrong]] == group[y[wrong]]).mean()) if wrong.any() else float("nan")


def urgency_metrics(pred, y, urgent_class):
    """How urgent ("red-flag") classes are handled.

    exact_recall        urgent clips given exactly the right class
    kept_urgent         urgent clips given some urgent class (the right one or another)
    wrong_urgent        urgent clips given a DIFFERENT urgent class: still flagged, but as the
                        wrong emergency, so this must not be counted as a success
    missed              urgent clips given a non-urgent class
    false_alarm         non-urgent clips given an urgent class
    precision           clips given an urgent class that really are urgent
    """
    urgent = np.asarray(urgent_class, bool)
    is_u, said_u = urgent[y], urgent[pred]
    n_u, n_n, n_said = is_u.sum(), (~is_u).sum(), said_u.sum()

    def share(mask, total):
        return float(mask.sum() / total) if total else float("nan")

    return {
        "urgent_clips": int(n_u),
        "exact_recall": share(is_u & (pred == y), n_u),
        "kept_urgent": share(is_u & said_u, n_u),
        "wrong_urgent": share(is_u & said_u & (pred != y), n_u),
        "missed": share(is_u & ~said_u, n_u),
        "false_alarm": share(~is_u & said_u, n_n),
        "precision": share(said_u & is_u, n_said),
    }


def class_table():
    with open(paths.METADATA / "glosses.tsv", encoding="utf-8", newline="") as f:
        return {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}


def pooled(seed_data):
    """One seed's test predictions over all held-out signers."""
    signers = sorted(seed_data)
    pred = np.concatenate([seed_data[s]["logits"].argmax(1) for s in signers])
    y = np.concatenate([seed_data[s]["y"] for s in signers])
    who = np.concatenate([np.full(len(seed_data[s]["y"]), s) for s in signers])
    return pred, y, who


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--tag", default="v0.1")
    ap.add_argument("--urgent", nargs="+", default=["yes"], help="values of the red_flag column that count as urgent")
    ap.add_argument("--top", type=int, default=10, help="number of confusions to list")
    args = ap.parse_args()
    table = class_table()

    for name in args.names:
        run = load(name, args.tag)
        if run is None:
            print(f"\n{name}: no finished seed under tag {args.tag}")
            continue
        rows = [table[c] for c in run["classes"]]
        label = [r["english"] for r in rows]
        urgent = [r["red_flag"] in args.urgent for r in rows]
        seeds = [pooled(sd) for sd in run["seeds"].values()]
        print(f"\n{name}  [run {run['id']}, {len(seeds)} seeds, {len(rows)} classes, {sum(urgent)} urgent]")

        for column, title in (("type", "by sign type"), ("clinical_domain", "by clinical domain")):
            groups = [r[column] for r in rows]
            acc = collections.defaultdict(list)
            for pred, y, who in seeds:
                for g, (a, n) in group_accuracy(pred, y, who, groups).items():
                    acc[g].append((a, n))
            local = np.nanmean([error_locality(pred, y, groups) for pred, y, _ in seeds])
            print(f"  accuracy {title}: " + "; ".join(f"{g} {100 * np.mean([a for a, _ in v]):.1f}% ({v[0][1]} clips)" for g, v in sorted(acc.items())))
            print(f"    errors that stay within the same {column.replace('_', ' ')}: {100 * local:.0f}%")

        counts = collections.Counter()
        totals = collections.Counter()
        for pred, y, _ in seeds:
            for t, p, c, _ in confusion_pairs(pred, y, top=10_000):
                counts[(t, p)] += c
            for c in y:
                totals[int(c)] += 1
        print("  most frequent confusions (true -> predicted, share of that class's clips):")
        for (t, p), c in counts.most_common(args.top):
            print(f"    {label[t]} -> {label[p]}: {100 * c / totals[t]:.1f}%" + ("   [both urgent]" if urgent[t] and urgent[p] else ""))

        if any(urgent):
            m = [urgency_metrics(pred, y, urgent) for pred, y, _ in seeds]
            mean = {k: float(np.nanmean([x[k] for x in m])) for k in m[0]}
            print(f"  urgent symptoms ({int(mean['urgent_clips'])} test clips per seed; red_flag in {args.urgent}):")
            print(f"    recognised exactly {100 * mean['exact_recall']:.1f}%   recognised as a different urgent symptom {100 * mean['wrong_urgent']:.1f}%"
                  f"   recognised as non-urgent {100 * mean['missed']:.1f}%")
            print(f"    non-urgent clips recognised as urgent {100 * mean['false_alarm']:.1f}%   of clips recognised as urgent, truly urgent {100 * mean['precision']:.1f}%")


if __name__ == "__main__":
    main()
