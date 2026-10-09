"""Metrics and statistics for signer-independent evaluation.

The unit of inference is the signer, not the clip: the question is how a model does on a
new person, and there are five of them. So the primary number is the mean over held-out
signers of per-signer accuracy (seeds averaged within a signer first), always printed with
the five per-signer values. Intervals come from a hierarchical bootstrap that resamples
signers, then clips within each signer and gloss. With five signers no signer-level test
can reach p < 0.05 (the smallest two-sided exact p is 0.0625), so model comparisons are
reported as per-signer paired differences against a margin fixed in advance.
"""
import numpy as np


def topk_correct(logits, y, k=1):
    """Boolean array: is the true class among the k highest logits of each clip."""
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return (top == y[:, None]).any(axis=1)


def macro_f1(pred, y, num_classes):
    f1 = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        if tp + fp + fn == 0:
            continue  # class absent from this evaluation set
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else float("nan")


def restricted_accuracy(logits, y, groups):
    """Accuracy when candidates are limited to classes in the same group as the true class.

    With `groups` = the recording sitting of each class, session cues carry no information
    about the answer, so this isolates how much of plain accuracy the sign itself explains.
    """
    groups = np.asarray(groups)
    masked = np.where(groups[None, :] == groups[y][:, None], logits, -np.inf)
    return float((masked.argmax(1) == y).mean())


def summarize(logits, y, num_classes=None):
    num_classes = num_classes or logits.shape[1]
    pred = logits.argmax(1)
    return {
        "n": int(len(y)),
        "top1": float((pred == y).mean()),
        "top5": float(topk_correct(logits, y, 5).mean()),
        "macro_f1": macro_f1(pred, y, num_classes),
    }


def signer_macro(correct_by_signer):
    """Mean over signers of per-signer accuracy.

    `correct_by_signer` maps signer -> array (seeds, clips) of 0/1 (or (clips,) for one seed).
    Returns the mean, the per-signer accuracies, the between-signer standard deviation and
    the mean within-signer standard deviation across seeds.
    """
    per_signer, seed_sd = {}, []
    for s, c in correct_by_signer.items():
        c = np.atleast_2d(np.asarray(c, float))
        per_seed = c.mean(axis=1)
        per_signer[s] = float(per_seed.mean())
        seed_sd.append(per_seed.std(ddof=1) if len(per_seed) > 1 else 0.0)
    vals = np.array(list(per_signer.values()))
    return {
        "signer_macro": float(vals.mean()),
        "per_signer": per_signer,
        "worst_signer": float(vals.min()),
        "between_signer_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "seed_sd": float(np.mean(seed_sd)),
    }


def _resample_cells(cells, rng):
    """Indices that resample clips with replacement inside each (gloss) cell."""
    return np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in cells])


def hierarchical_bootstrap(correct_by_signer, gloss_by_signer, other=None, n_boot=2000, seed=0):
    """Percentile interval for signer-macro accuracy, or for a paired difference.

    Resamples signers with replacement, then clips within each signer and gloss. If
    `other` is given (same structure, same clips in the same order), the same resampled
    clips are used for both models and the interval is for accuracy(a) - accuracy(b).
    With five signers the interval is wide and should be read as descriptive.
    """
    rng = np.random.default_rng(seed)
    signers = list(correct_by_signer)
    cells = {}
    for s in signers:
        g = np.asarray(gloss_by_signer[s])
        cells[s] = [np.flatnonzero(g == v) for v in np.unique(g)]

    def acc(table, s, idx):
        return np.atleast_2d(np.asarray(table[s], float))[:, idx].mean()

    stats = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(len(signers), size=len(signers), replace=True)
        vals = []
        for j in draw:
            s = signers[j]
            idx = _resample_cells(cells[s], rng)
            v = acc(correct_by_signer, s, idx)
            if other is not None:
                v -= acc(other, s, idx)
            vals.append(v)
        stats[b] = np.mean(vals)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def paired_comparison(correct_a, correct_b, gloss_by_signer, margin=0.03, n_boot=2000, seed=0):
    """Per-signer paired differences of model a minus model b.

    `passes_margin` is the decision rule fixed in the protocol: the mean difference reaches
    `margin` and a is not worse than b on any signer.
    """
    a, b = signer_macro(correct_a), signer_macro(correct_b)
    diffs = {s: a["per_signer"][s] - b["per_signer"][s] for s in a["per_signer"]}
    mean_diff = float(np.mean(list(diffs.values())))
    lo, hi = hierarchical_bootstrap(correct_a, gloss_by_signer, other=correct_b, n_boot=n_boot, seed=seed)
    return {
        "mean_diff": mean_diff,
        "per_signer_diff": diffs,
        "signers_improved": int(sum(d > 0 for d in diffs.values())),
        "n_signers": len(diffs),
        "ci95": (lo, hi),
        "margin": margin,
        "passes_margin": bool(mean_diff >= margin and min(diffs.values()) >= 0),
    }
