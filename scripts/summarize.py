"""Leave-one-signer-out results on the Ethiopian dataset for one or more configurations.

    python scripts/summarize.py conv_bigru_as_described kp_transformer_rtmw [--tag v0.1] [--versus conv_bigru_as_described]

For each configuration: signer-macro top-1 (the primary number) with the five per-signer
values, a t interval over those five values, between-signer and seed spread, and top-5,
macro-F1 and within-session accuracy averaged over seeds the same way as top-1.
With --versus, per-signer paired differences against that configuration.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import datasets, manifest, metrics, paths  # noqa: E402

T_975_DF4 = 2.776  # two-sided 95% t quantile for five signers


def load(name, tag, run_id=None):
    """Predictions of the newest (or the requested) run of a configuration: seed -> signer -> arrays."""
    base = paths.RUNS / name / tag
    ids = sorted((p for p in base.glob("*") if (p / "seed0" / "identity.json").exists() or any(p.glob("seed*/identity.json"))),
                 key=lambda p: max(f.stat().st_mtime for f in p.glob("seed*/identity.json")))
    if run_id:
        ids = [p for p in ids if p.name == run_id]
    if not ids:
        return None
    chosen = ids[-1]
    run = {"id": chosen.name, "other_ids": [p.name for p in ids[:-1]], "seeds": {}, "results": [], "trained": True}
    n_signers = len(datasets.ETHSL.main_signers)
    for sd in sorted(chosen.glob("seed*")):
        folds_ = sorted(sd.glob("outer*/test_preds.npz"))
        if len(folds_) < n_signers:
            continue  # this seed has not finished every outer fold
        per_signer = {}
        try:
            loaded = [np.load(f) for f in folds_]
        except (EOFError, ValueError, OSError) as e:   # a prediction file cut off mid-write
            print(f"  skipping {name} {sd.name}: unreadable prediction file ({e})")
            continue
        for f, z in zip(folds_, loaded):
            if str(z["run_id"]) != chosen.name:
                raise ValueError(f"{f} belongs to run {z['run_id']}, not {chosen.name}")
            order = np.argsort(z["clip_ids"])
            signer = int(z["signer_ids"][0])
            per_signer[signer] = {"logits": z["logits"][order], "y": z["y"][order], "clip_ids": z["clip_ids"][order]}
            res = json.loads((f.parent / "result.json").read_text())
            run["results"].append(res)
            run["trained"] = run["trained"] and res["trained"]
        run["seeds"][sd.name] = per_signer
    if not run["seeds"]:
        return None
    first = next(iter(run["seeds"].values()))
    for per_signer in run["seeds"].values():   # every seed must have scored exactly the same clips
        for s in first:
            if not np.array_equal(per_signer[s]["clip_ids"], first[s]["clip_ids"]):
                raise ValueError(f"{name}: seeds disagree on the test clips of signer {s}")
    run["classes"] = json.loads(next(chosen.glob("seed*/identity.json")).read_text())["classes"]
    return run


def correct_table(run):
    signers = sorted(next(iter(run["seeds"].values())))
    return {s: np.stack([(sd[s]["logits"].argmax(1) == sd[s]["y"]) for sd in run["seeds"].values()]).astype(float) for s in signers}


def class_sessions(classes):
    """Recording session of each class (majority over its clips), as a list aligned with `classes`."""
    votes = collections.defaultdict(collections.Counter)
    for r in manifest.load(datasets.ETHSL.manifest):
        if r["usable"] and r["export_session"] is not None:
            votes[r["class_idx"]][r["export_session"]] += 1
    return [votes[c].most_common(1)[0][0] if votes[c] else -1 for c in classes]


def within_session(logits, y, sessions):
    """Accuracy when rivals are limited to classes of the same recording session, with its
    chance level. Only clips whose session holds at least two classes are counted."""
    sessions = np.asarray(sessions)
    size = np.array([np.sum(sessions == s) for s in sessions])
    keep = size[y] >= 2
    if not keep.any():
        return float("nan"), float("nan")
    return metrics.restricted_accuracy(logits[keep], y[keep], sessions), float(np.mean(1 / size[y][keep]))


def describe(name, run, sessions):
    correct = correct_table(run)
    m = metrics.signer_macro(correct)
    vals = np.array(list(m["per_signer"].values()))
    half = T_975_DF4 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) == 5 else float("nan")
    secondary = collections.defaultdict(list)
    for sd in run["seeds"].values():       # each seed is one model; average the metrics, not the predictions
        for s, d in sd.items():
            summ = metrics.summarize(d["logits"], d["y"])
            ws, chance = within_session(d["logits"], d["y"], sessions)
            for k, v in (("top5", summ["top5"]), ("macro_f1", summ["macro_f1"]), ("within", ws), ("chance", chance)):
                secondary[k].append(v)
    sec = {k: float(np.nanmean(v)) for k, v in secondary.items()}
    inner = collections.defaultdict(list)
    for res in run["results"]:
        inner[res["test_signers"][0]].append(res["inner_val_acc"])
    n_clips = sum(len(d["y"]) for d in next(iter(run["seeds"].values())).values())
    print(f"\n{name}  [run {run['id']}, {len(run['seeds'])} seeds, {len(run['classes'])} classes, {n_clips} test clips]")
    if run["other_ids"]:
        print(f"  note: older runs of this configuration exist and are not shown: {', '.join(run['other_ids'])}")
    if not run["trained"]:
        print("  DID NOT TRAIN: the training loss stayed near the uniform-guess level in at least one fold. "
              "The numbers below describe an optimisation failure, not generalisation.")
    print(f"  signer-macro top-1   {100 * m['signer_macro']:.1f}%   (95% t interval over the five signers: +/- {100 * half:.1f})")
    print("  per held-out signer  " + "  ".join(f"s{s}: {100 * v:.1f}" for s, v in sorted(m["per_signer"].items())) + f"   worst {100 * m['worst_signer']:.1f}")
    print(f"  spread               between signers {100 * m['between_signer_sd']:.1f} points; between seeds, per signer, {100 * m['seed_sd']:.1f} points")
    print(f"  top-5 {100 * sec['top5']:.1f}%   macro-F1 {100 * sec['macro_f1']:.1f}%   "
          f"within-session top-1 {100 * sec['within']:.1f}% (chance {100 * sec['chance']:.1f}%)")
    print("  inner validation by outer fold  " + "  ".join(f"s{s}: {100 * np.mean(v):.1f}" for s, v in sorted(inner.items()))
          + f"   epochs chosen: {sorted({r['selected_epochs'] for r in run['results']})}")
    return correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--tag", default="v0.1")
    ap.add_argument("--versus")
    ap.add_argument("--margin", type=float, default=0.03)
    args = ap.parse_args()

    runs, tables = {}, {}
    for name in args.names:
        run = load(name, args.tag)
        if run is None:
            print(f"\n{name}: no finished seed under tag {args.tag}")
            continue
        runs[name] = run
        tables[name] = describe(name, run, class_sessions(run["classes"]))

    if args.versus and args.versus in runs:
        ref = runs[args.versus]
        ref_first = next(iter(ref["seeds"].values()))
        for name, run in runs.items():
            if name == args.versus:
                continue
            first = next(iter(run["seeds"].values()))
            if run["classes"] != ref["classes"] or any(not np.array_equal(first[s]["clip_ids"], ref_first[s]["clip_ids"]) for s in first):
                print(f"\n{name} and {args.versus} were not scored on the same clips and classes: no paired comparison")
                continue
            cmp = metrics.paired_comparison(tables[name], tables[args.versus], {s: first[s]["y"] for s in first}, margin=args.margin)
            print(f"\n{name} minus {args.versus}: mean {100 * cmp['mean_diff']:+.1f} points; better on {cmp['signers_improved']} of {cmp['n_signers']} signers; "
                  + "  ".join(f"s{s}: {100 * d:+.1f}" for s, d in sorted(cmp["per_signer_diff"].items()))
                  + f"\n  bootstrap range of the mean difference (signers, then clips): {100 * cmp['ci95'][0]:+.1f} to {100 * cmp['ci95'][1]:+.1f}"
                  + f"\n  mean gain reaches the {100 * args.margin:.0f}-point margin and no signer is worse: {'yes' if cmp['passes_margin'] else 'no'}")


if __name__ == "__main__":
    main()
