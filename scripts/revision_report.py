"""Every number of the revised analysis, from stored predictions only (nothing is trained here).

    python scripts/revision_report.py --out ../runs/revision_r1 [--tag r1]

Reads, for each configuration of the revision (tag r1), the leave-one-signer-out predictions
(runs/<name>/r1/<id>/seed<k>/outer<t>/), the final-stage predictions for the probe signer
(runs/<name>/r1/<id>/seed<k>/final/), the random-split results and the per-clip answers of the
recording-property regression (scripts/shortcut_baselines.py --save), and writes

    <out>/revision_numbers.json    every number, keyed by configuration and measure
    <out>/revision_summary.md      the same as readable tables

Conventions, as in the submitted analysis: the unit of inference is the signer; a seed is one
model, so a signer's accuracy is the mean over seeds and the primary number is the mean over
the five held-out signers, given with the five values and a 95% t interval over them.
Same-session accuracy restricts the candidate answers to the signs recorded in the same
session as the true sign (clips of a sign alone in its session are left out). Comparisons
between models are reported as per-signer differences only; no decision rule is applied.
"""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import class_sessions  # noqa: E402

from ethsl import datasets, manifest, metrics, paths  # noqa: E402

T_975_DF4 = 2.776
MAIN = ["r1_kpt_pre_mh", "r1_kpt_scr_mh", "r1_spoter_mh", "r1_slgcn_mh", "r1_hybrid_mh", "r1_convbigru_mh", "r1_stackgru_mh"]
ABLATION = {  # (pretrained, mirrored, head movement)
    (0, 0, 0): "r1_kpt_scr_plain", (0, 1, 0): "r1_kpt_scr_m", (0, 0, 1): "r1_kpt_scr_h", (0, 1, 1): "r1_kpt_scr_mh",
    (1, 0, 0): "r1_kpt_pre_plain", (1, 1, 0): "r1_kpt_pre_m", (1, 0, 1): "r1_kpt_pre_h", (1, 1, 1): "r1_kpt_pre_mh"}
REPRESENTATION = ["r1_kpt_scr_mh_noshape", "r1_kpt_scr_mh_nomouth", "r1_kpt_scr_mh_nohands"]
REFERENCE = ["conv_bigru_as_described", "conv_bigru_tuned", "gonfa_gru_tuned"]
ACCEPT = (0.95, 0.90, 0.80)        # shares of the training signers' out-of-fold clips accepted by an open-set threshold


def run_dirs(name, tag, dataset):
    """Run folders of a configuration whose identity is on `dataset`, newest last."""
    out = []
    for p in (paths.RUNS / name / tag).glob("*"):
        ids = sorted(p.glob("seed*/identity.json"))
        if ids and json.loads(ids[0].read_text())["dataset"] == dataset:
            out.append(p)
    return sorted(out, key=lambda p: max(f.stat().st_mtime for f in p.glob("seed*/identity.json")))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_loso(name, tag):
    dirs = run_dirs(name, tag, f"ethsl:{tag}")
    if not dirs:
        return None
    chosen = dirs[-1]
    run = {"id": chosen.name, "other_ids": [p.name for p in dirs[:-1]], "seeds": {}, "results": []}
    for sd in sorted(chosen.glob("seed*")):
        files = sorted(sd.glob("outer*/test_preds.npz"))
        if len(files) < len(datasets.ETHSL.main_signers):
            continue
        per = {}
        for f in files:
            z = np.load(f)
            if str(z["run_id"]) != chosen.name:
                raise ValueError(f"{f} belongs to run {z['run_id']}")
            order = np.argsort(z["clip_ids"])
            s = int(z["signer_ids"][0])
            d = {"logits": z["logits"][order], "y": z["y"][order], "clip_ids": z["clip_ids"][order]}
            if "logits_mirrored" in z.files:
                d["mirrored"] = z["logits_mirrored"][order]
            if "extra_logits" in z.files:
                d["extra"] = z["extra_logits"]
                d["extra_clip_ids"] = z["extra_clip_ids"]
                d["extra_class_idx"] = z["extra_class_idx"]
            inner = np.load(f.parent / "inner_preds.npz")
            d["inner_logits"], d["inner_y"] = inner["logits"], inner["y"]
            res = json.loads((f.parent / "result.json").read_text())
            run["results"].append(res)
            per[s] = d
        run["seeds"][sd.name] = per
    if not run["seeds"]:
        return None
    run["classes"] = json.loads(next(chosen.glob("seed*/identity.json")).read_text())["classes"]
    return run


def load_final(name, tag):
    dirs = run_dirs(name, tag, f"ethsl:{tag}:final")
    if not dirs:
        return None
    chosen, seeds = dirs[-1], {}
    for sd in sorted(chosen.glob("seed*")):
        f = sd / "final" / "test_preds.npz"
        if f.exists():
            z = np.load(f)
            seeds[sd.name] = {k: z[k] for k in z.files}
            seeds[sd.name]["result"] = json.loads((sd / "final" / "result.json").read_text())
            seeds[sd.name]["inner_logits"] = np.load(sd / "final" / "inner_preds.npz")["logits"]
    return {"id": chosen.name, "seeds": seeds} if seeds else None


def t_half(vals):
    vals = np.asarray(vals, float)
    return float(T_975_DF4 * vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) == 5 else float("nan")


def per_signer_mean(run, fn):
    """{signer: mean over seeds of fn(signer data)}, skipping NaN values."""
    out = collections.defaultdict(list)
    for per in run["seeds"].values():
        for s, d in per.items():
            v = fn(d)
            if v == v:
                out[s].append(v)
    return {s: float(np.mean(v)) for s, v in sorted(out.items())}


def summary_of(per_signer):
    vals = list(per_signer.values())
    return {"mean": float(np.mean(vals)), "half_width": t_half(vals), "per_signer": per_signer,
            "worst": float(np.min(vals)), "best": float(np.max(vals))}


def same_session_fn(sessions):
    sessions = np.asarray(sessions)
    size = np.array([np.sum(sessions == s) for s in sessions])

    def fn(d, key="logits"):
        keep = size[d["y"]] >= 2
        return metrics.restricted_accuracy(d[key][keep], d["y"][keep], sessions) if keep.any() else float("nan")
    return fn, size


def clopper_pearson(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def auroc(pos, neg):
    """Probability that a known clip scores above an unknown one (ties count one half)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def class_table():
    with open(paths.METADATA / "glosses.tsv", encoding="utf-8", newline="") as f:
        return {int(r["index"]): r for r in csv.DictReader(f, delimiter="\t")}


def urgent_handling(run, urgent):
    """Per seed: counts of urgent clips answered exactly, as another urgent sign, as a non-urgent
    sign, and false alarms on non-urgent clips; with exact 95% intervals on the distinct clips."""
    urgent = np.asarray(urgent, bool)
    per_seed = []
    for per in run["seeds"].values():
        pred = np.concatenate([d["logits"].argmax(1) for d in per.values()])
        y = np.concatenate([d["y"] for d in per.values()])
        is_u, said_u = urgent[y], urgent[pred]
        per_seed.append({"urgent_clips": int(is_u.sum()), "exact": int((is_u & (pred == y)).sum()),
                         "other_urgent": int((is_u & said_u & (pred != y)).sum()), "non_urgent": int((is_u & ~said_u).sum()),
                         "nonurgent_clips": int((~is_u).sum()), "false_alarm": int((~is_u & said_u).sum())})
    out = {"per_seed": per_seed}
    for k, n in (("exact", "urgent_clips"), ("other_urgent", "urgent_clips"), ("non_urgent", "urgent_clips"), ("false_alarm", "nonurgent_clips")):
        counts = [p[k] for p in per_seed]
        total = per_seed[0][n]
        out[k] = {"mean_share": float(np.mean(counts) / total), "counts": counts, "clips": total,
                  "ci95_worst_seed": clopper_pearson(max(counts), total) if k != "exact" else clopper_pearson(min(counts), total)}
    return out


def openset(run, classes):
    """Open-set test on Ethiopian signs: clips of signs outside the vocabulary signed by the
    held-out signer, against that signer's clips of known signs. Familiarity = highest class
    probability; thresholds fixed per fold on the training signers' out-of-fold clips."""
    res = {"auroc": [], "energy_auroc": [], "by_accept": {a: collections.defaultdict(list) for a in ACCEPT}, "unknown_clips": 0,
           "unknown_by_class": collections.Counter()}
    for per in run["seeds"].values():
        known, unknown, ek, eu = [], [], [], []
        for d in per.values():
            if "extra" not in d or not len(d["extra"]):
                pk = softmax(d["logits"]).max(1)
                known.append(pk)
                ek.append(np.log(np.exp(d["logits"] - d["logits"].max(1, keepdims=True)).sum(1)) + d["logits"].max(1))
                continue
            pk, pu = softmax(d["logits"]).max(1), softmax(d["extra"]).max(1)
            known.append(pk)
            unknown.append(pu)
            ek.append(np.log(np.exp(d["logits"] - d["logits"].max(1, keepdims=True)).sum(1)) + d["logits"].max(1))
            eu.append(np.log(np.exp(d["extra"] - d["extra"].max(1, keepdims=True)).sum(1)) + d["extra"].max(1))
            inner = softmax(d["inner_logits"]).max(1)
            for a in ACCEPT:
                thr = np.quantile(inner, 1 - a)
                acc_k = pk >= thr
                res["by_accept"][a]["threshold"].append(float(thr))
                res["by_accept"][a]["known_accepted"].append(float(acc_k.mean()))
                res["by_accept"][a]["accepted_correct"].append(float((d["logits"].argmax(1)[acc_k] == d["y"][acc_k]).mean()) if acc_k.any() else float("nan"))
                res["by_accept"][a]["unknown_declined_n"].append(int((pu < thr).sum()))
                res["by_accept"][a]["unknown_n"].append(int(len(pu)))
        if unknown:
            res["auroc"].append(auroc(np.concatenate(known), np.concatenate(unknown)))
            res["energy_auroc"].append(auroc(np.concatenate(ek), np.concatenate(eu)))
    first = next(iter(run["seeds"].values()))
    for d in first.values():
        if "extra" in d:
            res["unknown_clips"] += len(d["extra"])
            res["unknown_by_class"].update(int(c) for c in d["extra_class_idx"])
    # which known sign each unknown clip was answered with (all seeds), by the unknown sign
    answers = collections.defaultdict(collections.Counter)
    for per in run["seeds"].values():
        for d in per.values():
            if "extra" in d and len(d["extra"]):
                for c, a in zip(d["extra_class_idx"], d["extra"].argmax(1)):
                    answers[int(c)][int(a)] += 1
    res["answers_to_unknown"] = {c: dict(v) for c, v in answers.items()}
    out = {"auroc_mean": float(np.mean(res["auroc"])) if res["auroc"] else float("nan"), "auroc_by_seed": res["auroc"],
           "energy_auroc_mean": float(np.mean(res["energy_auroc"])) if res["energy_auroc"] else float("nan"),
           "unknown_clips": res["unknown_clips"], "unknown_by_class": dict(res["unknown_by_class"]),
           "answers_to_unknown": res["answers_to_unknown"], "operating_points": {}}
    for a, v in res["by_accept"].items():
        if v["unknown_n"]:
            declined, total = int(np.sum(v["unknown_declined_n"])), int(np.sum(v["unknown_n"]))
            out["operating_points"][str(a)] = {
                "threshold_median": float(np.median(v["threshold"])), "threshold_range": [float(np.min(v["threshold"])), float(np.max(v["threshold"]))],
                "known_accepted": float(np.mean(v["known_accepted"])), "accepted_correct": float(np.nanmean(v["accepted_correct"])),
                "unknown_declined": declined / total, "unknown_declined_count": declined, "unknown_scored": total,
                "unknown_answered_with_known_sign": 1 - declined / total}
    return out


def errors_within_session(run, sessions):
    sessions = np.asarray(sessions)
    wrong = same = 0
    for per in run["seeds"].values():
        for d in per.values():
            pred = d["logits"].argmax(1)
            m = pred != d["y"]
            wrong += int(m.sum())
            same += int((sessions[pred[m]] == sessions[d["y"][m]]).sum())
    return {"errors": wrong, "within_session": same}


def shortcut_strata(run, shortcut, key):
    """Accuracy of a model on clips that the recording-property regression answered correctly
    and wrongly, and how often the model's error repeats the regression's wrong answer."""
    probs = dict(zip(shortcut[f"{key}__clip_ids"].tolist(), shortcut[f"{key}__probs"]))
    out = {"shortcut_right": [], "shortcut_wrong": [], "model_follows_wrong_shortcut": [], "n_right": 0, "n_wrong": 0}
    for per in run["seeds"].values():
        hit, miss, follow, wrong_n = [], [], 0, 0
        for d in per.values():
            sc = np.array([probs[c].argmax() for c in d["clip_ids"]])
            pred = d["logits"].argmax(1)
            right = sc == d["y"]
            hit.append(pred[right] == d["y"][right])
            miss.append(pred[~right] == d["y"][~right])
            follow += int(((pred == sc) & ~right).sum())
            wrong_n += int((~right).sum())
        hit, miss = np.concatenate(hit), np.concatenate(miss)
        out["shortcut_right"].append(float(hit.mean()))
        out["shortcut_wrong"].append(float(miss.mean()))
        out["model_follows_wrong_shortcut"].append(follow / max(1, wrong_n))
        out["n_right"], out["n_wrong"] = int(len(hit)), int(len(miss))
    return {k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in out.items()}


def final_stage(final, classes, sessions, shortcut):
    """The probe signer: accuracy of the model refitted on all five main signers."""
    sessions = np.asarray(sessions)
    out = {"per_seed_correct": [], "per_seed_same_session": [], "clips": None, "per_clip": {}, "unknown": []}
    for name, z in final["seeds"].items():
        pred = z["logits"].argmax(1)
        y = z["y"]
        out["clips"] = int(len(y))
        out["per_seed_correct"].append(int((pred == y).sum()))
        size = np.array([np.sum(sessions == s) for s in sessions])
        keep = size[y] >= 2
        out["per_seed_same_session"].append(float(metrics.restricted_accuracy(z["logits"][keep], y[keep], sessions)))
        for c, p, t in zip(z["clip_ids"].tolist(), pred.tolist(), y.tolist()):
            out["per_clip"].setdefault(c, {"true": int(t), "answers": []})["answers"].append(int(p))
        if "extra_logits" in z:
            out["unknown"].append({"clip_ids": z["extra_clip_ids"].tolist(), "max_prob": softmax(z["extra_logits"]).max(1).tolist(),
                                   "answer": z["extra_logits"].argmax(1).tolist(),
                                   "threshold90": float(np.quantile(softmax(z["inner_logits"]).max(1), 0.10)) if "inner_logits" in z else None})
        out["selected"] = out.get("selected", []) + [{"lr": z["result"].get("selected_lr"), "epochs": z["result"]["selected_epochs"]}]
    k = out["per_seed_correct"]
    out["mean_accuracy"] = float(np.mean(k) / out["clips"])
    out["ci95_pooled_seed_mean"] = clopper_pearson(int(round(np.mean(k))), out["clips"])
    if shortcut is not None:
        key = "all_of_the_above"
        pp = dict(zip(shortcut[f"{key}__probe_clip_ids"].tolist(), shortcut[f"{key}__probe_probs"]))
        out["shortcut_correct"] = int(sum(pp[c].argmax() == v["true"] for c, v in out["per_clip"].items() if c in pp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shortcuts", default=str(paths.RUNS / "shortcut_baselines_r1.npz"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = class_table()
    shortcut = np.load(args.shortcuts) if Path(args.shortcuts).exists() else None
    numbers, md = {"tag": args.tag, "configs": {}}, []

    names = MAIN + [n for n in ABLATION.values() if n not in MAIN] + REPRESENTATION + REFERENCE
    for name in names:
        run = load_loso(name, args.tag)
        if run is None:
            numbers["configs"][name] = None
            continue
        classes = run["classes"]
        sessions = class_sessions(classes)
        same_fn, size = same_session_fn(sessions)
        urgent = [table[c]["red_flag"] == "yes" for c in classes]
        top1 = summary_of(per_signer_mean(run, lambda d: float((d["logits"].argmax(1) == d["y"]).mean())))
        same = summary_of(per_signer_mean(run, same_fn))
        entry = {"run_id": run["id"], "older_runs": run["other_ids"], "seeds": len(run["seeds"]), "classes": len(classes),
                 "top1": top1, "same_session": same,
                 "top3": float(np.mean([metrics.topk_correct(d["logits"], d["y"], 3).mean() for per in run["seeds"].values() for d in per.values()])),
                 "macro_f1": float(np.mean([metrics.macro_f1(d["logits"].argmax(1), d["y"], len(classes)) for per in run["seeds"].values() for d in per.values()])),
                 "trained": all(r["trained"] for r in run["results"]),
                 "selected_lr": collections.Counter(str(r.get("selected_lr")) for r in run["results"]),
                 "selected_epochs_median": float(np.median([r["selected_epochs"] for r in run["results"]])),
                 "inner_val": float(np.mean([r["inner_val_acc"] for r in run["results"]])),
                 "errors": errors_within_session(run, sessions), "urgent": urgent_handling(run, urgent),
                 "same_session_chance": float(np.mean(1 / size[size >= 2]))}
        if all("mirrored" in d for per in run["seeds"].values() for d in per.values()):
            entry["mirrored"] = summary_of(per_signer_mean(run, lambda d: float((d["mirrored"].argmax(1) == d["y"]).mean())))
        if any("extra" in d for per in run["seeds"].values() for d in per.values()):
            entry["openset"] = openset(run, classes)
        if shortcut is not None:
            entry["shortcut_strata_all"] = shortcut_strata(run, shortcut, "all_of_the_above")
            entry["shortcut_strata_pure"] = shortcut_strata(run, shortcut, "without_clip_length_and_hand_visibility")
        final = load_final(name, args.tag)
        if final is not None:
            entry["final"] = final_stage(final, classes, sessions, shortcut)
        rs = sorted((paths.RUNS / name / f"{args.tag}_randomsplit").glob("*/seed*/result.json"))
        if rs:
            vals = [json.loads(p.read_text())["test_top1"] for p in rs]
            entry["random_split"] = {"seeds": len(vals), "mean": float(np.mean(vals)), "excess": float(np.mean(vals) - top1["mean"])}
        numbers["configs"][name] = entry

    # paired per-signer differences
    pairs = [("r1_kpt_pre_mh", "r1_kpt_scr_mh")] + [("r1_kpt_pre_mh", n) for n in MAIN[2:]] + [("r1_kpt_scr_mh", n) for n in MAIN[2:]]
    numbers["paired"] = {}
    for a, b in pairs:
        ea, eb = numbers["configs"].get(a), numbers["configs"].get(b)
        if ea and eb:
            for measure in ("top1", "same_session"):
                d = {s: ea[measure]["per_signer"][s] - eb[measure]["per_signer"][s] for s in ea[measure]["per_signer"]}
                numbers["paired"][f"{a} - {b} ({measure})"] = {"mean": float(np.mean(list(d.values()))), "per_signer": d,
                                                                "min": float(min(d.values())), "max": float(max(d.values())),
                                                                "signers_better": int(sum(v > 0 for v in d.values())),
                                                                "signers_worse": int(sum(v < 0 for v in d.values()))}
    # main effects of the 2 x 2 x 2 ablation (mean over the four corners at each level)
    corners = {k: numbers["configs"].get(v) for k, v in ABLATION.items()}
    if all(corners.values()):
        eff = {}
        for i, factor in enumerate(("pretraining", "mirroring", "head_movement")):
            for measure in ("top1", "same_session", "mirrored"):
                if all(measure in c for c in corners.values()):
                    on = np.mean([c[measure]["mean"] for k, c in corners.items() if k[i] == 1])
                    off = np.mean([c[measure]["mean"] for k, c in corners.items() if k[i] == 0])
                    eff[f"{factor} ({measure})"] = float(on - off)
        numbers["ablation_main_effects"] = eff

    (out_dir / "revision_numbers.json").write_text(json.dumps(numbers, indent=2, default=lambda o: dict(o) if isinstance(o, collections.Counter) else str(o)))
    md.append(f"# Revision analysis (tag {args.tag})\n")
    md.append("| Configuration | Seeds | Top-1 | +/- | Worst | Same-session | Top-3 | Macro-F1 | Mirrored | Random split | Sixth signer |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        e = numbers["configs"].get(name)
        if not e:
            md.append(f"| {name} | not finished | | | | | | | | | |")
            continue
        md.append(f"| {name} | {e['seeds']} | {100 * e['top1']['mean']:.1f} | {100 * e['top1']['half_width']:.1f} | {100 * e['top1']['worst']:.1f} | "
                  f"{100 * e['same_session']['mean']:.1f} | {100 * e['top3']:.1f} | {100 * e['macro_f1']:.1f} | "
                  + (f"{100 * e['mirrored']['mean']:.1f}" if "mirrored" in e else "") + " | "
                  + (f"{100 * e['random_split']['mean']:.1f}" if "random_split" in e else "") + " | "
                  + (f"{e['final']['per_seed_correct']} of {e['final']['clips']}" if "final" in e else "") + " |")
    md.append("\n## Paired per-signer differences (points)\n")
    for k, v in numbers["paired"].items():
        md.append(f"- {k}: mean {100 * v['mean']:+.1f}, range {100 * v['min']:+.1f} to {100 * v['max']:+.1f}, better on {v['signers_better']} of 5, worse on {v['signers_worse']}")
    if "ablation_main_effects" in numbers:
        md.append("\n## Ablation main effects (points)\n")
        for k, v in numbers["ablation_main_effects"].items():
            md.append(f"- {k}: {100 * v:+.1f}")
    md.append("\n## Open set on Ethiopian signs, urgent signs, errors\n")
    for name in names:
        e = numbers["configs"].get(name)
        if not e:
            continue
        line = f"- {name}: errors within session {e['errors']['within_session']} of {e['errors']['errors']}; urgent non-urgent counts {e['urgent']['non_urgent']['counts']} of {e['urgent']['non_urgent']['clips']} (exact 95% upper {100 * e['urgent']['non_urgent']['ci95_worst_seed'][1]:.1f}%), other urgent {100 * e['urgent']['other_urgent']['mean_share']:.1f}%, false alarms {100 * e['urgent']['false_alarm']['mean_share']:.1f}%"
        if "openset" in e and e["openset"]["operating_points"]:
            op = e["openset"]["operating_points"].get("0.9", {})
            line += f"; open set AUROC {e['openset']['auroc_mean']:.3f} on {e['openset']['unknown_clips']} unknown clips, at 90% acceptance: known accepted {100 * op.get('known_accepted', float('nan')):.1f}%, unknown declined {100 * op.get('unknown_declined', float('nan')):.1f}%"
        if "shortcut_strata_all" in e:
            s = e["shortcut_strata_all"]
            line += f"; accuracy where recording properties right {100 * s['shortcut_right']:.1f}% ({s['n_right']}), wrong {100 * s['shortcut_wrong']:.1f}% ({s['n_wrong']}), follows wrong shortcut {100 * s['model_follows_wrong_shortcut']:.1f}%"
        md.append(line)
    (out_dir / "revision_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
