"""Open-set test on the AUTSL few-signer simulation: does the model know what it does not know?

    python scripts/run_openset.py --config configs/kp_s_hm_wlasl_aslc.yaml --seed 0 --draws 2 --holdout 0
    python scripts/run_openset.py --report kp_s_hm_wlasl_aslc

A deployed recogniser will be shown signs outside its vocabulary. Here a tenth of the 100
simulation classes is withheld from training (--holdout k withholds every tenth class
starting at the k-th). The model is trained on the other 90 classes from four signers, as in
scripts/run_fewsigner.py, and then shown clips of unseen signers: clips of known classes,
which it should recognise, and clips of the withheld classes, which it should decline.

The confidence of a prediction is its highest class probability. A threshold is set on the
out-of-fold predictions of the four training signers so that a chosen share of their clips
is accepted, and is then applied unchanged to the unseen signers. Reported per run:
accuracy on known classes, how well confidence separates known from withheld classes
(area under the ROC curve), and at each threshold the share of known clips accepted, the
accuracy on those, and the share of withheld-class clips declined.

Each run also stores, for every clip, the logits and the features the classification layer
reads (outputs.npz), so that other ways of scoring familiarity can be compared without
retraining: see SCORES. --report compares them on the stored outputs (--holdouts restricts
the report to some withheld sets, so that a score can be chosen on some and checked on others). For a score that needs
reference clips (distance to class centres or to training clips), the reference is the
training set of the model that produced the features, and the threshold again comes from
out-of-fold clips: each training signer scored by a model refit without that signer, against
that model's own training clips.
Results go to runs/<config name>/autsl-openset/<run id>/seed<k>/draw<i>_holdout<k>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fewsigner import DRAWS, SPEC, capped  # noqa: E402

from ethsl import data, experiment, folds, manifest, models, paths, train  # noqa: E402

ACCEPT = (0.95, 0.90, 0.80)   # share of development clips accepted when the threshold is set


def confidence(logits, n_known):
    """Highest probability among the vocabulary classes. When the model has an extra
    "not in the vocabulary" output, its probability mass counts against every class."""
    z = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True))[:, :n_known].max(axis=1)


def read_layer(model):
    """The classification layer, whose input is a clip's feature vector."""
    for name in ("head", "out"):
        if hasattr(model, name):
            return getattr(model, name)
    sys.exit("feature scores need a model whose classification layer is called `head` or `out`")


def outputs(model, cfg, rows, landmarks):
    """Logits and the features the classification layer reads, for each clip in order."""
    grabbed = []
    hook = read_layer(model).register_forward_pre_hook(lambda _, inputs: grabbed.append(inputs[0].detach().cpu().numpy()))
    try:
        logits = train.predict_rows(model, cfg, rows, landmarks)
    finally:
        hook.remove()
    return logits.astype(np.float16), np.concatenate(grabbed).astype(np.float16)


def shrunk_covariance(x):
    """Covariance of centred rows `x`, shrunk towards a multiple of the identity by the
    Ledoit-Wolf amount, so that it can be inverted when directions have almost no variance."""
    n, p = x.shape
    s = x.T @ x / n
    mu = np.trace(s) / p
    spread = (s ** 2).sum() - p * mu ** 2
    noise = ((x ** 2).sum(axis=1) ** 2).sum() / n - (s ** 2).sum()
    shrink = 1.0 if spread <= 0 else float(np.clip(noise / (n * spread), 0.0, 1.0))
    return (1 - shrink) * s + shrink * mu * np.eye(p)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def _sq_dist(a, b):
    return np.maximum((a ** 2).sum(1)[:, None] - 2 * a @ b.T + (b ** 2).sum(1)[None], 0.0)


NEIGHBOURS = 5   # fixed in advance, not tuned


def familiarity(logits, feats, ref_feats, ref_y, n_known):
    """Scores of how much each clip looks like the vocabulary; higher means more familiar.

    `logits`, `feats` belong to the clips being scored; `ref_feats`, `ref_y` to the training
    clips of the model that produced them. The first three scores read the outputs only.
    """
    z = logits[:, :n_known].astype(np.float64)
    f, r = feats.astype(np.float64), ref_feats.astype(np.float64)
    classes = np.unique(ref_y)
    out = {"highest probability": confidence(logits, n_known),
           "highest logit": z.max(axis=1),
           "log-sum of logits (energy)": z.max(axis=1) + np.log(np.exp(z - z.max(axis=1, keepdims=True)).sum(axis=1))}

    fu, ru = _unit(f), _unit(r)
    centres = _unit(np.stack([ru[ref_y == c].mean(axis=0) for c in classes]))
    out["cosine to nearest class centre"] = (fu @ centres.T).max(axis=1)
    out[f"distance to {NEIGHBOURS}th nearest training clip"] = -np.sqrt(np.partition(_sq_dist(fu, ru), NEIGHBOURS - 1, axis=1)[:, NEIGHBOURS - 1])

    means = np.stack([r[ref_y == c].mean(axis=0) for c in classes])
    within = r - means[np.searchsorted(classes, ref_y)]
    white = np.linalg.cholesky(np.linalg.inv(shrunk_covariance(within)))     # x @ white has identity covariance
    nearest = _sq_dist(f @ white, means @ white).min(axis=1)
    out["Mahalanobis distance to nearest class"] = -nearest
    centre = r.mean(axis=0, keepdims=True)
    white0 = np.linalg.cholesky(np.linalg.inv(shrunk_covariance(r - centre)))
    out["Mahalanobis, relative to the whole training set"] = -(nearest - _sq_dist(f @ white0, centre @ white0)[:, 0])
    return out


SCORES = ("highest probability", "highest logit", "log-sum of logits (energy)", "cosine to nearest class centre",
          f"distance to {NEIGHBOURS}th nearest training clip", "Mahalanobis distance to nearest class",
          "Mahalanobis, relative to the whole training set")


def auroc(pos, neg):
    """Probability that a known-class clip gets a higher score than a withheld-class clip;
    a tie counts one half."""
    _, inverse, counts = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]        # tied values share their mean rank
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    read_layer(models.build(cfg["model"], 2, **cfg["model_args"]))   # stop now, not after the inner runs, if features cannot be read
    classes = [int(c) for c in (SPEC.video_root / "fewsigner_classes.txt").read_text().split()]
    withheld = set(classes[args.holdout::10])
    known = [c for c in classes if c not in withheld]
    label_map = {c: i for i, c in enumerate(known)}
    pool = [r for r in manifest.load(SPEC.manifest)
            if r["usable"] and r["split_shipped"] in ("train", "val") and r["class_idx"] in set(classes)]
    landmarks = data.load_landmarks(pool, experiment.feature_folders(SPEC, cfg))
    outliers = experiment.load_outliers(cfg, args.seed) if cfg["outliers"] else None
    all_signers = sorted({r["signer_id"] for r in pool})
    for i in args.draws:
        dev = list(DRAWS[i])
        unseen = [r for r in pool if r["signer_id"] not in dev]
        dev_rows = [r for r in capped(pool, dev, args.clips_per_signer) if r["class_idx"] in label_map]
        test_known = [r for r in unseen if r["class_idx"] in label_map]
        test_withheld = [r for r in unseen if r["class_idx"] in withheld]
        identity = train.run_identity(cfg, f"autsl-openset:cap{args.clips_per_signer}:draw{i}:holdout{args.holdout}",
                                      [r["clip_id"] for r in dev_rows + test_known + test_withheld], known)
        out = experiment.run_dir(paths.RUNS, identity, "autsl-openset", args.seed) / f"draw{i}_holdout{args.holdout}"
        out.mkdir(parents=True, exist_ok=True)

        fits = []
        for val in dev:   # inner loop: epoch count and out-of-fold confidences of the training signers
            fits.append(train.fit(cfg, folds.select(dev_rows, [s for s in dev if s != val]), folds.select(dev_rows, [val]),
                                  landmarks, label_map, args.seed, outliers=outliers))
        epochs = train.select_epochs([f["curve"] for f in fits])
        n_known = len(known)
        oof_conf = np.concatenate([confidence(f["epoch_logits"][epochs - 1], n_known) for f in fits])

        def labels(rows_):
            return np.array([label_map[r["class_idx"]] for r in rows_])

        # The models behind the out-of-fold predictions, rebuilt to read their features: the
        # same training stopped at the chosen epoch. `refit_gap` records how closely each
        # reproduces the tracked run it repeats.
        stored, refit_gap = {}, 0.0
        for k, val in enumerate(dev):
            tr, ev = folds.select(dev_rows, [s for s in dev if s != val]), folds.select(dev_rows, [val])
            again = train.fit(cfg, tr, ev, landmarks, label_map, args.seed, epochs=epochs, track=False,
                              return_model=True, outliers=outliers)
            refit_gap = max(refit_gap, float(np.abs(again["epoch_logits"][-1].astype(np.float32)
                                                    - fits[k]["epoch_logits"][epochs - 1].astype(np.float32)).max()))
            stored[f"fold{k}_ref_logits"], stored[f"fold{k}_ref_feats"] = outputs(again["model"], cfg, tr, landmarks)
            stored[f"fold{k}_ref_y"] = labels(tr)
            stored[f"fold{k}_held_logits"], stored[f"fold{k}_held_feats"] = outputs(again["model"], cfg, ev, landmarks)
            stored[f"fold{k}_held_y"] = labels(ev)
            # what a model trained on three of the signers says about the unseen signers' clips
            stored[f"fold{k}_known_logits"], stored[f"fold{k}_known_feats"] = outputs(again["model"], cfg, test_known, landmarks)
            stored[f"fold{k}_withheld_logits"], stored[f"fold{k}_withheld_feats"] = outputs(again["model"], cfg, test_withheld, landmarks)

        fit = train.fit(cfg, dev_rows, test_known, landmarks, label_map, args.seed, epochs=epochs, track=False,
                        return_model=True, outliers=outliers)
        y = labels(test_known)
        correct = fit["logits"].argmax(1) == y
        conf_known = confidence(fit["epoch_logits"][-1], n_known)
        stored["ref_logits"], stored["ref_feats"] = outputs(fit["model"], cfg, dev_rows, landmarks)
        stored["known_logits"], stored["known_feats"] = outputs(fit["model"], cfg, test_known, landmarks)
        stored["withheld_logits"], stored["withheld_feats"] = outputs(fit["model"], cfg, test_withheld, landmarks)
        conf_withheld = confidence(stored["withheld_logits"], n_known)
        np.savez_compressed(out / "outputs.npz", run_id=identity["id"], n_known=n_known, train_signers=np.array(dev),
                            ref_y=labels(dev_rows), ref_signer=np.array([r["signer_id"] for r in dev_rows]),
                            known_y=y, known_signer=np.array([r["signer_id"] for r in test_known]),
                            known_clip_ids=np.array([r["clip_id"] for r in test_known]),
                            withheld_class=np.array([r["class_idx"] for r in test_withheld]),
                            withheld_signer=np.array([r["signer_id"] for r in test_withheld]),
                            withheld_clip_ids=np.array([r["clip_id"] for r in test_withheld]), **stored)

        result = {"run_id": identity["id"], "seed": args.seed, "draw": i, "holdout": args.holdout, "train_signers": dev,
                  "unseen_signers": len(all_signers) - len(dev), "known_clips": len(y), "withheld_clips": len(conf_withheld),
                  "selected_epochs": epochs, "known_top1": float(correct.mean()), "auroc": auroc(conf_known, conf_withheld),
                  "trained": bool(fit["trained"]), "refit_gap": refit_gap, "thresholds": {}}
        for share in ACCEPT:
            thr = float(np.quantile(oof_conf, 1 - share))
            keep = conf_known >= thr
            result["thresholds"][str(share)] = {
                "threshold": thr, "known_accepted": float(keep.mean()),
                "accuracy_on_accepted": float(correct[keep].mean()) if keep.any() else float("nan"),
                "withheld_declined": float((conf_withheld < thr).mean())}
        (out / "result.json").write_text(json.dumps(result, indent=2))
        t = result["thresholds"]["0.9"]
        print(f"{cfg['name']} draw {i} holdout {args.holdout}: known top-1 {100 * result['known_top1']:.1f}%, AUROC {result['auroc']:.3f}; "
              f"threshold set to accept 90% of training-signer clips: accepts {100 * t['known_accepted']:.1f}% of known clips "
              f"({100 * t['accuracy_on_accepted']:.1f}% correct), declines {100 * t['withheld_declined']:.1f}% of withheld-class clips", flush=True)


REFERENCE_BASED = SCORES[3:]


def compare_scores(files):
    """Every score in SCORES on the stored outputs of the given runs."""
    rows = {s: [] for s in SCORES}
    matched = {s: [] for s in REFERENCE_BASED}
    extra = []
    for f in files:
        z = np.load(f)
        n, n_k = int(z["n_known"]), len(z["known_y"])
        logits = np.concatenate([z["known_logits"], z["withheld_logits"]])     # known clips first
        feats = np.concatenate([z["known_feats"], z["withheld_feats"]])
        full = familiarity(logits, feats, z["ref_feats"], z["ref_y"], n)
        held = [familiarity(z[f"fold{k}_held_logits"], z[f"fold{k}_held_feats"], z[f"fold{k}_ref_feats"], z[f"fold{k}_ref_y"], n)
                for k in range(4)]
        thr = {s: np.quantile(np.concatenate([h[s] for h in held]), 0.10) for s in SCORES}   # accepts 90% of out-of-fold clips
        correct = z["known_logits"][:, :n].argmax(axis=1) == z["known_y"]

        def at_threshold(score, t):
            keep = score[:n_k] >= t
            return keep.mean(), correct[keep].mean() if keep.any() else np.nan, (score[n_k:] < t).mean()

        for s in SCORES:
            known, withheld = full[s][:n_k], full[s][n_k:]
            oracle = np.quantile(known, 0.10)                      # accepts 90% of the unseen signers' known clips
            rows[s].append((auroc(known, withheld),) + at_threshold(full[s], thr[s]) + ((withheld < oracle).mean(),))
        # Each threshold was set against a reference of three signers' clips, while the refit
        # model's reference holds four, and a distance to a larger reference set is smaller for
        # that reason alone. So also score against each three-signer part of the reference.
        parts = []
        for signer in z["train_signers"]:
            m = z["ref_signer"] != signer
            part = familiarity(logits, feats, z["ref_feats"][m], z["ref_y"][m], n)
            parts.append([at_threshold(part[s], thr[s]) for s in REFERENCE_BASED])
        for j, s in enumerate(REFERENCE_BASED):
            matched[s].append(np.nanmean([p[j] for p in parts], axis=0))

        def mean_prob(part):   # the refit model and the four models that each lack one training signer
            p = [np.exp(lg - lg.max(axis=1, keepdims=True)) for lg in
                 [z[f"{part}_logits"].astype(np.float64)] + [z[f"fold{k}_{part}_logits"].astype(np.float64) for k in range(4)]]
            return np.mean([(q / q.sum(axis=1, keepdims=True))[:, :n] for q in p], axis=0)

        pk, pw = mean_prob("known"), mean_prob("withheld")
        extra.append((auroc(pk.max(axis=1), pw.max(axis=1)), (pk.argmax(axis=1) == z["known_y"]).mean(),
                      (pw.max(axis=1) < np.quantile(pk.max(axis=1), 0.10)).mean()))
    base = np.array(rows[SCORES[0]])
    print(f"  scores compared on {len(files)} runs with stored outputs")
    print("  separation of known from withheld clips of unseen signers (no threshold from the training signers involved):")
    print("    score                                              AUROC   runs above    withheld declined at the threshold that passes")
    print("                                                               the first     90% of the unseen signers' known clips")
    for s in SCORES:
        r = np.array(rows[s])
        print(f"    {s:48s} {r[:, 0].mean():.3f}   {int((r[:, 0] > base[:, 0]).sum()):2d} of {len(r):2d}      {100 * r[:, 4].mean():5.1f}%")
    e = np.array(extra)
    print(f"    {'highest mean probability of five models*':48s} {e[:, 0].mean():.3f}   {int((e[:, 0] > base[:, 0]).sum()):2d} of {len(e):2d}      {100 * e[:, 2].mean():5.1f}%")
    print(f"    * the refit model averaged with the four models that each lack one training signer; known top-1 {100 * e[:, 1].mean():.1f}%."
          " No out-of-fold threshold exists for it.")
    print("  at the threshold that accepts 90% of the training signers' out-of-fold clips:")
    print("    score                                              known accepted   correct among accepted   withheld declined")
    for s in SCORES:
        r = np.array(rows[s])
        print(f"    {s:48s}    {100 * r[:, 1].mean():5.1f}%           {100 * np.nanmean(r[:, 2]):5.1f}%                  {100 * r[:, 3].mean():5.1f}%")
        if s in matched:
            r = np.array(matched[s])
            print(f"    {'  same, reference cut to three signers**':48s}    {100 * r[:, 0].mean():5.1f}%           {100 * np.nanmean(r[:, 1]):5.1f}%                  {100 * r[:, 2].mean():5.1f}%")
    print("    ** a threshold for a score that needs reference clips is set against three signers' clips (a model that lacks the fourth),")
    print("       but the refit model's reference holds four signers' clips, which shifts such a score by itself. These rows score against")
    print("       each three-signer part of the refit model's reference instead (mean of the four parts).")


def report(name, holdouts=None):
    found = sorted((paths.RUNS / name / "autsl-openset").glob("*/seed*/draw*_holdout*/result.json"))
    found = [p for p in found if holdouts is None or int(p.parent.name.split("holdout")[1]) in holdouts]
    if not found:
        sys.exit(f"{name}: no open-set results")
    # Results from different versions of the code are not mixed: keep the version of the newest result.
    code = {p: json.loads((p.parents[1] / "identity.json").read_text())["code"] for p in found}
    newest = code[max(found, key=lambda p: p.stat().st_mtime)]
    older = sum(code[p] != newest for p in found)
    found = [p for p in found if code[p] == newest]
    results = [json.loads(p.read_text()) for p in found]
    cells = [(r["seed"], r["draw"], r["holdout"]) for r in results]
    if len(set(cells)) < len(cells):
        sys.exit(f"{name}: two results of one code version share a seed, draw and withheld set")
    if older:
        print(f"note: {older} results from earlier versions of the code exist and are not shown")
    print(f"{name}: {len(results)} runs ({len({r['draw'] for r in results})} draws x {len({r['holdout'] for r in results})} withheld sets)")
    print(f"  known classes, unseen signers: top-1 {100 * np.mean([r['known_top1'] for r in results]):.1f}%;  "
          f"known vs withheld by confidence: AUROC {np.mean([r['auroc'] for r in results]):.3f} "
          f"(range {min(r['auroc'] for r in results):.3f}-{max(r['auroc'] for r in results):.3f})")
    print("  threshold set to accept this share of training-signer clips | known clips accepted | correct among accepted | withheld-class clips declined")
    for share in ACCEPT:
        t = [r["thresholds"][str(share)] for r in results]
        print(f"    {100 * share:.0f}%                                                    {100 * np.mean([x['known_accepted'] for x in t]):5.1f}%"
              f"                 {100 * np.nanmean([x['accuracy_on_accepted'] for x in t]):5.1f}%                  {100 * np.mean([x['withheld_declined'] for x in t]):5.1f}%")
    stored = [p.parent / "outputs.npz" for p in found if (p.parent / "outputs.npz").exists()]
    if stored:
        gaps = [r["refit_gap"] for r in results if "refit_gap" in r]
        print(f"  largest logit difference between a tracked inner run and its repeat: {max(gaps):.3f}")
        compare_scores(stored)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, nargs="+")
    ap.add_argument("--holdout", type=int, default=0, choices=range(10), help="which tenth of the classes to withhold")
    ap.add_argument("--clips-per-signer", type=int, default=6)
    ap.add_argument("--report", metavar="CONFIG_NAME", help="summarise finished runs of a configuration and exit")
    ap.add_argument("--holdouts", type=int, nargs="+", help="with --report: only runs with these withheld sets")
    args = ap.parse_args()
    if args.report:
        report(args.report, args.holdouts)
    elif args.config and args.draws:
        run(args)
    else:
        ap.error("give --config and --draws, or --report")


if __name__ == "__main__":
    main()
