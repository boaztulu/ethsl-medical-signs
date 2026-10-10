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

from ethsl import data, experiment, folds, manifest, paths, train  # noqa: E402

ACCEPT = (0.95, 0.90, 0.80)   # share of development clips accepted when the threshold is set


def confidence(logits, n_known):
    """Highest probability among the vocabulary classes. When the model has an extra
    "not in the vocabulary" output, its probability mass counts against every class."""
    z = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True))[:, :n_known].max(axis=1)


def auroc(pos, neg):
    """Probability that a known-class clip gets a higher confidence than a withheld-class clip."""
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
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
        fit = train.fit(cfg, dev_rows, test_known, landmarks, label_map, args.seed, epochs=epochs, track=False,
                        return_model=True, outliers=outliers)
        y = np.array([label_map[r["class_idx"]] for r in test_known])
        correct = fit["logits"].argmax(1) == y
        conf_known = confidence(fit["epoch_logits"][-1], n_known)
        conf_withheld = confidence(train.predict_rows(fit["model"], cfg, test_withheld, landmarks), n_known)

        result = {"run_id": identity["id"], "seed": args.seed, "draw": i, "holdout": args.holdout, "train_signers": dev,
                  "unseen_signers": len(all_signers) - len(dev), "known_clips": len(y), "withheld_clips": len(conf_withheld),
                  "selected_epochs": epochs, "known_top1": float(correct.mean()), "auroc": auroc(conf_known, conf_withheld),
                  "trained": bool(fit["trained"]), "thresholds": {}}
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


def report(name):
    results = [json.loads(p.read_text()) for p in (paths.RUNS / name / "autsl-openset").glob("*/seed*/draw*_holdout*/result.json")]
    if not results:
        sys.exit(f"{name}: no open-set results")
    print(f"{name}: {len(results)} runs ({len({r['draw'] for r in results})} draws x {len({r['holdout'] for r in results})} withheld sets)")
    print(f"  known classes, unseen signers: top-1 {100 * np.mean([r['known_top1'] for r in results]):.1f}%;  "
          f"known vs withheld by confidence: AUROC {np.mean([r['auroc'] for r in results]):.3f} "
          f"(range {min(r['auroc'] for r in results):.3f}-{max(r['auroc'] for r in results):.3f})")
    print("  threshold set to accept this share of training-signer clips | known clips accepted | correct among accepted | withheld-class clips declined")
    for share in ACCEPT:
        t = [r["thresholds"][str(share)] for r in results]
        print(f"    {100 * share:.0f}%                                                    {100 * np.mean([x['known_accepted'] for x in t]):5.1f}%"
              f"                 {100 * np.nanmean([x['accuracy_on_accepted'] for x in t]):5.1f}%                  {100 * np.mean([x['withheld_declined'] for x in t]):5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, nargs="+")
    ap.add_argument("--holdout", type=int, default=0, choices=range(10), help="which tenth of the classes to withhold")
    ap.add_argument("--clips-per-signer", type=int, default=6)
    ap.add_argument("--report", metavar="CONFIG_NAME", help="summarise finished runs of a configuration and exit")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    elif args.config and args.draws:
        run(args)
    else:
        ap.error("give --config and --draws, or --report")


if __name__ == "__main__":
    main()
