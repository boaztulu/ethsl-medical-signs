"""How many signers does it take? The few-signer simulation on AUTSL with 2 to 7 training signers.

    python scripts/run_signer_count.py --config configs/kp_s_hm_wlasl_aslc.yaml --signers 3 --subset 0 --clips-per-signer 6
    python scripts/run_signer_count.py --report kp_s_hm_wlasl_aslc

The procedure is that of scripts/run_openset.py: a tenth of the 100 classes is withheld, each
training signer is the validation signer once, the epoch count comes from those inner curves,
the model is refit on all training signers, and a confidence threshold is set on the training
signers' out-of-fold predictions. What changes is who trains. Seven signers of AUTSL recorded
enough clips to train from; --signers k --subset j picks the j-th of a fixed list of k-signer
subsets of them (SUBSETS), balanced so that every signer trains equally often.

Every run is tested on the same people: the 30 signers of AUTSL's training and validation
splits who are not among those seven. (scripts/run_openset.py also tests on the three or so
of the seven who are not training, so its numbers are close to, but not the same as, the
four-signer rows here.) The official AUTSL test signers are never loaded.

Two questions, answered by two sets of runs:
  more signers, each recording the same amount   --clips-per-signer 6 with 2, 3, 4, 6, 7 signers
  a fixed amount of recording, split among       12 clips per class in total:
  more or fewer signers                          2 signers x 6, 3 x 4, 4 x 3, 6 x 2
Results go to runs/<config name>/autsl-signers/<run id>/seed<k>/.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_fewsigner import DRAWS, SPEC, capped  # noqa: E402
from run_openset import ACCEPT, auroc, confidence  # noqa: E402

from ethsl import data, experiment, folds, manifest, paths, train  # noqa: E402

TRAINABLE = tuple(SPEC.main_signers)
FOUR = [DRAWS[i] for i in (2, 8, 10, 18, 22, 26, 33)]     # the development draws of the simulation
SUBSETS = {
    2: [(TRAINABLE[i], TRAINABLE[(i + 1) % 7]) for i in range(7)],              # every signer in two pairs
    3: [tuple(s for s in TRAINABLE if s not in four) for four in FOUR],         # every pair of signers together once
    4: FOUR,                                                                    # every pair together twice
    6: [tuple(s for s in TRAINABLE if s != left_out) for left_out in TRAINABLE],
    7: [TRAINABLE],
}
TAG = "autsl-signers"


def run(args):
    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    dev = list(SUBSETS[args.signers][args.subset])
    classes = [int(c) for c in (SPEC.video_root / "fewsigner_classes.txt").read_text().split()]
    withheld = set(classes[args.holdout::10])
    known = [c for c in classes if c not in withheld]
    label_map = {c: i for i, c in enumerate(known)}
    pool = [r for r in manifest.load(SPEC.manifest)
            if r["usable"] and r["split_shipped"] in ("train", "val") and r["class_idx"] in set(classes)]
    landmarks = data.load_landmarks(pool, experiment.feature_folders(SPEC, cfg))
    unseen = [r for r in pool if r["signer_id"] not in TRAINABLE]
    dev_rows = [r for r in capped(pool, dev, args.clips_per_signer) if r["class_idx"] in label_map]
    test_known = [r for r in unseen if r["class_idx"] in label_map]
    test_withheld = [r for r in unseen if r["class_idx"] in withheld]
    identity = train.run_identity(cfg, f"{TAG}:{'-'.join(map(str, dev))}:cap{args.clips_per_signer}:holdout{args.holdout}",
                                  [r["clip_id"] for r in dev_rows + test_known + test_withheld], known)
    out = experiment.run_dir(paths.RUNS, identity, TAG, args.seed) / f"k{args.signers}_s{args.subset}_cap{args.clips_per_signer}_holdout{args.holdout}"
    out.mkdir(parents=True, exist_ok=True)

    fits = [train.fit(cfg, folds.select(dev_rows, [s for s in dev if s != val]), folds.select(dev_rows, [val]),
                      landmarks, label_map, args.seed) for val in dev]
    epochs = train.select_epochs([f["curve"] for f in fits])
    n_known = len(known)
    oof_conf = np.concatenate([confidence(f["epoch_logits"][epochs - 1], n_known) for f in fits])
    fit = train.fit(cfg, dev_rows, test_known, landmarks, label_map, args.seed, epochs=epochs, track=False, return_model=True)
    y = np.array([label_map[r["class_idx"]] for r in test_known])
    who = np.array([r["signer_id"] for r in test_known])
    correct = fit["logits"].argmax(1) == y
    withheld_logits = train.predict_rows(fit["model"], cfg, test_withheld, landmarks)
    conf_known, conf_withheld = confidence(fit["logits"], n_known), confidence(withheld_logits, n_known)
    np.savez_compressed(out / "logits.npz", run_id=identity["id"], n_known=n_known, train_signers=np.array(dev),
                        known_logits=fit["logits"].astype(np.float16), known_y=y, known_signer=who,
                        withheld_logits=withheld_logits.astype(np.float16),
                        withheld_signer=np.array([r["signer_id"] for r in test_withheld]), out_of_fold_confidence=oof_conf)

    result = {"run_id": identity["id"], "seed": args.seed, "signers": args.signers, "subset": args.subset, "train_signers": dev,
              "clips_per_signer": args.clips_per_signer, "holdout": args.holdout, "training_clips": len(dev_rows),
              "test_signers": len(set(who.tolist())), "known_clips": len(y), "withheld_clips": len(conf_withheld),
              "selected_epochs": epochs, "known_top1": float(correct.mean()),
              "known_top1_signer_mean": float(np.mean([correct[who == s].mean() for s in np.unique(who)])),
              "inner_top1": float(np.mean([f["curve"][epochs - 1] for f in fits])),
              "auroc": auroc(conf_known, conf_withheld), "trained": bool(fit["trained"]), "thresholds": {}}
    for share in ACCEPT:
        thr = float(np.quantile(oof_conf, 1 - share))
        keep = conf_known >= thr
        result["thresholds"][str(share)] = {
            "threshold": thr, "known_accepted": float(keep.mean()),
            "accuracy_on_accepted": float(correct[keep].mean()) if keep.any() else float("nan"),
            "withheld_declined": float((conf_withheld < thr).mean())}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    t = result["thresholds"]["0.9"]
    print(f"{cfg['name']} signers {dev} x {args.clips_per_signer} clips, holdout {args.holdout}: known top-1 {100 * result['known_top1']:.1f}%, "
          f"AUROC {result['auroc']:.3f}; at the 90% threshold accepts {100 * t['known_accepted']:.1f}% of known clips "
          f"({100 * t['accuracy_on_accepted']:.1f}% correct), declines {100 * t['withheld_declined']:.1f}% of withheld-class clips", flush=True)


def report(name):
    found = sorted((paths.RUNS / name / TAG).glob("*/seed*/k*_holdout*/result.json"))
    if not found:
        sys.exit(f"{name}: no results")
    # Results from different versions of the code are not mixed: keep the version of the newest result.
    code = {p: json.loads((p.parents[1] / "identity.json").read_text())["code"] for p in found}
    newest = code[max(found, key=lambda p: p.stat().st_mtime)]
    older = sum(code[p] != newest for p in found)
    results = [json.loads(p.read_text()) for p in found if code[p] == newest]
    cells = [(r["seed"], r["signers"], r["subset"], r["clips_per_signer"], r["holdout"]) for r in results]
    if len(set(cells)) < len(cells):
        sys.exit(f"{name}: two results of one code version share a seed, subset, clip count and withheld set")
    if older:
        print(f"note: {older} results from earlier versions of the code exist and are not shown")
    failed = [r for r in results if not r["trained"]]
    if failed:
        print(f"note: {len(failed)} runs DID NOT TRAIN and are left out")
    groups = collections.defaultdict(list)
    for r in results:
        if r["trained"]:
            groups[(r["signers"], r["clips_per_signer"])].append(r)
    holdouts = sorted({r["holdout"] for r in results})
    print(f"{name}: {len(results)} runs, withheld sets {holdouts}, {results[0]['test_signers']} test signers, seeds {sorted({r['seed'] for r in results})}")

    print("  columns: signers x clips per class from each | runs | known top-1 (lowest-highest run) | AUROC (lowest-highest) | at the threshold")
    print("  accepting 90% of the training signers' out-of-fold clips: known accepted | correct among accepted | withheld declined")

    def table(title, keys):
        print(f"  {title}")
        for key in keys:
            rs = groups.get(key)
            if not rs:
                continue
            top, au = [r["known_top1"] for r in rs], [r["auroc"] for r in rs]
            t = [r["thresholds"]["0.9"] for r in rs]
            print(f"    {key[0]} x {key[1]}  | {len(rs):2d} | {100 * np.mean(top):5.1f}% ({100 * min(top):.1f}-{100 * max(top):.1f})"
                  f" | {np.mean(au):.3f} ({min(au):.3f}-{max(au):.3f}) | {100 * np.mean([x['known_accepted'] for x in t]):5.1f}%"
                  f" | {100 * np.nanmean([x['accuracy_on_accepted'] for x in t]):5.1f}% | {100 * np.mean([x['withheld_declined'] for x in t]):5.1f}%")

    table("more signers, 6 clips per class from each:", [(k, 6) for k in sorted(SUBSETS)])
    table("12 clips per class in total, split among more or fewer signers:", [(2, 6), (3, 4), (4, 3), (6, 2)])
    rest = sorted(set(groups) - {(k, 6) for k in SUBSETS} - {(3, 4), (4, 3), (6, 2)})
    if rest:
        table("other combinations:", rest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signers", type=int, choices=sorted(SUBSETS), help="number of training signers")
    ap.add_argument("--subset", type=int, default=0, help="which of the fixed subsets of that size")
    ap.add_argument("--clips-per-signer", type=int, default=6, help="training clips per class from each training signer")
    ap.add_argument("--holdout", type=int, default=0, choices=range(10), help="which tenth of the classes to withhold")
    ap.add_argument("--report", metavar="CONFIG_NAME", help="summarise finished runs of a configuration and exit")
    args = ap.parse_args()
    if args.report:
        report(args.report)
    elif args.config and args.signers:
        if not 0 <= args.subset < len(SUBSETS[args.signers]):
            ap.error(f"--subset must be 0..{len(SUBSETS[args.signers]) - 1} for {args.signers} signers")
        run(args)
    else:
        ap.error("give --config and --signers, or --report")


if __name__ == "__main__":
    main()
