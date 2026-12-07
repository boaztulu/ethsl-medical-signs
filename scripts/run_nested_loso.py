"""Nested leave-one-signer-out on the Ethiopian dataset, for one configuration and one seed.

    python scripts/run_nested_loso.py --config configs/kp_transformer_rtmw.yaml --seed 0 --stage inner
    python scripts/run_nested_loso.py --config configs/kp_transformer_rtmw.yaml --seed 0 --stage confirm
    python scripts/run_nested_loso.py --config configs/kp_transformer_rtmw.yaml --seed 0 --stage final

--stage inner    trains on the inner folds only and never touches a test signer. Use this
                 for all development.
--stage confirm  also refits on the four development signers of each outer fold, for the
                 epoch count (and learning rate) chosen on that fold's inner folds, and scores
                 the held-out signer once. The run must be registered first
                 (scripts/register_run.py with the same arguments).
--stage final    the same procedure one level up: the five main signers are the development
                 signers (each is the validation signer once), the model is refitted on all
                 five and scores the probe signer, who was recorded in another room and was
                 never used before. Registered separately (register_run.py --stage final).

In the confirm and final stages the refitted model also scores the test signer's clips of
signs outside the vocabulary (all usable clips of classes that are not evaluated), for the
open-set test on Ethiopian signs; these clips take no part in training or in any choice.

Results go to runs/<config name>/<tag>/<run id>/seed<k>/outer<t>/ (final: .../seed<k>/final/).
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, experiment, folds, manifest, paths, registry, train  # noqa: E402


def setup(args):
    """Configuration, class list, data and run identity shared by this script and register_run.py.

    The identity covers the clips the stage uses: the main signers' clips of the evaluated
    classes, the probe signer's clips for the final stage, and the clips outside the
    vocabulary that the stage scores.
    """
    spec = datasets.ETHSL
    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    stage = getattr(args, "stage", "confirm")
    all_rows = manifest.load(spec.manifest)
    classes = folds.complete_classes(all_rows, spec.main_signers, args.min_clips)
    signers = tuple(spec.main_signers) + (tuple(spec.probe_signers) if stage == "final" else ())
    rows, label_map, landmarks = experiment.prepare(spec, cfg, classes, signers)
    scored_by = spec.probe_signers if stage == "final" else spec.main_signers
    outside = [r for r in folds.select(all_rows, scored_by) if r["class_idx"] not in set(classes)]
    if outside:
        landmarks.update(data.load_landmarks(outside, experiment.feature_folders(spec, cfg)))
    tag = f"{spec.name}:{args.dataset_tag}" + (":final" if stage == "final" else "")
    identity = train.run_identity(cfg, tag, [r["clip_id"] for r in rows + outside], classes)
    return spec, cfg, rows, label_map, landmarks, identity, outside


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset-tag", default="v0.1", help="dataset version the results belong to")
    ap.add_argument("--min-clips", type=int, default=4, help="a class is used only if every main signer has this many usable clips")
    ap.add_argument("--stage", choices=["inner", "confirm", "final"], default="inner")
    return ap


def main():
    ap = arguments()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer", type=int, nargs="*", help="restrict to these test signers (for job arrays)")
    ap.add_argument("--repeat", action="store_true",
                    help="train a stored, registered run again into runs/<name>/<tag>_repeat/ (repeatability check; "
                         "the outer-test log marks it as a repeat)")
    args = ap.parse_args()

    spec, cfg, rows, label_map, landmarks, identity, outside = setup(args)
    if args.stage in ("confirm", "final"):
        registry.require_registered(identity)
    out = experiment.run_dir(paths.RUNS, identity, args.dataset_tag + ("_repeat" if args.repeat else ""), args.seed)
    purpose = f"repeat of registered run {identity['id']} to check that its stored predictions are reproduced" if args.repeat else None
    print(f"{cfg['name']} [{identity['id']}] seed {args.seed}: {len(label_map)} classes, {len(rows)} clips, "
          f"{len(outside)} clips outside the vocabulary, stage {args.stage}" + (" (repeat)" if args.repeat else ""), flush=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    if args.stage == "final":
        experiment.run_fold(cfg, rows, landmarks, label_map, list(spec.main_signers), list(spec.probe_signers), args.seed,
                            out / "final", identity, confirm=True, probe_signers=spec.probe_signers, log=log,
                            extra_rows=outside, purpose=purpose)
        return
    for fold in folds.nested_loso(spec.main_signers):
        if args.outer and fold["test"] not in args.outer:
            continue
        experiment.run_fold(cfg, rows, landmarks, label_map, fold["dev"], [fold["test"]], args.seed,
                            out / f"outer{fold['test']}", identity, confirm=args.stage == "confirm",
                            probe_signers=spec.probe_signers, log=log, extra_rows=outside, purpose=purpose)


if __name__ == "__main__":
    main()
