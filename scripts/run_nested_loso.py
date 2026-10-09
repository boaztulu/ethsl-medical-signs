"""Nested leave-one-signer-out on the Ethiopian dataset, for one configuration and one seed.

    python scripts/run_nested_loso.py --config configs/kp_transformer_rtmw.yaml --seed 0 --stage inner
    python scripts/run_nested_loso.py --config configs/kp_transformer_rtmw.yaml --seed 0 --stage confirm

--stage inner    trains on the inner folds only and never touches a test signer. Use this
                 for all development.
--stage confirm  also refits on the four development signers of each outer fold, for the
                 epoch count chosen on that fold's inner folds, and scores the held-out
                 signer once. The run must be registered first (scripts/register_run.py
                 with the same arguments).

Results go to runs/<config name>/<tag>/<run id>/seed<k>/outer<t>/.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import datasets, experiment, folds, manifest, paths, registry, train  # noqa: E402


def setup(args):
    """Configuration, class list, data and run identity shared by this script and register_run.py."""
    spec = datasets.ETHSL
    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    classes = folds.complete_classes(manifest.load(spec.manifest), spec.main_signers, args.min_clips)
    rows, label_map, landmarks = experiment.prepare(spec, cfg, classes, spec.main_signers)
    identity = train.run_identity(cfg, f"{spec.name}:{args.dataset_tag}", [r["clip_id"] for r in rows], classes)
    return spec, cfg, rows, label_map, landmarks, identity


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset-tag", default="v0.1", help="dataset version the results belong to")
    ap.add_argument("--min-clips", type=int, default=4, help="a class is used only if every main signer has this many usable clips")
    return ap


def main():
    ap = arguments()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", choices=["inner", "confirm"], default="inner")
    ap.add_argument("--outer", type=int, nargs="*", help="restrict to these test signers (for job arrays)")
    args = ap.parse_args()

    spec, cfg, rows, label_map, landmarks, identity = setup(args)
    if args.stage == "confirm":
        registry.require_registered(identity)
    out = experiment.run_dir(paths.RUNS, identity, args.dataset_tag, args.seed)
    print(f"{cfg['name']} [{identity['id']}] seed {args.seed}: {len(label_map)} classes, {len(rows)} clips, stage {args.stage}", flush=True)
    for fold in folds.nested_loso(spec.main_signers):
        if args.outer and fold["test"] not in args.outer:
            continue
        experiment.run_fold(cfg, rows, landmarks, label_map, fold["dev"], [fold["test"]], args.seed,
                            out / f"outer{fold['test']}", identity, confirm=args.stage == "confirm",
                            probe_signers=spec.probe_signers, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
