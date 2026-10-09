"""AUTSL in its standard protocol: all 226 classes, official signer-independent split.

    python scripts/run_autsl_standard.py --config configs/kp_s_hm_wlasl_aslc.yaml --seed 0
    python scripts/run_autsl_standard.py --config configs/kp_s_hm_wlasl_aslc.yaml --seed 0 --confirm

Trains on the official training signers and chooses the epoch count on the official
validation signers. Without --confirm it stops there and prints validation accuracy. With
--confirm it retrains for that epoch count and scores the official test signers once; that
score is logged like every other use of test signers.
The few-signer simulation (scripts/run_fewsigner.py) never loads the official test signers,
so a configuration developed there can be confirmed here without having seen them.
Results go to runs/<config name>/autsl-standard/<run id>/seed<k>/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, experiment, manifest, paths, registry, train  # noqa: E402

SPEC = datasets.AUTSL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--confirm", action="store_true", help="also score the official test signers")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    folders = experiment.feature_folders(SPEC, cfg)
    usable = [r for r in manifest.load(SPEC.manifest) if r["usable"]]
    rows = [r for r in usable if all((folder / f"{r['clip_id']}.npz").exists() for folder in folders)]
    if len(rows) < len(usable):
        print(f"{len(usable) - len(rows)} of {len(usable)} clips have no features and are left out", flush=True)
    classes = sorted({r["class_idx"] for r in rows})
    label_map = {c: i for i, c in enumerate(classes)}
    part = {s: [r for r in rows if r["split_shipped"] == s] for s in ("train", "val", "test")}
    landmarks = data.load_landmarks(part["train"] + part["val"] + (part["test"] if args.confirm else []), folders)
    identity = train.run_identity(cfg, "autsl-standard", [r["clip_id"] for r in rows], classes)
    out = experiment.run_dir(paths.RUNS, identity, "autsl-standard", args.seed)
    print(f"{cfg['name']} [{identity['id']}] seed {args.seed}: {len(classes)} classes, "
          f"{len(part['train'])} training / {len(part['val'])} validation / {len(part['test'])} test clips", flush=True)

    val = train.fit(cfg, part["train"], part["val"], landmarks, label_map, args.seed)
    epochs = train.select_epochs([val["curve"]])
    result = {"run_id": identity["id"], "seed": args.seed, "selected_epochs": epochs,
              "val_top1": float(val["curve"][epochs - 1]), "trained": val["trained"]}
    print(f"validation top-1 {100 * result['val_top1']:.2f}% at {epochs} epochs", flush=True)

    if args.confirm:
        mirror = cfg["builder"] in ("kp_tokens", "crop_tokens")
        fit = train.fit(cfg, part["train"], part["test"], landmarks, label_map, args.seed, epochs=epochs,
                        track=False, mirrored_eval=mirror)
        y = np.array([label_map[r["class_idx"]] for r in part["test"]])
        extra = {"logits_mirrored": fit["logits_mirrored"]} if mirror else {}
        np.savez(out / "test_preds.npz", run_id=identity["id"], logits=fit["logits"], y=y, **extra,
                 clip_ids=np.array([r["clip_id"] for r in part["test"]]),
                 signer_ids=np.array([r["signer_id"] for r in part["test"]]))
        correct = fit["logits"].argmax(1) == y
        signers = np.array([r["signer_id"] for r in part["test"]])
        result["test_top1"] = float(correct.mean())
        result["test_top1_per_signer"] = {int(s): float(correct[signers == s].mean()) for s in np.unique(signers)}
        if mirror:
            result["test_top1_mirrored"] = float((fit["logits_mirrored"].argmax(1) == y).mean())
        result["trained"] = bool(result["trained"] and fit["trained"])
        registry.log_outer_test({"name": identity["name"], "run_id": identity["id"], "dataset": "autsl-standard",
                                 "seed": args.seed, "test_signers": sorted(result["test_top1_per_signer"]),
                                 "top1": result["test_top1"], "trained": result["trained"]})
        print(f"test top-1 {100 * result['test_top1']:.2f}% | per signer "
              + "  ".join(f"{s}: {100 * a:.1f}" for s, a in result["test_top1_per_signer"].items()), flush=True)
    with open(out / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
