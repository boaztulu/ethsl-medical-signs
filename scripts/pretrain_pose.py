"""Pretrain a keypoint encoder on another sign language (WLASL) for later fine-tuning.

    python scripts/pretrain_pose.py --config configs/pretrain_wlasl_kp_s.yaml --seed 0 [--datasets wlasl aslcitizen]

Trains the configuration's model to classify the glosses of the pretraining sources on their
train and validation clips, reports accuracy on WLASL's test clips as a sanity check of the encoder, and saves
the encoder (every weight except the classification head) to
external/pretrained/<config name>-<hash of the weights>.pt, with a .json next to it saying
how it was made. A fine-tuning configuration then names that file in `init_from`.
WLASL's own split is not signer-independent; that does not matter for pretraining, and no
WLASL number from this script is a benchmark result.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import data, datasets, experiment, manifest, paths, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", default=["wlasl"], help="pretraining sources; glosses of different sources are separate classes")
    ap.add_argument("--min-clips", type=int, default=6, help="glosses with fewer usable training clips are left out")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = train.resolve(yaml.safe_load(f))
    train_rows, test_rows, landmarks, label_map, sizes = [], [], {}, {}, {}
    for name in args.datasets:
        spec = datasets.BY_NAME[name]
        folders = experiment.feature_folders(spec, cfg)
        rows = [r for r in manifest.load(spec.manifest) if r["usable"]]
        have = [r for r in rows if all((folder / f"{r['clip_id']}.npz").exists() for folder in folders)]
        if len(have) < len(rows):
            print(f"{name}: {len(rows) - len(have)} of {len(rows)} usable clips have no features and are left out", flush=True)
        fit_rows = [r for r in have if r["split_shipped"] in ("train", "val")]
        count = {}
        for r in fit_rows:
            count[r["class_idx"]] = count.get(r["class_idx"], 0) + 1
        keep = {c for c, n in count.items() if n >= args.min_clips}
        # Only WLASL's test clips are scored (a sanity check of the encoder); other sources'
        # test signers are not loaded at all.
        used = [r for r in fit_rows if r["class_idx"] in keep] + \
               ([r for r in have if r["split_shipped"] == "test" and r["class_idx"] in keep] if name == "wlasl" else [])
        loaded = data.load_landmarks(used, folders)
        for r in used:   # one joint label space and clip namespace over all sources
            joint = label_map.setdefault((name, r["class_idx"]), len(label_map))
            row = {**r, "clip_id": f"{name}:{r['clip_id']}", "class_idx": joint}
            landmarks[row["clip_id"]] = loaded[r["clip_id"]]
            (test_rows if r["split_shipped"] == "test" else train_rows).append(row)
        sizes[name] = {"classes": len(keep), "training_clips": sum(r["split_shipped"] != "test" for r in used)}
    label_map = {joint: joint for joint in label_map.values()}
    print(f"{cfg['name']}: {sizes}, {len(test_rows)} WLASL test clips", flush=True)

    fit = train.fit(cfg, train_rows, test_rows, landmarks, label_map, args.seed, signer_disjoint=False, return_model=True)
    encoder = {k: v.cpu() for k, v in fit["model"].state_dict().items() if not k.startswith("head.")}
    buf = io.BytesIO()
    torch.save(encoder, buf)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()[:10]
    out = paths.ROOT / "external" / "pretrained"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{cfg['name']}-{digest}.pt"
    target.write_bytes(buf.getvalue())
    info = {"file": str(target.relative_to(paths.ROOT)), "config": cfg, "code": train.code_hash(), "seed": args.seed,
            "pretraining_data": {n: "train and validation clips" for n in args.datasets}, "sources": sizes,
            "classes": len(label_map), "training_clips": len(train_rows),
            "wlasl_test_top1": float(fit["curve"][-1]), "wlasl_test_top1_best_epoch": float(fit["curve"].max()),
            "final_train_loss": float(fit["train_loss"][-1]), "trained": fit["trained"]}
    target.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"WLASL test top-1 {100 * info['wlasl_test_top1']:.1f}% (best epoch {100 * info['wlasl_test_top1_best_epoch']:.1f}%), "
          f"final training loss {info['final_train_loss']:.3f}", flush=True)
    print(f"saved {info['file']}  ->  init_from: {info['file']}", flush=True)


if __name__ == "__main__":
    main()
