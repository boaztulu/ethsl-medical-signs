"""Random-split evaluation: 80/10/10 of the clips of each class, signers mixed.

    python scripts/run_random_split.py --config configs/conv_bigru_as_described.yaml --seed 0

A random split does not estimate accuracy on a new signer, because the same people, and
repeated takes of the same sign by the same person, are on both sides of it. It is run
only to measure how much such a split inflates accuracy relative to leave-one-signer-out,
on the same clips (signers 0-4; the probe signer stays out, as everywhere else).
Results go to runs/<config name>/<dataset tag>_randomsplit/<run id>/seed<k>/result.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_nested_loso import arguments, setup  # noqa: E402

from ethsl import experiment, paths, train  # noqa: E402


def main():
    ap = arguments()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spec, cfg, rows, label_map, landmarks, identity, _ = setup(args)

    rng = np.random.default_rng(args.seed)
    split = {"train": [], "val": [], "test": []}
    for c in label_map:
        clips = [r for r in rows if r["class_idx"] == c]
        order = rng.permutation(len(clips))
        k = max(1, int(0.1 * len(clips)))
        split["test"] += [clips[i] for i in order[:k]]
        split["val"] += [clips[i] for i in order[k:2 * k]]
        split["train"] += [clips[i] for i in order[2 * k:]]

    kw = dict(probe_signers=spec.probe_signers, signer_disjoint=False)
    # With an lr_grid the learning rate is chosen on the validation clips together with the epoch count.
    grid = list(cfg["lr_grid"]) if cfg["lr_grid"] else [cfg["lr"]]
    inners = [train.fit({**cfg, "lr": lr}, split["train"], split["val"], landmarks, label_map, args.seed, **kw) for lr in grid]
    pick, epochs = train.select_lr_and_epochs([[i["curve"]] for i in inners])
    inner, lr = inners[pick], grid[pick]
    final = train.fit({**cfg, "lr": lr}, split["train"], split["test"], landmarks, label_map, args.seed, epochs=epochs, **kw)
    y = np.array([label_map[r["class_idx"]] for r in split["test"]])
    result = {"run_id": identity["id"], "n_train": len(split["train"]), "n_val": len(split["val"]), "n_test": len(split["test"]),
              "selected_epochs": epochs, "selected_lr": lr, "val_acc": float(inner["curve"][epochs - 1]),
              "test_top1": float((final["logits"].argmax(1) == y).mean()), "trained": bool(inner["trained"] and final["trained"])}
    out = experiment.run_dir(paths.RUNS, identity, f"{args.dataset_tag}_randomsplit", args.seed)
    with open(out / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"{cfg['name']} seed {args.seed} random split: {result}", flush=True)


if __name__ == "__main__":
    main()
