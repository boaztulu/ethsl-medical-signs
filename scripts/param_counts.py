"""Number of trainable parameters of every model of the paper, for 13 classes.

    python scripts/param_counts.py
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import models, train  # noqa: E402

CONFIGS = ["r1_kpt_pre_mh", "r1_kpt_scr_mh", "r1_spoter_mh", "r1_slgcn_mh", "r1_hybrid_mh", "r1_convbigru_mh", "r1_stackgru_mh",
           "conv_bigru_as_described", "conv_bigru_tuned", "gonfa_gru_tuned"]


def main():
    root = Path(__file__).resolve().parents[1]
    for name in CONFIGS:
        cfg = train.resolve(yaml.safe_load(open(root / "configs" / f"{name}.yaml", encoding="utf-8")))
        args = dict(cfg["model_args"])
        if cfg["model"] == "conv_bigru":
            args = {k: v for k, v in args.items() if k != "input_dim"}
            args["frames"] = cfg["builder_args"].get("t", 48)
        m = models.build(cfg["model"], 13, **args)
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"{name:26s} {cfg['model']:18s} {n:>10,d}")


if __name__ == "__main__":
    main()
