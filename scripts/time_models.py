"""Classification time of one clip for every network of the comparison, on processor threads.

    python scripts/time_models.py [--threads 4]

Builds each network for 13 classes (weights do not change the time), runs it in evaluation
mode on one clip of 32 frames x 233 values, and prints the median of 36 calls after 5 warm-up
calls. The time of pose estimation is measured separately (see the article).
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ethsl import models, train  # noqa: E402

CONFIGS = ["r1_kpt_pre_mh", "r1_spoter_mh", "r1_slgcn_mh", "r1_hybrid_mh", "r1_convbigru_mh", "r1_stackgru_mh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    root = Path(__file__).resolve().parents[1]
    x = torch.randn(1, 32, 233)
    for name in CONFIGS:
        cfg = train.resolve(yaml.safe_load(open(root / "configs" / f"{name}.yaml", encoding="utf-8")))
        m = models.build(cfg["model"], 13, **cfg["model_args"]).eval()
        with torch.no_grad():
            for _ in range(5):
                m(x)
            times = []
            for _ in range(36):
                t0 = time.perf_counter()
                m(x)
                times.append(time.perf_counter() - t0)
        print(f"{name:20s} {1000 * statistics.median(times):7.1f} ms per clip ({args.threads} threads)", flush=True)


if __name__ == "__main__":
    main()
