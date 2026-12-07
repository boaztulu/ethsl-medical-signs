"""Register several configurations for outer-test (or final-stage) evaluation at once.

    python scripts/register_many.py --dataset-tag r1 --stage confirm --note "why" configs/a.yaml configs/b.yaml ...

The same as running scripts/register_run.py once per configuration with these arguments, in
one process. Prints the run identity of each, so that the registration can be checked
against REVISION_PLAN.md before any job is submitted.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_nested_loso import setup  # noqa: E402

from ethsl import registry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--dataset-tag", required=True)
    ap.add_argument("--min-clips", type=int, default=4)
    ap.add_argument("--stage", choices=["confirm", "final"], default="confirm")
    ap.add_argument("--note", required=True)
    args = ap.parse_args()
    for config in args.configs:
        one = argparse.Namespace(config=config, dataset_tag=args.dataset_tag, min_clips=args.min_clips, stage=args.stage)
        identity = setup(one)[5]
        registry.register(identity, args.note)
        print(f"registered {identity['name']} [{identity['id']}] on {identity['dataset']}, code {identity['code']}, "
              f"{len(identity['classes'])} classes", flush=True)


if __name__ == "__main__":
    main()
