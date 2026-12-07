"""Register a run for outer-test evaluation.

    python scripts/register_run.py --config configs/x.yaml --note "why this run is being confirmed" [--dataset-tag ..] [--min-clips ..]

Do this once development on the inner folds is finished for the configuration, and before
its --stage confirm run, with the same --dataset-tag, --min-clips and --stage (confirm, or final for the probe signer). The registration
covers this recipe, this version of the code and these exact clips and classes; if any of
them changes the run has to be registered again. The note is kept with the registration.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_nested_loso import arguments, setup  # noqa: E402

from ethsl import registry  # noqa: E402

ap = arguments()
ap.add_argument("--note", required=True)
args = ap.parse_args()
identity = setup(args)[5]
registry.register(identity, args.note)
print(f"registered {identity['name']} [{identity['id']}] on {identity['dataset']}, {len(identity['classes'])} classes")
