"""Save the trained models of a finished run, so that they can be loaded later (for example by the web app).

    python scripts/export_serving.py --config configs/kp_transformer_rtmw.yaml [--seed 0] [--outer 0 1] [--force]

The pipeline stores predictions, not weights. For each outer fold of a finished, registered
leave-one-signer-out run this script trains the fold's model again: same recipe, same seed,
same four training signers, and the epoch count that run chose on its inner folds. It then
compares the new model with the run's stored predictions for the held-out signer and writes

    serving/<config name>/<dataset tag>/seed<k>/fold<t>.pt     weights of the model that never saw signer t
    serving/<config name>/<dataset tag>/seed<k>/fold<t>.json   what it is, and how closely it repeats the stored run

Nothing is selected here, and a configuration without a registered run that has stored test
predictions cannot be exported. Because the held-out signer is scored again, every export is
appended to the outer-test log, marked as a repeat of the run it copies. A fold that has
already been exported is left alone unless --force is given, so that a second training can
never silently take the place of the first.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_nested_loso import arguments, setup  # noqa: E402

from ethsl import folds, paths, registry, train  # noqa: E402

SERVING = paths.ROOT / "serving"


def reference_run(name, dataset, tag, seed):
    """Folder of the newest registered run of this configuration and dataset that has results for the seed."""
    ids = [i for i, entry in registry.registered().items() if entry["name"] == name and entry.get("dataset") == dataset]
    found = [p for p in (paths.RUNS / name / tag / i / f"seed{seed}" for i in ids) if any(p.glob("outer*/test_preds.npz"))]
    if not found:
        sys.exit(f"{name}: no registered run on {dataset} has stored test predictions for seed {seed}")
    return max(found, key=lambda p: (p / "identity.json").stat().st_mtime)


def main():
    ap = arguments()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer", type=int, nargs="*", help="restrict to these held-out signers")
    ap.add_argument("--force", action="store_true", help="train again and replace folds that were already exported")
    args = ap.parse_args()
    spec, cfg, rows, label_map, landmarks, identity, _ = setup(args)
    ref = reference_run(cfg["name"], identity["dataset"], args.dataset_tag, args.seed)
    ref_identity = json.loads((ref / "identity.json").read_text())
    if ref_identity["classes"] != identity["classes"] or ref_identity["clips"] != identity["clips"]:
        sys.exit(f"{cfg['name']}: the stored run {ref_identity['id']} used other clips or classes than are selected now")
    out = SERVING / cfg["name"] / args.dataset_tag / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{cfg['name']} seed {args.seed}: repeating run {ref_identity['id']} (code {ref_identity['code']}) with code {identity['code']}", flush=True)
    for fold in folds.nested_loso(spec.main_signers):
        t = fold["test"]
        stored_dir = ref / f"outer{t}"
        if (args.outer and t not in args.outer) or not (stored_dir / "test_preds.npz").exists():
            continue
        done = out / f"fold{t}.json"
        if done.exists() and not args.force:
            kept = json.loads(done.read_text())
            print(f"  fold {t}: already exported on {kept['exported']} (test {kept['test_top1']:.3f}); kept, --force trains it again", flush=True)
            continue
        stored_result = json.loads((stored_dir / "result.json").read_text())
        stored = np.load(stored_dir / "test_preds.npz")
        test_rows = folds.select(rows, [t])
        fit = train.fit(cfg, folds.select(rows, fold["dev"]), test_rows, landmarks, label_map, args.seed,
                        epochs=stored_result["selected_epochs"], probe_signers=spec.probe_signers, track=False, return_model=True)
        order = {c: i for i, c in enumerate(stored["clip_ids"].tolist())}
        pick = np.array([order[r["clip_id"]] for r in test_rows])       # stored predictions in today's row order
        y = np.array([label_map[r["class_idx"]] for r in test_rows])
        if not np.array_equal(stored["y"][pick], y):
            sys.exit(f"fold {t}: the stored run labelled its test clips differently")
        gap = float(np.abs(fit["logits"] - stored["logits"][pick]).max())
        same = float((fit["logits"].argmax(1) == stored["logits"][pick].argmax(1)).mean())
        top1 = float((fit["logits"].argmax(1) == y).mean())
        torch.save(fit["model"].state_dict(), out / f"fold{t}.pt")
        meta = {"name": cfg["name"], "dataset": identity["dataset"], "seed": args.seed, "held_out_signer": t,
                "training_signers": fold["dev"], "epochs": stored_result["selected_epochs"], "classes": identity["classes"],
                "config": cfg, "code": identity["code"], "repeats_run": ref_identity["id"], "repeats_code": ref_identity["code"],
                "largest_logit_difference": gap, "same_prediction_share": same, "test_top1": top1,
                "stored_test_top1": stored_result["test_top1"], "trained": bool(fit["trained"]),
                "exported": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (out / f"fold{t}.json").write_text(json.dumps(meta, indent=2))
        registry.log_outer_test({"name": cfg["name"], "run_id": identity["id"], "dataset": identity["dataset"], "seed": args.seed,
                                 "test_signers": [t], "top1": top1, "trained": bool(fit["trained"]),
                                 "purpose": f"export of serving weights; repeats registered run {ref_identity['id']}",
                                 "largest_logit_difference": gap})
        print(f"  fold {t}: {stored_result['selected_epochs']} epochs, test {top1:.3f} (stored run {stored_result['test_top1']:.3f}), "
              f"largest logit difference {gap:.4f}, same prediction on {100 * same:.1f}% of clips", flush=True)


if __name__ == "__main__":
    main()
