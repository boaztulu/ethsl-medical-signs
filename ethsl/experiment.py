"""One fold of a signer-independent experiment, shared by every protocol.

A fold has development signers and test signers. Inside it, each development signer is the
validation signer once (inner loop); the epoch count is chosen from those inner curves; the
model is refit on all development signers and, in the confirm stage, the test signers are
scored once. Leave-one-signer-out on the Ethiopian data and the few-signer simulation on a
public benchmark are both sequences of such folds.
"""
import json
import time

import numpy as np

from . import data, datasets, folds, manifest, registry, train


def feature_folders(spec, cfg):
    """Feature folders a configuration reads: `source` is one name or a list of names."""
    source = train.resolve(cfg)["source"]
    return [spec.features / s for s in ([source] if isinstance(source, str) else source)]


def load_outliers(cfg, seed=0):
    """(rows, landmarks) of a random pool of signs from other datasets, for outlier exposure.

    cfg["outliers"] names the source datasets and the pool size. Clips come from the
    sources' train and validation splits; clip ids are prefixed with the source name.
    """
    spec_ = train.resolve(cfg)["outliers"]
    rng = np.random.default_rng(seed)
    candidates = []
    for name in spec_["datasets"]:
        source = datasets.BY_NAME[name]
        folders = feature_folders(source, cfg)
        for r in manifest.load(source.manifest):
            if r["usable"] and r["split_shipped"] in ("train", "val") and all((f / f"{r['clip_id']}.npz").exists() for f in folders):
                candidates.append((name, r))
    picks = [candidates[i] for i in rng.choice(len(candidates), size=min(spec_["pool"], len(candidates)), replace=False)]
    rows, landmarks = [], {}
    for name in spec_["datasets"]:
        mine = [r for n, r in picks if n == name]
        loaded = data.load_landmarks(mine, feature_folders(datasets.BY_NAME[name], cfg))
        for r in mine:
            row = {**r, "clip_id": f"{name}:{r['clip_id']}"}
            rows.append(row)
            landmarks[row["clip_id"]] = loaded[r["clip_id"]]
    return rows, landmarks


def prepare(spec, cfg, classes, signers):
    """Rows, label map and landmarks for the given classes and signers of a dataset."""
    rows = folds.select(manifest.load(spec.manifest), signers, classes)
    label_map = {c: i for i, c in enumerate(classes)}
    landmarks = data.load_landmarks(rows, feature_folders(spec, cfg))
    return rows, label_map, landmarks


def run_dir(base, identity, tag, seed):
    """runs/<name>/<tag>/<identity>/seed<k>: a change of recipe, code, clips or classes lands elsewhere."""
    out = base / identity["name"] / tag / identity["id"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "identity.json", "w", encoding="utf-8") as f:
        json.dump({**identity, "environment": train.environment()}, f, indent=2)
    return out


def run_fold(cfg, rows, landmarks, label_map, dev_signers, test_signers, seed, fold_dir, identity,
             confirm=False, probe_signers=(), log=print):
    """Inner loop, epoch selection and (if `confirm`) the refit and test of one fold."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    stale = fold_dir / "test_preds.npz"
    if stale.exists():
        stale.unlink()   # never leave predictions of an earlier attempt next to new results
    t0 = time.time()
    fits, val_rows = [], []
    for val in dev_signers:
        train_rows = folds.select(rows, [s for s in dev_signers if s != val])
        val_rows.append(folds.select(rows, [val]))
        fits.append(train.fit(cfg, train_rows, val_rows[-1], landmarks, label_map, seed, probe_signers=probe_signers))
    curves = np.stack([f["curve"] for f in fits])
    epochs = train.select_epochs(curves)
    # Out-of-fold predictions at the selected epoch: each development clip scored by a model
    # that never saw its signer. Fusion weights and calibration are fitted on these.
    flat = [r for part in val_rows for r in part]
    np.savez(fold_dir / "inner_preds.npz", run_id=identity["id"],
             logits=np.concatenate([f["epoch_logits"][epochs - 1] for f in fits]).astype(np.float32),
             y=np.array([label_map[r["class_idx"]] for r in flat]),
             clip_ids=np.array([r["clip_id"] for r in flat]), signer_ids=np.array([r["signer_id"] for r in flat]))
    result = {
        "run_id": identity["id"], "seed": seed, "dev_signers": list(dev_signers), "test_signers": list(test_signers),
        "selected_epochs": epochs, "inner_val_acc": float(curves[:, epochs - 1].mean()),
        "inner_val_acc_per_signer": dict(zip(map(str, dev_signers), curves[:, epochs - 1].tolist())),
        "inner_train_loss": float(np.mean([f["train_loss"][epochs - 1] for f in fits])),
        "trained": bool(all(f["trained"] for f in fits)),
    }
    np.save(fold_dir / "inner_curves.npy", curves)
    line = f"inner val {result['inner_val_acc']:.3f} at {epochs} epochs"

    if confirm:
        test_rows = folds.select(rows, test_signers)
        fit = train.fit(cfg, folds.select(rows, dev_signers), test_rows, landmarks, label_map, seed,
                        epochs=epochs, probe_signers=probe_signers, track=False,
                        mirrored_eval=train.resolve(cfg)["builder"] in ("kp_tokens", "crop_tokens"))
        y = np.array([label_map[r["class_idx"]] for r in test_rows])
        extra = {"logits_mirrored": fit["logits_mirrored"]} if "logits_mirrored" in fit else {}
        if extra:
            result["test_top1_mirrored"] = float((fit["logits_mirrored"].argmax(1) == y).mean())
        np.savez(fold_dir / "test_preds.npz", run_id=identity["id"], logits=fit["logits"], y=y, **extra,
                 clip_ids=np.array([r["clip_id"] for r in test_rows]),
                 signer_ids=np.array([r["signer_id"] for r in test_rows]))
        result["test_top1"] = float((fit["logits"].argmax(1) == y).mean())
        result["trained"] = bool(result["trained"] and fit["trained"])
        result["refit_train_loss"] = float(fit["train_loss"][-1])
        registry.log_outer_test({"name": identity["name"], "run_id": identity["id"], "dataset": identity["dataset"],
                                 "seed": seed, "test_signers": list(test_signers), "top1": result["test_top1"],
                                 "trained": result["trained"]})
        line += f" | test {result['test_top1']:.3f}"
    if not result["trained"]:
        line += " | DID NOT TRAIN (loss stayed near the uniform-guess level)"
    with open(fold_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    log(f"  {fold_dir.name}: {line}  ({time.time() - t0:.0f}s)")
    return result
