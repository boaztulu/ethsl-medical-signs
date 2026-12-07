"""Training and evaluation of one model on one split."""
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from . import data, folds, keypoints, models, paths
from .data import ClipDataset

DEFAULTS = {
    "model_args": {}, "builder_args": {}, "source": "mediapipe_holistic",
    "optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.05, "batch_size": 32,
    "max_epochs": 100, "warmup_epochs": 5, "schedule": "cosine", "label_smoothing": 0.1,
    "jitter": True, "grad_clip": 1.0,
    # Pretrained start: a file written by scripts/pretrain_pose.py. Its name carries a hash of
    # its contents, so a configuration that names it is tied to those exact weights.
    "init_from": None, "encoder_lr_scale": 1.0,
    # Outlier exposure: {"datasets": [...], "pool": N, "ratio": r}. The model gets one more
    # output, "not in the vocabulary", trained on signs from other datasets (see fit).
    "outliers": None,
    # Learning rates tried in the inner folds (experiment.run_fold): the rate and the epoch count
    # with the best smoothed mean inner-validation curve are refit. None: `lr` only.
    "lr_grid": None,
}


def resolve(cfg):
    for k in ("name", "model", "builder"):
        if k not in cfg:
            raise KeyError(f"config is missing '{k}'")
    if cfg.get("optimizer") == "adam" and "weight_decay" not in cfg:
        # The default decay is meant for AdamW; as Adam's coupled L2 it would wreck training.
        raise KeyError("a config with optimizer 'adam' must set weight_decay explicitly")
    out = {**DEFAULTS, **cfg}
    if out["builder"] == "kp_tokens":
        out["model_args"] = {"input_dim": keypoints.TOKEN_DIM[out["source"]], **out["model_args"]}
    if out["builder"] == "crop_tokens":
        out["model_args"] = {"input_dim": keypoints.CROP_TOKEN_DIM, **out["model_args"]}
    return out


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def code_hash():
    """Hash of the package source: results from different code must not be mixed."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def run_identity(cfg, dataset, clip_ids, classes):
    """Everything that defines a result: the recipe, the code, and the exact clips and classes.

    Results are stored under this identity and a configuration is registered for
    outer-test evaluation under it, so changing any part produces a different run.
    """
    cfg = resolve(cfg)
    parts = {
        "config": {k: v for k, v in cfg.items() if k != "name"},
        "code": code_hash(),
        "dataset": dataset,
        "clips": _digest(sorted(map(str, clip_ids))),
        "classes": list(map(int, classes)),
    }
    return {"name": cfg["name"], "id": _digest(parts), **parts}


def environment():
    return {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "device": "cuda" if torch.cuda.is_available() else "cpu", "threads": torch.get_num_threads()}


def _loader(rows, landmarks, cfg, label_map, train, seed, **extra_builder_args):
    ds = ClipDataset(rows, landmarks, data.builder(cfg["builder"], cfg["source"]), label_map,
                     train=train and cfg["jitter"], seed=seed, **{**cfg["builder_args"], **extra_builder_args})
    # A trailing batch of one or two clips would otherwise be the last update before scoring.
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=train, drop_last=train,
                      generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device)).float().cpu() for x, _ in loader]).numpy()


def predict_rows(model, cfg, rows, landmarks, seed=0, device=None, **builder_args):
    """Logits of a trained model on clips whose labels play no part (for example clips of
    classes the model was not trained on)."""
    cfg = resolve(cfg)
    device = device or next(model.parameters()).device
    no_labels = {r["class_idx"]: 0 for r in rows}
    return predict(model, _loader(rows, landmarks, cfg, no_labels, False, seed, **builder_args), device)


def fit(cfg, train_rows, eval_rows, landmarks, label_map, seed, epochs=None, device=None,
        probe_signers=(), signer_disjoint=True, track=True, return_model=False, mirrored_eval=False,
        outliers=None, extra_rows=None):
    """Train on `train_rows`; score `eval_rows` after every epoch (only at the end if not `track`).

    Returns a dict with
      curve       accuracy on eval_rows after each epoch (just the final value if not `track`)
      epoch_logits  logits on eval_rows after each scored epoch, as float16 (epochs, clips, classes)
      logits      logits on eval_rows after the last epoch
      train_loss  mean training loss of each epoch
      trained     False if the model never left the uniform prediction (training loss still
                  near ln(classes), or identical logits for every clip). Such a run is an
                  optimisation failure and must not be reported as a generalisation result.
    `epochs` stops training early: the refit on all development signers runs for the epoch
    count chosen on the inner folds. The learning-rate schedule is always laid out over
    cfg["max_epochs"], so a refit follows the same schedule the inner runs followed up to
    that epoch.
    `signer_disjoint=False` is only for the random-split comparison (signers mixed).
    `mirrored_eval` adds "logits_mirrored": the final model scored on left-right mirrored
    eval clips (only for builders that can mirror, i.e. kp_tokens).
    `outliers` = (rows, landmarks) of signs outside the vocabulary (see experiment.load_outliers).
    The model then has one extra output trained to fire on them. "logits" stays restricted to
    the vocabulary, so accuracy is computed as usual, and "unknown_logit" holds the extra
    output for each eval clip; "epoch_logits" keeps all outputs.
    `extra_rows` are further clips scored by the final model only, whose classes need not be
    in `label_map` (clips of signs outside the vocabulary, for the open-set test); their
    logits are returned as "extra_logits". They must not share a signer with the training rows.
    A model that sets `aux_loss` in its forward pass during training (an auxiliary objective,
    already weighted) has it added to the classification loss.
    """
    cfg = resolve(cfg)
    if signer_disjoint:
        folds.check_disjoint(train_rows, eval_rows, probe_signers)
    else:
        folds.check_clips_disjoint(train_rows, eval_rows, probe_signers)
    if extra_rows:
        folds.check_disjoint(train_rows, extra_rows, probe_signers)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or cfg["max_epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if device == "cuda":
        # Repeatable GPU runs need deterministic kernels (and CUBLAS_WORKSPACE_CONFIG set by the job script).
        # The fused attention kernels have no deterministic backward pass, so attention uses the plain one.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)

    num_classes = len(set(label_map.values()))
    model = models.build(cfg["model"], num_classes + (outliers is not None), **cfg["model_args"])
    if cfg["init_from"]:
        models.load_pretrained(model, paths.ROOT / cfg["init_from"])
    model.to(device)
    if hasattr(model, "decay_parameters"):
        decay = model.decay_parameters()
    else:
        decay = [p for p in model.parameters() if p.ndim > 1]
    decay_ids = {id(p) for p in decay}
    # Four groups: (decayed or not) x (pretrained encoder or freshly initialised head).
    groups = []
    for is_head in (False, True):
        lr = cfg["lr"] * (1.0 if is_head or not cfg["init_from"] else cfg["encoder_lr_scale"])
        named = [(n, p) for n, p in model.named_parameters() if n.startswith("head.") == is_head]
        groups.append({"params": [p for _, p in named if id(p) in decay_ids], "weight_decay": cfg["weight_decay"], "lr": lr})
        groups.append({"params": [p for _, p in named if id(p) not in decay_ids], "weight_decay": 0.0, "lr": lr})
    groups = [g for g in groups if g["params"]]
    opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[cfg["optimizer"]](groups, lr=cfg["lr"])
    train_loader = _loader(train_rows, landmarks, cfg, label_map, True, seed)
    if outliers is not None:
        mixed = data.WithOutliers(train_loader.dataset, outliers[0], outliers[1], data.builder(cfg["builder"], cfg["source"]),
                                  n=int(round(cfg["outliers"]["ratio"] * len(train_rows))), unknown_label=num_classes,
                                  seed=seed, **cfg["builder_args"])
        train_loader = DataLoader(mixed, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                                  generator=torch.Generator().manual_seed(seed))
    eval_loader = _loader(eval_rows, landmarks, cfg, label_map, False, seed)
    steps = max(1, cfg["max_epochs"] * len(train_loader))
    warm = cfg["warmup_epochs"] * len(train_loader)

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        if cfg["schedule"] == "constant":
            return 1.0
        return 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    y_eval = np.array([label_map[r["class_idx"]] for r in eval_rows])

    curve, losses, logits, epoch_logits = [], [], None, []
    for _ in range(epochs):
        model.train()
        total, batches = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            if getattr(model, "aux_loss", None) is not None:
                loss = loss + model.aux_loss
            loss.backward()
            if cfg["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            total, batches = total + loss.item(), batches + 1
        losses.append(total / max(1, batches))
        if track or len(losses) == epochs:
            full = predict(model, eval_loader, device)
            logits = full[:, :num_classes]
            curve.append(float((logits.argmax(1) == y_eval).mean()))
            epoch_logits.append(full.astype(np.float16))
    trained = bool(losses[-1] < 0.9 * math.log(num_classes) and logits.std(axis=0).max() > 1e-6)
    out = {"curve": np.array(curve), "logits": logits, "train_loss": np.array(losses), "trained": trained,
           "epoch_logits": epoch_logits}
    if outliers is not None:
        out["unknown_logit"] = full[:, num_classes]
    if mirrored_eval:
        out["logits_mirrored"] = predict(model, _loader(eval_rows, landmarks, cfg, label_map, False, seed, mirror=True),
                                         device)[:, :num_classes]
    if extra_rows:
        no_labels = {r["class_idx"]: 0 for r in extra_rows}
        out["extra_logits"] = predict(model, _loader(extra_rows, landmarks, cfg, no_labels, False, seed), device)[:, :num_classes]
        if mirrored_eval:
            out["extra_logits_mirrored"] = predict(model, _loader(extra_rows, landmarks, cfg, no_labels, False, seed, mirror=True),
                                                   device)[:, :num_classes]
    if return_model:
        out["model"] = model
    return out


def smoothed_curve(curves, smooth=5):
    """Mean inner-validation curve, as a moving average of `smooth` epochs (so one lucky epoch
    on one validation signer does not decide)."""
    mean = np.mean(np.stack(curves), axis=0)
    if len(mean) >= smooth:
        pad = smooth // 2
        padded = np.concatenate([np.full(pad, mean[0]), mean, np.full(pad, mean[-1])])
        mean = np.convolve(padded, np.ones(smooth) / smooth, mode="valid")
    return mean


def select_epochs(curves, smooth=5):
    """Epoch count that maximises the smoothed mean inner-validation curve."""
    return int(np.argmax(smoothed_curve(curves, smooth))) + 1


def select_lr_and_epochs(curves_by_lr, smooth=5):
    """(index into the grid, epoch count) with the highest smoothed mean inner-validation
    accuracy over all learning rates of the grid; ties go to the earlier entry of the grid."""
    best = None
    for i, curves in enumerate(curves_by_lr):
        s = smoothed_curve(curves, smooth)
        e = int(np.argmax(s))
        if best is None or s[e] > best[2]:
            best = (i, e + 1, s[e])
    return best[0], best[1]
