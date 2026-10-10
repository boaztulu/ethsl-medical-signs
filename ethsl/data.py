"""Clip features built from cached landmarks, and the dataset that serves them.

Two kinds of builder:
  * `conv_bigru` and `gonfa` reproduce the inputs of the two earlier baselines (raw
    MediaPipe coordinates in the layout each source describes);
  * `kp_tokens` is the project's own keypoint representation (see keypoints.py).
All of them take frames through sampling.frame_positions, which spreads a fixed number of
positions over the whole clip. The one exception is `pad_short=True`, kept for the
Conv2D + BiGRU baseline as described, whose zero padding is part of its design.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from . import keypoints
from .sampling import frame_positions, take

# 75 face-mesh points (lips, both eyes, nose tip and bridge) completing the Conv2D + BiGRU
# baseline's 150 landmarks = 33 pose + 21 + 21 hands + 75 face. Its source does not specify
# which 150 landmarks it used; this layout is an assumption made here.
_LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
_RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
FACE75 = keypoints.LIPS + _LEFT_EYE + _RIGHT_EYE + [1, 4, 6]


def conv_bigru_input(lm, rng=None, t=48, pad_short=True):
    """(t, 150, 3) array of raw MediaPipe x, y, z, as the Conv2D + BiGRU baseline expects.

    With `pad_short`, clips shorter than t are kept whole and padded with zero frames at
    the end, which is what the original's Masking layer implies; this shows the model how
    long those clips are.
    """
    x = np.concatenate([lm["pose"][:, :, :3], lm["lh"], lm["rh"], lm["face"][:, FACE75]], axis=1)
    n = len(x)
    if pad_short and n < t:
        return np.concatenate([x, np.zeros((t - n,) + x.shape[1:], x.dtype)]).astype(np.float32)
    return take(x, frame_positions(n, t, rng)).astype(np.float32)


def gonfa_input(lm, rng=None, t=30):
    """(t, 1662) array: pose 33x4, face 468x3, left hand, right hand, flattened per frame."""
    n = len(lm["pose"])
    x = np.concatenate([lm["pose"].reshape(n, -1), lm["face"].reshape(n, -1),
                        lm["lh"].reshape(n, -1), lm["rh"].reshape(n, -1)], axis=1)
    return take(x, frame_positions(n, t, rng)).astype(np.float32)


def builder(name, source):
    if name == "kp_tokens":
        return keypoints.kp_tokens(source)
    return {"conv_bigru": conv_bigru_input, "gonfa": gonfa_input, "crop_tokens": keypoints.crop_tokens}[name]


def load_landmarks(rows, folders):
    """Cached arrays of each clip, keyed by clip id. Fails loudly if any are missing.

    `folders` is one feature folder or several; with several, each clip's arrays from all of
    them are merged into one dict (their array names do not overlap).
    """
    folders = [folders] if not isinstance(folders, (list, tuple)) else list(folders)
    out = {r["clip_id"]: {} for r in rows}
    for folder in folders:
        missing = [r["clip_id"] for r in rows if not (folder / f"{r['clip_id']}.npz").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} clips have no features in {folder}, e.g. {missing[:5]}")
        for r in rows:
            with np.load(folder / f"{r['clip_id']}.npz") as z:
                out[r["clip_id"]].update({k: z[k] for k in z.files})
    return out


class WithOutliers(Dataset):
    """Training clips followed by `n` slots, each returning a random out-of-vocabulary clip
    labelled `unknown_label`. A different outlier clip is drawn every time a slot is read,
    so each epoch sees a new sample of the outlier pool."""

    def __init__(self, base, outlier_rows, outlier_landmarks, build, n, unknown_label, seed=0, **builder_args):
        self.base, self.rows, self.landmarks, self.build = base, outlier_rows, outlier_landmarks, build
        self.n, self.unknown_label, self.args = n, unknown_label, builder_args
        self.rng = np.random.default_rng(seed + 1)

    def __len__(self):
        return len(self.base) + self.n

    def __getitem__(self, i):
        if i < len(self.base):
            return self.base[i]
        r = self.rows[self.rng.integers(len(self.rows))]
        return torch.from_numpy(self.build(self.landmarks[r["clip_id"]], self.rng, **self.args)), self.unknown_label


class ClipDataset(Dataset):
    """Clips with their class index. `label_map` maps dataset class_idx to 0..C-1.

    Draws its random numbers from one generator, so it must be used with num_workers=0.
    """

    def __init__(self, rows, landmarks, build, label_map, train, seed=0, **builder_args):
        self.rows, self.landmarks, self.build = rows, landmarks, build
        self.label_map, self.train, self.args = label_map, train, builder_args
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.build(self.landmarks[r["clip_id"]], self.rng if self.train else None, **self.args)
        return torch.from_numpy(x), self.label_map[r["class_idx"]]
