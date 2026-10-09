"""Choosing which frames of a clip a model sees.

Clip length predicts the gloss well above chance in this dataset, so the sampling must not
let a model read it. Every clip is reduced to the same number of positions spread over its
whole length with ONE random phase per clip. For clips at least as long as the target this
gives distinct, strictly increasing frames (no repeated frame whose count would reveal the
length). Shorter clips are stretched by linear interpolation instead of repeating frames.
"""
import numpy as np


def frame_positions(n, t, rng=None):
    """Positions of `t` samples in a clip of `n` frames.

    Returns integer frame indices when n >= t, otherwise fractional frame coordinates to
    interpolate at. `rng` draws the phase for training; without it the phase is central.
    """
    u = rng.random() if rng is not None else 0.5
    pos = (np.arange(t) + u) * n / t
    if n >= t:
        return np.minimum(pos.astype(np.int64), n - 1)
    return np.clip(pos - 0.5, 0, n - 1)


def take(a, pos, valid=None):
    """Values of per-frame array `a` at `pos` (as returned by frame_positions).

    Fractional positions are linearly interpolated. `valid` (frames,) marks frames in which
    the content of `a` was actually detected: an interpolated value never mixes a detected
    frame with an undetected one, it falls back to whichever neighbour was detected.
    Boolean arrays take the nearest frame.
    """
    if np.issubdtype(pos.dtype, np.integer):
        return a[pos]
    if a.dtype == bool:
        return a[np.rint(pos).astype(np.int64)]
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, len(a) - 1)
    w = (pos - lo).astype(np.float32).reshape((-1,) + (1,) * (a.ndim - 1))
    out = (1 - w) * a[lo] + w * a[hi]
    if valid is not None:
        vlo, vhi = valid[lo], valid[hi]
        shape = (-1,) + (1,) * (a.ndim - 1)
        out = np.where((vlo & ~vhi).reshape(shape), a[lo], out)
        out = np.where((~vlo & vhi).reshape(shape), a[hi], out)
    return out.astype(a.dtype)
