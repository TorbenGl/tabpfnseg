"""Changed copies of the example images, so that the network always gets the same number of example views ("slots").

With n slots and k examples, slot s holds example s % k. The first k slots are the examples as they are, the rest are copies:
mirrored, zoomed in on the object, zoomed and mirrored, then random zooms (every second one mirrored).
"""
from __future__ import annotations

import numpy as np


def mirror(img: np.ndarray, m: np.ndarray):
    return img[:, ::-1].copy(), m[:, ::-1].copy()


def zoom(img: np.ndarray, m: np.ndarray, side: float = 0.7, at=None):
    """A window of `side` of the height and width, centred on `at` (default: the object) as far as the image allows."""
    if at is None:
        at = np.argwhere(m).mean(0) if m.any() else np.array(m.shape) / 2
    cut = []
    for n, c in zip(m.shape, at):
        k = max(1, round(side * n))
        s = int(np.clip(round(c - k / 2), 0, n - k))
        cut.append(slice(s, s + k))
    return img[tuple(cut)].copy(), m[tuple(cut)].copy()


def copy(img: np.ndarray, m: np.ndarray, c: int, rng: np.random.Generator):
    """Copy number c >= 1 of one example. Random zooms are centred on a random pixel of the object, so it stays visible."""
    if c == 1:
        return mirror(img, m)
    if c in (2, 3):
        out = zoom(img, m)
    else:
        fg = np.argwhere(m)
        out = zoom(img, m, rng.uniform(0.5, 0.9), fg[rng.integers(len(fg))] if len(fg) else None)
    return mirror(*out) if c % 2 else out


def slots(n: int, k: int):
    """[(example, copy number)] for n slots and k examples; copy number 0 = the example as it is."""
    assert n >= k, f"{k} examples do not fit into {n} slots"
    return [(s % k, s // k) for s in range(n)]
