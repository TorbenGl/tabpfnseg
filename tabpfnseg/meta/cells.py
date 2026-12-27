"""Positions of the cached patches, recovered without the backbone (the cache keeps only features and labels).

    python -m tabpfnseg.meta.cells cache/fss_trn cache/aqb_suim ...

cache.py drew the patches of every image with one seeded generator, so the same draws are repeated here from the image
sizes. Check: the foreground fractions of the recovered patches must equal frac.npy, for every image.
Writes <cache>/cells.npy: images x patches x 2, float32, the patch centre (y, x) in patches, i.e. 16 px at a long edge of 1,024.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from ..data.datasets import build_dataset
from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec
from .cache import collect


class _NoBackbone:
    patch_size, dim, device = 16, 1024, "cpu"


def recover(path: str, ds=None, bb=None) -> np.ndarray:
    meta = json.load(open(os.path.join(path, "meta.json")))
    a = meta["args"]
    ds = ds or build_dataset(a["dataset"], os.environ.get("TABPFNSEG_DATA", a["root"]), a["split"])
    pairs = collect(ds, a["per_class"], a["seed"], a["pool"])
    images = sorted({p[1] for p in pairs})
    index = {im: i for i, im in enumerate(images)}
    assert [[p[0], index[p[1]]] for p in pairs] == meta["pairs"], f"{path}: the dataset lists other images than the cache"
    fb = FeatureBuilder(bb or _NoBackbone(), FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"), a["img_size"], native=True)
    frac = np.load(os.path.join(path, "frac.npy"), mmap_mode="r")
    by_image: dict[str, list[int]] = {}
    for j, p in enumerate(pairs):
        by_image.setdefault(p[1], []).append(j)
    rng = np.random.default_rng(a["seed"])
    out = np.zeros((len(images), a["patches"], 2), np.float32)
    for i, im in enumerate(images):
        for n, j in enumerate(by_image[im]):
            img, mask = ds.load(im, pairs[j][2])
            if n == 0:
                h, w = fb.grid_hw(*img.shape[:2])
                cells = rng.choice(h * w, a["patches"], replace=h * w < a["patches"])
                out[i] = np.stack([cells // w, cells % w], 1) + 0.5
            got = fb.mask_fraction(mask).numpy().reshape(-1)[cells].astype(np.float16)
            assert np.abs(got - frac[j]).max() < 2e-3, f"{path}: image {i} does not match its cached labels"
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        f = os.path.join(path, "cells.npy")
        if not os.path.exists(f):
            c = recover(path)
            np.save(f + ".tmp.npy", c)
            os.replace(f + ".tmp.npy", f)
        print("DONE", f, flush=True)
