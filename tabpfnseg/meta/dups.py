"""Near-duplicate images between training images and validation queries of different datasets (CPU only).

    python -m tabpfnseg.meta.dups --out results_meta/dups.json

Candidates: dHash (8x8) distance <= --hamming, confirmed by the correlation of 64x64 grey thumbnails >= --corr
(same test as scripts/check_leakage.py, but every pair is compared). Rows = training images (the cached ones),
columns = validation queries. Needed before datasets are split into folds: duplicates must stay in one fold.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from ..data.datasets import AQUABENCH_CONFIGS, build_dataset
from ..data.episodes import dhash
from .cache import collect


def describe(path: str):
    img = np.asarray(Image.open(path).convert("RGB"))
    t = np.asarray(Image.fromarray(img).convert("L").resize((64, 64), Image.BILINEAR), np.float32).ravel()
    t -= t.mean()
    return dhash(img), t / (np.linalg.norm(t) + 1e-6)


def matches(a, b, hamming: int, corr: float) -> np.ndarray:
    """(i, j) of the confirmed pairs; a, b = (hashes uint64, thumbnails)."""
    out = []
    for s in range(0, len(a[0]), 256):
        x = np.bitwise_count(a[0][s:s + 256, None] ^ b[0][None])
        i, j = np.nonzero(x <= hamming)
        ok = (a[1][s + i] * b[1][j]).sum(1) >= corr
        out.append(np.stack([s + i[ok], j[ok]], 1))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("TABPFNSEG_DATA", "datasets"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hamming", type=int, default=6)
    ap.add_argument("--corr", type=float, default=0.95)
    ap.add_argument("--per_class", type=int, default=60, help="as in the training caches")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args(argv)
    sets = [f"aqb_{c}" for c in AQUABENCH_CONFIGS]
    tr, va = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        def load(paths):
            paths = sorted(set(paths))
            r = list(pool.map(describe, [os.path.join(a.root, p) for p in paths], chunksize=16))
            return np.array([h for h, _ in r], np.uint64), np.stack([t for _, t in r]), paths

        for s in sets:
            ds = build_dataset(s, a.root, "val")
            tr[s] = load([i for _, i, _ in collect(ds, a.per_class, 0, "support")])
            va[s] = load([i for _, i, _ in collect(ds, 0, 0)])
            print(f"{s}: {len(tr[s][0])} training images, {len(va[s][0])} validation queries", flush=True)
        ds = build_dataset("fss1000", a.root, "trn")
        tr["fss1000"] = load([i for _, i, _ in collect(ds, 0, 0)])
    res = {}
    print("| training \\ queries hit | " + " | ".join(s[4:] for s in sets) + " |\n| --- |" + " --- |" * len(sets))
    for t in tr:
        row = []
        for v in sets:
            m = matches(tr[t], va[v], a.hamming, a.corr)
            hit = len(set(m[:, 1].tolist()))
            res[f"{t}->{v}"] = {"queries_hit": hit, "queries": len(va[v][0]),
                                "examples": [[tr[t][2][i], va[v][2][j]] for i, j in m[:20]]}
            row.append(str(hit))
        print(f"| {t} | " + " | ".join(row) + " |", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
