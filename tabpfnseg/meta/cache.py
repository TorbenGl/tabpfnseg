"""Feature cache for training: a random subset of patch features per image, once, shared by all arms.

    python -m tabpfnseg.meta.cache --dataset fss1000 --split trn --out cache/fss_trn

<out>/feat.npy   images x patches x 1024, float16 (2,048 patches: 4.2 MB per image)
<out>/frac.npy   pairs x patches, float16: foreground fraction of the class in each cached patch
<out>/cells.npy  images x patches x 2: patch centres (y, x) in patches
<out>/feat_L.npy the same patches after block L (--add_layers, for the attentive probe)
<out>/view_feat.npy, view_frac.npy  changed copies of every pair (--add_views): pairs x copies x patches (x 1024)
<out>/meta.json  pairs = [class, image index], source, settings
Features: the frozen recipe (DINOv3 ViT-L last block, long edge 1,024 px, native aspect, L2-normalised).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np
import torch

from ..data.datasets import build_dataset
from .views import slots


def collect(ds, per_class: int, seed: int, pool: str = "items"):
    """(class, image, mask) pairs, at most `per_class` per class (0 = all)."""
    src = ds.support_items if pool == "support" else ds.items
    rng = np.random.default_rng(seed)
    out = []
    for c in ds.classes:
        it = src[c]
        if per_class and len(it) > per_class:
            it = [it[i] for i in sorted(rng.choice(len(it), per_class, replace=False))]
        out += [(c, i, m) for i, m in it]
    return out


def add_layers(path: str, layers: list[int], root: str, device: str, min_free_gb: float, ds=None, bb=None) -> None:
    """Intermediate layers of an existing cache, at the patches it already holds (cells.npy). The last layer is computed
    again and must agree with feat.npy, for every image."""
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec

    todo = [l for l in layers if not os.path.exists(os.path.join(path, f"feat_{l}.npy"))]
    if not todo:
        print(f"[skip] {path} has layers {layers}")
        return
    a = json.load(open(os.path.join(path, "meta.json")))["args"]
    ds = ds or build_dataset(a["dataset"], root, a["split"])
    first = {}
    for _, im, m in collect(ds, a["per_class"], a["seed"], a["pool"]):
        first.setdefault(im, m)
    old, cells = (np.load(os.path.join(path, n), mmap_mode="r") for n in ("feat.npy", "cells.npy"))
    assert len(first) == len(old), "the dataset lists other images than the cache"
    need, free = old.nbytes * len(todo) / 1e9, shutil.disk_usage(path).free / 1e9
    print(f"{path}: layers {todo}, {need:.1f} GB needed, {free:.0f} GB free", flush=True)
    assert free - need > min_free_gb, "not enough free disk"
    fb = FeatureBuilder(bb or build_backbone(a["backbone"], device), FeatureSpec.parse("layers=" + ",".join(map(str, [*todo, -1]))),
                        ResSpec.parse("patch"), a["img_size"], native=True, cache_size=0)
    name = lambda l: os.path.join(path, f"feat_{l}.npy")
    new = [np.lib.format.open_memmap(name(l) + ".tmp", "w+", np.float16, old.shape) for l in todo]
    for i, im in enumerate(sorted(first)):
        f = fb.features(ds.load(im, first[im])[0])
        y, x = torch.from_numpy(np.floor(cells[i]).astype(np.int64)).to(f.device).T
        parts = f[:, y, x].T.half().cpu().numpy().reshape(len(y), len(todo) + 1, -1)
        cos = (parts[:, -1].astype(np.float32) * old[i]).sum(1)
        # measured: mean 0.9999 at the right patches, at most 0.978 one patch off; single patches can fall to 0.97 by rounding
        assert cos.mean() > 0.995, f"{path}: image {i} differs from the cache (mean cosine {cos.mean():.4f})"
        for j, n in enumerate(new):
            n[i] = parts[:, j]
        if (i + 1) % 500 == 0:
            print(f"[{i + 1}/{len(first)}]", flush=True)
    for l, n in zip(todo, new):
        n.flush()
        os.replace(name(l) + ".tmp", name(l))              # the final name = complete
    print("DONE", path, todo)


def add_views(path: str, n: int, patches: int, root: str, device: str, min_free_gb: float, ds=None, bb=None) -> None:
    """n changed copies of every (class, image) pair of an existing cache (views.copy 1 to n), a few random patches each."""
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec
    from .views import copy

    name = lambda x: os.path.join(path, f"view_{x}.npy")  # noqa: E731
    if os.path.exists(name("feat")):
        print(f"[skip] {path} has copies")
        return
    meta = json.load(open(os.path.join(path, "meta.json")))
    a = meta["args"]
    ds = ds or build_dataset(a["dataset"], root, a["split"])
    pairs = collect(ds, a["per_class"], a["seed"], a["pool"])
    index = {im: i for i, im in enumerate(sorted({p[1] for p in pairs}))}
    assert [[p[0], index[p[1]]] for p in pairs] == meta["pairs"], f"{path}: the dataset lists other images than the cache"
    fb = FeatureBuilder(bb or build_backbone(a["backbone"], device), FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"),
                        a["img_size"], native=True, cache_size=0)
    need, free = len(pairs) * n * patches * fb.dim * 2 / 1e9, shutil.disk_usage(path).free / 1e9
    print(f"{path}: {n} copies of {len(pairs)} pairs, {need:.1f} GB needed, {free:.0f} GB free", flush=True)
    assert free - need > min_free_gb, "not enough free disk"
    feat = np.lib.format.open_memmap(name("feat") + ".tmp", "w+", np.float16, (len(pairs), n, patches, fb.dim))
    frac = np.zeros((len(pairs), n, patches), np.float16)
    for j, (_, im, mask) in enumerate(pairs):
        rng, raw = np.random.default_rng([a["seed"], j, 7]), ds.load(im, mask)
        for c in range(n):
            img, m = copy(*raw, c + 1, rng)
            f = fb.features(img).reshape(fb.dim, -1).T
            o = rng.choice(len(f), patches, replace=len(f) < patches)
            feat[j, c] = f[torch.from_numpy(o).to(f.device)].half().cpu().numpy()
            frac[j, c] = fb.mask_fraction(m).numpy().reshape(-1)[o]
        if (j + 1) % 250 == 0:
            print(f"[{j + 1}/{len(pairs)}]", flush=True)
    feat.flush()
    np.save(name("frac"), frac)
    os.replace(name("feat") + ".tmp", name("feat"))        # the final name = complete
    print("DONE", path, n, "copies")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add_layers", default="", help="e.g. 6,12,18: only add these layers to the existing cache --out")
    ap.add_argument("--add_views", type=int, default=0, help="only add this many changed copies to the existing cache --out")
    ap.add_argument("--view_patches", type=int, default=256)
    ap.add_argument("--dataset")
    ap.add_argument("--split")
    ap.add_argument("--pool", default="items", choices=["items", "support"],
                    help="support: the AQUABENCH train-split pool")
    ap.add_argument("--root", default=os.environ.get("TABPFNSEG_DATA", "datasets"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_class", type=int, default=0)
    ap.add_argument("--patches", type=int, default=2048)
    ap.add_argument("--backbone", default="dinov3_l")
    ap.add_argument("--img_size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_free_gb", type=float, default=600, help="refuse to write below this much free disk")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.add_layers:
        return add_layers(a.out, [int(x) for x in a.add_layers.split(",")], a.root, a.device, a.min_free_gb)
    if a.add_views:
        return add_views(a.out, a.add_views, a.view_patches, a.root, a.device, a.min_free_gb)
    assert a.dataset and a.split, "--dataset and --split are needed for a new cache"
    if os.path.exists(os.path.join(a.out, "meta.json")):
        print(f"[skip] {a.out} exists")
        return
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec

    ds = build_dataset(a.dataset, a.root, a.split)
    pairs = collect(ds, a.per_class, a.seed, a.pool)
    images = sorted({p[1] for p in pairs})
    index = {im: i for i, im in enumerate(images)}
    fb = FeatureBuilder(build_backbone(a.backbone, a.device), FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"),
                        a.img_size, native=True, cache_size=0)
    need = len(images) * a.patches * fb.dim * 2 / 1e9
    os.makedirs(a.out, exist_ok=True)
    free = shutil.disk_usage(a.out).free / 1e9
    print(f"{len(pairs)} pairs, {len(images)} images, {need:.1f} GB needed, {free:.0f} GB free", flush=True)
    assert free - need > a.min_free_gb, "not enough free disk"
    feat = np.lib.format.open_memmap(os.path.join(a.out, "feat.npy"), "w+", np.float16, (len(images), a.patches, fb.dim))
    frac = np.zeros((len(pairs), a.patches), np.float16)
    at = np.zeros((len(images), a.patches, 2), np.float32)  # patch centres (y, x), as meta/cells.py recovers them for older caches
    by_image: dict[str, list[int]] = {}
    for j, p in enumerate(pairs):
        by_image.setdefault(p[1], []).append(j)
    rng = np.random.default_rng(a.seed)
    for n, im in enumerate(images):
        cells = None
        for j in by_image[im]:
            img, mask = ds.load(im, pairs[j][2])
            if cells is None:
                f = fb.features(img)
                w = f.shape[2]
                f = f.reshape(f.shape[0], -1).T
                cells = rng.choice(len(f), a.patches, replace=len(f) < a.patches)
                at[index[im]] = np.stack([cells // w, cells % w], 1) + 0.5
                feat[index[im]] = f[torch.from_numpy(cells).to(f.device)].half().cpu().numpy()
            frac[j] = fb.mask_fraction(mask).numpy().reshape(-1)[cells]
        if (n + 1) % 500 == 0:
            print(f"[{n + 1}/{len(images)}]", flush=True)
    feat.flush()
    np.save(os.path.join(a.out, "frac.npy"), frac)
    np.save(os.path.join(a.out, "cells.npy"), at)
    with open(os.path.join(a.out, "meta.json"), "w") as f:   # written last = the cache is complete
        json.dump({"pairs": [[p[0], index[p[1]]] for p in pairs], "args": vars(a)}, f)
    print("DONE", a.out)


class CachedPairs:
    """Random episodes from one cache. An episode needs >= shots + 1 images of the class."""

    def __init__(self, path: str, max_shots: int = 5, layers=()):
        """layers: intermediate layers in front of the last one, so a row has (len(layers) + 1) x dim columns."""
        meta = json.load(open(os.path.join(path, "meta.json")))
        self.name = os.path.basename(path.rstrip("/"))
        self.feat = np.load(os.path.join(path, "feat.npy"), mmap_mode="r")
        self.stack = [np.load(os.path.join(path, f"feat_{l}.npy"), mmap_mode="r") for l in layers] + [self.feat]
        self.fg = np.load(os.path.join(path, "frac.npy")) >= 0.5
        by_class: dict[str, list[tuple[int, int]]] = {}
        for j, (c, i) in enumerate(meta["pairs"]):
            if self.fg[j].any() and not self.fg[j].all():
                by_class.setdefault(c, []).append((j, i))
        self.by_class = {c: v for c, v in by_class.items() if len(v) >= 2}
        self.classes = sorted(self.by_class)
        n = np.bincount([i for v in by_class.values() for _, i in v], minlength=len(self.feat))
        self.crowded = n >= 2                              # images that show at least two of the cached classes
        self.max_shots = max_shots
        self.dim = self.feat.shape[-1]
        self._means = None
        f = os.path.join(path, "cells.npy")                # patch positions (meta/cells.py)
        self.cells = np.load(f, mmap_mode="r") if os.path.exists(f) else None
        f = [os.path.join(path, f"view_{x}.npy") for x in ("feat", "frac")]
        self.views = np.load(f[0], mmap_mode="r") if os.path.exists(f[0]) else None
        self.view_fg = np.load(f[1]) >= 0.5 if self.views is not None else None

    def rows(self, i: int, o: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(f[i])[o] for f in self.stack], 1)

    def shift(self, rng, strength: float) -> np.ndarray:
        """A realistic offset between two images: difference of the mean features of two random images."""
        if self._means is None:                            # cached patches are in random order -> 64 are a fair sample
            self._means = np.stack([np.asarray(f[:64]).astype(np.float32).mean(0) for f in self.feat])
        a, b = rng.integers(len(self._means), size=2)
        return rng.uniform(0, strength) * (self._means[a] - self._means[b])

    def sample_rows(self, rng, n: int) -> np.ndarray:
        im = rng.integers(len(self.feat), size=n // 64)
        return np.concatenate([self.rows(i, rng.integers(self.feat.shape[1], size=64)) for i in im])

    def episode(self, rng, n_ctx: int, n_query: int, shots: int | None = None, same_image: bool = False, cls=None,
                shift: float = 0.0, exact: bool = False, pos: bool = False,
                hard: float = 0.0, n_slots: int = 0):
        """Context rows from the support images, query rows from another image of the class.
        same_image (key ablation): context and query rows are disjoint patches of the same images.
        pos: also return the positions of the query patches.
        hard: with this probability the query image also shows another class (where the class has such images), so
        that only the example tells what to segment.
        exact: only classes with more than `shots` images, so the episode has exactly that many supports."""
        # n_slots: always this many example views (views.slots): the examples and random copies of them, equal shares of n_ctx
        assert not n_slots or (self.views is not None and len(self.stack) == 1 and not same_image and not shift), \
            f"{self.name}: slots need copies (cache --add_views), the last layer only, no same_image and no shift"
        assert not exact or any(len(v) > shots for v in self.by_class.values()), f"{self.name}: no class with {shots} supports"
        while True:
            c = cls or self.classes[rng.integers(len(self.classes))]
            items = self.by_class[c]
            if exact and len(items) <= shots:
                continue
            k = min(shots or int(rng.integers(1, self.max_shots + 1)), len(items) - 1)
            pick = [items[i] for i in rng.permutation(len(items))[: k + 1]]
            sup, q = pick[:k], pick[k:]
            if hard and rng.random() < hard:
                many = [x for x in items if self.crowded[x[1]]]
                if many:
                    q = [many[rng.integers(len(many))]]
                    sup = [x for x in pick if x != q[0]][:k]
            P = self.feat.shape[1]
            if same_image:
                rows = [(j, i, rng.permutation(P)) for j, i in sup]
                nc = [len(s) for s in np.array_split(np.arange(n_ctx), k)]
                nq = [len(s) for s in np.array_split(np.arange(n_query), k)]
                if nc[0] + nq[0] > P:                          # 1 image: keep the ratio, repeat rows to fill up
                    cut = P * n_ctx // (n_ctx + n_query)
                    ctx = [(j, i, np.resize(o[:cut], n)) for (j, i, o), n in zip(rows, nc)]
                    qry = [(j, i, np.resize(o[cut:], n)) for (j, i, o), n in zip(rows, nq)]
                else:
                    ctx = [(j, i, o[:n]) for (j, i, o), n in zip(rows, nc)]
                    qry = [(j, i, o[n:n + m]) for (j, i, o), n, m in zip(rows, nc, nq)]
            else:
                nc = [len(s) for s in np.array_split(np.arange(n_ctx), k)]
                ctx = [(j, i, rng.permutation(P)[:n]) for (j, i), n in zip(sup, nc)]
                if n_slots:
                    V, Pv = self.views.shape[1:3]
                    nc = [len(s) for s in np.array_split(np.arange(n_ctx), n_slots)]
                    order = [rng.permutation(V) for _ in sup]   # which copies: random, each at most once
                    ctx, copies = [], []
                    for (e, c), n in zip(slots(n_slots, k), nc):
                        if c:
                            copies.append((sup[e][0], order[e][c - 1], rng.permutation(Pv)[:n]))
                        else:
                            ctx.append((*sup[e], rng.permutation(P)[:n]))
                qry = [(q[0][0], q[0][1], rng.permutation(P)[:n_query])]
            yc = np.concatenate([self.fg[j][o] for j, _, o in ctx] + [self.view_fg[j, c][o] for j, c, o in (copies if n_slots else [])])
            if yc.any() and not yc.all():
                break
        off: dict[int, np.ndarray] = {}                    # one offset per image, shared by all of its rows

        def get(rows):
            out = []
            for _, i, o in rows:
                x = self.rows(i, o)
                if shift:
                    assert len(self.stack) == 1, "the shift is defined for the last layer only"
                    if i not in off:
                        off[i] = self.shift(rng, shift)
                    x = x.astype(np.float32) + off[i]
                    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float16)
                out.append(x)
            return np.concatenate(out)

        xc = [get(ctx)] + ([np.asarray(self.views[j, c])[o] for j, c, o in copies] if n_slots else [])
        ep = np.concatenate(xc), yc, get(qry), np.concatenate([self.fg[j][o] for j, _, o in qry])
        return ep + (np.concatenate([np.asarray(self.cells[i])[o] for _, i, o in qry]),) if pos else ep


if __name__ == "__main__":
    main()
