"""Score many arms on the same episodes and the same features (full grids, mIoU at the original resolution).

    python -m tabpfnseg.meta.evaluate --dataset aqb_suim --split val --shots 1 --episodes 300 \
        --arms knn,base,trnpca,results_meta/fss_B/best.pt --out results_meta_eval

`--arms`: knn (raw features), base (untuned TabPFN, PCA per episode; base@6-12-18: PCA over these
layers and the last one), raw (untuned TabPFN, all
columns, no PCA), trnpca / knn_trnpca (frozen PCA of the training
patches, taken from --proj_from), a checkpoint path, or knn@<checkpoint> (kNN on that arm's learned projection).
Every arm is reported at a raw 0.5 threshold and after min-max per query (as the recipe). Patch AUROC = ranking only.
Prefixes (no training, parameters fixed in advance, not tuned):
  2r:<arm>  second round: confident query patches (min-max score >= 0.8 / <= 0.2) join the context with their pseudo-label
  lp:<arm>  label propagation of the scores over the query image's own patch graph (cosine, 10 neighbours, alpha 0.8)
  ce:<arm>  every image is centred on its own mean patch and normalised again (removes a constant shift between images)
  su:<arm>  only 2,048 random context rows, as in training
  mi:<arm>  the example also as a mirror image: twice the context rows
  zo:<arm>  mi, and a third view that zooms in on the object (a window of 70% of both sides)
  qm:<arm>  mean of the scores of the new image and of its mirror image
  v3: / v5: / vX:<arm>  always 3 / 5 / 10 example views, whatever the number of examples: the examples and changed copies of
            them (views.py), 12,288 context rows in total
  do:<arm>  features without their position part (the 500 main directions of a noise image, as in INSID3 and SegPFN)
  db:<arm>  mean of the scores with and without the position part; write both next to the network, e.g. lp:qm:v5:db:<arm>
  bc:<arm>  back-check: for several cuts, the mask of the new image becomes the example and the real examples are
            segmented again; the cut whose answer fits their known masks best is moved to 0.5. Read it at the raw 0.5!
            b2: / b3: the same with another measure of the fit (soft IoU, log loss)
  en:<arm>+<arm>  mean of the min-max scores of several arms
Thresholds: raw 0.5, min-max + 0.5, Otsu per query (threshold from the score histogram).
--control same_image: no support image; one half of the query's patches is the context, the other half is scored
(8 x 8 patch blocks, so context and query cells are rarely neighbours).
--control wrong_support: supports and masks come from the next episode of another class, the score is still for the
query's own class. A model that uses its context must fail here; what is left is learned habit ("this is foreground").
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import time

import numpy as np
import torch

from ..data.datasets import build_dataset
from ..data.episodes import get_or_create_episodes
from ..eval.metrics import Meter, inter_union
from ..methods.heads import KNNHead
from ..run import provenance
from .model import build_arm, load_arm, parse_layers
from .train import auroc
from .views import copy, mirror, slots, zoom


def safe_attention(net, rows_times_columns: int = 4096 * 128) -> None:
    """No cuDNN attention and smaller row chunks. cuDNN failed on one ~12,000-row table after 275 good episodes
    (job 78384_1, 'mha_graph.execute ... is_good()'). Chunking the rows of the embedding stages is exact."""
    from torch.nn.attention import SDPBackend

    from tabpfn.architectures.shared import scaled_dot_product_attention as sdpa

    sdpa._SDPA_BACKENDS = [b for b in sdpa._SDPA_BACKENDS if b != SDPBackend.CUDNN_ATTENTION]
    net.inference_chunk_cells = min(net.inference_chunk_cells, rows_times_columns)


PREFIXES = ("2r:", "lp:", "ce:", "su:", "mi:", "zo:", "qm:", "v3:", "v5:", "vX:", "bc:", "b2:", "b3:", "do:", "db:")
VIEWS = {"v3": 3, "v5": 5, "vX": 10}
CUTS = np.arange(0.2, 0.81, 0.1)
MEMO_KEEPS = ("pos", "views", "mirrored query", "slots", "support pos", "rows per image", "position basis")


def arm_name(spec: str) -> str:
    if spec[:3] == "en:":
        return "en-" + "+".join(arm_name(x) for x in spec[3:].split("+"))
    if spec[:3] in PREFIXES:
        return spec[:2] + "-" + arm_name(spec[3:])
    pre, _, path = spec.rpartition("@")
    if not path.endswith(".pt"):
        return spec
    name = os.path.basename(os.path.dirname(path))
    return (pre + "@" if pre else "") + name + ("" if path.endswith("best.pt") else "_last")


def arm_layers(spec: str) -> list[int]:
    """Intermediate layers that the checkpoints in an arm need."""
    out = set()
    for x in (spec[3:] if spec[:3] == "en:" else spec).split("+"):
        path = x.rpartition("@")[2].rpartition(":")[2]
        if x.rpartition(":")[2].startswith("base@"):
            out |= {int(l) for l in path.split("-")}
        if path.endswith(".pt"):
            out |= set(parse_layers(json.load(open(os.path.join(os.path.dirname(path), "config.json"))).get("layers", "")))
    return sorted(out)


class Predictor:
    def __init__(self, spec: str, a, dim: int):
        self.knn = spec.startswith("knn")
        self.name, self.dev = arm_name(spec), a.device
        path = spec.rpartition("@")[2]
        self.model, self.cols = None, slice(-dim, None)    # of the layers side by side: the last one
        if spec == "knn":
            return
        if path.endswith(".pt"):
            self.model = load_arm(path, a.tabpfn)
            seen = json.load(open(os.path.join(os.path.dirname(path), "config.json")))["cache"].split(",")
            assert a.dataset not in map(os.path.basename, seen) or "seen" in self.name, \
                f"{path} was trained on {a.dataset}: a control must have 'seen' in its name"
        else:
            arm = "trnpca" if spec.endswith("trnpca") else spec.partition("@")[0]
            self.model = build_arm(arm, a.tabpfn, a.k, dim=dim, layers=1 + len(arm_layers(spec)))
            if arm == "trnpca":                            # deterministic: rebuilt from the training cache
                from .cache import CachedPairs

                X = CachedPairs(a.proj_from).sample_rows(np.random.default_rng(0), 65536)
                self.model.init_proj(torch.from_numpy(X).float())
        if self.model.layers > 1:
            at = [a.layers.index(l) for l in arm_layers(spec)] + [len(a.layers)]
            self.cols = torch.cat([torch.arange(j * dim, (j + 1) * dim) for j in at]).to(a.device)
        self.model.to(a.device).eval()
        if self.model.net is not None:
            safe_attention(self.model.net)

    @torch.no_grad()
    def __call__(self, xc, yc, xq, memo=None):
        if bool(yc.all()) or not bool(yc.any()):
            return np.full(len(xq), float(yc[0]), np.float32)
        xc, xq = xc[:, self.cols], xq[:, self.cols]
        if self.knn:
            if self.model is not None:
                t = self.model.table(xc[None], xq[None])[0]
                xc, xq = t[: len(xc)], t[len(xc):]
            return KNNHead(device=self.dev).fit_predict(xc.cpu().numpy(), yc.cpu().numpy(), xq.cpu().numpy())
        with torch.autocast(self.dev.split(":")[0], torch.bfloat16, enabled=self.dev != "cpu"):
            z = self.model(xc[None], yc[None], xq[None], memo["pos"][None] if self.model.mix else None)[0]
        return torch.sigmoid(z).cpu().numpy()

    @torch.no_grad()
    def batch(self, xc, ycs, xq, pos):
        """One table with several labelings: context N x D, labels T x N, query M x D -> scores T x M"""
        xc, xq = xc[:, self.cols], xq[:, self.cols]
        assert self.model.refiner is None
        with torch.autocast(self.dev.split(":")[0], enabled=False):
            t = self.model.table(xc[None], xq[None])       # the rows are the same for all labelings: one PCA
        if self.model.mix:
            self.model.image.update(feat=xq[None, :, -self.model.dim:], pos=pos[None])
        with torch.autocast(self.dev.split(":")[0], torch.bfloat16, enabled=self.dev != "cpu"):
            out = [self.model.classify(t, y[None])[0] for y in ycs]
        return torch.sigmoid(torch.stack(out).float())


def otsu(p: np.ndarray, bins: int = 256) -> np.ndarray:
    """Scores shifted so that Otsu's threshold lands on 0.5."""
    if p.max() - p.min() < 1e-6:                           # constant scores have no two groups: keep the raw threshold
        return p
    h, e = np.histogram(p.astype(np.float64), bins=bins)   # float32 cannot hold 256 bins of a very narrow range
    c, w = (e[1:] + e[:-1]) / 2, h / h.sum()
    w0, m0 = np.cumsum(w), np.cumsum(w * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.nan_to_num((m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0)), posinf=0.0)
    best = np.flatnonzero(var >= var.max() - 1e-12)        # a gap in the histogram gives a plateau: take its middle
    return p - e[1 + int(best[len(best) // 2])] + 0.5


@torch.no_grad()
def propagate(p: np.ndarray, X: torch.Tensor, k: int = 10, alpha: float = 0.8, iters: int = 20) -> np.ndarray:
    x = torch.nn.functional.normalize(X.float(), dim=1)
    sim = x @ x.T
    sim.fill_diagonal_(-1)
    v, i = sim.topk(min(k, len(x) - 1), dim=1)
    w = torch.zeros_like(sim).scatter_(1, i, v.clamp_min(0) ** 3)
    w = torch.maximum(w, w.T)
    d = w.sum(1).clamp_min(1e-6).rsqrt()
    w = w * d[:, None] * d[None]
    p0 = torch.from_numpy(p.astype(np.float32)).to(x.device)
    q, n0, n = p0, torch.ones_like(p0), torch.ones_like(p0)
    for _ in range(iters):                                 # n: the same smoothing of a constant, so scores keep their scale
        q, n = alpha * (w @ q) + (1 - alpha) * p0, alpha * (w @ n) + (1 - alpha) * n0
    return (q / n).cpu().numpy()


class Wrapped:
    """2r: / lp: / ce: / su: / mi: / zo: / qm: on top of another arm. `memo` holds this episode's plain scores, so the arm runs only once."""

    def __init__(self, spec: str, inner, dim: int = 0, plain=None):
        """plain: the network without any prefix, for the back-check"""
        self.plain = plain
        self.dim = dim                                     # columns of the last layer (0: there is only one)
        self.kind, self.inner, self.name = spec[:2], inner, arm_name(spec)

    def __call__(self, xc, yc, xq, memo):
        at = {k: memo.get(k) for k in MEMO_KEEPS}
        if self.kind in VIEWS:
            rows, labels = memo["slots"](VIEWS[self.kind])
            return self.inner(rows, labels, xq, at)
        if self.kind in ("mi", "zo"):
            extra = [memo["views"](f) for f in ((mirror,) if self.kind == "mi" else (mirror, zoom))]
            return self.inner(torch.cat([xc, *(x for x, _ in extra)]), torch.cat([yc, *(y for _, y in extra)]), xq, at)
        if self.kind == "ce":
            xc, xq = xc[:, -self.dim:], xq[:, -self.dim:]
            f = lambda x: torch.nn.functional.normalize(x.float() - x.float().mean(0), dim=1).to(x.dtype)
            return self.inner(torch.cat([f(x) for x in xc.split(memo["rows per image"])]), yc, f(xq), at)
        if self.kind == "su":
            i = torch.randperm(len(xc), generator=torch.Generator().manual_seed(0))[:2048].to(xc.device)
            return self.inner(xc[i], yc[i], xq, at)
        if self.kind in ("do", "db"):
            U = memo["position basis"]()
            q = self.inner(*(without_position(x[:, -self.dim:], U) if i != 1 else x for i, x in enumerate((xc, yc, xq))), at)
            if self.kind == "do":
                return q
        p = memo.get(self.inner.name)
        if p is None:
            p = memo[self.inner.name] = self.inner(xc, yc, xq, memo)
        if self.kind == "db":
            return (p + q) / 2
        if self.kind == "qm":
            rows, back = memo["mirrored query"]()
            return (p + self.inner(xc, yc, rows, at)[back]) / 2
        if self.kind in ("bc", "b2", "b3"):
            m, seen = minmax(p), memo.setdefault("back", {})
            if self.inner.name not in seen:
                seen[self.inner.name] = back_check(self.plain, xc, yc, xq, m, memo)
            fit = seen[self.inner.name]
            return m - CUTS[int(np.argmax(fit[self.kind]))] + 0.5
        if self.kind == "lp":
            return propagate(p, xq[:, -self.dim:])
        m = minmax(p)
        keep = np.flatnonzero((m >= 0.8) | (m <= 0.2))
        t = torch.from_numpy(keep).to(xq.device)
        return self.inner(torch.cat([xc, xq[t]]), torch.cat([yc, torch.from_numpy(m[keep] >= 0.5).to(yc.device)]), xq, at)


@torch.no_grad()
def back_check(net, xc, yc, xq, m: np.ndarray, memo, rows: int = 2048) -> dict:
    """How well does the mask of the new image at each cut give back the known masks of the examples? One value per cut
    and measure (higher = better). All cuts share the same context rows and differ only in the labels."""
    i = torch.randperm(len(xq), generator=torch.Generator().manual_seed(0))[:rows]
    lab = torch.from_numpy(np.stack([m[i.numpy()] >= t for t in CUTS])).to(xq.device)
    use = [t for t in range(len(CUTS)) if bool(lab[t].any()) and not bool(lab[t].all())]
    fit = {k: np.full(len(CUTS), -np.inf) for k in ("bc", "b2", "b3")}
    if use:
        ps = []
        for x, pos in zip(xc.split(memo["rows per image"]), memo["support pos"]):   # query attention works within one image
            ps.append(net.batch(xq[i.to(xq.device)], lab[use], x, pos))
        p, y = torch.cat(ps, 1).double(), yc.double()[None]
        both = lambda a: ((a * y).sum(1) / (a + y - a * y).sum(1).clamp_min(1e-9)).cpu().numpy()    # noqa: E731
        fit["bc"][use], fit["b2"][use] = both((p >= 0.5).double()), both(p)
        q = p.clamp(1e-4, 1 - 1e-4)
        fit["b3"][use] = (y * q.log() + (1 - y) * (1 - q).log()).mean(1).cpu().numpy()
    return fit


@torch.no_grad()
def position_basis(fb, rank: int = 500) -> torch.Tensor:
    """D x rank: main directions of the patch features of a noise image = what the features say about the position alone."""
    side = fb.grid * fb.bb.patch_size
    noise = torch.randn(1, 3, side, side, generator=torch.Generator().manual_seed(0))
    f = fb.bb.forward_layers(noise, fb.spec.layers)[fb.spec.layers[-1]]
    t = torch.nn.functional.normalize(f.reshape(f.shape[0], -1).float(), dim=0)
    t = t - t.mean(1, keepdim=True)
    return torch.linalg.eigh(t @ t.T)[1][:, -min(rank, len(t) // 2):].contiguous()


def without_position(x: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
    t = torch.nn.functional.normalize(x.float(), dim=1)
    return torch.nn.functional.normalize(t - (t @ U) @ U.T, dim=1).to(x.dtype)


def other_supports(eps, j: int):
    """Supports of the next episode (cyclic) of another class that do not show the query image."""
    for o in eps[j + 1:] + eps[:j]:
        if o.cls != eps[j].cls and all(s[0] != eps[j].query[0] for s in o.supports):
            return o.supports
    raise ValueError("wrong_support needs a dataset with at least two classes")


class Ensemble:
    """en:a+b: mean of the min-max scores of several arms."""

    def __init__(self, spec: str, members):
        self.members, self.name = members, arm_name(spec)

    def __call__(self, xc, yc, xq, memo):
        for m in self.members:
            if m.name not in memo:
                memo[m.name] = m(xc, yc, xq, memo)
        return np.mean([minmax(memo[m.name]) for m in self.members], 0)


THRESHOLDS = {"raw": lambda p: p, "minmax": lambda p: minmax(p), "otsu": otsu}


def minmax(p):
    return (p - p.min()) / max(float(p.max() - p.min()), 1e-6)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--purpose", default="tune", choices=["tune", "report"], help="report: final scores of a frozen method, needed for a test split")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedup_hamming", type=int, default=2)
    ap.add_argument("--episode_dir", default="episodes")
    ap.add_argument("--root", default=os.environ.get("TABPFNSEG_DATA", "datasets"))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--proj_from", default="cache/fss_trn")
    ap.add_argument("--control", default="none", choices=["none", "same_image", "wrong_support"])
    ap.add_argument("--tabpfn", default=os.path.join(os.environ.get("TABPFN_MODEL_CACHE_DIR", "checkpoints/tabpfn"),
                                                     "tabpfn-v3.5-20260909.safetensors"))
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--backbone", default="dinov3_l")
    ap.add_argument("--img_size", type=int, default=1024)
    ap.add_argument("--out", default="results_meta_eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    assert a.split != "test" or a.purpose == "report", "decisions are made on validation splits only (final scores: --purpose report)"
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec

    tag = f"{a.dataset}_{a.split}_{a.shots}shot" + ("" if a.control == "none" else f"_{a.control}")
    todo = [s for s in a.arms.split(",") if not os.path.exists(os.path.join(a.out, tag, arm_name(s), "summary.json"))]
    if not todo:
        print("[skip] nothing to do for", tag)
        return
    ds = build_dataset(a.dataset, a.root, a.split)
    n = None if a.episodes == ds.num_images() else a.episodes
    eps, path = get_or_create_episodes(ds, a.shots, n, a.seed, a.episode_dir, a.dedup_hamming)
    eps = eps[: a.limit]
    a.layers = sorted({l for s in todo for l in arm_layers(s)})
    fb = FeatureBuilder(build_backbone(a.backbone, a.device), FeatureSpec.parse("layers=" + ",".join(map(str, [*a.layers, -1]))),
                        ResSpec.parse("patch"), a.img_size, native=True, cache_size=32)
    dim = fb.bb.dim
    plain: dict[str, Predictor] = {}
    basis = functools.cache(lambda: position_basis(fb))

    def make(spec):
        if spec[:3] in PREFIXES:
            net = spec
            while net[:3] in PREFIXES:
                net = net[3:]
            check = spec[:3] in ("bc:", "b2:", "b3:")
            assert not check or (net[:3] != "en:" and not net.startswith("knn")), "the back-check needs one network"
            return Wrapped(spec, make(spec[3:]), dim, make(net) if check else None)
        if spec[:3] == "en:":
            return Ensemble(spec, [make(x) for x in spec[3:].split("+")])
        return plain.setdefault(spec, None) or plain.__setitem__(spec, Predictor(spec, a, dim)) or plain[spec]

    arms = [make(s) for s in todo]
    print(f"{tag}: {len(eps)} episodes from {path}; arms {[x.name for x in arms]}", flush=True)
    recs = {x.name: [] for x in arms}
    grids = {x.name: {} for x in arms}
    t0 = time.time()
    for n_done, ep in enumerate(eps, 1):
        img, gt = ds.load(*ep.query)
        fq = fb.features(img, ep.query[0])
        D, H, W = fq.shape
        yq = fb.mask_fraction(gt).numpy().reshape(-1) >= 0.5
        Xq = fq.reshape(D, -1).T
        if a.control == "same_image":
            rng = np.random.default_rng([a.seed, ep.idx])
            block = rng.random((H // 8 + 1, W // 8 + 1)) < 0.5
            ctx = np.kron(block, np.ones((8, 8), bool))[:H, :W].reshape(-1)
            if not (yq[ctx].any() and (~yq[ctx]).any() and yq[~ctx].any()):
                continue
            Xc, yc, Xs, ys = Xq[torch.from_numpy(ctx).to(Xq.device)], yq[ctx], Xq[torch.from_numpy(~ctx).to(Xq.device)], yq[~ctx]
        else:
            fs, ys_, spos = [], [], []
            for s in (other_supports(eps, n_done - 1) if a.control == "wrong_support" else ep.supports):
                im, m = ds.load(*s)
                f = fb.features(im, s[0])
                spos.append(torch.from_numpy(np.stack(np.indices(f.shape[1:]), -1).reshape(-1, 2) + 0.5).float().to(a.device))
                fs.append(f.reshape(D, -1).T)
                ys_.append(fb.mask_fraction(m).numpy().reshape(-1) >= 0.5)
            Xc, yc, Xs, ys = torch.cat(fs), np.concatenate(ys_), Xq, yq
        yct = torch.from_numpy(yc).to(a.device)
        memo = {"rows per image": [len(Xc)] if a.control == "same_image" else [len(f) for f in fs]}
        memo["position basis"] = basis
        memo["pos"] = torch.from_numpy(np.stack(np.indices((H, W)), -1).reshape(-1, 2) + 0.5).float().to(a.device)
        if a.control == "none":
            done = {}

            def views(f, done=done, ep=ep):                # rows and labels of a changed copy of every support, made once
                if f not in done:
                    got = [f(*ds.load(*s)) for s in ep.supports]
                    rows = [fb.features(im).reshape(D, -1).T for im, _ in got]
                    done[f] = torch.cat(rows), torch.from_numpy(np.concatenate([fb.mask_fraction(m).numpy().reshape(-1) >= 0.5 for _, m in got])).to(a.device)
                return done[f]

            def fill(n, done=done, ep=ep, fs=fs, ys_=ys_, budget=12288):
                """Rows and labels of n example views, an equal share of the budget each."""
                if n not in done:
                    rng, rows, labels, raw = np.random.default_rng([a.seed, ep.idx, 7]), [], [], {}
                    for j, c in slots(n, len(fs)):
                        if c:
                            raw[j] = raw.get(j) or ds.load(*ep.supports[j])
                            im, m = copy(*raw[j], c, rng)
                            x, y = fb.features(im).reshape(D, -1).T, fb.mask_fraction(m).numpy().reshape(-1) >= 0.5
                        else:
                            x, y = fs[j], ys_[j]
                        o = np.sort(rng.permutation(len(x))[: budget // n])
                        rows.append(x[torch.from_numpy(o).to(x.device)])
                        labels.append(y[o])
                    done[n] = torch.cat(rows), torch.from_numpy(np.concatenate(labels)).to(a.device)
                return done[n]

            def mirrored(done=done, img=img, H=H, W=W):    # rows of the mirrored query; index that puts its scores back in place
                if "query" not in done:
                    done["query"] = fb.features(img[:, ::-1].copy()).reshape(D, -1).T, np.arange(H * W).reshape(H, W)[:, ::-1].reshape(-1)
                return done["query"]

            memo.update({"views": views, "mirrored query": mirrored, "slots": fill, "support pos": spos})
        if a.control == "same_image":
            memo["pos"] = memo["pos"][torch.from_numpy(~ctx).to(a.device)]
        for x in arms:
            t = time.time()
            p = memo[x.name] if x.name in memo else x(Xc, yct, Xs, memo)
            memo[x.name] = p
            dt = time.time() - t
            rec = {"idx": ep.idx, "cls": ep.cls, "time": dt, "auroc": auroc(p, ys), "n_ctx": len(yc)}
            for name, q in ((n, f(p)) for n, f in THRESHOLDS.items()):
                if a.control == "same_image":              # scored on the held-out patches only
                    rec[name] = inter_union(q >= 0.5, ys)
                else:
                    rec[name] = inter_union(fb.grid_to_image(q.reshape(H, W), gt.shape) >= 0.5, gt)
            recs[x.name].append(rec)
            if a.control == "none":
                grids[x.name][str(ep.idx)] = p.reshape(H, W).astype(np.float16)
        if n_done % 25 == 0:
            print(f"[{n_done}/{len(eps)}] {(time.time() - t0) / n_done:.2f} s/ep", flush=True)
    if a.device != "cpu":
        print(f"{(time.time() - t0) / max(len(eps), 1):.2f} s/ep, peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    for x in arms:
        out = os.path.join(a.out, tag, x.name)
        os.makedirs(out, exist_ok=True)
        s = {}
        for name in THRESHOLDS:
            meter = Meter()
            for r in recs[x.name]:
                meter.add_counts(r["cls"], *r[name])
            s[name] = meter.summary()
        s["auroc"] = 100 * float(np.nanmean([r["auroc"] for r in recs[x.name]]))
        s["seconds"] = float(np.mean([r["time"] for r in recs[x.name]]))
        s["config"] = {**vars(a), "episode_file": path, "provenance": provenance()}
        with open(os.path.join(out, "episodes.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs[x.name])
        if grids[x.name]:
            np.savez_compressed(os.path.join(out, "scores.npz"), **grids[x.name])
        json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"DONE {tag} {x.name}: raw {s['raw']['mIoU']:.2f}  minmax {s['minmax']['mIoU']:.2f}  otsu {s['otsu']['mIoU']:.2f}  "
              f"AUROC {s['auroc']:.2f}  {s['seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
