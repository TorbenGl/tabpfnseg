"""Turn an image (+ mask) into a table: one row per spatial location, one column per feature.

This is the core design space of the "is TabPFN an in-context segmenter?" question:

  WHICH features per row  (FeatureSpec)
    layers : which ViT blocks to concatenate, e.g. "24" or "4,8,12,16,20,24" (6 x 1024 = 6144 for ViT-L)
    pools  : local-context gathering around each patch, applied to every layer:
             1 = the patch itself, k = k x k mean pool (stride 1) centred on the patch,
             g = global mean of the image's own tokens (image context)
             e.g. layers=24 pools=1,3,5,9,17,g  -> 6 x 1024 = 6144 ("patch + area around it")
    rgb    : append mean Lab colour of the cell (+ its local std) -- cheap high-res cue
    l2     : L2-normalise every (layer,pool) block (keeps blocks on the same scale)

  AT WHICH RESOLUTION rows live  (ResSpec)
    patch  : one row per ViT patch (e.g. 37x37 for 518px / 14). Labels = mask area fraction >= .5
    xN     : features upsampled to N x the patch grid (bilinear | nearest | jbu = joint bilateral
             upsampling guided by the RGB image). Labels = mask area fraction on that grid.

  WHICH rows go into the context  (sampling)
    all | uniform | balanced | boundary  with a cap `max_ctx` (rows over all K supports).
    For non-uniform sampling the class prior seen by the in-context learner differs from the
    true prior -> `prior_correct` re-weights the predicted odds back (see methods/feature_methods).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- specs
@dataclass
class FeatureSpec:
    layers: list[int] = field(default_factory=lambda: [-1])
    pools: list[str] = field(default_factory=lambda: ["1"])
    rgb: bool = False
    l2: bool = True
    pos: bool = False  # + 2 columns: (y, x) of the cell centre, in [-0.5, 0.5]

    @classmethod
    def parse(cls, s: str) -> "FeatureSpec":
        """'layers=4,8,12,16,20,24;pools=1,3;rgb=1;l2=1'"""
        spec = cls()
        if not s:
            return spec
        for part in s.split(";"):
            if not part.strip():
                continue
            k, v = part.split("=")
            k = k.strip()
            if k == "layers":
                spec.layers = [int(x) for x in v.split(",")]
            elif k == "pools":
                spec.pools = [x.strip() for x in v.split(",")]
            elif k == "rgb":
                spec.rgb = bool(int(v))
            elif k == "l2":
                spec.l2 = bool(int(v))
            elif k == "pos":
                spec.pos = bool(int(v))
            else:
                raise ValueError(f"unknown feature key {k}")
        return spec

    def dim(self, backbone_dim: int) -> int:
        per_layer = sum(1 if p == "cos" else backbone_dim for p in self.pools)
        return len(self.layers) * per_layer + (6 if self.rgb else 0) + (2 if self.pos else 0)


@dataclass
class ResSpec:
    mode: str = "patch"  # patch | xN
    factor: int = 1
    up: str = "bilinear"  # bilinear | nearest | jbu

    @classmethod
    def parse(cls, res: str, up: str = "bilinear") -> "ResSpec":
        if res == "patch":
            return cls("patch", 1, up)
        if res.startswith("x"):
            return cls("up", int(res[1:]), up)
        raise ValueError(res)


# --------------------------------------------------------------------------- colour
def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    """x: 3xHxW in [0,1] -> Lab scaled to roughly [0,1]."""
    x = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=x.device)
    xyz = torch.einsum("ij,jhw->ihw", M, x) / torch.tensor([0.9505, 1.0, 1.089], device=x.device).view(3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    L = 116 * f[1] - 16
    a = 500 * (f[0] - f[1])
    b = 200 * (f[1] - f[2])
    return torch.stack([L / 100, (a + 128) / 255, (b + 128) / 255])


# --------------------------------------------------------------------------- upsampling
def jbu_upsample(feat: torch.Tensor, guide_hr: torch.Tensor, out_hw: tuple[int, int],
                 radius: int = 1, sigma_spatial: float = 0.75, sigma_range: float = 0.12) -> torch.Tensor:
    """Joint bilateral upsampling (Kopf et al. 2007), training-free.

    feat     : C x h x w low-res features
    guide_hr : 3 x H x W guide image (Lab, [0,1]) at the output resolution
    Each output pixel = normalised sum over the (2r+1)^2 nearest low-res cells of
        exp(-d_spatial^2 / 2 s_s^2) * exp(-||guide(p) - guide_lr(q)||^2 / 2 s_r^2) * feat(q)
    so features "snap" to colour edges instead of being blurred across them.
    """
    C, h, w = feat.shape
    H, W = out_hw
    dev = feat.device
    guide_hr = F.interpolate(guide_hr[None], size=(H, W), mode="bilinear", align_corners=False, antialias=True)[0]
    guide_lr = F.interpolate(guide_hr[None], size=(h, w), mode="area")[0]
    # continuous low-res coordinates of output pixel centres
    uy = (torch.arange(H, device=dev) + 0.5) * h / H - 0.5
    ux = (torch.arange(W, device=dev) + 0.5) * w / W - 0.5
    cy, cx = uy.round().long(), ux.round().long()
    # log-weights first, then subtract the per-pixel max before exp: with a sharp colour edge all
    # (2r+1)^2 range weights can underflow to 0 in float32, which would zero the feature there.
    logw, idx = [], []
    for dy in range(-radius, radius + 1):
        qy = (cy + dy).clamp(0, h - 1)
        ly = -((uy - qy) ** 2) / (2 * sigma_spatial**2)
        for dx in range(-radius, radius + 1):
            qx = (cx + dx).clamp(0, w - 1)
            lx = -((ux - qx) ** 2) / (2 * sigma_spatial**2)
            g_q = guide_lr[:, qy][:, :, qx]  # 3xHxW
            lr = -((guide_hr - g_q) ** 2).sum(0) / (2 * sigma_range**2)
            logw.append(ly[:, None] + lx[None, :] + lr)
            idx.append((qy, qx))
    m = torch.stack(logw).amax(0)
    num = torch.zeros(C, H, W, device=dev, dtype=feat.dtype)
    den = torch.zeros(1, H, W, device=dev, dtype=feat.dtype)
    for lw, (qy, qx) in zip(logw, idx):
        wgt = torch.exp(lw - m)[None].to(feat.dtype)  # max weight per pixel is exactly 1 -> den >= 1
        num += wgt * feat[:, qy][:, :, qx]
        den += wgt
    return num / den


def upsample(feat: torch.Tensor, out_hw, mode: str, guide: torch.Tensor | None = None) -> torch.Tensor:
    if feat.shape[-2:] == tuple(out_hw):
        return feat
    if mode == "jbu":
        return jbu_upsample(feat, guide, out_hw)
    if mode == "nearest":
        return F.interpolate(feat[None], size=out_hw, mode="nearest")[0]
    return F.interpolate(feat[None], size=out_hw, mode="bilinear", align_corners=False)[0]


# --------------------------------------------------------------------------- builder
class FeatureBuilder:
    def __init__(self, backbone, spec: FeatureSpec, res: ResSpec, img_size: int, cache_size: int = 64,
                 debias: int = 0, letterbox: bool = False, native: bool = False, extras: list | None = None):
        self.bb, self.spec, self.res, self.img_size = backbone, spec, res, img_size
        self.extras = extras or []    # extra VFMs (features/extra_encoders.py), appended as column blocks
        self.letterbox = letterbox    # keep aspect ratio: long edge -> img_size, pad with the ImageNet mean
        self.native = native          # keep aspect ratio without padding: long edge -> img_size, non-square grid
        assert not (letterbox and native), "choose one of letterbox / native"
        self.debias = debias          # FROST/INSID3 positional debiasing: rank r (0 = off)
        self._debias_basis: dict[int, torch.Tensor] = {}
        assert img_size % backbone.patch_size == 0, "img_size must be a multiple of the patch size"
        self.grid = img_size // backbone.patch_size
        self.out_hw = (self.grid * res.factor, self.grid * res.factor)
        self._cache: dict[str, torch.Tensor] = {}
        self._cache_order: list[str] = []
        self.cache_size = cache_size

    @property
    def dim(self) -> int:
        return self.spec.dim(self.bb.dim) + sum(e.dim for e in self.extras)

    @property
    def blocks(self) -> list[tuple[str, int, int]]:
        """Column ranges per encoder: (name, start, end); the first block is the DINOv3 table (+ rgb / pos)."""
        main = self.spec.dim(self.bb.dim)
        out, s = [("main", 0, main)], main
        for e in self.extras:
            out.append((e.name, s, s + e.dim))
            s += e.dim
        return out

    @torch.no_grad()
    def _debias_layer(self, l: int, f: torch.Tensor) -> torch.Tensor:
        """Project out the r leading directions of the token covariance of a content-free Gaussian-noise
        image (positional component shared by all images; INSID3 / FROST), on L2-normalised tokens."""
        C, h, w = f.shape
        if (l, h, w) not in self._debias_basis:  # one basis per patch-grid shape (native grids vary)
            g = torch.Generator().manual_seed(0)
            p = self.bb.patch_size
            noise = torch.randn(1, 3, h * p, w * p, generator=g)
            for ll, m in self.bb.forward_layers(noise, self.spec.layers).items():
                T = F.normalize(m.reshape(m.shape[0], -1).float(), dim=0)
                T = T - T.mean(1, keepdim=True)
                _, vecs = torch.linalg.eigh(T @ T.T / T.shape[1])
                self._debias_basis[(ll, h, w)] = vecs[:, -self.debias:].contiguous()  # C x r, largest eigenvalues
        U = self._debias_basis[(l, h, w)]
        t = F.normalize(f.reshape(C, -1).float(), dim=0)
        t = F.normalize(t - U @ (U.T @ t), dim=0)
        return t.reshape(C, h, w).to(f.dtype)

    # ----------------------------------------------------------------- letterbox geometry (SegPFN-style)
    PAD_RGB = (124, 116, 104)  # ImageNet mean in uint8

    def input_hw(self, h: int, w: int):
        """Backbone input size for an h x w image: square (default / letterbox) or native aspect ratio,
        long edge -> img_size, short edge rounded to a multiple of the patch size."""
        S, p = self.img_size, self.bb.patch_size
        if not self.native:
            return S, S
        s = S / max(h, w)
        nh, nw = (S, max(p, int(round(w * s / p)) * p)) if h >= w else (max(p, int(round(h * s / p)) * p), S)
        return nh, nw

    def grid_hw(self, h: int, w: int):
        """Working grid (rows, cols) for an h x w image."""
        if not self.native:
            return self.out_hw
        nh, nw = self.input_hw(h, w)
        f = self.res.factor
        return nh // self.bb.patch_size * f, nw // self.bb.patch_size * f

    def box(self, h: int, w: int):
        """(x0, y0, x1, y1) of the image inside the square canvas (whole canvas without letterbox)."""
        S = self.img_size
        if not self.letterbox:
            return 0, 0, S, S
        s = S / max(h, w)
        nw, nh = max(1, int(w * s + 0.5)), max(1, int(h * s + 0.5))
        x0, y0 = (S - nw) // 2, (S - nh) // 2
        return x0, y0, x0 + nw, y0 + nh

    def to_canvas(self, img: np.ndarray) -> np.ndarray:
        if not self.letterbox:
            return img
        from PIL import Image as _Image

        x0, y0, x1, y1 = self.box(*img.shape[:2])
        canvas = np.empty((self.img_size, self.img_size, 3), np.uint8)
        canvas[:] = self.PAD_RGB
        canvas[y0:y1, x0:x1] = np.asarray(_Image.fromarray(img).resize((x1 - x0, y1 - y0), _Image.BILINEAR))
        return canvas

    def valid_grid(self, h: int, w: int) -> np.ndarray:
        """Grid cells with at least half of their pixels inside the image (all True without letterbox)."""
        if self.native:
            return np.ones(self.grid_hw(h, w), bool)
        x0, y0, x1, y1 = self.box(h, w)
        v = torch.zeros(1, 1, self.img_size, self.img_size)
        v[..., y0:y1, x0:x1] = 1
        return (F.adaptive_avg_pool2d(v, self.out_hw)[0, 0] >= 0.5).numpy()

    def grid_to_image(self, p_grid: np.ndarray, hw) -> np.ndarray:
        """Grid scores -> original image resolution (bilinear), cropping the letterbox padding."""
        t = torch.from_numpy(np.ascontiguousarray(p_grid)).float()[None, None]
        if self.letterbox:
            x0, y0, x1, y1 = self.box(*hw)
            t = F.interpolate(t, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            t = t[..., y0:y1, x0:x1]
        return F.interpolate(t, size=tuple(hw), mode="bilinear", align_corners=False)[0, 0].numpy()

    @torch.no_grad()
    def features(self, img: np.ndarray, key: str | None = None) -> torch.Tensor:
        """-> D x H' x W' feature grid (on the backbone device)."""
        if key is not None and key in self._cache:
            return self._cache[key]
        img = self.to_canvas(img)
        in_hw = self.input_hw(*img.shape[:2])
        out_hw = self.grid_hw(*img.shape[:2])
        x = self.bb.preprocess(img, in_hw)
        layer_maps = self.bb.forward_layers(x, self.spec.layers)
        img01 = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(self.bb.device)
        guide = rgb_to_lab(F.interpolate(img01[None], size=in_hw, mode="bilinear",
                                         align_corners=False, antialias=True)[0])
        blocks = []
        for l in self.spec.layers:
            f = layer_maps[l]  # C x g x g
            if self.debias:
                f = self._debias_layer(l, f)
            for p in self.spec.pools:
                if p == "1":
                    b = f
                elif p == "g":
                    b = f.mean(dim=(1, 2), keepdim=True).expand_as(f)
                elif p in ("cls", "pmc", "cos"):
                    # CLS token of this layer. cls: the CLS vector on every patch (constant per image);
                    # pmc: patch minus CLS (unit vectors), i.e. the patch relative to the image summary;
                    # cos: one column, cosine(patch, CLS)
                    c = F.normalize(self.bb.last_cls[l].to(f.device, f.dtype), dim=0)[:, None, None]
                    if p == "cls":
                        b = c.expand_as(f)
                    elif p == "pmc":
                        b = F.normalize(f, dim=0) - c
                    else:
                        blocks.append((F.normalize(f, dim=0) * c).sum(0, keepdim=True))
                        continue  # a single column: no L2 normalisation
                else:
                    k = int(p)
                    b = F.avg_pool2d(f[None], k, stride=1, padding=k // 2, count_include_pad=False)[0]
                if self.spec.l2:
                    b = F.normalize(b, dim=0)
                blocks.append(b)
        feat = torch.cat(blocks, 0)
        feat = upsample(feat, out_hw, self.res.up, guide)
        if self.spec.rgb:
            lab = F.interpolate(guide[None], size=out_hw, mode="area")[0]
            lab2 = F.interpolate((guide**2)[None], size=out_hw, mode="area")[0]
            std = (lab2 - lab**2).clamp_min(0).sqrt()
            feat = torch.cat([feat, lab, std], 0)
        if self.spec.pos:
            # (y, x) of every cell centre in [-0.5, 0.5]. Same columns for every head; magnitude ~ one
            # L2-normalised feature block, so cosine heads (knn/proto) are not dominated by position.
            H, W = feat.shape[-2:]
            yy = (torch.arange(H, device=feat.device, dtype=feat.dtype) + 0.5) / H - 0.5
            xx = (torch.arange(W, device=feat.device, dtype=feat.dtype) + 0.5) / W - 0.5
            feat = torch.cat([feat, yy[:, None].expand(H, W)[None], xx[None, :].expand(H, W)[None]], 0)
        for e in self.extras:  # other VFMs: their grid covers the whole image -> resample to the working grid
            m = e.grid(img).to(feat.device, torch.float32)
            m = F.interpolate(m[None], size=tuple(out_hw), mode="bilinear", align_corners=False)[0]
            feat = torch.cat([feat, F.normalize(m, dim=0).to(feat.dtype)], 0)
        if key is not None:
            self._cache[key] = feat
            self._cache_order.append(key)
            if len(self._cache_order) > self.cache_size:
                self._cache.pop(self._cache_order.pop(0), None)
        return feat

    def mask_fraction(self, mask: np.ndarray) -> torch.Tensor:
        """Fraction of foreground pixels inside each grid cell (H' x W'), via area pooling.
        With letterbox: fraction over the valid (non-padding) pixels; NaN for cells that are mostly padding."""
        if self.letterbox:
            h, w = mask.shape[:2]
            x0, y0, x1, y1 = self.box(h, w)
            m = torch.from_numpy(mask.astype(np.float32))[None, None]
            fg = torch.zeros(1, 1, self.img_size, self.img_size)
            fg[..., y0:y1, x0:x1] = F.interpolate(m, size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)
            v = torch.zeros_like(fg)
            v[..., y0:y1, x0:x1] = 1
            num, den = F.adaptive_avg_pool2d(fg, self.out_hw)[0, 0], F.adaptive_avg_pool2d(v, self.out_hw)[0, 0]
            frac = num / den.clamp_min(1e-6)
            frac[den < 0.5] = float("nan")
            return frac
        m = torch.from_numpy(mask).float()[None, None]
        m = F.interpolate(m, size=self.input_hw(*mask.shape[:2]), mode="bilinear", align_corners=False)
        return F.adaptive_avg_pool2d(m, self.grid_hw(*mask.shape[:2]))[0, 0]


# --------------------------------------------------------------------------- context sampling
def boundary_weight(frac: np.ndarray, sigma: float = 2.0, lam: float = 4.0) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    frac = np.nan_to_num(frac)
    hard = frac >= 0.5
    if hard.all() or (~hard).all():
        return np.ones_like(frac)
    d = np.minimum(distance_transform_edt(hard), distance_transform_edt(~hard))
    return 1.0 + lam * np.exp(-(d**2) / (2 * sigma**2))


def select_context(fracs: list[np.ndarray], strategy: str, max_ctx: int, rng: np.random.Generator,
                   ambig: tuple[float, float] | None = None):
    """Choose which support cells become context rows.

    Returns (list of flat index arrays per support, sampled_fg_rate, true_fg_rate)
    """
    n_sup = len(fracs)
    flat = [f.reshape(-1) for f in fracs]
    labels = [(f >= 0.5) for f in flat]
    valid = []
    for f in flat:
        v = ~np.isnan(f)  # letterbox padding cells carry NaN and are never context rows
        if ambig is not None:  # drop mixed cells (e.g. 0.2 < frac < 0.8): cleaner labels, fewer boundary rows
            v = (f <= ambig[0]) | (f >= ambig[1])
        valid.append(v)
    total = sum(int(v.sum()) for v in valid)
    if max_ctx <= 0:  # no cap: every valid support cell is a context row
        max_ctx = max(total, 1)
    true_rate = float(np.concatenate([l[v] for l, v in zip(labels, valid)]).mean()) if total else 0.0
    if total <= max_ctx and strategy in ("all", "uniform"):
        idx = [np.nonzero(v)[0] for v in valid]
        return idx, true_rate, true_rate
    if strategy == "all":  # cap exceeded -> uniform subsample keeps the true prior
        strategy = "uniform"

    per = max_ctx // n_sup
    out = []
    for f, l, v, fr in zip(flat, labels, valid, fracs):
        cand = np.nonzero(v)[0]
        if len(cand) <= per:
            out.append(cand)
            continue
        if strategy == "uniform":
            out.append(rng.choice(cand, per, replace=False))
        elif strategy == "balanced":
            fg, bg = cand[l[cand]], cand[~l[cand]]
            n_fg = min(len(fg), per // 2)
            n_bg = min(len(bg), per - n_fg)
            n_fg = min(len(fg), per - n_bg)
            out.append(np.concatenate([rng.choice(fg, n_fg, replace=False) if n_fg else fg[:0],
                                       rng.choice(bg, n_bg, replace=False) if n_bg else bg[:0]]))
        elif strategy == "boundary":
            w = boundary_weight(fr).reshape(-1)[cand]
            out.append(rng.choice(cand, per, replace=False, p=w / w.sum()))
        else:
            raise ValueError(strategy)
    sampled = np.concatenate([l[i] for l, i in zip(labels, out)])
    return out, float(sampled.mean()) if len(sampled) else 0.0, true_rate
