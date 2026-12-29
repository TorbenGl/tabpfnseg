"""TabPFN-3.5 as a trainable in-context segmenter: LoRA, a learned projection, and controls.

We call the network directly (one forward pass, no estimator ensemble, no sklearn preprocessing), so the untuned
baseline ("base") and every tuned arm go through exactly the same path. The network standardises each column with
the context rows itself.

Input modes (how 1,024 DINOv3 columns become the table)
  pca      PCA-k fitted on the context rows of each episode (existing recipe + --pca). With several layers: every layer
           is centred and scaled to the same total variance on the context rows, then one PCA over all of them
  proj     one fixed linear map shared by all episodes: (x - mean) @ W. Initialised with the PCA of the training
           patches; frozen = control "trnpca", trained = arm A
  probe    proj on the last layer + an attentive probe over intermediate layers (LayerProbe), trained end to end
  raw      all DINOv3 columns as they are: no PCA, no projection. A column means the same in every episode
Arms
  A  proj trained, TabPFN frozen      B  pca, LoRA      C  proj trained + LoRA
  raw  raw columns, untuned            D  raw columns, LoRA            P  probe + LoRA
  scratch  proj trained + a small transformer without TabPFN's pretraining
Query attention (mix = number of layers, with any TabPFN arm): in TabPFN a query row attends to the context rows only, so
every patch of the query image is judged alone. Added layers let the query patches attend to each other, by content and
position (RoPE) and by the similarity of their image features. Zero at the start = the arm without them.
Score refiner (refine = number of steps, on top of query attention): the usual hand-made steps after the network as a
few trained numbers, see ScoreRefiner. Neutral at the start.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGETS = ("q_projection", "k_projection", "v_projection", "out_projection")


def load_tabpfn(path: str) -> nn.Module:
    from tabpfn.model_loading import load_model

    model = load_model(path=Path(path), estimator_type="classifier")[0]
    return model.float().requires_grad_(False)


class LoRALinear(nn.Module):
    """W x + (alpha / r) B A x, with W frozen and B = 0 at the start (= the untuned model)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def inject_lora(model: nn.Module, r: int, alpha: float) -> int:
    """LoRA on the in-context attention layers and on the classifier decoder's query / key projections."""
    n = 0
    places = [b.icl_attention for b in model.icl_blocks]
    places += [m for m in model.heads.modules() if type(m).__name__ == "ManyClassDecoder"]
    for mod in places:
        for name in LORA_TARGETS:
            if isinstance(getattr(mod, name, None), nn.Linear):
                setattr(mod, name, LoRALinear(getattr(mod, name), r, alpha))
                n += 1
    assert n >= 4 * len(model.icl_blocks) + 2, f"only {n} layers wrapped: decoder not found?"
    return n


def rope2d(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x: B x heads x N x d (d divisible by 4), pos: B x N x 2 in patches. Wavelengths 4 to 256 patches."""
    n = x.shape[-1] // 4
    w = 2 * math.pi / (4 * 64 ** (torch.arange(n, device=x.device) / max(n - 1, 1)))
    ang = (pos.float()[..., None] * w).flatten(2)[:, None]                      # B x 1 x N x d/2
    a, b = x.float().chunk(2, -1)
    return torch.cat([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).to(x.dtype)


class QueryMixer(nn.Module):
    """Attention between the query rows of one image, with a zero-initialised output. use: both | attn (learned
    attention only) | sim (image-similarity heads only) | nopos (both, but the learned attention gets no positions)."""

    def __init__(self, dim: int, use: str = "both", inner: int = 256, heads: int = 8, scales=(8.0, 32.0)):
        super().__init__()
        assert use in ("both", "attn", "sim", "nopos"), use
        self.use = use
        self.heads, self.norm = heads, nn.LayerNorm(dim)
        if use != "sim":
            self.qkv = nn.Linear(dim, 3 * inner)
        if use != "attn":
            self.val = nn.Linear(dim, inner)                     # values of the two image-similarity heads
            self.log_scale = nn.Parameter(torch.tensor(scales).log())
        self.out = nn.Linear(inner * (2 if use in ("both", "nopos") else 1), dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, feat, pos):
        B, N, _ = x.shape
        h, parts = self.norm(x), []
        if self.use != "sim":
            q, k, v = (t.view(B, N, self.heads, -1).transpose(1, 2) for t in self.qkv(h).chunk(3, -1))
            if self.use != "nopos":
                q, k = rope2d(q, pos), rope2d(k, pos)
            parts.append(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        if self.use != "attn":
            u = self.val(h).view(B, N, len(self.log_scale), -1).transpose(1, 2)
            f = F.normalize(feat.float(), dim=-1).to(u.dtype)[:, None].expand(-1, len(self.log_scale), -1, -1)
            s = self.log_scale.exp().view(1, -1, 1, 1).to(f.dtype)
            parts.append(F.scaled_dot_product_attention(f * s, f, u, scale=1.0).transpose(1, 2).flatten(2))
        return self.out(torch.cat(parts, -1))


class MixedBlock(nn.Module):
    """One of TabPFN's in-context blocks, then attention between the query rows. `image`: features and positions."""

    def __init__(self, block, mixer, image: dict):
        super().__init__()
        self.block, self.mixer, self.image = block, mixer, image

    def forward(self, x, n_ctx, *args, **kw):
        x, kv = self.block(x, n_ctx, *args, **kw)
        q = x[:, n_ctx:]
        return torch.cat([x[:, :n_ctx], q + self.mixer(q, self.image["feat"], self.image["pos"]).to(q.dtype)], 1), kv


def inject_mixers(model: nn.Module, n: int, image: dict, use: str = "both") -> None:
    """n mixers, evenly spaced over the second half of the in-context blocks, the last one after the last block."""
    L = len(model.icl_blocks)
    at = {L - 1 - round(i * (L / 2) / n) for i in range(n)}
    assert len(at) == n, f"{n} mixers do not fit into the second half of {L} blocks"
    dim = model.icl_blocks[0].layernorm.normalized_shape[-1]
    for i in at:
        model.icl_blocks[i] = MixedBlock(model.icl_blocks[i], QueryMixer(dim, use), image)


class ScoreRefiner(nn.Module):
    """Last stage, trained with the rest: (1) evidence from the example: is a query patch closer to its foreground or its
    background patches? (2) `steps` rounds of averaging the scores over similar and near query patches, (3) a shift per
    image from the mean, minimum and maximum score, so that 0.5 can be the threshold. At the start it changes nothing."""

    def __init__(self, steps: int, scale: float = 30.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.full((2,), math.log(scale)))         # sharpness: example, query patches
        self.evidence = nn.Parameter(torch.zeros(()))
        self.near = nn.Parameter(torch.zeros(()))                                # > 0: near patches count more
        self.rate = nn.Parameter(torch.zeros(steps))
        self.level = nn.Parameter(torch.zeros(4))

    def forward(self, z, fc, yc, fq, pos):
        """z: B x M scores (logits), fc / fq: image features of the context and query rows, pos: patch centres"""
        fc, fq = F.normalize(fc.float(), dim=-1), F.normalize(fq.float(), dim=-1)
        s = self.log_scale.exp()
        sim = s[0] * fq @ fc.transpose(1, 2)                                     # B x M x N
        side = lambda y: (sim.masked_fill(~y[:, None], -1e4).logsumexp(-1)       # noqa: E731
                          - y.sum(-1, keepdim=True).clamp_min(1).log())
        both = (yc.any(-1) & (~yc).any(-1))[:, None]                             # else the example says nothing
        z = z.float() + self.evidence * (side(yc) - side(~yc)) * both
        if len(self.rate):
            d = torch.cdist(pos.float(), pos.float()) / 8                        # in units of 8 patches
            w = (s[1] * fq @ fq.transpose(1, 2) - self.near * d).softmax(-1)
            for r in self.rate:
                z = z + r * ((w @ z[..., None])[..., 0] - z)
        stats = torch.stack([z.mean(-1), z.amin(-1), z.amax(-1), torch.ones_like(z[:, 0])], -1)
        return z + (stats @ self.level)[:, None]


class LayerProbe(nn.Module):
    """Attentive probe over the layers of one patch: the patch's last-layer token asks, the tokens of all layers answer.
    Its output is added to the k projected columns; zero at the start (= the last-layer projection alone)."""

    def __init__(self, dim: int, layers: int, k: int, inner: int = 256, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.register_buffer("mean", torch.zeros(layers, dim))
        self.register_buffer("scale", torch.ones(layers, 1))
        self.down = nn.Parameter(torch.randn(layers, dim, inner) / math.sqrt(dim))
        self.level = nn.Parameter(torch.zeros(layers, inner))
        self.norm, self.q, self.kv = nn.LayerNorm(inner), nn.Linear(inner, inner), nn.Linear(inner, 2 * inner)
        self.out = nn.Linear(inner, k)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def init_stats(self, X: torch.Tensor):
        """X: rows x layers x dim. Each layer: mean 0, average squared entry 1."""
        self.mean.copy_(X.mean(0))
        self.scale.copy_((X - X.mean(0)).square().mean((0, 2)).sqrt()[:, None])

    def forward(self, x):
        """... x layers x dim -> ... x k"""
        lead = x.shape[:-2]
        h = torch.einsum("nld,ldi->nli", ((x - self.mean) / self.scale).flatten(0, -3), self.down)
        h = self.norm(h + self.level)
        split = lambda t: t.view(len(t), -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2)
        q, (k, v) = self.q(h[:, -1:]), self.kv(h).chunk(2, -1)
        a = (split(q) @ split(k).transpose(-1, -2) / math.sqrt(h.shape[-1] // self.heads)).softmax(-1)
        return self.out((a @ split(v)).transpose(1, 2).flatten(1)).view(*lead, -1)


def pca_basis(X: torch.Tensor, k: int):
    """Mean and top-k directions (same call as methods.feature_segmenter.pca_fit_transform)."""
    X = X.float()
    mu = X.mean(0, keepdim=True)
    return mu, torch.pca_lowrank(X - mu, q=k, center=False, niter=4)[2][:, :k]


class ScratchICL(nn.Module):
    """Small in-context transformer without pretraining: rows attend to the context rows only; the output is an
    attention-weighted vote over the context labels, like TabPFN's classifier head."""

    def __init__(self, dim_in: int, dim: int = 512, depth: int = 6, heads: int = 8):
        super().__init__()
        self.inp, self.lab = nn.Linear(dim_in, dim), nn.Embedding(2, dim)
        self.blocks = nn.ModuleList(nn.ModuleDict({
            "n1": nn.LayerNorm(dim), "q": nn.Linear(dim, dim), "kv": nn.Linear(dim, 2 * dim), "o": nn.Linear(dim, dim),
            "n2": nn.LayerNorm(dim), "ff": nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)),
        }) for _ in range(depth))
        self.norm, self.dq, self.dk, self.heads = nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Linear(dim, dim), heads

    def _split(self, x):
        return x.view(*x.shape[:2], self.heads, -1).transpose(1, 2)

    def forward(self, x_RBC, y_NB):
        n = y_NB.shape[0]
        x = x_RBC.transpose(0, 1)
        mu, sd = x[:, :n].mean(1, keepdim=True), x[:, :n].std(1, keepdim=True) + 1e-6
        h = self.inp((x - mu) / sd)
        h = torch.cat([h[:, :n] + self.lab(y_NB.T.long()), h[:, n:]], 1)
        for b in self.blocks:
            z = b["n1"](h)
            k, v = b["kv"](z[:, :n]).chunk(2, -1)
            a = F.scaled_dot_product_attention(self._split(b["q"](z)), self._split(k), self._split(v))
            h = h + b["o"](a.transpose(1, 2).flatten(2))
            h = h + b["ff"](b["n2"](h))
        h = self.norm(h)
        v = F.one_hot(y_NB.T.long(), 2).to(h.dtype)[:, None].expand(-1, self.heads, -1, -1)
        p = F.scaled_dot_product_attention(self._split(self.dq(h[:, n:])), self._split(self.dk(h[:, :n])), v).mean(1)
        return torch.log(p.clamp_min(1e-5) + 3e-5).transpose(0, 1)


class EpisodeModel(nn.Module):
    """(context features, labels, query features) -> foreground logit difference, for a batch of equal-sized episodes."""

    def __init__(self, tabpfn: nn.Module | None, mode: str, k: int = 128, dim: int = 1024, mix: int = 0,
                 mix_use: str = "both", layers: int = 1, refine: int = 0):
        """dim: columns of one DINOv3 layer. layers > 1 (probe, pca): x holds the layers side by side, the last layer last."""
        super().__init__()
        self.image: dict = {}
        if mix:
            inject_mixers(tabpfn, mix, self.image, mix_use)
        self.mix = mix
        assert mix or not refine, "the refiner needs the patch positions: use it with query attention"
        self.refiner = ScoreRefiner(refine) if refine else None
        assert mode in {1: ("pca", "proj", "raw")}.get(layers, ("pca", "probe")), (mode, layers)
        self.net, self.mode, self.k, self.dim, self.layers = tabpfn, mode, k, dim, layers
        self.scratch = ScratchICL(k) if tabpfn is None else None
        if mode == "probe":
            self.probe = LayerProbe(dim, layers, k)
        if mode in ("proj", "probe"):
            self.register_buffer("mean", torch.zeros(1, dim))
            self.W = nn.Parameter(torch.zeros(dim, k), requires_grad=False)
        self.recompute = self.compile = False
        if mode == "raw":                                    # larger chunks than TabPFN's default (memory only)
            tabpfn.inference_chunk_cells, tabpfn.inference_col_chunk_size = 4 * 2048 * 768, 128

    def init_proj(self, X: torch.Tensor):
        if self.mode == "probe":
            self.probe.init_stats(X.float().unflatten(-1, (self.layers, self.dim)))
        mu, V = pca_basis(X[:, -self.dim:], self.k)
        self.mean.copy_(mu)
        self.W.data.copy_(V)

    def table(self, xc, xq):
        """B x N x D and B x M x D -> B x (N + M) x k"""
        if self.mode in ("proj", "probe"):
            x = torch.cat([xc, xq], 1).float()
            t = (x[..., -self.dim:] - self.mean) @ self.W
            return t + self.probe(x.unflatten(-1, (self.layers, self.dim))) if self.mode == "probe" else t
        if self.mode == "raw":
            return torch.cat([xc, xq], 1).float()
        out = []
        for c, q in zip(xc, xq):
            if self.layers > 1:
                c, q = (t.float().unflatten(-1, (self.layers, self.dim)) for t in (c, q))
                mu = c.mean(0)
                sd = (c - mu).square().mean((0, 2)).sqrt().clamp_min(1e-6)[:, None]
                c, q = (((t - mu) / sd).flatten(1) for t in (c, q))
            mu, V = pca_basis(c, self.k)
            out.append((torch.cat([c, q]).float() - mu) @ V)
        return torch.stack(out)

    def forward(self, xc, yc, xq, pos=None):
        """pos: B x M x 2, patch centres (y, x) of the query rows in patches; needed with query attention."""
        with torch.autocast(xc.device.type, enabled=False):
            x = self.table(xc, xq)
        if self.mix:
            assert pos is not None and pos.shape[:2] == xq.shape[:2], "query attention needs the patch positions"
            self.image.update(feat=xq[..., -self.dim:], pos=pos)
        z = self.classify(x, yc)
        if self.refiner is not None:
            with torch.autocast(xc.device.type, enabled=False):
                z = self.refiner(z, xc[..., -self.dim:], yc.bool(), xq[..., -self.dim:], pos)
        return z

    def classify(self, table, yc):
        """The network alone, on a finished table (B x (N + M) x columns, context rows first)."""
        x, y = table.float().transpose(0, 1), yc.float().transpose(0, 1)      # rows x episodes (x columns)
        if self.scratch is not None:
            out = self.scratch(x, y)
        else:
            import dataclasses

            po = dataclasses.replace(self.net.get_default_performance_options(),
                                     force_recompute_layer=self.recompute and self.training,
                                     enable_torch_compile=self.compile)
            if self.mode == "raw":                           # 8 times the cells: embed the rows in chunks in training too.
                self.net.training = False                    # This flag of the top module does nothing else; the result is
                                                             # the same, and those stages are frozen (no gradients kept)
            out = self.net(x, y, "multiclass", performance_options=po)
        out = out[..., :2].float()                           # log of the class votes, M x B x 2
        return (out[..., 1] - out[..., 0]).transpose(0, 1)   # sigmoid of this = renormalised p(fg)


def trainable_state(m: EpisodeModel) -> dict:
    keep = {n for n, p in m.named_parameters() if p.requires_grad}
    keep |= {"mean", "W"} if m.mode in ("proj", "probe") else set()
    keep |= {"probe.mean", "probe.scale"} if m.mode == "probe" else set()
    return {n: v.detach().cpu().clone() for n, v in m.state_dict().items() if n in keep}


ARMS = {  # arm: (input mode, train the projection, LoRA, pretrained TabPFN)
    "base": ("pca", False, False, True), "trnpca": ("proj", False, False, True),
    "A": ("proj", True, False, True), "B": ("pca", False, True, True), "C": ("proj", True, True, True),
    "raw": ("raw", False, False, True), "D": ("raw", False, True, True), "P": ("probe", True, True, True),
    "scratch": ("proj", True, False, False),
}


def parse_layers(s: str) -> list[int]:
    """'6,12,18' -> the intermediate layers of the probe (the last layer always comes on top)"""
    return [int(x) for x in s.split(",") if x]


def build_arm(arm: str, tabpfn_path: str | None, k: int = 128, r: int = 8, alpha: float = 8.0, dim: int = 1024,
              mix: int = 0, mix_use: str = "both", layers: int = 1, refine: int = 0):
    mode, train_w, lora, pretrained = ARMS[arm]
    net = load_tabpfn(tabpfn_path) if pretrained else None
    if lora:
        inject_lora(net, r, alpha)
    m = EpisodeModel(net, mode, k, dim, mix, mix_use, layers, refine)
    if train_w:
        m.W.requires_grad_(True)
    return m


def load_arm(ckpt: str, tabpfn_path: str) -> EpisodeModel:
    d = torch.load(ckpt, map_location="cpu", weights_only=True)
    c = d["cfg"]
    m = build_arm(c["arm"], tabpfn_path, c["k"], c["r"], c["alpha"], c["dim"], c.get("mix", 0),
                  c.get("mix_use", "both"), 1 + len(parse_layers(c.get("layers", ""))), c.get("refine", 0))
    missing, unexpected = m.load_state_dict(d["state"], strict=False)
    assert not unexpected, unexpected
    need = set(trainable_state(m))
    assert need == set(d["state"]), f"checkpoint does not match the arm: {need ^ set(d['state'])}"
    return m.eval()
