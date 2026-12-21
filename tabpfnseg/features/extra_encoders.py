"""Additional frozen vision foundation models (VFMs) whose patch features are appended to the DINOv3 table.

Idea (2026-12-21): TabPFN tolerates heterogeneous columns (6-layer table: kNN -18.7, TabPFN -1.9 at 1-shot), so a
table built from several encoders that see different things might help TabPFN where kNN cannot use it.

Every encoder returns a C x h x w grid for an uint8 H x W x 3 image covering the WHOLE image; FeatureBuilder
resamples it (bilinear) to the DINOv3 working grid and L2-normalises it like the DINOv3 block. Nothing is trained.

  siglip2   google/siglip2-large-patch16-512   language-aligned (semantics), 1024-d, fixed 512 px square input
                                               (32 x 32 grid; aspect ratio not kept, as in its pretraining)
  sam       facebook/sam-vit-large             SAM image encoder neck (boundaries / objectness), 256-d,
                                               long side 1024 + padding as in SAM; the padding is cropped
  dummyx    random projection of 16 x 16 cell colours, 8-d (CPU smoke tests only)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float() / 255.0


class Siglip2Encoder:
    name, repo, size = "siglip2", "google/siglip2-large-patch16-512", 512

    def __init__(self, device="cuda", dtype=torch.bfloat16):
        from transformers import AutoModel

        m = AutoModel.from_pretrained(self.repo, torch_dtype=dtype)
        if "Siglip2" in type(m).__name__:
            raise RuntimeError(f"{self.repo} loaded as {type(m).__name__} (NaFlex API); use a fixed-resolution checkpoint")
        self.model = m.vision_model.to(device).eval()
        vc = m.config.vision_config
        self.dim, self.patch = vc.hidden_size, vc.patch_size
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def grid(self, img: np.ndarray) -> torch.Tensor:
        S = self.size
        x = F.interpolate(_to_tensor(img), size=(S, S), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - 0.5) / 0.5).to(self.device, self.dtype)
        t = self.model(pixel_values=x).last_hidden_state[0]       # N x C (patch tokens, no CLS in SigLIP)
        g = S // self.patch
        return t.T.reshape(-1, g, g).float()


class SamEncoder:
    name, repo, size = "sam", "facebook/sam-vit-large", 1024

    def __init__(self, device="cuda", dtype=torch.float32):
        from transformers import SamModel

        self.model = SamModel.from_pretrained(self.repo).to(device).eval()
        self.dim, self.patch = 256, 16
        self.device = device

    @torch.no_grad()
    def grid(self, img: np.ndarray) -> torch.Tensor:
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        x = F.interpolate(_to_tensor(img), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = F.pad(x, (0, self.size - nw, 0, self.size - nh))      # SAM pads the normalised image with 0
        emb = self.model.get_image_embeddings(pixel_values=x.to(self.device))[0]   # 256 x 64 x 64
        gh, gw = math.ceil(nh / self.patch), math.ceil(nw / self.patch)
        return emb[:, :gh, :gw].float()


class DummyExtra:
    name = "dummyx"

    def __init__(self, device="cpu", dtype=None):
        g = torch.Generator().manual_seed(1)
        self.proj = torch.randn(3, 8, generator=g)
        self.dim, self.device = 8, device

    @torch.no_grad()
    def grid(self, img: np.ndarray) -> torch.Tensor:
        h, w = img.shape[:2]
        x = F.adaptive_avg_pool2d(_to_tensor(img), (max(1, h // 16), max(1, w // 16)))[0]  # 3 x h' x w'
        return torch.tanh(torch.einsum("chw,cd->dhw", x, self.proj)).to(self.device)


EXTRA_ENCODERS = {"siglip2": Siglip2Encoder, "sam": SamEncoder, "dummyx": DummyExtra}


def build_extra_encoders(names: str, device: str) -> list:
    out = []
    for n in [s for s in (names or "").split(",") if s]:
        if n not in EXTRA_ENCODERS:
            raise ValueError(f"unknown extra encoder {n}; choose from {sorted(EXTRA_ENCODERS)}")
        out.append(EXTRA_ENCODERS[n](device=device))
    return out
