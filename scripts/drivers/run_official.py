"""Run an OFFICIAL baseline (FROST, Where to Cut?, INSID3 or SegPFN, their own code) on episodes exported by scripts/external_baseline.py.

    python scripts/drivers/run_official.py --method frost  --repo external/FROST \
        --ckpt external/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
        --episodes external/fss1000_val_1shot/episodes.json --pred_dir external/fss1000_val_1shot/pred_frost
    python scripts/drivers/run_official.py --method insid3 --repo external/INSID3 --crf 1 \
        --episodes external/fss1000_val_1shot/episodes.json --pred_dir external/fss1000_val_1shot/pred_insid3

SegPFN (2026-12-11): model = SegPFN(weights); model.predict(query, [(image, mask), ...], mode=...) -> bool mask.
FROST and INSID3 expose the same public API (checked in their code, 2026-12-10):
    model.reset_state(); model.set_reference(image, mask) [once per shot]; model.set_target(image); model.segment()
"Where to Cut?" (adaptive, arXiv 2611.35977) is built on FROST: same API, same checkpoint, same environment.
Settings are the papers' defaults (DINOv3 ViT-L/16, 1024 px; INSID3 with CRF as in its paper). One mask per episode
-> <pred_dir>/<idx>.png (0/255). Existing predictions are skipped, so the script can be restarted.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["frost", "adaptive", "insid3", "segpfn"])
ap.add_argument("--repo", required=True)
ap.add_argument("--ckpt", default=None, help="FROST: Meta's DINOv3 ViT-L .pth (filename must keep the -<hash> suffix)")
ap.add_argument("--crf", type=int, default=1, help="INSID3: CRF mask refinement (paper setting)")
ap.add_argument("--segpfn_mode", default="full", choices=["full", "no-refinement", "crf-only"],
                help="SegPFN: full (paper), no-refinement (no FoRIS correction), crf-only (TabPFN + min-max + CRF)")
ap.add_argument("--weights", default=None, help="SegPFN: weights folder (default <repo>/weights)")
ap.add_argument("--episodes", required=True)
ap.add_argument("--pred_dir", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

eps = json.load(open(os.path.abspath(a.episodes)))["episodes"]
pred_dir = os.path.abspath(a.pred_dir)
os.makedirs(pred_dir, exist_ok=True)
repo = os.path.abspath(a.repo)
ckpt = os.path.abspath(a.ckpt) if a.ckpt else None  # resolve before chdir
sys.path.insert(0, repo)
os.chdir(repo)  # INSID3 looks for its weights in ./pretrain

if a.method == "frost":
    from frost import build_frost
    model = build_frost(ckpt, device=a.device)
elif a.method == "adaptive":
    from model import build_frost
    model = build_frost(ckpt, device=a.device)
elif a.method == "insid3":
    from models import build_insid3
    model = build_insid3(mask_refiner="crf") if a.crf else build_insid3()
else:
    sys.path.insert(0, os.path.join(repo, "src"))
    from segpfn.model import SegPFN
    model = SegPFN(os.path.abspath(a.weights) if a.weights else os.path.join(repo, "weights"))
rgb = lambda p: Image.open(p).convert("RGB")  # noqa: E731

t0, done = time.time(), 0
for e in eps:
    out = os.path.join(pred_dir, f"{e['idx']}.png")
    if os.path.exists(out):
        continue
    if a.method == "segpfn":  # stateless API: predict(query, [(image, mask), ...]); masks are 0/255
        refs = [(rgb(s["image"]), Image.open(s["mask"]).convert("L")) for s in e["supports"]]
        m = model.predict(rgb(e["query"]["image"]), refs, mode=a.segpfn_mode, foreground_value=255)
    else:
        model.reset_state()  # references must not leak into the next episode
        for s in e["supports"]:
            model.set_reference(rgb(s["image"]), Image.open(s["mask"]))
        model.set_target(rgb(e["query"]["image"]))
        m = model.segment()
    m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
    m = np.squeeze(m)
    Image.fromarray(((m > 0.5) * 255).astype(np.uint8)).save(out)
    done += 1
    if done % 50 == 0:
        print(f"[{done}] {(time.time() - t0) / done:.2f} s/ep", flush=True)
mem = ""
try:
    import torch
    if torch.cuda.is_available():
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB"
except ImportError:
    pass
print(f"{a.method} done: {done} new predictions in {pred_dir} "
      f"({(time.time() - t0) / max(done, 1):.2f} s/ep{mem})")
