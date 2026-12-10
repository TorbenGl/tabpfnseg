"""Run an OFFICIAL baseline (FROST or INSID3, their own code) on episodes exported by scripts/external_baseline.py.

    python scripts/drivers/run_official.py --method frost  --repo external/FROST \
        --ckpt external/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth \
        --episodes external/fss1000_val_1shot/episodes.json --pred_dir external/fss1000_val_1shot/pred_frost
    python scripts/drivers/run_official.py --method insid3 --repo external/INSID3 --crf 1 \
        --episodes external/fss1000_val_1shot/episodes.json --pred_dir external/fss1000_val_1shot/pred_insid3

Both repos expose the same public API (checked in their code, 2026-12-10):
    model.reset_state(); model.set_reference(image, mask) [once per shot]; model.set_target(image); model.segment()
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
ap.add_argument("--method", required=True, choices=["frost", "insid3"])
ap.add_argument("--repo", required=True)
ap.add_argument("--ckpt", default=None, help="FROST: Meta's DINOv3 ViT-L .pth (filename must keep the -<hash> suffix)")
ap.add_argument("--crf", type=int, default=1, help="INSID3: CRF mask refinement (paper setting)")
ap.add_argument("--episodes", required=True)
ap.add_argument("--pred_dir", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

eps = json.load(open(os.path.abspath(a.episodes)))["episodes"]
pred_dir = os.path.abspath(a.pred_dir)
os.makedirs(pred_dir, exist_ok=True)
repo = os.path.abspath(a.repo)
sys.path.insert(0, repo)
os.chdir(repo)  # INSID3 looks for its weights in ./pretrain

if a.method == "frost":
    from frost import build_frost
    model = build_frost(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", a.ckpt))
                        if a.ckpt and not os.path.isabs(a.ckpt) else a.ckpt, device=a.device)
else:
    from models import build_insid3
    model = build_insid3(mask_refiner="crf") if a.crf else build_insid3()
rgb = lambda p: Image.open(p).convert("RGB")  # noqa: E731

t0, done = time.time(), 0
for e in eps:
    out = os.path.join(pred_dir, f"{e['idx']}.png")
    if os.path.exists(out):
        continue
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
print(f"{a.method} done: {done} new predictions in {pred_dir}")
