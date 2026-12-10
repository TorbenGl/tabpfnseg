"""Run the OFFICIAL FROST code (github.com/jhpark-ai/FROST) on episodes exported by scripts/external_baseline.py.

    python scripts/drivers/frost_driver.py --frost_root external/FROST \
        --ckpt external/weights/dinov3_vitl16_pretrain_lvd1689m.pth \
        --episodes external/fss1000_val_1shot/episodes.json --pred_dir external/fss1000_val_1shot/pred_frost

Uses only FROST's public API from its README (build_frost, set_reference, set_target, segment). One mask per
episode is written to <pred_dir>/<idx>.png (0 / 255, query resolution). Existing predictions are skipped, so the
script can be restarted. Then score with: scripts/external_baseline.py score ... --pred_dir <pred_dir>.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--frost_root", required=True)
ap.add_argument("--ckpt", required=True, help="official DINOv3 ViT-L/16 LVD-1689M .pth (Meta release, not the HF one)")
ap.add_argument("--episodes", required=True)
ap.add_argument("--pred_dir", required=True)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

sys.path.insert(0, os.path.abspath(a.frost_root))
from frost import build_frost  # noqa: E402

eps = json.load(open(a.episodes))["episodes"]
os.makedirs(a.pred_dir, exist_ok=True)
model = build_frost(a.ckpt, device=a.device)
RESET = next((n for n in ("reset", "clear", "clear_reference", "clear_references", "reset_reference")
              if callable(getattr(model, n, None))), None)
rgb = lambda p: Image.open(p).convert("RGB")  # noqa: E731

t0, done = time.time(), 0
for e in eps:
    out = os.path.join(a.pred_dir, f"{e['idx']}.png")
    if os.path.exists(out):
        continue
    if len(e["supports"]) == 1:   # README 1-shot path
        s = e["supports"][0]
        m = model.segment_one(rgb(s["image"]), Image.open(s["mask"]), rgb(e["query"]["image"]))
    else:                         # README k-shot path; references must not leak into the next episode
        if RESET is None:
            sys.exit("FROST model has no reset method for k-shot; run: grep -n 'def ' external/FROST/frost/*.py")
        getattr(model, RESET)()
        for s in e["supports"]:
            model.set_reference(rgb(s["image"]), Image.open(s["mask"]))
        model.set_target(rgb(e["query"]["image"]))
        m = model.segment()
    m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
    Image.fromarray((m.astype(bool) * 255).astype(np.uint8)).save(out)
    done += 1
    if done % 50 == 0:
        print(f"[{done}] {(time.time() - t0) / done:.2f} s/ep", flush=True)
print(f"FROST done: {done} new predictions in {a.pred_dir}")
