"""Dense-CRF post-processing applied AFTER a run, from its saved patch-grid scores (no TabPFN/kNN rerun).

    python scripts/crf_eval.py results/<run_name> [results/<run2> ...]        # CPU, ~0.3 s per episode

For every episode: the saved grid scores (<run>/probs/<idx>.npy, after min-max if the run used it) are upsampled to
the query resolution exactly like the run did (bilinear), then
  * "before": thresholded at 0.5  -> must reproduce the run's own mIoU (checked, abort if not)
  * "after" : a fully connected CRF (Kraehenbuehl & Koltun 2011, SimpleCRF) on the image colours, then 0.5
and the "after" result is written as its own run <run_name>_crf/{summary.json, config.json, episodes.jsonl}, so the
tables show both rows. CRF settings are fixed library defaults (not tuned): 5 mean-field iterations, Gaussian kernel
sxy=3 compat=3, bilateral kernel sxy=80 srgb=13 compat=10, computed at long edge 640 px (as INSID3's crf_size).
Install: uv pip install SimpleCRF   (CPU, no CUDA). Its only Linux wheel needs glibc >= 2.39; on older systems
build the 0.2.1.1 sdist with one NumPy-2 fix (needs a C++ compiler, e.g. module load GCCcore/14.3.0):
    curl -sL -o s.tgz https://files.pythonhosted.org/packages/fe/0e/3a7b8ab1f0bade961d1bce85b152045b2962d706bd1feb2c61e129d5ed51/SimpleCRF-0.2.1.1.tar.gz
    tar xzf s.tgz && sed -i 's/NPY_IN_ARRAY/NPY_ARRAY_IN_ARRAY/g' SimpleCRF-0.2.1.1/*_python/*.cpp
    uv pip install ./SimpleCRF-0.2.1.1
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tabpfnseg.data.datasets import DEFAULT_EPISODES, build_dataset  # noqa: E402
from tabpfnseg.data.episodes import get_or_create_episodes  # noqa: E402
from tabpfnseg.eval.metrics import Meter, inter_union  # noqa: E402

CRF = {"iters": 5, "g_sxy": 3, "g_compat": 3, "b_sxy": 80, "b_srgb": 13, "b_compat": 10, "size": 640}


def upsample(grid, hw):
    t = torch.from_numpy(grid.astype(np.float32))[None, None]
    return F.interpolate(t, size=tuple(hw), mode="bilinear", align_corners=False)[0, 0].numpy()


def dense_crf(img, prob, c=CRF):
    """img uint8 HxWx3, prob HxW in [0,1] -> refined foreground indicator HxW (0/1 float).
    Backend: SimpleCRF's denseCRF (Kraehenbuehl & Koltun's implementation, prebuilt wheels, CPU)."""
    import denseCRF

    H, W = prob.shape
    s = min(1.0, c["size"] / max(H, W))
    h, w = max(1, round(H * s)), max(1, round(W * s))
    im = np.ascontiguousarray(np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR)))
    p = np.clip(upsample(prob, (h, w)), 1e-4, 1 - 1e-4)
    P = np.ascontiguousarray(np.stack([1 - p, p], -1).astype(np.float32))
    lab = denseCRF.densecrf(im, P, (float(c["b_compat"]), float(c["b_sxy"]), float(c["b_srgb"]),
                                    float(c["g_compat"]), float(c["g_sxy"]), float(c["iters"])))
    return upsample(lab.astype(np.float32), (H, W))


def evaluate(run_dir, backend=dense_crf):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if cfg.get("letterbox"):
        sys.exit(f"{run_dir}: letterbox runs are not supported (padding crop)")
    summ_run = json.load(open(os.path.join(run_dir, "summary.json")))
    ds = build_dataset(cfg["dataset"], cfg["root"], cfg["split"])
    n = cfg["episodes"] if cfg["episodes"] is not None else DEFAULT_EPISODES.get(cfg["dataset"])
    if cfg["dataset"] == "fss1000" and n == ds.num_images():
        n = None
    eps, _ = get_or_create_episodes(ds, cfg["shots"], n, cfg["seed"], cfg["episode_dir"], cfg["dedup_hamming"])
    eps = eps[cfg["start"]: (cfg["start"] + cfg["limit"]) if cfg["limit"] else None]
    before, after = Meter(), Meter()
    out_dir = run_dir.rstrip("/") + "_crf"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "episodes.jsonl"), "w") as f:
        for e in eps:
            gp = os.path.join(run_dir, "probs", f"{e.idx}.npy")
            if not os.path.exists(gp):
                sys.exit(f"{run_dir}: no saved scores for episode {e.idx} (run made before --save_probs?)")
            img, gt = ds.load(*e.query)
            prob = upsample(np.load(gp), gt.shape)
            before.add(e.cls, prob >= 0.5, gt)
            fi, fu, bi, bu = inter_union(backend(img, prob) >= 0.5, gt)
            iou = after.add_counts(e.cls, fi, fu, bi, bu)
            f.write(json.dumps({"idx": e.idx, "cls": e.cls, "iou": iou, "fg_i": fi, "fg_u": fu, "bg_i": bi,
                                "bg_u": bu}) + "\n")
    sb, sa = before.summary(), after.summary()
    if abs(sb["mIoU"] - summ_run["mIoU"]) > 0.05:  # float16 grids: tiny differences are fine
        sys.exit(f"{run_dir}: recomputed mIoU {sb['mIoU']:.2f} != run {summ_run['mIoU']:.2f}; nothing trusted")
    cfg.update({"run_name": cfg["run_name"] + "_crf", "postprocess": {"dense_crf": CRF, "from_run": run_dir}})
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1, default=str)
    json.dump(sa, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(f"{cfg['run_name']}: before {sb['mIoU']:.2f}  after CRF {sa['mIoU']:.2f}  ({sa['mIoU'] - sb['mIoU']:+.2f})")
    return sb, sa


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    for r in ap.parse_args().runs:
        if r.rstrip("/").endswith("_crf"):   # output of an earlier pass, not a run
            continue
        try:
            evaluate(r)
        except SystemExit as e:              # one bad run must not stop the others
            print(f"SKIPPED {e}")
