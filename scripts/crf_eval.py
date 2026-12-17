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


_INSID3 = {}


def insid3_crf(img, prob, repo="external/INSID3", size=640, device="cuda"):
    """INSID3's own boundary-band CRF (utils/refinement.py: init_crf + crf_refine, their settings, unchanged code),
    applied to OUR binary patch mask exactly like INSID3's _finalize_mask: binary mask upsampled to size x size,
    image resized to size x size, CRF decides only a ~10 px band around the boundary, result resized to the image."""
    if not _INSID3:
        sys.path.insert(0, os.path.abspath(repo))
        from utils.refinement import crf_refine, init_crf
        crf, band_px, p_core = init_crf(size, device)
        _INSID3.update(refine=crf_refine, crf=crf, band=band_px, p_core=p_core)
    H, W = prob.shape
    m = torch.from_numpy((prob >= 0.5).astype(np.float32))[None, None]
    m = (F.interpolate(m, size=(size, size), mode="bilinear", align_corners=False)[0, 0] > 0.5).to(device)
    x = torch.from_numpy(np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))).float().div(255)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = ((x.permute(2, 0, 1) - mean) / std)[None].to(device)
    out = _INSID3["refine"](_INSID3["crf"], _INSID3["band"], _INSID3["p_core"], x, m)
    out = F.interpolate(out.float()[None, None].cpu(), size=(H, W), mode="nearest")[0, 0].numpy()
    return out


def evaluate(run_dir, backend=dense_crf, suffix="_crf", note=None):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if cfg.get("external") or "root" not in cfg or not os.path.isdir(os.path.join(run_dir, "probs")):
        sys.exit(f"{run_dir}: no saved patch scores (external baseline, SegGPT/SAM3 or run without --save_probs)")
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
    out_dir = run_dir.rstrip("/") + suffix
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "episodes.jsonl"), "w") as f:
        for e in eps:
            gp = os.path.join(run_dir, "probs", f"{e.idx}.npy")
            if not os.path.exists(gp):
                sys.exit(f"{run_dir}: no saved scores for episode {e.idx} (run made before --save_probs?)")
            img, gt = ds.load(*e.query)
            grid = np.load(gp)
            prob = upsample(grid, gt.shape)
            before.add(e.cls, prob >= 0.5, gt)
            fi, fu, bi, bu = inter_union(backend(img, prob) >= 0.5, gt)
            iou = after.add_counts(e.cls, fi, fu, bi, bu)
            f.write(json.dumps({"idx": e.idx, "cls": e.cls, "iou": iou, "fg_i": fi, "fg_u": fu, "bg_i": bi,
                                "bg_u": bu}) + "\n")
    sb, sa = before.summary(), after.summary()
    if abs(sb["mIoU"] - summ_run["mIoU"]) > 0.05:  # float16 grids: tiny differences are fine
        sys.exit(f"{run_dir}: recomputed mIoU {sb['mIoU']:.2f} != run {summ_run['mIoU']:.2f}; nothing trusted")
    cfg.update({"run_name": cfg["run_name"] + suffix, "postprocess": {"crf": note or {"simplecrf": CRF},
                                                                     "from_run": run_dir}})
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1, default=str)
    json.dump(sa, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(f"{cfg['run_name']}: before {sb['mIoU']:.2f}  after {sa['mIoU']:.2f}  ({sa['mIoU'] - sb['mIoU']:+.2f})")
    return sb, sa


if __name__ == "__main__":
    import functools
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders or glob patterns (quoted patterns are expanded here)")
    ap.add_argument("--backend", default="simplecrf", choices=["simplecrf", "insid3"],
                    help="simplecrf: generic dense CRF on the score map; insid3: INSID3's boundary-band CRF (GPU)")
    ap.add_argument("--insid3_repo", default="external/INSID3")
    a = ap.parse_args()
    if a.backend == "insid3":
        backend = functools.partial(insid3_crf, repo=a.insid3_repo)
        suffix, note = "_insid3crf", {"insid3_band_crf": "utils/refinement.py init_crf/crf_refine, crf_size 640"}
    else:
        backend, suffix, note = dense_crf, "_crf", None
    runs = sorted({p for r in a.runs for p in (glob.glob(r) or [r])})
    for r in runs:
        if r.rstrip("/").endswith(("_crf", "_insid3crf")):   # output of an earlier pass, not a run
            continue
        try:
            evaluate(r, backend, suffix, note)
        except SystemExit as e:              # one bad run must not stop the others
            print(f"SKIPPED {e}")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {r}: {type(e).__name__}: {e}")
