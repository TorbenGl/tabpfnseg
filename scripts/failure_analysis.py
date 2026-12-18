"""Failure analysis of a finished run from its saved patch scores (CPU, no rerun, no GPU).

    python scripts/failure_analysis.py --run results_xdomain/<tabpfn run> [--ref results_xdomain/<knn run>] \
        [--out results_failure] [--gallery 20]

Per episode (query mask used for ANALYSIS only, never by a method):
  (a) ranking vs threshold   patch AUROC of the saved scores against the query mask on the patch grid; IoU at the
                             run's 0.5 threshold vs the best possible threshold for this query ("oracle threshold",
                             0.05..0.95). High AUROC + low IoU = calibration / threshold failure; low AUROC = the
                             scores do not separate the object (features / context failure).
  (b) paired vs --ref        IoU(run) - IoU(ref) on the identical episode (e.g. TabPFN vs kNN on the same table).
  (c) object properties      query fg share, support fg share, size ratio query/support, number of connected
                             components, boundary share (thin / fragmented objects), from the masks only.
  (d) resolution ceiling     oracle grid: the query mask area-pooled to the run's patch grid and upsampled exactly like
                             the scores -> the IoU no method on this grid can exceed (per episode).
  (f) context composition    foreground share of the context rows (logged by the run).
  failure type               empty (predicted nothing), full (> 90 % of the image), miss (recall < 0.5),
                             bleed (precision < 0.5), partial (both >= 0.5 but IoU < 0.5), ok (IoU >= 0.5).
Outputs <out>/<run name>/: episodes.csv (one row per episode), summary.md (the tables below), gallery/ (worst
episodes: image | ground truth | run scores | ref scores, scores as a heat map with the 0.5 contour).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tabpfnseg.data.datasets import DEFAULT_EPISODES, build_dataset  # noqa: E402
from tabpfnseg.data.episodes import get_or_create_episodes, load_episodes  # noqa: E402

FAIL = 0.2   # an episode with IoU < 0.2 counts as a failure


def auroc(p, y):
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def iou(pred, gt):
    u = (pred | gt).sum()
    return float((pred & gt).sum() / u) if u else 1.0


def up(grid, hw):
    t = torch.from_numpy(np.ascontiguousarray(grid, dtype=np.float32))[None, None]
    return F.interpolate(t, size=tuple(hw), mode="bilinear", align_corners=False)[0, 0].numpy()


def pool(mask, ghw, input_hw):
    """Query mask -> fg fraction per patch, as the builder does it (resize to the input size, area pooling)."""
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    m = F.interpolate(m, size=input_hw, mode="bilinear", align_corners=False)
    return F.adaptive_avg_pool2d(m, ghw)[0, 0].numpy()


def shape_stats(mask):
    from scipy.ndimage import binary_erosion, label

    a = int(mask.sum())
    if a == 0:
        return 0, 0.0
    n = label(mask)[1]
    boundary = a - int(binary_erosion(mask).sum())
    return n, boundary / a


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    recs = {}
    for line in open(os.path.join(run_dir, "episodes.jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        recs[r["idx"]] = r
    return cfg, recs


def episodes_of(cfg):
    ds = build_dataset(cfg["dataset"], cfg["root"], cfg["split"])
    if cfg.get("episode_file") and os.path.exists(cfg["episode_file"]):
        eps, _ = load_episodes(cfg["episode_file"])
    else:
        n = cfg["episodes"] if cfg["episodes"] is not None else DEFAULT_EPISODES.get(cfg["dataset"])
        if cfg["dataset"] == "fss1000" and n == ds.num_images():
            n = None
        eps, _ = get_or_create_episodes(ds, cfg["shots"], n, cfg["seed"], cfg["episode_dir"], cfg["dedup_hamming"])
    eps = eps[cfg["start"]: (cfg["start"] + cfg["limit"]) if cfg["limit"] else None]
    return ds, eps


def heat(img, p, size=256):
    """Image blended with the score map (red = high), 0.5 contour in white."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    hw = (max(1, round(h * s)), max(1, round(w * s)))
    im = np.asarray(Image.fromarray(img).resize(hw[::-1], Image.BILINEAR)).astype(np.float32)
    if p is None:
        return im.astype(np.uint8)
    q = np.clip(up(p, hw) if p.shape != hw else p, 0, 1)
    out = im * 0.45
    out[..., 0] += 255 * q * 0.55
    out[..., 2] += 255 * (1 - q) * 0.25
    m = q >= 0.5
    edge = m ^ np.pad(m, 1, mode="edge")[1:-1, 2:] | m ^ np.pad(m, 1, mode="edge")[2:, 1:-1]
    out[edge] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


def bins(rows, key, edges, labels):
    out = []
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        sel = [r for r in rows if lo <= r[key] < hi]
        if sel:
            out.append((lab, len(sel), np.mean([r["iou"] for r in sel]),
                        np.mean([r["iou"] < FAIL for r in sel]) * 100,
                        np.mean([r["d_ref"] for r in sel]) if "d_ref" in sel[0] else float("nan"),
                        np.mean([r["oracle_grid"] for r in sel])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", default=None, help="paired run on the same episodes (e.g. kNN on the same table)")
    ap.add_argument("--out", default="results_failure")
    ap.add_argument("--gallery", type=int, default=20)
    a = ap.parse_args()

    cfg, recs = load_run(a.run)
    rcfg, rrecs = load_run(a.ref) if a.ref else (None, {})
    if a.ref and rcfg.get("episode_file") != cfg.get("episode_file"):
        sys.exit("run and ref use different episode files - not paired")
    ds, eps = episodes_of(cfg)
    name = os.path.basename(a.run.rstrip("/"))
    out = os.path.join(a.out, name)
    os.makedirs(os.path.join(out, "gallery"), exist_ok=True)
    long_side = cfg["img_size"]
    patch = 8 if cfg.get("backbone") == "dummy" else 16   # DINOv3 /16 (dummy smoke-test backbone: 8)
    rows = []
    for k, e in enumerate(eps):
        if e.idx not in recs:
            continue
        gp = os.path.join(a.run, "probs", f"{e.idx}.npy")
        if not os.path.exists(gp):
            sys.exit(f"no saved scores for episode {e.idx}: run made without --save_probs")
        img, gt = ds.load(*e.query)
        gt = gt.astype(bool)
        grid = np.load(gp).astype(np.float32)
        ghw = grid.shape
        H, W = gt.shape
        input_hw = (ghw[0] * patch, ghw[1] * patch) if cfg.get("native_aspect") else (long_side, long_side)
        prob = up(grid, (H, W))
        pred = prob >= 0.5
        r = {"idx": e.idx, "cls": e.cls, "iou": iou(pred, gt)}
        # (a) ranking vs threshold
        yq = pool(gt, ghw, input_hw) >= 0.5
        r["auroc"] = auroc(grid.ravel(), yq.ravel())
        ths = np.linspace(0.05, 0.95, 19)
        best = max(ths, key=lambda t: iou(prob >= t, gt))
        r["oracle_thr"], r["oracle_thr_iou"] = float(best), iou(prob >= best, gt)
        # (d) resolution ceiling
        r["oracle_grid"] = iou(up(pool(gt, ghw, input_hw), (H, W)) >= 0.5, gt)
        # (c) object properties
        r["q_fg"] = float(gt.mean())
        sup_fg = [float(ds.load(*sp)[1].astype(bool).mean()) for sp in e.supports]
        r["s_fg"] = float(np.mean(sup_fg))
        r["size_ratio"] = r["q_fg"] / max(r["s_fg"], 1e-6)
        r["n_comp"], r["boundary_share"] = shape_stats(gt)
        # failure type
        tp, pa = (pred & gt).sum(), pred.sum()
        rec_, prec = tp / max(gt.sum(), 1), tp / max(pa, 1)
        r["pred_fg"] = float(pred.mean())
        r["recall"], r["precision"] = float(rec_), float(prec)
        r["type"] = ("ok" if r["iou"] >= 0.5 else "empty" if pa == 0 else "full" if r["pred_fg"] > 0.9
                     else "miss" if rec_ < 0.5 else "bleed" if prec < 0.5 else "partial")
        # (f) context composition, (b) paired
        r["ctx_fg"] = float(recs[e.idx].get("ctx_fg_rate", float("nan")))
        if a.ref and e.idx in rrecs:
            rp = os.path.join(a.ref, "probs", f"{e.idx}.npy")
            r["ref_iou"] = (iou(up(np.load(rp).astype(np.float32), (H, W)) >= 0.5, gt) if os.path.exists(rp)
                            else float(rrecs[e.idx]["iou"]))
            r["d_ref"] = r["iou"] - r["ref_iou"]
        rows.append(r)
        if (k + 1) % 50 == 0:
            print(f"[{k + 1}/{len(eps)}]", flush=True)

    keys = list(rows[0].keys())
    with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- summary
    I = np.array([r["iou"] for r in rows])
    fail = [r for r in rows if r["iou"] < FAIL]
    L = [f"# Failure analysis: {name}", "",
         f"{len(rows)} episodes, {cfg['dataset']} {cfg['split']} {cfg['shots']}-shot, method {cfg['method']}"
         + (f", ref {os.path.basename(a.ref.rstrip('/'))}" if a.ref else ""), "",
         "Episode IoU (mean over episodes, not the class-averaged mIoU):", "",
         f"- mean {I.mean() * 100:.1f}, median {np.median(I) * 100:.1f}; failures (IoU < {FAIL}): "
         f"{len(fail)} ({len(fail) / len(rows) * 100:.0f} %); IoU >= 0.5: {np.mean(I >= 0.5) * 100:.0f} %", ""]
    au = np.array([r["auroc"] for r in rows])
    L += ["## (a) Ranking vs threshold", "",
          f"- patch AUROC: mean {np.nanmean(au):.3f}, median {np.nanmedian(au):.3f}",
          f"- IoU at 0.5: {I.mean() * 100:.1f} -> best threshold per query (oracle, analysis only): "
          f"{np.mean([r['oracle_thr_iou'] for r in rows]) * 100:.1f}",
          "- failures by AUROC (do the scores rank the object above the background?):", "",
          "| AUROC of the failed episode | episodes | share of failures | mean oracle-threshold IoU |",
          "| --- | --- | --- | --- |"]
    for lo, hi, lab in [(0.9, 1.01, ">= 0.9 (ranking fine -> threshold / calibration)"),
                        (0.75, 0.9, "0.75-0.9 (weak ranking)"), (0, 0.75, "< 0.75 (scores do not separate)")]:
        sel = [r for r in fail if lo <= r["auroc"] < hi]
        if sel:
            L.append(f"| {lab} | {len(sel)} | {len(sel) / max(len(fail), 1) * 100:.0f} % | "
                     f"{np.mean([r['oracle_thr_iou'] for r in sel]) * 100:.1f} |")
    nan_au = [r for r in fail if not np.isfinite(r["auroc"])]
    if nan_au:
        L.append(f"| undefined (object smaller than one patch on the grid) | {len(nan_au)} | "
                 f"{len(nan_au) / len(fail) * 100:.0f} % | — |")
    types = {}
    for r in rows:
        types.setdefault(r["type"], []).append(r)
    L += ["", "## Failure types (all episodes)", "", "| type | episodes | share | mean IoU |", "| --- | --- | --- | --- |"]
    for t in ["ok", "partial", "miss", "bleed", "empty", "full"]:
        if t in types:
            L.append(f"| {t} | {len(types[t])} | {len(types[t]) / len(rows) * 100:.0f} % | "
                     f"{np.mean([r['iou'] for r in types[t]]) * 100:.1f} |")
    L += ["", "miss = predicted less than half of the object, bleed = less than half of the prediction is object, "
          "partial = both >= 0.5 but IoU < 0.5, empty = nothing predicted, full = > 90 % of the image.", ""]
    G = np.array([r["oracle_grid"] for r in rows])
    L += ["## (d) Resolution ceiling (oracle grid)", "",
          f"- mean oracle-grid IoU {G.mean() * 100:.1f}; episodes with ceiling < 0.5: {np.mean(G < 0.5) * 100:.0f} %; "
          f"failures with ceiling < 0.5: {np.mean([r['oracle_grid'] < 0.5 for r in fail]) * 100 if fail else 0:.0f} %",
          ""]
    hdr = "| bin | episodes | mean IoU | failures | IoU − ref | oracle grid |\n| --- | --- | --- | --- | --- | --- |"
    L += ["## (c) Object properties", "", "Query foreground share:", "", hdr]
    for b in bins(rows, "q_fg", [0, .01, .05, .15, .4, 1.01], ["< 1 %", "1–5 %", "5–15 %", "15–40 %", "> 40 %"]):
        L.append(f"| {b[0]} | {b[1]} | {b[2] * 100:.1f} | {b[3]:.0f} % | {b[4] * 100:+.1f} | {b[5] * 100:.1f} |")
    L += ["", "Size ratio query / support foreground:", "", hdr]
    for b in bins(rows, "size_ratio", [0, .25, .5, 2, 4, 1e9], ["< 1/4", "1/4–1/2", "1/2–2", "2–4", "> 4"]):
        L.append(f"| {b[0]} | {b[1]} | {b[2] * 100:.1f} | {b[3]:.0f} % | {b[4] * 100:+.1f} | {b[5] * 100:.1f} |")
    L += ["", "Connected components of the query object:", "", hdr]
    for b in bins(rows, "n_comp", [0, 1.5, 3.5, 10.5, 1e9], ["1", "2–3", "4–10", "> 10"]):
        L.append(f"| {b[0]} | {b[1]} | {b[2] * 100:.1f} | {b[3]:.0f} % | {b[4] * 100:+.1f} | {b[5] * 100:.1f} |")
    L += ["", "Boundary share (boundary pixels / object pixels; high = thin or fragmented):", "", hdr]
    for b in bins(rows, "boundary_share", [0, .01, .03, .1, 1.01], ["< 1 %", "1–3 %", "3–10 %", "> 10 %"]):
        L.append(f"| {b[0]} | {b[1]} | {b[2] * 100:.1f} | {b[3]:.0f} % | {b[4] * 100:+.1f} | {b[5] * 100:.1f} |")
    L += ["", "## (f) Context foreground share", "", hdr]
    for b in bins(rows, "ctx_fg", [0, .01, .05, .15, .4, 1.01], ["< 1 %", "1–5 %", "5–15 %", "15–40 %", "> 40 %"]):
        L.append(f"| {b[0]} | {b[1]} | {b[2] * 100:.1f} | {b[3]:.0f} % | {b[4] * 100:+.1f} | {b[5] * 100:.1f} |")
    if a.ref:
        D = np.array([r["d_ref"] for r in rows])
        L += ["", "## (b) Paired with ref (same episodes)", "",
              f"- mean IoU − ref {D.mean() * 100:+.1f}; run better by > 10: {np.mean(D > .1) * 100:.0f} %, "
              f"worse by > 10: {np.mean(D < -.1) * 100:.0f} %, both fail: "
              f"{np.mean([(r['iou'] < FAIL) and (r['ref_iou'] < FAIL) for r in rows]) * 100:.0f} %, "
              f"only run fails: {np.mean([(r['iou'] < FAIL) and (r['ref_iou'] >= FAIL) for r in rows]) * 100:.0f} %, "
              f"only ref fails: {np.mean([(r['iou'] >= FAIL) and (r['ref_iou'] < FAIL) for r in rows]) * 100:.0f} %",
              "- failure types where the run is worse by > 10: "
              + ", ".join(f"{t} {sum(1 for r in rows if r['d_ref'] < -.1 and r['type'] == t)}"
                          for t in ["partial", "miss", "bleed", "empty", "full", "ok"])]
        per = {}
        for r in rows:
            per.setdefault(r["cls"], []).append(r["d_ref"])
        worst = sorted(per.items(), key=lambda kv: np.mean(kv[1]))[:8]
        L += ["- classes where the run loses most to ref (mean episode IoU difference): "
              + ", ".join(f"{c} {np.mean(v) * 100:+.1f} (n={len(v)})" for c, v in worst)]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------------------------------------------------------- gallery of the worst episodes
    by = {r["idx"]: r for r in rows}
    worst = sorted(rows, key=lambda r: (r["d_ref"] if a.ref else r["iou"]))[: a.gallery]
    epi = {e.idx: e for e in eps}
    for rank, r in enumerate(worst):
        e = epi[r["idx"]]
        img, gt = ds.load(*e.query)
        sup_img, sup_m = ds.load(*e.supports[0])
        p = np.load(os.path.join(a.run, "probs", f"{e.idx}.npy")).astype(np.float32)
        rp = os.path.join(a.ref, "probs", f"{e.idx}.npy") if a.ref else None
        q = np.load(rp).astype(np.float32) if rp and os.path.exists(rp) else None
        tiles = [heat(sup_img, sup_m.astype(np.float32)), heat(img, gt.astype(np.float32)), heat(img, p),
                 heat(img, q) if a.ref else None]
        tiles = [t for t in tiles if t is not None]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 4), (0, 0))) for t in tiles]
        Image.fromarray(np.concatenate(tiles, 1)).save(os.path.join(
            out, "gallery", f"{rank:02d}_ep{e.idx}_{str(e.cls).replace('/', '-')}_iou{r['iou'] * 100:.0f}"
            + (f"_ref{r['ref_iou'] * 100:.0f}" if a.ref else "") + ".png"))
    print(f"-> {out}/summary.md, episodes.csv, gallery/ (support+mask | query+GT | run scores"
          + (" | ref scores)" if a.ref else ")"))


if __name__ == "__main__":
    main()
