"""SegPFN's own pipeline (support views, position-debiased branch, cluster smoothing, reference-guided correction, CRF)
with our tuned TabPFN in the place of its TabPFN. SegPFN is imported from its checkout (--segpfn), not copied.

    python -m tabpfnseg.meta.refine --episodes external/aqb_suim_val_1shot/episodes.json \
        --arms B=results_meta/mix_B_F1/best.pt,C=results_meta/mix_C_F1/best.pt --mix segpfn+B,B+C

Needs SegPFN's environment and the episodes exported by scripts/external_baseline.py. Sources of patch scores:
  segpfn       its unchanged classifier (control: must give the official scores)
  base         untuned TabPFN, one pass on each of SegPFN's four tables (2 feature branches x 2 context samples)
  <arm>        a tuned network on the same four tables; arms with a learned projection use the plain branch only
  own-<arm>    a tuned network on all rows of the original supports: no views, no debiased branch (as in evaluate.py)
  en-a+b       mean of the min-max scores
Refinements, written as <refinement>-<source>: none, cluster, full (cluster smoothing + guided correction), lp (label
propagation), lpfull (lp, then full). The CRF is slow (most of the time per image), so it runs only for the pairs in --crf,
written as <refinement>+crf-<source>: full+crf-segpfn is SegPFN as published, none+crf-segpfn its "crf-only". Output as in evaluate.py under the key "minmax", so scripts/meta_table.py and meta_ci.py read it.
Patch scores, clusters, seed prior and evidence are kept (patches/), so other refinements need no GPU model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from ..eval.metrics import Meter, inter_union
from .evaluate import minmax, propagate, safe_attention
from .model import build_arm, load_arm

MODES = ("none", "cluster", "full", "lp", "lpfull")


class Tuned:
    def __init__(self, model, device):
        self.model, self.device = model.to(device).eval(), device
        assert model.mode in ("pca", "proj") and model.layers == 1 and model.refiner is None, "SegPFN's tables are PCA tables: use an arm with PCA or a projection"
        if self.model.net is not None:                       # None: the small model without pretraining
            safe_attention(self.model.net)

    @torch.no_grad()
    def __call__(self, table: np.ndarray, y: np.ndarray, image=None) -> np.ndarray:
        """table: context rows first; image: features and positions of the query patches (query attention). Returns p(foreground) of the query rows."""
        if y.min() == y.max():
            return np.full(len(table) - len(y), float(y[0]), np.float32)
        x = torch.from_numpy(np.ascontiguousarray(table)).float().to(self.device)[None]
        if self.model.mix:
            f, p = (torch.from_numpy(np.ascontiguousarray(v)).float().to(self.device)[None] for v in image)
            self.model.image.update(feat=f, pos=p)
        with torch.autocast(self.device.split(":")[0], torch.bfloat16, enabled=self.device != "cpu"):
            z = self.model.classify(x, torch.from_numpy(y == 1).to(self.device)[None])[0]
        return torch.sigmoid(z).float().cpu().numpy()

    def columns(self, rows: np.ndarray) -> np.ndarray:
        """The learned projection of L2-normalised patch features."""
        m = self.model
        with torch.no_grad():
            return ((torch.from_numpy(rows).float().to(self.device) - m.mean) @ m.W).cpu().numpy()


def patch_probability(arm: Tuned, views, query_rows, idx, episode_id, own: bool = False, tables: dict | None = None) -> np.ndarray:
    """tables: the PCA tables of this episode, shared by the arms without a learned projection."""
    from segpfn.geometry import GRID
    from segpfn.tables import context_rows, normalize, project

    image = normalize(query_rows[0]), np.stack([idx // GRID, idx % GRID], 1) + 0.5
    y = np.concatenate([v.labels for v in views])
    size = [len(v.labels) for v in views]
    original = np.repeat([v.original for v in views], size)
    if own:
        contexts = [[np.flatnonzero(original)]]
    else:
        s = context_rows(y, np.repeat([v.group for v in views], size), original, episode_id)
        contexts = [s[:2], s[2:]]
    out = []
    for j, members in enumerate(contexts[:1] if arm.model.mode == "proj" else contexts):
        rows = np.concatenate([v.rows[j] for v in views])
        if arm.model.mode == "proj":
            xs, xq = arm.columns(normalize(rows)), arm.columns(normalize(query_rows[j]))
        else:
            if tables is None or j not in tables:
                xs, xq = project(rows, query_rows[j], original)
                if tables is not None:
                    tables[j] = xs, xq
            xs, xq = tables[j] if tables is not None else (xs, xq)
        out += [arm(np.concatenate([xs[m], xq]), y[m], image) for m in members]
    return np.mean(out, 0, dtype=np.float32)


def refine(p, mode, clusters, guidance, rows):
    """Patch scores after one refinement, before the CRF."""
    from segpfn.refinement import patch_scores

    if mode.startswith("lp"):
        p = propagate(p, rows)
    if mode in ("none", "lp"):
        return patch_scores(p)
    return patch_scores(p, clusters, None if mode == "cluster" else guidance)


@torch.inference_mode()
def run_episode(sp, arms, mixes, modes, crf, query, references, keep=None):
    """{"<refinement>[+crf]-<source>": boolean mask} for one episode, through SegPFN's steps in SegPFN.predict's order."""
    from segpfn.geometry import PATCH, Geometry, patch_sum, score_canvas
    from segpfn.refinement import cluster_labels
    from segpfn.tables import normalize
    from segpfn.views import digest, rgb_id

    geo = Geometry(*query.size)
    idx = np.flatnonzero(patch_sum(geo.valid_pixels()) >= PATCH ** 2 // 2)
    views, grids, ids = sp._support(references, "full", 255, None)
    names = ["segpfn", *arms, *("en-" + m for m in mixes)]
    if len(np.unique(np.concatenate([v.labels for v in views if v.original]))) < 2:
        return {k: np.zeros((query.height, query.width), bool) for k in [f"{m}-{n}" for m in modes for n in names] + list(crf)}
    episode_id = digest({"query": rgb_id(query), "references": ids})
    canvas = geo.canvas(query)
    feat, rgb = sp._encode(canvas)
    rows = feat.rows(idx)
    with torch.inference_mode(False):
        p = {"segpfn": sp._predict_patches(views, rows, geo.rgbxy(canvas)[idx] if len(references) > 1 else None, episode_id)}
    tables = {}
    for n, arm in arms.items():
        p[n] = patch_probability(arm, views, rows, idx, episode_id, own=n.startswith("own-"), tables=tables)
    for m in mixes:
        p["en-" + m] = np.mean([minmax(p[x]) for x in m.split("+")], 0, dtype=np.float32)
    x = torch.from_numpy(normalize(rows[0])).to(sp.device)
    clusters, guidance = cluster_labels(x), sp._guidance(grids, feat, rgb, idx)
    if keep:
        g = guidance if guidance is not None else (np.zeros(0), np.zeros(0))
        np.savez_compressed(keep, idx=idx.astype(np.int16), clusters=clusters.astype(np.int16), prior=g[0].astype(np.float16),
                            evidence=g[1].astype(np.float16), **{"p_" + n: v.astype(np.float16) for n, v in p.items() if n[:3] != "en-"})
    out = {}
    for n in names:
        for m in modes:
            mask = score_canvas(refine(p[n], m, clusters, guidance, x), idx) >= 0.5
            out[f"{m}-{n}"] = geo.restore(mask)
            if f"{m}+crf-{n}" in crf:
                out[f"{m}+crf-{n}"] = geo.restore(sp.crf(rgb, mask))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, help="episodes.json of scripts/external_baseline.py export")
    ap.add_argument("--arms", default="", help="name=checkpoint,... ; the name base = untuned; own-<name> see above")
    ap.add_argument("--mix", default="", help="averages, e.g. segpfn+B,B+C")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--crf", default="full+crf-segpfn", help="results that also need the CRF, e.g. full+crf-segpfn,none+crf-B")
    ap.add_argument("--segpfn", default=os.path.expanduser("~/tabpfnseg/external/SegPFN"))
    ap.add_argument("--tabpfn", default=os.path.join(os.environ.get("TABPFN_MODEL_CACHE_DIR", "checkpoints/tabpfn"),
                                                     "tabpfn-v3.5-20260909.safetensors"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results_meta_refine")
    a = ap.parse_args(argv)
    spec = json.load(open(a.episodes))
    assert spec["split"] != "test", "decisions are made on validation splits only"
    out = os.path.join(a.out, f"{spec['dataset']}_{spec['split']}_{spec['shots']}shot")
    if os.path.exists(os.path.join(out, "done.json")):
        print("[skip] finished:", out)
        return
    sys.path.insert(0, os.path.join(a.segpfn, "src"))
    from segpfn.model import SegPFN

    sp = SegPFN(os.path.join(a.segpfn, "weights"))
    arms, loaded = {}, {}
    for item in filter(None, a.arms.split(",")):
        name, _, path = item.partition("=")
        if path not in loaded:
            if path:
                seen = json.load(open(os.path.join(os.path.dirname(path), "config.json")))["cache"].split(",")
                assert spec["dataset"] not in map(os.path.basename, seen), f"{path} was trained on {spec['dataset']}"
            loaded[path] = Tuned(load_arm(path, a.tabpfn) if path else build_arm("base", a.tabpfn), str(sp.device))
        arms[name] = loaded[path]
    os.makedirs(os.path.join(out, "patches"), exist_ok=True)
    log = os.path.join(out, "episodes.jsonl")                  # one line per episode: a restart continues here
    lines = [x for x in open(log) if x.endswith("\n")] if os.path.exists(log) else []     # a killed job can leave half a line
    recs = [json.loads(x) for x in lines]
    have, t0, n = {r["idx"] for r in recs}, time.time(), 0
    rgb = lambda f: Image.open(f).convert("RGB")
    with open(log, "w") as f:
        f.writelines(lines)
        f.flush()
        for e in spec["episodes"][: a.limit]:
            if e["idx"] in have:
                continue
            gt = np.asarray(Image.open(e["query"]["mask"]).convert("L")) > 0
            refs = [(rgb(s["image"]), Image.open(s["mask"]).convert("L")) for s in e["supports"]]
            masks = run_episode(sp, arms, list(filter(None, a.mix.split(","))), a.modes.split(","), a.crf.split(","), rgb(e["query"]["image"]),
                                refs, os.path.join(out, "patches", f"{e['idx']}.npz"))
            assert set(a.crf.split(",")) <= set(masks), "unknown name in --crf"
            recs.append({"idx": e["idx"], "cls": e["cls"], "counts": {k: inter_union(m, gt) for k, m in masks.items()}})
            f.write(json.dumps(recs[-1]) + "\n")
            f.flush()
            n += 1
            if n % 10 == 0:
                print(f"{out} [{len(recs)}] {(time.time() - t0) / n:.2f} s/ep", flush=True)
    for k in recs[0]["counts"]:
        d, meter = os.path.join(out, k), Meter()
        os.makedirs(d, exist_ok=True)
        for r in recs:
            meter.add_counts(r["cls"], *r["counts"][k])
        with open(os.path.join(d, "episodes.jsonl"), "w") as f:
            f.writelines(json.dumps({"idx": r["idx"], "cls": r["cls"], "minmax": r["counts"][k]}) + "\n" for r in recs)
        json.dump({"minmax": meter.summary(), "config": vars(a)}, open(os.path.join(d, "summary.json"), "w"), indent=1)
        print(f"DONE {out} {k}: {meter.summary()['mIoU']:.2f}", flush=True)
    json.dump({"episodes": len(recs), "seconds": (time.time() - t0) / max(n, 1)}, open(os.path.join(out, "done.json"), "w"))


if __name__ == "__main__":
    main()
