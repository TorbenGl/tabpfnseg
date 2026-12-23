"""Score many arms on the same episodes and the same features (full grids, mIoU at the original resolution).

    python -m tabpfnseg.meta.evaluate --dataset aqb_suim --split val --shots 1 --episodes 300 \
        --arms knn,base,trnpca,results_meta/fss_B/best.pt --out results_meta_eval

`--arms`: knn (raw features), base (untuned TabPFN, PCA per episode), trnpca / knn_trnpca (frozen PCA of the training
patches, taken from --proj_from), a checkpoint path, or knn@<checkpoint> (kNN on that arm's learned projection).
Every arm is reported at a raw 0.5 threshold and after min-max per query (as the recipe). Patch AUROC = ranking only.
--control same_image: no support image; one half of the query's patches is the context, the other half is scored
(8 x 8 patch blocks, so context and query cells are rarely neighbours).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ..data.datasets import build_dataset
from ..data.episodes import get_or_create_episodes
from ..eval.metrics import Meter, inter_union
from ..methods.heads import KNNHead
from ..run import provenance
from .model import build_arm, load_arm
from .train import auroc


def arm_name(spec: str) -> str:
    pre, _, path = spec.rpartition("@")
    if not path.endswith(".pt"):
        return spec
    name = os.path.basename(os.path.dirname(path))
    return (pre + "@" if pre else "") + name + ("" if path.endswith("best.pt") else "_last")


class Predictor:
    def __init__(self, spec: str, a, dim: int):
        self.knn = spec.startswith("knn")
        self.name, self.dev = arm_name(spec), a.device
        path = spec.rpartition("@")[2]
        self.model = None
        if spec == "knn":
            return
        if path.endswith(".pt"):
            self.model = load_arm(path, a.tabpfn)
        else:
            arm = "trnpca" if spec.endswith("trnpca") else spec
            self.model = build_arm(arm, a.tabpfn, a.k, dim=dim)
            if arm == "trnpca":                            # deterministic: rebuilt from the training cache
                from .cache import CachedPairs

                X = CachedPairs(a.proj_from).sample_rows(np.random.default_rng(0), 65536)
                self.model.init_proj(torch.from_numpy(X).float())
        self.model.to(a.device).eval()

    @torch.no_grad()
    def __call__(self, xc, yc, xq):
        if bool(yc.all()) or not bool(yc.any()):
            return np.full(len(xq), float(yc[0]), np.float32)
        if self.knn:
            if self.model is not None:
                t = self.model.table(xc[None], xq[None])[0]
                xc, xq = t[: len(xc)], t[len(xc):]
            return KNNHead(device=self.dev).fit_predict(xc.cpu().numpy(), yc.cpu().numpy(), xq.cpu().numpy())
        with torch.autocast(self.dev.split(":")[0], torch.bfloat16, enabled=self.dev != "cpu"):
            z = self.model(xc[None], yc[None], xq[None])[0]
        return torch.sigmoid(z).cpu().numpy()


def minmax(p):
    return (p - p.min()) / max(float(p.max() - p.min()), 1e-6)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dedup_hamming", type=int, default=2)
    ap.add_argument("--episode_dir", default="episodes")
    ap.add_argument("--root", default=os.environ.get("TABPFNSEG_DATA", "datasets"))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--proj_from", default="cache/fss_trn")
    ap.add_argument("--control", default="none", choices=["none", "same_image"])
    ap.add_argument("--tabpfn", default=os.path.join(os.environ.get("TABPFN_MODEL_CACHE_DIR", "checkpoints/tabpfn"),
                                                     "tabpfn-v3.5-20260909.safetensors"))
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--backbone", default="dinov3_l")
    ap.add_argument("--img_size", type=int, default=1024)
    ap.add_argument("--out", default="results_meta_eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    assert a.split != "test", "decisions are made on validation splits only"
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec

    tag = f"{a.dataset}_{a.split}_{a.shots}shot" + ("" if a.control == "none" else f"_{a.control}")
    todo = [s for s in a.arms.split(",") if not os.path.exists(os.path.join(a.out, tag, arm_name(s), "summary.json"))]
    if not todo:
        print("[skip] nothing to do for", tag)
        return
    ds = build_dataset(a.dataset, a.root, a.split)
    n = None if a.episodes == ds.num_images() else a.episodes
    eps, path = get_or_create_episodes(ds, a.shots, n, a.seed, a.episode_dir, a.dedup_hamming)
    eps = eps[: a.limit]
    fb = FeatureBuilder(build_backbone(a.backbone, a.device), FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"),
                        a.img_size, native=True, cache_size=32)
    arms = [Predictor(s, a, fb.dim) for s in todo]
    print(f"{tag}: {len(eps)} episodes from {path}; arms {[x.name for x in arms]}", flush=True)
    recs = {x.name: [] for x in arms}
    grids = {x.name: {} for x in arms}
    t0 = time.time()
    for n_done, ep in enumerate(eps, 1):
        img, gt = ds.load(*ep.query)
        fq = fb.features(img, ep.query[0])
        D, H, W = fq.shape
        yq = fb.mask_fraction(gt).numpy().reshape(-1) >= 0.5
        Xq = fq.reshape(D, -1).T
        if a.control == "same_image":
            rng = np.random.default_rng([a.seed, ep.idx])
            block = rng.random((H // 8 + 1, W // 8 + 1)) < 0.5
            ctx = np.kron(block, np.ones((8, 8), bool))[:H, :W].reshape(-1)
            if not (yq[ctx].any() and (~yq[ctx]).any() and yq[~ctx].any()):
                continue
            Xc, yc, Xs, ys = Xq[torch.from_numpy(ctx).to(Xq.device)], yq[ctx], Xq[torch.from_numpy(~ctx).to(Xq.device)], yq[~ctx]
        else:
            fs, ys_ = [], []
            for s in ep.supports:
                im, m = ds.load(*s)
                fs.append(fb.features(im, s[0]).reshape(D, -1).T)
                ys_.append(fb.mask_fraction(m).numpy().reshape(-1) >= 0.5)
            Xc, yc, Xs, ys = torch.cat(fs), np.concatenate(ys_), Xq, yq
        yct = torch.from_numpy(yc).to(a.device)
        for x in arms:
            t = time.time()
            p = x(Xc, yct, Xs)
            dt = time.time() - t
            rec = {"idx": ep.idx, "cls": ep.cls, "time": dt, "auroc": auroc(p, ys), "n_ctx": len(yc)}
            for name, q in (("raw", p), ("minmax", minmax(p))):
                if a.control == "same_image":              # scored on the held-out patches only
                    rec[name] = inter_union(q >= 0.5, ys)
                else:
                    rec[name] = inter_union(fb.grid_to_image(q.reshape(H, W), gt.shape) >= 0.5, gt)
            recs[x.name].append(rec)
            if a.control == "none":
                grids[x.name][str(ep.idx)] = p.reshape(H, W).astype(np.float16)
        if n_done % 25 == 0:
            print(f"[{n_done}/{len(eps)}] {(time.time() - t0) / n_done:.2f} s/ep", flush=True)
    for x in arms:
        out = os.path.join(a.out, tag, x.name)
        os.makedirs(out, exist_ok=True)
        s = {}
        for name in ("raw", "minmax"):
            meter = Meter()
            for r in recs[x.name]:
                meter.add_counts(r["cls"], *r[name])
            s[name] = meter.summary()
        s["auroc"] = 100 * float(np.nanmean([r["auroc"] for r in recs[x.name]]))
        s["seconds"] = float(np.mean([r["time"] for r in recs[x.name]]))
        s["config"] = {**vars(a), "episode_file": path, "provenance": provenance()}
        with open(os.path.join(out, "episodes.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs[x.name])
        if grids[x.name]:
            np.savez_compressed(os.path.join(out, "scores.npz"), **grids[x.name])
        if a.limit is None:                                # partial runs never count as finished
            json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"DONE {tag} {x.name}: raw {s['raw']['mIoU']:.2f}  minmax {s['minmax']['mIoU']:.2f}  "
              f"AUROC {s['auroc']:.2f}  {s['seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
