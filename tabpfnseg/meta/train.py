"""Train one arm on cached segmentation episodes.

    python -m tabpfnseg.meta.train --arm B --cache cache/fss_trn --val cache/fss_val --out results_meta/fss_B

Checkpoint selection uses only the --val cache (1-shot patch IoU at a raw 0.5 threshold). AQUABENCH is never seen here.
Writes <out>/{config.json, log.jsonl, last.pt, best.pt}; a killed job continues from last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from ..run import provenance
from .cache import CachedPairs
from .model import ARMS, build_arm, parse_layers, trainable_state


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["base", "A", "B", "C", "D", "P", "scratch"],
                    help="base: TabPFN stays frozen, only --mix is trained")
    ap.add_argument("--layers", default="", help="intermediate DINOv3 layers for arm P (probe) or B (PCA over all layers), e.g. 6,12,18 (cache --add_layers)")
    ap.add_argument("--same_image", type=int, default=0, help="key ablation: context and query from the same images")
    ap.add_argument("--cache", required=True, help="comma list; each episode draws its dataset uniformly")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tabpfn", default=os.path.join(os.environ.get("TABPFN_MODEL_CACHE_DIR", "checkpoints/tabpfn"),
                                                     "tabpfn-v3.5-20260909.safetensors"))
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--mix", type=int, default=0, help="number of attention layers between the query patches (model.QueryMixer); "
                                                       "needs cells.npy in every cache")
    ap.add_argument("--mix_use", default="both", choices=["both", "attn", "sim", "nopos"], help="ablations of QueryMixer")
    ap.add_argument("--refine", type=int, default=0, help="trained refinement of the scores with this many smoothing steps "
                                                          "(model.ScoreRefiner), with --mix")
    ap.add_argument("--lr_refine", type=float, default=3e-3, help="its few scalars")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=4, help="episodes per step")
    ap.add_argument("--n_ctx", type=int, default=2048)
    ap.add_argument("--rows_per_image", type=int, default=0,
                    help="context rows per support image, as in a real episode: one step has 1-5 supports and that many "
                         "times these rows (replaces --n_ctx in training; validation keeps --n_ctx)")
    ap.add_argument("--slots", type=int, default=0, help="always this many example views: the 1-5 examples and changed copies of "
                                                         "them (views.py); needs cache --add_views, also for --val")
    ap.add_argument("--no_position", type=int, default=0, help="take the position part out of all features (evaluate.position_basis); "
                                                               "score such a model with the prefix do:")
    ap.add_argument("--n_query", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA / scratch transformer")
    ap.add_argument("--lr_proj", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--val_episodes", type=int, default=240)
    ap.add_argument("--recompute", type=int, default=0, help="checkpoint the in-context layers (less memory, slower)")
    ap.add_argument("--compile", type=int, default=0, help="torch.compile inside TabPFN: half the time with raw columns")
    ap.add_argument("--dice", type=float, default=0.0, help="weight of a soft Dice loss per episode (threshold-aware)")
    ap.add_argument("--shift", type=float, default=0.0, help="image-shift augmentation strength (cache.CachedPairs.shift)")
    ap.add_argument("--hard", type=float, default=0.0, help="share of episodes whose query image also shows another class")
    ap.add_argument("--flip", type=float, default=0.0,
                    help="share of episodes with foreground and background swapped in context and query: 'what usually is "
                         "foreground' is no help there, only the context labels are")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def cache_basis(path, device):
    """evaluate.position_basis for the backbone and image size of a cache."""
    from ..features.backbone import build_backbone
    from ..features.builder import FeatureBuilder, FeatureSpec, ResSpec
    from .evaluate import position_basis

    m = json.load(open(os.path.join(path, "meta.json")))["args"]
    return position_basis(FeatureBuilder(build_backbone(m["backbone"], device), FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"),
                                         m["img_size"], native=True))


def to_batch(eps, device, U=None):
    """-> context rows, labels, query rows, query labels, query positions (None without them); U: position part to take out"""
    xc, yc, xq, yq, *pos = (np.stack(z) for z in zip(*eps))
    t = lambda z: torch.from_numpy(z).to(device, non_blocking=True)  # noqa: E731
    xc, xq = t(xc).float(), t(xq).float()
    if U is not None:
        from .evaluate import without_position

        xc, xq = (without_position(x.flatten(0, 1), U).view_as(x) for x in (xc, xq))
    return xc, t(yc), xq, t(yq).float(), t(pos[0]) if pos else None


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


@torch.no_grad()
def validate(model, val_eps, a, U=None):
    was = model.training
    model.eval()
    loss, iou, iou_mm, auc = [], [], [], []
    for s in range(0, len(val_eps), a.batch):
        xc, yc, xq, yq, pos = to_batch(val_eps[s:s + a.batch], a.device, U)
        with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device != "cpu"):
            z = model(xc, yc, xq, pos)
        loss.append(float(F.binary_cross_entropy_with_logits(z, yq)))
        for p, y in zip(torch.sigmoid(z).cpu().numpy(), yq.cpu().numpy() > 0.5):
            mm = (p - p.min()) / max(p.max() - p.min(), 1e-6)
            for lst, q in ((iou, p >= 0.5), (iou_mm, mm >= 0.5)):
                lst.append((q & y).sum() / max((q | y).sum(), 1))
            auc.append(auroc(p, y))
    model.train(was)
    return {"val_loss": float(np.mean(loss)), "val_iou": 100 * float(np.mean(iou)),
            "val_iou_minmax": 100 * float(np.mean(iou_mm)), "val_auroc": 100 * float(np.nanmean(auc))}


def main(argv=None):
    a = get_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "done")):
        print(f"[skip] {a.out} is finished")
        return
    torch.manual_seed(a.seed)
    layers = parse_layers(a.layers)
    data = [CachedPairs(p, layers=layers) for p in a.cache.split(",")]
    val = CachedPairs(a.val, layers=layers)
    assert not a.mix or not a.same_image, "query attention would see context patches of the same image"
    missing = [d.name for d in [*data, val] if d.cells is None]
    assert not a.mix or not missing, f"no cells.npy in {missing}: run tabpfnseg.meta.cells"
    overlap = {(d.name, c) for d in data for c in d.classes if d.name.split("_")[0] == val.name.split("_")[0]
               and c in val.by_class}
    assert a.arm != "base" or a.mix, "arm base trains only the query attention: use --mix"
    assert not a.slots or not a.rows_per_image, "--slots shares --n_ctx between the views"
    assert not overlap, f"training classes in the validation cache: {sorted(overlap)[:5]}"
    assert not a.no_position or ARMS[a.arm][0] == "pca" and not layers, "--no_position is for arms with one layer and a PCA per episode"
    U = cache_basis(a.cache.split(",")[0], a.device) if a.no_position else None
    vr = np.random.default_rng(12345)                      # the same validation episodes for every arm
    val_eps = [val.episode(vr, a.n_ctx, a.n_query, shots=1, cls=val.classes[i % len(val.classes)],
                           pos=bool(a.mix), n_slots=a.slots)
               for i in range(a.val_episodes)]

    model = build_arm(a.arm, a.tabpfn, a.k, a.r, a.alpha, data[0].dim, a.mix, a.mix_use, 1 + len(layers), a.refine)
    if model.mode in ("proj", "probe"):                             # PCA of the training patches = control "trnpca"
        r0 = np.random.default_rng(0)
        X = np.concatenate([d.sample_rows(r0, 65536 // len(data)) for d in data])
        model.init_proj(torch.from_numpy(X).float())
    model.recompute, model.compile = bool(a.recompute), bool(a.compile)
    model.to(a.device).train()
    proj = [p for n, p in model.named_parameters() if p.requires_grad and n == "W"]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and n != "W" and not n.startswith("refiner.")]
    last_stage = [p for n, p in model.named_parameters() if n.startswith("refiner.")]
    print(f"arm {a.arm}: trainable {sum(p.numel() for p in proj + rest + last_stage):,} parameters; "
          f"{[(d.name, len(d.classes)) for d in data]}", flush=True)
    opt = torch.optim.AdamW([g for g in ({"params": proj, "lr": a.lr_proj, "weight_decay": 0.0},
                                         {"params": rest, "lr": a.lr, "weight_decay": 0.01},
                                         {"params": last_stage, "lr": a.lr_refine, "weight_decay": 0.0}) if g["params"]])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, 1.0)
                                              * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1.0))))
    cfg = {**vars(a), "dim": data[0].dim, "provenance": provenance()}
    step, best = 0, -1.0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        d = torch.load(last, map_location="cpu", weights_only=False)
        same = {k: v for k, v in {"mix": 0, "mix_use": "both", "hard": 0.0, "compile": 0, "layers": "", "refine": 0, "lr_refine": 3e-3, "slots": 0, "no_position": 0, **d["cfg"]}.items() if k not in ("provenance", "device")}
        assert same == {k: v for k, v in cfg.items() if k not in ("provenance", "device")}, "settings changed: use a new --out"
        model.load_state_dict(d["state"], strict=False)
        opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"])
        step, best = d["step"], d["best"]
        print(f"[resume] step {step}, best {best:.2f}", flush=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

    def make(s):                                           # episodes depend on (seed, step) only -> resumable
        rng = np.random.default_rng([a.seed, s, 1])
        return [(xc, ~yc, xq, ~yq, *pos) if a.flip and rng.random() < a.flip else (xc, yc, xq, yq, *pos)
                for xc, yc, xq, yq, *pos in draw(s)]

    def draw(s):
        rng = np.random.default_rng([a.seed, s])
        if a.rows_per_image:                               # all episodes of a step share the number of supports
            k = int(rng.integers(1, data[0].max_shots + 1))
            return [data[rng.integers(len(data))].episode(rng, k * a.rows_per_image, a.n_query, shots=k, exact=True,
                                                          shift=a.shift, pos=bool(a.mix), hard=a.hard) for _ in range(a.batch)]
        return [data[rng.integers(len(data))].episode(rng, a.n_ctx, a.n_query, same_image=bool(a.same_image),
                                                      shift=a.shift, pos=bool(a.mix), hard=a.hard, n_slots=a.slots)
                for _ in range(a.batch)]

    def save(name, **extra):
        tmp = os.path.join(a.out, name + ".tmp")
        torch.save({"state": trainable_state(model), "cfg": cfg, "step": step, "best": best, **extra}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    if step == 0:
        write({"step": 0, **validate(model, val_eps, a, U)})
    t0, s0, run = time.time(), step, []
    with ThreadPoolExecutor(4) as pool:
        queue = [pool.submit(make, s) for s in range(step, min(step + 8, a.steps))]
        while step < a.steps:
            xc, yc, xq, yq, pos = to_batch(queue.pop(0).result(), a.device, U)
            if step + 8 < a.steps:
                queue.append(pool.submit(make, step + 8))
            with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device != "cpu"):
                z = model(xc, yc, xq, pos)
            loss = F.binary_cross_entropy_with_logits(z, yq)
            if a.dice:
                q = torch.sigmoid(z)
                loss = loss + a.dice * (1 - (2 * (q * yq).sum(1) + 1) / (q.sum(1) + yq.sum(1) + 1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(proj + rest + last_stage, 1.0)
            if torch.isfinite(gn):
                opt.step()
            sched.step()
            step += 1
            run.append(float(loss.detach()))
            if step % a.val_every == 0 or step == a.steps:
                rec = {"step": step, "loss": float(np.mean(run)), "grad_norm": float(gn),
                       "s_per_step": (time.time() - t0) / (step - s0), **validate(model, val_eps, a, U)}
                if a.device != "cpu":
                    rec["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                run = []
                write(rec)
                if rec["val_iou"] > best:
                    best = rec["val_iou"]
                    save("best.pt")
                save("last.pt", opt=opt.state_dict(), sched=sched.state_dict())
    open(os.path.join(a.out, "done"), "w").close()


if __name__ == "__main__":
    main()
