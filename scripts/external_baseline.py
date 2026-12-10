"""Run baselines from their OFFICIAL code (INSID3, FROST, FoRIS, SegPFN, ...) on exactly our episodes.

We do not copy their code. Instead:

  1) export   -> writes our episode list as plain files any repo can read:
                 <out>/episodes.json   [{idx, cls, query: {image, mask}, supports: [{image, mask}, ...]}, ...]
                 <out>/masks/*.png     binary masks (0/255) at the image's original resolution
  2) the official code predicts one binary mask per episode -> <pred_dir>/<idx>.png (any size; 0 = bg, >0 = fg)
     (a small per-repo driver script loops over episodes.json; see the Notion page "Final validation round V1")
  3) score    -> evaluates those masks with OUR metric (per-class IoU accumulated over episodes, mIoU over classes)
                 and writes results/<name>/{summary.json, config.json, episodes.jsonl} like tabpfnseg.run

The protocol arguments are the same as for tabpfnseg.run, so the episode file is identical:

  python scripts/external_baseline.py export --dataset fss1000 --split val --purpose tune --episodes 600 \
      --limit 300 --shots 1 --seed 0 --out_dir external/fss1000_val_1shot
  python scripts/external_baseline.py score  --dataset fss1000 --split val --purpose tune --episodes 600 \
      --limit 300 --shots 1 --seed 0 --pred_dir external/fss1000_val_1shot/pred_insid3 --name <run name>
"""
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tabpfnseg.data.datasets import DEFAULT_EPISODES, build_dataset  # noqa: E402
from tabpfnseg.data.episodes import get_or_create_episodes  # noqa: E402
from tabpfnseg.eval.metrics import Meter, inter_union  # noqa: E402
from tabpfnseg.run import check_protocol, get_args, provenance  # noqa: E402


def _episodes(a):
    check_protocol(a)
    ds = build_dataset(a.dataset, a.root, a.split)
    n = a.episodes if a.episodes is not None else DEFAULT_EPISODES.get(a.dataset)
    if a.dataset == "fss1000" and n == ds.num_images():
        n = None
    eps, ep_path = get_or_create_episodes(ds, a.shots, n, a.seed, a.episode_dir, a.dedup_hamming)
    eps = eps[a.start: (a.start + a.limit) if a.limit else None]
    return ds, eps, ep_path


def export(a, out_dir):
    ds, eps, ep_path = _episodes(a)
    mdir = os.path.join(out_dir, "masks")
    os.makedirs(mdir, exist_ok=True)
    written = {}

    def item(it):
        img_rel, mask_rel = it
        key = f"{img_rel}|{mask_rel}"
        if key not in written:
            _, m = ds.load(img_rel, mask_rel)
            p = os.path.join(mdir, f"{len(written):06d}.png")
            Image.fromarray((m > 0).astype(np.uint8) * 255).save(p)
            written[key] = os.path.abspath(p)
        return {"image": os.path.abspath(os.path.join(ds.root, img_rel)), "mask": written[key]}

    rows = [{"idx": e.idx, "cls": e.cls, "query": item(e.query), "supports": [item(s) for s in e.supports]}
            for e in eps]
    json.dump({"episode_file": ep_path, "dataset": a.dataset, "split": a.split, "shots": a.shots, "seed": a.seed,
               "episodes": rows}, open(os.path.join(out_dir, "episodes.json"), "w"), indent=1)
    print(f"exported {len(rows)} episodes ({len(written)} masks) -> {out_dir}/episodes.json")


def score(a, pred_dir, name, method):
    ds, eps, ep_path = _episodes(a)
    meter = Meter()
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    missing = []
    with open(os.path.join(out_dir, "episodes.jsonl"), "w") as f:
        for e in eps:
            p = os.path.join(pred_dir, f"{e.idx}.png")
            if not os.path.exists(p):
                missing.append(e.idx)
                continue
            _, gt = ds.load(*e.query)
            pred = np.asarray(Image.open(p).convert("L"))
            if pred.shape != gt.shape:
                pred = np.asarray(Image.fromarray(pred).resize(gt.shape[::-1], Image.NEAREST))
            fi, fu, bi, bu = inter_union(pred > 0, gt > 0)
            iou = meter.add_counts(e.cls, fi, fu, bi, bu)
            f.write(json.dumps({"idx": e.idx, "cls": e.cls, "iou": iou, "fg_i": fi, "fg_u": fu,
                                "bg_i": bi, "bg_u": bu}) + "\n")
    if missing:
        sys.exit(f"{len(missing)} predictions missing in {pred_dir} (first: {missing[:5]}); nothing written")
    summ = meter.summary()
    cfg = {"run_name": name, "method": method, "external": True, "pred_dir": os.path.abspath(pred_dir),
           "episode_file": ep_path, "n_episodes_run": len(eps), "provenance": provenance(),
           **{k: v for k, v in vars(a).items() if k in ("dataset", "split", "shots", "seed", "episodes", "limit")}}
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1, default=str)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(f"DONE {name}: mIoU {summ['mIoU']:.2f}  FB-IoU {summ['FB-IoU']:.2f}")
    return summ


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("export", "score"):
        sys.exit(__doc__)
    cmd, rest = sys.argv[1], sys.argv[2:]

    def pop(flag, default=None):
        if flag in rest:
            i = rest.index(flag)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default

    out_dir, pred_dir, name, method = pop("--out_dir"), pop("--pred_dir"), pop("--name"), pop("--external_method", "external")
    a = get_args(rest)
    if cmd == "export":
        export(a, out_dir or "external/episodes")
    else:
        score(a, pred_dir, name or f"{a.dataset}_{a.split}_{a.shots}shot_s{a.seed}_{method}", method)
