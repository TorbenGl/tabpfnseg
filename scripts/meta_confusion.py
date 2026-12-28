"""Does a model mark other objects than the one in the example? Needs the 1-shot scores.npz of evaluate.py (no GPU).

    python scripts/meta_confusion.py --arms base,mix_B,mix_Q --ref mix_B [--seed 1 --out results_meta_confirm]

For query images that show at least one other annotated class (>= 1% of the image): share of the target, of the other
classes and of the background that is marked (min-max scores >= 0.5, on patches; mean over episodes, then datasets).
Then the paired mIoU difference to --ref, for images with one class and with several classes. An arm may name its own
results directory: arm@directory.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meta_ci import paired  # noqa: E402

SETS = "suim,trashcan,uiis10k,coralscapes,cou,liaci,seaclear"                  # deepfish and l4s have one class


def shares(p, target, others, background):
    """Marked share of three patch masks, for one map of scores."""
    p = p.astype(np.float32)
    p = (p - p.min()) / max(p.max() - p.min(), 1e-6) >= 0.5
    return [p[m].mean() if m.any() else np.nan for m in (target, others, background)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--ref", default="mix_B")
    ap.add_argument("--out", default="results_meta_eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--data", default=os.environ.get("TABPFNSEG_DATA", "datasets"))
    a = ap.parse_args(argv)
    arms = {x.partition("@")[0]: x.partition("@")[2] or a.out for x in a.arms.split(",")}
    share, diff = {n: [] for n in arms}, {n: {"all": [], "one class": [], "several": []} for n in arms if n != a.ref}
    for d in a.sets.split(","):
        eps = json.load(open(glob.glob(f"episodes/aqb_{d}_val_1shot_seed{a.seed}_n*.json")[0]))
        eps = eps["episodes"] if isinstance(eps, dict) else eps
        classes: dict[str, set] = {}
        for line in open(f"{a.data}/aquabench/{d}/validation/pairs.tsv").read().splitlines():
            c, row, frac = line.split("\t")
            if int(c) not in (0, 255) and float(frac) >= 0.01:
                classes.setdefault(row, set()).add(int(c))
        score, res = {}, {}
        for n, root in arms.items():
            p = [q for q in glob.glob(f"{root}/aqb_{d}_val_1shot/*") if re.sub(r"_F\d", "", os.path.basename(q)) == n]
            assert len(p) == 1, (n, root, d, p)
            z = np.load(p[0] + "/scores.npz")
            score[n] = {k: z[k] for k in z.files}
            res[n] = {e["idx"]: (e["cls"], *e["minmax"][:2]) for e in map(json.loads, open(p[0] + "/episodes.jsonl"))}
        rows, several = {n: [] for n in arms}, set()
        for i, e in enumerate(eps):
            i = e.get("idx", i)
            path, c = e["query"][1].split("::")
            others = classes.get(os.path.basename(path)[:-4], set()) - {int(c)}
            if not others:
                continue
            several.add(i)
            H, W = score[next(iter(arms))][str(i)].shape
            m = np.asarray(Image.open(f"{a.data}/{path}").resize((W, H), Image.NEAREST))
            for n in arms:
                rows[n].append(shares(score[n][str(i)], m == int(c), np.isin(m, list(others)), m == 0))
        for n in arms:
            share[n].append(np.nanmean(rows[n], 0))
            if n == a.ref:
                continue
            for k, keep in (("all", res[n]), ("one class", set(res[n]) - several), ("several", several)):
                if len(keep) >= 15:
                    f = lambda r: {i: x for i, x in r.items() if i in keep}
                    diff[n][k].append(paired(f(res[n]), f(res[a.ref]), 2000, np.random.default_rng(0)))
    print("| arm | target marked | other classes marked | background marked |\n| --- | --- | --- | --- |")
    for n in arms:
        print(f"| {n} | " + " | ".join(f"{100 * x:.1f}" for x in np.nanmean(share[n], 0)) + " |")
    print(f"\n| difference to {a.ref} | all | images with one class | with several classes |\n| --- | --- | --- | --- |")
    for n, v in diff.items():
        cells = []
        for r in v.values():
            lo, hi = np.percentile(np.mean([b for _, b in r], 0), [2.5, 97.5])
            cells.append(f"{np.mean([p for p, _ in r]):+.1f} ({lo:+.1f} to {hi:+.1f}), {len(r)} sets")
        print(f"| {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
