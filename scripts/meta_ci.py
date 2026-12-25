"""Paired bootstrap of arms against a reference arm: episodes are redrawn within each class, the same draw for both arms.
Statistic: class-averaged mIoU per dataset, then the mean over the AQUABENCH sets that both arms have.
It covers the choice of episodes only, not the training seed.
    python scripts/meta_ci.py --ref base [--arms a,b] [--shots 1] [--metric minmax] [--n 2000]
    python scripts/meta_ci.py --out results_meta_cross --sets fss1000 --by_class"""
import argparse
import glob
import json
import os
import re

import numpy as np


def load(d, metric):
    r = {}
    for line in open(os.path.join(d, "episodes.jsonl")):
        e = json.loads(line)
        r[e["idx"]] = (e["cls"], e[metric][0], e[metric][1])
    return r


def paired(x, y, n, rng, by_class=False):
    """(difference, n bootstrap differences) in mIoU points; x, y = {episode: (class, intersection, union)}.
    by_class: redraw the classes instead of the episodes within them (FSS-1000 has about one episode per class)."""
    ids = sorted(set(x) & set(y))
    point, boot = 0.0, np.zeros(n)
    classes = sorted({x[i][0] for i in ids})
    if by_class:
        s = {c: np.sum([[*x[i][1:], *y[i][1:]] for i in ids if x[i][0] == c], 0) for c in classes}
        d = np.array([100 * (v[0] / max(v[1], 1) - v[2] / max(v[3], 1)) for v in s.values()])
        return float(d.mean()), d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    for c in classes:
        k = [i for i in ids if x[i][0] == c]
        v = np.array([[*x[i][1:], *y[i][1:]] for i in k])                       # intersection, union of x and of y
        w = rng.multinomial(len(k), np.full(len(k), 1 / len(k)), n).astype(float)
        for m, acc in ((np.ones((1, len(k))), None), (w, boot)):
            s = m @ v
            d = 100 * (s[:, 0] / np.maximum(s[:, 1], 1) - s[:, 2] / np.maximum(s[:, 3], 1)) / len(classes)
            if acc is None:
                point += float(d[0])
            else:
                acc += d
    return point, boot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results_meta_eval")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--arms", default="")
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--metric", default="minmax", choices=["raw", "minmax", "otsu"])
    ap.add_argument("--control", default="")
    ap.add_argument("--sets", default="aqb_*", help="pattern of the dataset names")
    ap.add_argument("--by_class", action="store_true", help="redraw classes, not episodes")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    dirs = {}
    for d in glob.glob(os.path.join(a.out, f"{a.sets}_val_{a.shots}shot" + (f"_{a.control}" if a.control else ""), "*", "summary.json")):
        d = os.path.dirname(d)
        arm = re.sub(r"_F\d", "", os.path.basename(d))
        dirs.setdefault(arm, {})[os.path.basename(os.path.dirname(d))] = d
    ref = {s: load(d, a.metric) for s, d in dirs.pop(a.ref).items()}
    rows = []
    for arm in a.arms.split(",") if a.arms else dirs:
        sets = sorted(set(dirs[arm]) & set(ref))
        rng = np.random.default_rng(0)
        r = [paired(load(dirs[arm][s], a.metric), ref[s], a.n, rng, a.by_class) for s in sets]
        if r:
            lo, hi = np.percentile(np.mean([b for _, b in r], 0), [2.5, 97.5])
            rows.append((np.mean([p for p, _ in r]), lo, hi, sum(p > 0 for p, _ in r), len(sets), arm))
    print(f"{a.metric}, {a.shots}-shot, difference to {a.ref}\n| arm | difference | 95% interval | sets better |\n| --- | --- | --- | --- |")
    for p, lo, hi, w, k, arm in sorted(rows, reverse=True):
        print(f"| {arm} | {p:+.1f} | {lo:+.1f} to {hi:+.1f} | {w} of {k} |")


if __name__ == "__main__":
    main()
