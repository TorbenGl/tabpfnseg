"""Table of results_meta_eval: rows = arms, columns = datasets, plus the AQUABENCH mean.
    python scripts/meta_table.py [--out results_meta_eval] [--shots 1] [--metric minmax|raw|otsu|auroc]"""
import argparse
import glob
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results_meta_eval")
ap.add_argument("--shots", type=int, default=1)
ap.add_argument("--metric", default="minmax", choices=["raw", "minmax", "otsu", "auroc"])
ap.add_argument("--control", default="")
a = ap.parse_args()
suffix = f"_val_{a.shots}shot" + (f"_{a.control}" if a.control else "")
tab, sets = {}, []
for d in sorted(glob.glob(os.path.join(a.out, "*" + suffix))):
    ds = os.path.basename(d)[: -len(suffix)]
    sets.append(ds)
    for p in glob.glob(os.path.join(d, "*", "summary.json")):
        s = json.load(open(p))
        if a.metric not in s:
            continue
        arm = re.sub(r"_F\d", "", os.path.basename(os.path.dirname(p)))   # leave-out folds of one arm = one row
        tab.setdefault(arm, {})[ds] = s["auroc"] if a.metric == "auroc" else s[a.metric]["mIoU"]
aqb = [s for s in sets if s.startswith("aqb_")]
print(f"{a.metric}, {a.shots}-shot {a.control}\n| arm | " + " | ".join(s.replace("aqb_", "") for s in sets) + f" | AQB mean ({len(aqb)}) |")
print("| --- |" + " --- |" * (len(sets) + 1))
for arm, r in sorted(tab.items(), key=lambda kv: -sum(kv[1].values()) / len(kv[1])):
    mean = f"{sum(r[s] for s in aqb) / len(aqb):.1f}" if aqb and all(s in r for s in aqb) else "-"
    print(f"| {arm} | " + " | ".join(f"{r[s]:.1f}" if s in r else "-" for s in sets) + f" | {mean} |")
