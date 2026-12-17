"""Permutation importance of the feature columns: which columns does the head actually use?

    python scripts/feature_importance.py <the usual tabpfnseg.run arguments> --limit 20 [--group_size 1]
        [--query_rows 1024] [--imp_out results_importance/<name>]

Per episode: build the exact table the run would build (same flags, same episode file), fit the head once on the
support rows, predict the query rows, then for every column group shuffle that group across the QUERY rows only
(context untouched) and predict again. Importance = drop of the query score:
    auc : patch-level AUROC of p(fg) against the query mask on the patch grid (label = area >= 50 %), threshold-free
    iou : foreground IoU on the patch grid after the run's score normalisation and the 0.5 threshold
TabPFN is fitted once per episode (fit_mode fit_with_cache), so each permutation costs only a predict. kNN is
refitted (cheap). Uses the query mask for SCORING only (analysis, not a method). Validation data only.

Outputs (<imp_out>/): importance.npz (per-episode arrays [episodes x groups] for auc/iou drop, column std in the
context, column mean |value|), summary.json (top groups, split-half rank correlation of the mean importance =
"is the ranking stable across episodes/classes?", share of the total importance in the top 1/5/10 % of groups,
rank correlation of importance with column spread, TabPFN's effective feature-subsampling config).
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tabpfnseg.data.datasets import DEFAULT_EPISODES, build_dataset  # noqa: E402
from tabpfnseg.data.episodes import get_or_create_episodes  # noqa: E402
from tabpfnseg.run import build_method, check_protocol, get_args, run_name  # noqa: E402


def auroc(p, y):
    """Mann-Whitney AUROC (ties averaged); nan if only one class."""
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)  # average ranks over ties
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grid_iou(p, y, minmax):
    if minmax:
        lo, hi = float(p.min()), float(p.max())
        p = (p - lo) / max(hi - lo, 1e-6)
    m = p >= 0.5
    u = (m | y).sum()
    return float((m & y).sum() / u) if u else float("nan")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    rest = sys.argv[1:]

    def pop(flag, default=None, cast=str):
        if flag in rest:
            i = rest.index(flag)
            v = rest[i + 1]
            del rest[i:i + 2]
            return cast(v)
        return default

    gsize = pop("--group_size", 1, int)
    qrows = pop("--query_rows", 0, int)   # >0: score on a random subset of query patches (speed; same subset for all groups)
    out_dir = pop("--imp_out")
    a = get_args(rest)
    check_protocol(a)
    if a.purpose != "tune":
        sys.exit("feature importance is analysis: run it on validation data (--split val --purpose tune)")
    out_dir = out_dir or os.path.join("results_importance", run_name(a) + f"_g{gsize}_q{qrows}_n{a.limit}")
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ds = build_dataset(a.dataset, a.root, a.split)
    n = a.episodes if a.episodes is not None else DEFAULT_EPISODES.get(a.dataset)
    if a.dataset == "fss1000" and n == ds.num_images():
        n = None
    eps, ep_path = get_or_create_episodes(ds, a.shots, n, a.seed, a.episode_dir, a.dedup_hamming)
    eps = eps[a.start: (a.start + a.limit) if a.limit else None]
    method, minfo = build_method(a)
    head, fb = method.head, method.fb
    is_tabpfn = a.method.startswith("tabpfn")
    minmax = a.score_norm == "minmax"

    def predict(Xc, yc, Xq):
        if is_tabpfn:  # already fitted on (Xc, yc) by method.predict -> predict only
            pr = head.model.predict_proba(Xq.astype(np.float32))
            return pr[:, list(head.model.classes_).index(1)]
        return head.fit_predict(Xc.astype(np.float32), yc, Xq.astype(np.float32))

    D_auc, D_iou, base_rows, col_std, col_abs = [], [], [], [], []
    def save(final=False):
        A, I = np.array(D_auc), np.array(D_iou)
        np.savez_compressed(os.path.join(out_dir, "importance.npz"), auc_drop=A, iou_drop=I,
                            col_std=np.array(col_std), col_abs=np.array(col_abs), group_size=gsize)
        m = np.nanmean(A, 0)
        order = np.argsort(-m)
        pos = np.clip(m, 0, None)
        share = {f"top{q}pct": float(pos[order[:max(1, int(len(m) * q / 100))]].sum() / max(pos.sum(), 1e-12))
                 for q in (1, 5, 10)}
        half = (spearman(np.nanmean(A[0::2], 0), np.nanmean(A[1::2], 0)) if len(A) >= 4 else None)
        gstd = np.array([np.mean(np.array(col_std)[:, s:s + gsize]) for s in range(0, A.shape[1] * gsize, gsize)])
        summ = {"run": run_name(a), "episode_file": ep_path, "n_episodes": len(A), "group_size": gsize, "query_rows": qrows,
                "n_groups": int(A.shape[1]), "base_auc": float(np.nanmean([r["auc"] for r in base_rows])),
                "base_iou": float(np.nanmean([r["iou"] for r in base_rows])),
                "top20_groups": [{"group": int(g), "cols": [int(g * gsize), int(min((g + 1) * gsize, A.shape[1] * gsize)) - 1],
                                  "auc_drop": float(m[g]), "iou_drop": float(np.nanmean(I[:, g]))} for g in order[:20]],
                "share_of_importance": share, "split_half_spearman": half,
                "spearman_importance_vs_column_std": spearman(m, gstd),
                "n_groups_with_negative_mean_drop": int((m < 0).sum()),
                "tabpfn_effective_config": head.info().get("effective") if hasattr(head, "info") else None,
                "seconds": time.time() - t_start, "episodes": base_rows}
        json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
        if final:
            print(json.dumps({k: v for k, v in summ.items() if k not in ("episodes", "top20_groups")}, indent=1,
                             default=str))
            print("top 10:", [(t["group"], round(t["auc_drop"], 4)) for t in summ["top20_groups"][:10]])

    t_start = time.time()
    for k, e in enumerate(eps):
        q_img, q_mask = ds.load(*e.query)
        sups = [ds.load(*s) for s in e.supports]
        method.predict([s[0] for s in sups], [s[1] for s in sups], q_img,
                       sup_keys=[s[0] for s in e.supports], q_key=e.query[0])
        Xc, yc, Xq = method.last_table
        if len(np.unique(yc >= 0.5)) < 2:
            print(f"episode {e.idx}: one-class support, skipped")
            continue
        yq = np.nan_to_num(fb.mask_fraction(q_mask).numpy()).reshape(-1) >= 0.5
        valid = fb.valid_grid(*q_img.shape[:2]).reshape(-1)
        sel = np.flatnonzero(valid)
        if qrows and len(sel) > qrows:
            sel = np.sort(rng.choice(sel, qrows, replace=False))
        Xq, yq = Xq[sel], yq[sel]
        valid = np.ones(len(sel), bool)
        p0 = predict(Xc, yc, Xq)
        b_auc, b_iou = auroc(p0[valid], yq[valid]), grid_iou(p0[valid], yq[valid], minmax)
        D = Xq.shape[1]
        groups = [np.arange(s, min(s + gsize, D)) for s in range(0, D, gsize)]
        d_auc, d_iou = np.zeros(len(groups)), np.zeros(len(groups))
        for gi, cols in enumerate(groups):
            Xp = Xq.copy()
            perm = rng.permutation(len(Xq))
            Xp[:, cols] = Xq[perm][:, cols]   # shuffle the group jointly across query rows
            p = predict(Xc, yc, Xp)
            d_auc[gi] = b_auc - auroc(p[valid], yq[valid])
            d_iou[gi] = b_iou - grid_iou(p[valid], yq[valid], minmax)
        D_auc.append(d_auc)
        D_iou.append(d_iou)
        base_rows.append({"idx": e.idx, "cls": e.cls, "auc": b_auc, "iou": b_iou})
        col_std.append(Xc.std(0))
        col_abs.append(np.abs(Xc).mean(0))
        el = time.time() - t_start
        print(f"[{k + 1}/{len(eps)}] ep {e.idx} ({e.cls}): base auc {b_auc:.3f} iou {b_iou:.3f}; "
              f"max drop auc {d_auc.max():.4f}; {el / (k + 1):.0f} s/episode", flush=True)
        save()  # after every episode: a time limit loses nothing

    save(final=True)


if __name__ == "__main__":
    main()
