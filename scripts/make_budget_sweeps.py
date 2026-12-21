"""Compact experiment plan for a ~24 GPU-hour budget (DINOv3 ViT-L only).

    python scripts/make_budget_sweeps.py
    bash slurm/submit_sweep.sh slurm/sweeps/budget_tune.txt 4      # step 1: tune on FSS-1000 val
    # look at the tune results, fill in BEST below, re-run this script, then:
    bash slurm/submit_sweep.sh slurm/sweeps/budget_report.txt 4    # step 2: report on the test sets

Compared with the full plan (scripts/make_sweeps.py, ~550k episodes) this keeps only what the two
questions need:
  Q1  TabPFN vs kNN / logreg / proto on identical feature tables   -> 5 feature sets x {tabpfn, knn}
  Q2  best TabPFN system vs SegGPT / SAM3                          -> one row per method in the report
and cuts: 1 backbone, 300 tuning episodes, a single x2 resolution check, 1 seed, fewer test episodes,
no SAM3 refinement, no underwater sets.
"""
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "slurm", "sweeps")

TUNE_EPISODES = 300                       # FSS-1000 val, 1-shot (enough to rank settings)
REPORT_EPISODES = {"fss1000": 1000, "deepglobe": 600, "isic": 600, "chestx": 600}
REPORT_SHOTS = [1, 5]
BB = "--backbone dinov3_l --img_size 512"
FEATS = {
    "last": "layers=24",
    "ml6": "layers=4,8,12,16,20,24",
    "nb6": "layers=24;pools=1,3,5,9,17,g",
    "ml3nb2": "layers=12,18,24;pools=1,5",
    "ml2nb3": "layers=18,24;pools=1,5,g",
}
TUNE = f"--dataset fss1000 --split val --purpose tune --episodes 600 --limit {TUNE_EPISODES} --shots 1 --seed 0 {BB}"

# >>> EDIT after the tune step (choose on FSS-1000 val only) <<<
BEST = {  # chosen on FSS-1000 val, 1-shot, 300 episodes (budget_tune, 2026-11-26)
    "tabpfn": "--method tabpfn --n_estimators 8 --features 'layers=18,24;pools=1,5,g'",   # 79.35 (best TabPFN; est16 +0.2 only)
    "knn": "--method knn --features 'layers=24'",                                          # 81.39 (best kNN)
    "logreg": "--method logreg --logreg_C 0.01 --features 'layers=24;pools=1,3,5,9,17,g'", # 74.84 (best C)
    "proto": "--method proto --features 'layers=24'",                                      # 74.55
}


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    lines = list(dict.fromkeys(lines))
    path = os.path.join(OUT, f"{name}.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{path}: {len(lines)} runs")


# ------------------------------------------------------------------ step 1: tune (FSS-1000 val)
t = []
# resolution ceilings (oracle, nearly free) on every dataset
for ds, eps in REPORT_EPISODES.items():
    for res in ["patch", "x2"]:
        if ds == "fss1000":
            t.append(f"{TUNE} --method oracle_grid --res {res}")
        else:  # the cross-domain sets have no val split; the oracle is a ceiling, not a tuned method
            t.append(f"--dataset {ds} --split test --episodes {eps} --shots 1 --seed 0 {BB} --method oracle_grid --res {res}")
# Q1 core: every feature set with TabPFN (8 estimators = all 6144 columns seen) and kNN
for f in FEATS.values():
    t.append(f"{TUNE} --method tabpfn --n_estimators 8 --features '{f}'")
    t.append(f"{TUNE} --method knn --features '{f}'")
t.append(f"{TUNE} --method proto --features '{FEATS['last']}'")
# fair linear baseline: tune C
for C in [0.01, 0.1, 1.0]:
    t.append(f"{TUNE} --method logreg --logreg_C {C} --features '{FEATS['nb6']}'")
# TabPFN knobs on nb6: estimators / PCA / soft-label regression
for est in [4, 16]:
    t.append(f"{TUNE} --method tabpfn --n_estimators {est} --features '{FEATS['nb6']}'")
t.append(f"{TUNE} --method tabpfn --n_estimators 1 --pca 768 --features '{FEATS['nb6']}'")
t.append(f"{TUNE} --method tabpfn_reg --n_estimators 8 --features '{FEATS['nb6']}'")
# one sub-patch check
for m in ["tabpfn --n_estimators 8", "knn"]:
    t.append(f"{TUNE} --method {m} --features '{FEATS['nb6']}' --res x2 --up jbu --sampling boundary --max_ctx 8000")
# dedicated segmenters on the same val episodes (Q2 reference + timing)
for m in ["seggpt", "sam3_stitch", "sam3_text"]:
    t.append(f"--dataset fss1000 --split val --purpose tune --episodes 600 --limit {TUNE_EPISODES} --shots 1 --seed 0 --method {m}")
# --- appended later (keep line numbers 1-31 stable for already-submitted arrays) ---
# position columns (y, x) and black/white anchor images as extra background context
for m in ["tabpfn --n_estimators 8", "knn"]:
    t.append(f"{TUNE} --method {m} --features '{FEATS['nb6']};pos=1'")
    t.append(f"{TUNE} --method {m} --features '{FEATS['nb6']}' --anchors bw")
# SAM3 refinement on the best TabPFN / kNN (plain replacement vs. boundary-band only), lines 36-39
for m in ["tabpfn --n_estimators 8 --features 'layers=18,24;pools=1,5,g'", "knn --features 'layers=24'"]:
    for ref in ["sam3", "sam3band"]:
        t.append(f"{TUNE} --method {m} --refine {ref}")
write("budget_tune", t)

# ------------------------------------------------------------------ step 2: report (test sets)
r = []
for ds, eps in REPORT_EPISODES.items():
    for shots in REPORT_SHOTS:
        base = f"--dataset {ds} --split test --episodes {eps} --shots {shots} --seed 0"
        for cfg in BEST.values():
            r.append(f"{base} {BB} {cfg}")
        for m in ["seggpt", "sam3_stitch", "sam3_text"]:
            r.append(f"{base} --method {m}")
write("budget_report", r)

# ------------------------------------------------------------------ FROST preprocessing check (frost_tune.txt)
# FROST recipe (arXiv 2606.31136) as preprocessing for every learner: positional debiasing (r=250),
# within-class shrinkage whitening (lambda=0.95), horizontally flipped supports. Fixed literature values, no tuning.
TABPFN_BEST = "tabpfn --n_estimators 8 --features 'layers=18,24;pools=1,5,g'"
LEARNERS = [TABPFN_BEST, "knn --features 'layers=24'", "proto --features 'layers=24'"]
TUNE5 = TUNE.replace("--shots 1", "--shots 5")
f = []
for m in LEARNERS:                                   # 1) FSS-1000 val 1-shot, FROST on (baselines: budget_tune)
    f.append(f"{TUNE} --method {m} --frost 1")
for flag in ["--debias 250", "--whiten 0.95", "--support_flip 1"]:   # 2) ablation: one component at a time
    f.append(f"{TUNE} --method {TABPFN_BEST} {flag}")
for m in LEARNERS:                                   # 3) FSS-1000 val 5-shot, FROST off / on
    f.append(f"{TUNE5} --method {m}")
    f.append(f"{TUNE5} --method {m} --frost 1")
for m in [TABPFN_BEST, "knn --features 'layers=24'"]:  # 4) FROST resolution: 1024 px -> 64x64 tokens
    f.append(f"{TUNE.replace('--img_size 512', '--img_size 1024')} --method {m} --frost 1")
# 5) Deepglobe test, same 600 episodes as the report (baselines = report). Fixed recipe, not tuned on test.
for shots in [1, 5]:
    for m in LEARNERS:
        f.append(f"--dataset deepglobe --split test --episodes 600 --shots {shots} --seed 0 {BB} --method {m} --frost 1")
write("frost_tune", f)

# ------------------------------------------------------------------ 5-shot version of the first tune (budget_tune5.txt)
# Same FSS-1000 val episodes protocol as budget_tune, but 5 support images. Runs that also appear in
# frost_tune (tabpfn/knn/proto baselines) have identical names and are skipped by --skip_done.
t5 = []
for fv in FEATS.values():                            # Q1: every feature set, TabPFN vs kNN
    t5.append(f"{TUNE5} --method tabpfn --n_estimators 8 --features '{fv}'")
    t5.append(f"{TUNE5} --method knn --features '{fv}'")
t5.append(f"{TUNE5} --method proto --features '{FEATS['last']}'")
t5.append(f"{TUNE5} --method logreg --logreg_C 0.01 --features '{FEATS['nb6']}'")
for m in ["seggpt", "sam3_stitch", "sam3_text"]:     # Q2 references
    t5.append(f"--dataset fss1000 --split val --purpose tune --episodes 600 --limit {TUNE_EPISODES} --shots 5 --seed 0 --method {m}")
write("budget_tune5", t5)

# ------------------------------------------------------------------ report + SAM3 band refinement (report_refine.txt)
# Chosen on FSS-1000 val (budget_tune lines 36-39): sam3band > sam3 > none for both TabPFN (+4.5) and kNN (+4.9).
rr = []
for ds, eps in REPORT_EPISODES.items():
    for shots in REPORT_SHOTS:
        base = f"--dataset {ds} --split test --episodes {eps} --shots {shots} --seed 0 {BB}"
        for key in ["tabpfn", "knn"]:
            rr.append(f"{base} {BEST[key]} --refine sam3band")
write("report_refine", rr)

# ------------------------------------------------------------------ SegPFN-style geometry / threshold (segpfn_tune.txt)
# min-max score normalisation per query (SegPFN) and 1024 px with kept aspect ratio (letterbox).
HI = "--img_size 1024 --letterbox 1"
sp = []
for m in [TABPFN_BEST, "knn --features 'layers=24'"]:
    for extra in ["--score_norm minmax", HI, f"{HI} --score_norm minmax"]:          # FSS-1000 val 1-shot
        sp.append(f"{TUNE.replace('--img_size 512', '')} --method {m} {extra}" if "1024" in extra
                  else f"{TUNE} --method {m} {extra}")
for extra in ["--score_norm minmax", f"{HI} --score_norm minmax"]:                 # FSS-1000 val 5-shot, TabPFN
    sp.append(f"{TUNE5.replace('--img_size 512', '')} --method {TABPFN_BEST} {extra}" if "1024" in extra
              else f"{TUNE5} --method {TABPFN_BEST} {extra}")
# diagnostic only (test set, fixed SegPFN recipe, not used for selection): our weakest case, ISIC 1-shot
for extra in ["--score_norm minmax", f"{HI} --score_norm minmax"]:
    base = f"--dataset isic --split test --episodes 600 --shots 1 --seed 0 {BB}"
    sp.append(f"{base.replace('--img_size 512', '')} --method {TABPFN_BEST} {extra}" if "1024" in extra
              else f"{base} --method {TABPFN_BEST} {extra}")
write("segpfn_tune", sp)

# ------------------------------------------------------------------ TabPFN on last-layer patch features in the report (report_last.txt)
# Clean Q1 on the test sets: TabPFN vs kNN on the identical raw last-layer table (kNN last is already in the report).
rl = []
for ds, eps in REPORT_EPISODES.items():
    for shots in REPORT_SHOTS:
        rl.append(f"--dataset {ds} --split test --episodes {eps} --shots {shots} --seed 0 {BB} "
                  f"--method tabpfn --n_estimators 8 --features 'layers=24'")
write("report_last", rl)

# ------------------------------------------------------------------ CLS token + patch token (cls_tune.txt), 8 estimators
# TabPFN on the raw last-layer patch tokens vs. the same + the CLS token of the image on every patch row.
# (pools also supports pmc = patch minus CLS and cos = cosine(patch, CLS); not run.)
ct = []
for tune in [TUNE, TUNE5]:
    for feats in ["layers=24", "layers=24;pools=1,cls"]:   # 'layers=24' = same run name as budget_tune(5) -> reused
        ct.append(f"{tune} --method tabpfn --n_estimators 8 --features '{feats}'")
write("cls_tune", ct)

# ------------------------------------------------------------------ report v2 (report_v2.txt)
# Chosen on FSS-1000 val (segpfn_tune): 1024 px + min-max = best TabPFN at 1-shot (84.6 vs 79.4) and 5-shot
# (90.4 vs 87.3). Aspect ratio: native (DINOv3/RoPE takes non-square grids) instead of letterbox padding; FSS-1000
# images are square, so on val letterbox == native == square and the choice is not affected.
# Same geometry + normalisation for every learner -> clean Q1 on identical tables.
V2 = "--backbone dinov3_l --img_size 1024 --native_aspect 1 --score_norm minmax"
r2 = []
for ds, eps in REPORT_EPISODES.items():
    for shots in REPORT_SHOTS:
        base = f"--dataset {ds} --split test --episodes {eps} --shots {shots} --seed 0 {V2}"
        r2.append(f"{base} --method tabpfn --n_estimators 8 --features 'layers=18,24;pools=1,5,g'")
        r2.append(f"{base} --method tabpfn --n_estimators 8 --features 'layers=24'")
        r2.append(f"{base} --method knn --features 'layers=24'")
write("report_v2", r2)

# ------------------------------------------------------------------ factorial study (ablation_val.txt, report_v3.txt)
# Goal: understand WHAT helps and WHY, not the best number. No hand-picked layer mixes: two orthogonal, nested axes,
# each with one a-priori level beyond the baseline:
#   depth   : L = last block (24)              | M = 6 evenly spread blocks (4, 8, ..., 24)
#             (HF hidden_states[0] is the patch embedding and is never used; the backbone asserts the layout)
#   spatial : patch token only                 | N = patch + 3x3 mean (immediate neighbours) + image mean
#   support : plain                            | d2 = + mirrored, upside down, both (4x context, no extra knob)
#   learner : TabPFN (8 est.)                  | kNN (cosine, k=16) on the identical table
# Fixed for everything: 1024 px, native aspect, min-max score normalisation, no context cap (--max_ctx 0).
# ablation_val: full grid on FSS-1000 val (300 episodes) -> all analysis + any choice is made here, never on test.
# report_v3: the depth x support x learner core on the 4 test sets, every cell reported (no selection on test).
GEO = f"{V2} --max_ctx 0"
F_DEPTH = {"L": "layers=24", "M": "layers=4,8,12,16,20,24"}
F_ALL = {**F_DEPTH, "LN": "layers=24;pools=1,3,g", "MN": "layers=4,8,12,16,20,24;pools=1,3,g"}
SUPPORT_1SHOT = {"plain": "", "d2": "--support_aug d2"}
HEADS = {"tabpfn": "--method tabpfn --n_estimators 8", "knn": "--method knn"}
VAL = f"--dataset fss1000 --split val --purpose tune --episodes 600 --limit {TUNE_EPISODES} --seed 0 {GEO}"

av = []
for fk, fv in F_ALL.items():
    for hk, hv in HEADS.items():
        for sk, sv in SUPPORT_1SHOT.items():
            av.append(f"{VAL} --shots 1 --features '{fv}' {sv} {hv}".replace("  ", " "))
        av.append(f"{VAL} --shots 5 --features '{fv}' {hv}")
for fk in ["L", "M"]:                                 # extra ablation: colour jitter on the d2 copies
    av.append(f"{VAL} --shots 1 --features '{F_ALL[fk]}' --support_aug d2 --jitter 0.2 {HEADS['tabpfn']}")
write("ablation_val", av)

r3 = []
for ds, eps in REPORT_EPISODES.items():
    for fk, fv in F_DEPTH.items():
        for shots, sv in [(1, ""), (1, "--support_aug d2"), (5, "")]:
            for hk, hv in HEADS.items():
                r3.append(f"--dataset {ds} --split test --episodes {eps} --shots {shots} --seed 0 {GEO} "
                          f"--features '{fv}' {sv} {hv}".replace("  ", " "))
write("report_v3", r3)

# ------------------------------------------------------------------ factorial study on every dataset (ablation_test.txt)
# Same full grid as ablation_val on the 4 test sets, to see the effects per domain. Analysis only: every cell is
# reported, nothing is chosen here. First 300 episodes of each report episode list (--limit 300); written to
# results_ablation/ because --limit is not part of the run name (would collide with full-length report_v3 runs).
ABL_EPISODES = 300
at = []
for ds, eps in REPORT_EPISODES.items():
    base = (f"--dataset {ds} --split test --episodes {eps} --limit {ABL_EPISODES} --seed 0 {GEO} "
            f"--out results_ablation")
    for fk, fv in F_ALL.items():
        for hk, hv in HEADS.items():
            for sk, sv in SUPPORT_1SHOT.items():
                at.append(f"{base} --shots 1 --features '{fv}' {sv} {hv}".replace("  ", " "))
            at.append(f"{base} --shots 5 --features '{fv}' {hv}")
    for fk in ["L", "M"]:
        at.append(f"{base} --shots 1 --features '{F_ALL[fk]}' --support_aug d2 --jitter 0.2 {HEADS['tabpfn']}")
write("ablation_test", at)

# ------------------------------------------------------------------ recipe: patch + 3x3 mean (focus_p3.txt)
# Decision 2026-12-10: the recipe is the last-layer patch token + its 3x3 mean ("P3"), for 1- and 5-shot.
# The image-mean block (g) is dropped: at 1-shot it is constant over all context rows (one support image), so it
# carries no information for TabPFN (constant column) and shifts every kNN similarity by the same amount.
# P3 vs L (last layer only) on FSS-1000 val, then on the 4 test sets (300 episodes, analysis grid -> results_ablation/).
P3 = "layers=24;pools=1,3"
fp = []
for shots in [1, 5]:
    for hk, hv in HEADS.items():
        fp.append(f"{VAL} --shots {shots} --features '{P3}' {hv}")
for ds, eps in REPORT_EPISODES.items():
    base = (f"--dataset {ds} --split test --episodes {eps} --limit {ABL_EPISODES} --seed 0 {GEO} "
            f"--out results_ablation")
    for shots in [1, 5]:
        for hk, hv in HEADS.items():
            fp.append(f"{base} --shots {shots} --features '{P3}' {hv}")
write("focus_p3", fp)

# ------------------------------------------------------------------ final validation round V1 (val_v1.txt)
# Last exploratory round, FSS-1000 val only (300 episodes, same episode file as every val run before), 1- and 5-shot,
# TabPFN and kNN on the identical table. Fixed: DINOv3-L last block, 1024 px, native aspect, no context cap.
#   Q1  does the 3x3 mean help?          L (patch) vs P3 (patch + 3x3)                 [L done in ablation_val]
#   Q2  is the image mean needed?        P3 vs LN (+ image mean) [LN done] and Pg (patch + image mean, no 3x3)
#   Q3  is min-max needed?               L and P3 without --score_norm minmax
# Q4 (INSID3, FROST from their official code) runs outside this file: scripts/external_baseline.py.
VALG = VAL.replace(" --score_norm minmax", "")           # same protocol, no min-max
FEATS_V1 = {"P3": "layers=24;pools=1,3", "Pg": "layers=24;pools=1,g"}
v1 = []
for shots in [1, 5]:
    for hk, hv in HEADS.items():
        for fv in FEATS_V1.values():                                         # Q1 + Q2 (with min-max)
            v1.append(f"{VAL} --shots {shots} --features '{fv}' {hv}")
        for fv in [F_ALL["L"], FEATS_V1["P3"]]:                              # Q3 (without min-max)
            v1.append(f"{VALG} --shots {shots} --features '{fv}' {hv}")
write("val_v1", v1)

# ------------------------------------------------------------------ Q5: dense CRF before / after (crf_v1.txt)
# CRF is applied after the run from the saved patch-grid scores (scripts/crf_eval.py, CPU, no rerun of TabPFN), so
# every row exists twice: before and after CRF. Runs made before --save_probs existed have no scores -> this sweep
# reruns the recipe (P3) and the plain patch (L) once with scores saved, into results_probs/ (val, 1/5-shot).
cr = []
for shots in [1, 5]:
    for hk, hv in HEADS.items():
        for fv in [F_ALL["L"], FEATS_V1["P3"]]:
            cr.append(f"{VAL} --shots {shots} --features '{fv}' {hv} --out results_probs")
write("crf_v1", cr)

# ------------------------------------------------------------------ cross-domain check, frozen recipe (xdomain_v1.txt)
# Over-engineering question: does the gap to SegPFN / INSID3 (tuned on COCO) hold off natural images?
# Deepglobe, ISIC, Chest X-ray test, 1/5-shot, first 300 episodes of the report episode files (same files as
# report_v2 / ablation_test), everything into results_xdomain/. Frozen recipe + kNN (scores saved -> INSID3 band CRF
# afterwards) + SegGPT + SAM3 stitch. SegPFN / INSID3 / FROST run on the exported episodes: slurm/external_suite.sh.
RECIPE = "--features 'layers=24' --method tabpfn --n_estimators 8"
xd = []
for ds in ["deepglobe", "isic", "chestx"]:
    for shots in [1, 5]:
        base = (f"--dataset {ds} --split test --episodes {REPORT_EPISODES[ds]} --limit {ABL_EPISODES} --shots {shots} "
                f"--seed 0 --out results_xdomain")
        xd.append(f"{base} {GEO} {RECIPE}")
        xd.append(f"{base} {GEO} --features 'layers=24' --method knn")
        xd.append(f"{base} --method seggpt")
        xd.append(f"{base} --method sam3_stitch")
write("xdomain_v1", xd)

# ------------------------------------------------------------------ min-max ablation off natural images (xdomain_nominmax.txt)
# Q3 was answered on FSS-1000 val (1-shot +3, 5-shot +0.3 for TabPFN, kNN unaffected). Check it on the cross-domain
# sets with the frozen recipe: the same runs as xdomain_v1 without --score_norm minmax (saved scores are after min-max,
# so this cannot be derived from xdomain_v1).
GEO_NOMM = GEO.replace(" --score_norm minmax", "")
xn = []
for ds in ["deepglobe", "isic", "chestx"]:
    for shots in [1, 5]:
        base = (f"--dataset {ds} --split test --episodes {REPORT_EPISODES[ds]} --limit {ABL_EPISODES} --shots {shots} "
                f"--seed 0 --out results_xdomain")
        xn.append(f"{base} {GEO_NOMM} {RECIPE}")
        xn.append(f"{base} {GEO_NOMM} --features 'layers=24' --method knn")
write("xdomain_nominmax", xn)

# ------------------------------------------------------------------ SegPFN's steps on our recipe (ladder_v1.txt)
# Question (2026-12-15): SegPFN crf-only (= TabPFN + min-max + CRF) beats our recipe + the same kind of CRF by
# +2.8 / +1.2 on FSS val, so the gap is in its INPUT / CONTEXT choices. Add them one at a time to the frozen recipe
# (FSS-1000 val only, 300 episodes, 1- and 5-shot, same episode file; every step is one flag, nothing tuned):
#   pca 64 / 128 / 256  PCA fitted on the context rows only (SegPFN: 128). Also tests "fewer columns are better for
#                       TabPFN" (each estimator sees only a subset of 1024 columns).
#   debias 500          positional debiasing from a constant image (SegPFN's second branch: 500 directions)
#   debias 500 + pca 128  = SegPFN's debiased branch
#   uniform, max_ctx 1024  SegPFN's context cap (without its fg floor)
#   smaller encoders    DINOv3 ViT-S, ViT-S+ (384-d) and ViT-B (768-d), last block (layers=-1), TabPFN and kNN:
#                       fewer columns than TabPFN's per-estimator feature budget, but weaker (distilled) features.
# Not here (not implemented / already answered): rotation-shift views (flips d2 did not help, R7), RGB + x,y columns
# (pos=1 no gain, R2), raw + debiased two-branch ensemble, fp32 encoder.
LAD = [("pca", "--pca 64"), ("pca", "--pca 128"), ("pca", "--pca 256"), ("deb", "--debias 500"),
       ("debpca", "--debias 500 --pca 128"), ("cap", "--sampling uniform --max_ctx 1024")]
ld = []
for shots in [1, 5]:
    for _, flag in LAD:
        ld.append(f"{VAL} --shots {shots} {RECIPE} {flag}")
    for enc in ["dinov3_s", "dinov3_sp", "dinov3_b"]:
        for hv in [HEADS["tabpfn"], HEADS["knn"]]:
            ld.append(f"{VAL} --shots {shots} --features 'layers=-1' {hv}".replace("--backbone dinov3_l", f"--backbone {enc}"))
write("ladder_v1", ld)

# ------------------------------------------------------------------ very small PCA (ladder_v2.txt)
# Feature importance (2026-12-17, FSS val 1-shot): on PCA-128, TabPFN puts 77 % of its importance on PC 1 and 96 % on
# the top 6 components. Does the recipe survive with only 8 / 16 / 32 components? (FSS val, 1/5-shot, 6 runs, cheap)
l2 = []
for shots in [1, 5]:
    for k in [8, 16, 32]:
        l2.append(f"{VAL} --shots {shots} {RECIPE} --pca {k}")
write("ladder_v2", l2)

# ------------------------------------------------------------------ AQUABENCH validation (aquabench_v1.txt)
# First validation data off natural images (2026-12-17): the 9 AQUABENCH configs, VALIDATION queries, train
# supports (protocol v0, see AquabenchDataset). 300 episodes per config (classes round-robin, query drawn uniformly,
# as for Deepglobe / ISIC); configs with fewer query pairs use every pair once (deepfish 56, l4s 100).
# Recipe vs. candidate recipe v2 (+ PCA-128), kNN, SegGPT, SAM3 stitch -> results_aquabench/.
# SegPFN / INSID3 / FROST on the same episodes: sbatch slurm/export_suite.sbatch aqb_<cfg> val <n> <n> 1 5
AQB_VAL_PAIRS = {"coralscapes": 855, "cou": 1360, "deepfish": 56, "l4s": 100, "liaci": 310, "seaclear": 737,
                 "suim": 420, "trashcan": 483, "uiis10k": 632}
AQB_EPISODES = {c: min(300, n) for c, n in AQB_VAL_PAIRS.items()}
aq = []
for cfg, n in AQB_EPISODES.items():
    for shots in [1, 5]:
        base = (f"--dataset aqb_{cfg} --split val --purpose tune --episodes {n} --shots {shots} --seed 0 "
                f"--out results_aquabench")
        aq.append(f"{base} {GEO} {RECIPE}")
        aq.append(f"{base} {GEO} {RECIPE} --pca 128")
        aq.append(f"{base} {GEO} --features 'layers=24' --method knn")
        aq.append(f"{base} --method seggpt")
        aq.append(f"{base} --method sam3_stitch")
write("aquabench_v1", aq)

# ------------------------------------------------------------------ many shots (memcheck_shots.txt, shots_v1.txt)
# Question (2026-12-17): does TabPFN keep gaining at 10 / 20 shots, and does SegPFN, whose context is capped at
# 1,024 rows (and without the cap, slurm/shots_suite.sh)? Datasets with >= 20 supports per class:
#   Deepglobe, ISIC test (analysis only; no decision on test), AQUABENCH val: suim, trashcan, uiis10k.
# Ours: candidate recipe v2 (+ PCA-128, 5-6x faster than raw at equal mIoU) and kNN. 1 / 5 shots exist for the
# test sets (xdomain_v1) and come from aquabench_v1 for the AQUABENCH sets (PCA-128 rows).
# memcheck first: 5 episodes Deepglobe 20-shot, raw and PCA-128 -> peak GPU memory + s/episode (results_memcheck/).
PCA_RECIPE = f"{RECIPE} --pca 128"
mc = []
for shots in [10, 20]:
    base = (f"--dataset deepglobe --split test --episodes {REPORT_EPISODES['deepglobe']} --limit 5 --shots {shots} "
            f"--seed 0 --out results_memcheck")
    mc.append(f"{base} {GEO} {RECIPE}")
    mc.append(f"{base} {GEO} {PCA_RECIPE}")
write("memcheck_shots", mc)
SHOT_SETS = [("deepglobe", "test", REPORT_EPISODES["deepglobe"], ABL_EPISODES),
             ("isic", "test", REPORT_EPISODES["isic"], ABL_EPISODES),
             ("aqb_suim", "val", 300, 300), ("aqb_trashcan", "val", 300, 300), ("aqb_uiis10k", "val", 300, 300)]
sh = []
for ds, sp, n, lim in SHOT_SETS:
    pur = "tune" if sp == "val" else "report"
    for shots in [10, 20]:
        base = (f"--dataset {ds} --split {sp} --purpose {pur} --episodes {n} --limit {lim} --shots {shots} --seed 0 "
                f"--out results_shots")
        sh.append(f"{base} {GEO} {PCA_RECIPE}")
        sh.append(f"{base} {GEO} --features 'layers=24' --method knn")
write("shots_v1", sh)

# ------------------------------------------------------------------ several VFMs, TabPFN as fusion learner (vfm_v1.txt)
# Idea (2026-12-21): TabPFN tolerates heterogeneous columns (R7: 6-layer table kNN -18.7, TabPFN -1.9 at 1-shot), so a
# table from several frozen encoders that see different things (DINOv3-L: local structure; SigLIP 2: semantics; SAM:
# boundaries) might help TabPFN where kNN cannot use it. Every encoder block PCA-128 on the context rows (plateau
# 64-256 measured on DINOv3; TabPFN sees <= 768 columns per estimator). Validation only: FSS-1000 val + AQUABENCH
# suim / trashcan / uiis10k val, 1 / 5 shots, 300 episodes -> results_vfm/.
#   DINO alone | + SigLIP 2 | + SAM | + both (early) | + both (late: one TabPFN per encoder, averaged)
#   kNN on DINO alone and on + both (control: can a cosine learner use the mixed table?)
VFM_SETS = [("fss1000", "--split val --purpose tune --episodes 600 --limit 300"),
            ("aqb_suim", "--split val --purpose tune --episodes 300"),
            ("aqb_trashcan", "--split val --purpose tune --episodes 300"),
            ("aqb_uiis10k", "--split val --purpose tune --episodes 300")]
VFM_TAB = [("", ""), ("--extra_encoders siglip2", ""), ("--extra_encoders sam", ""),
           ("--extra_encoders siglip2,sam", ""), ("--extra_encoders siglip2,sam", "--fusion late")]
vf = []
for ds, sp in VFM_SETS:
    for shots in [1, 5]:
        base = f"--dataset {ds} {sp} --shots {shots} --seed 0 --out results_vfm {GEO} --features 'layers=24' --pca_blocks 128"
        for enc, fus in VFM_TAB:
            vf.append(f"{base} {enc} {fus} --method tabpfn --n_estimators 8".replace("  ", " ").replace("  ", " "))
        for enc in ["", "--extra_encoders siglip2,sam"]:
            vf.append(f"{base} {enc} --method knn".replace("  ", " "))
write("vfm_v1", vf)
