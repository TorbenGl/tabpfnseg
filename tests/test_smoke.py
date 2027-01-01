"""CPU smoke tests (no downloads): pytest -q"""
import numpy as np
import pytest
import torch

from tabpfnseg.data.datasets import SyntheticDataset
from tabpfnseg.data.episodes import make_episodes
from tabpfnseg.features.builder import FeatureSpec, jbu_upsample, select_context
from tabpfnseg.methods.feature_segmenter import prior_correct
from tabpfnseg.run import main


def test_episodes_no_query_in_support():
    ds = SyntheticDataset()
    for shots in (1, 5):
        for e in make_episodes(ds, shots, None, seed=0, dedup_hamming=2):
            assert e.query[0] not in [s[0] for s in e.supports]
            assert len({s[0] for s in e.supports}) == shots
            assert all(s[0].split("/")[0] == e.cls for s in e.supports)


def test_episodes_deterministic():
    ds = SyntheticDataset()
    a = make_episodes(ds, 1, 20, seed=3)
    b = make_episodes(ds, 1, 20, seed=3)
    assert [(e.query, e.supports) for e in a] == [(e.query, e.supports) for e in b]


def test_feature_spec_dims():
    assert FeatureSpec.parse("layers=4,8,12,16,20,24").dim(1024) == 6144
    assert FeatureSpec.parse("layers=24;pools=1,3,5,9,17,g").dim(1024) == 6144
    assert FeatureSpec.parse("layers=24;rgb=1").dim(1024) == 1030


def test_jbu_shape_and_constant():
    f = torch.ones(5, 4, 4)
    g = torch.rand(3, 16, 16)
    up = jbu_upsample(f, g, (16, 16))
    assert up.shape == (5, 16, 16) and torch.allclose(up, torch.ones_like(up), atol=1e-5)


def test_prior_correction_identity_and_direction():
    p = np.array([0.2, 0.5, 0.8])
    assert np.allclose(prior_correct(p, 0.3, 0.3), p)
    assert (prior_correct(p, 0.5, 0.1) < p).all()  # context over-represents fg -> push down


def test_balanced_sampling():
    rng = np.random.default_rng(0)
    fr = np.zeros((40, 40)); fr[:8] = 1
    idx, sampled, true = select_context([fr], "balanced", 200, rng)
    assert abs(sampled - 0.5) < 0.01 and abs(true - 0.2) < 0.01


def test_leakage_guard_blocks_tuning_on_test():
    with pytest.raises(SystemExit):
        main(["--dataset", "synthetic", "--split", "test", "--purpose", "tune", "--device", "cpu"])


@pytest.mark.parametrize("extra", [
    ["--method", "proto"],
    ["--method", "knn", "--features", "layers=-1,2;pools=1,3,g;rgb=1"],
    ["--method", "logreg", "--res", "x4", "--up", "jbu", "--sampling", "boundary", "--max_ctx", "1500", "--pca", "16"],
    ["--method", "oracle_grid", "--res", "x2"],
])
def test_end_to_end(tmp_path, extra):
    s = main(["--dataset", "synthetic", "--backbone", "dummy", "--img_size", "160", "--device", "cpu",
              "--limit", "8", "--out", str(tmp_path)] + extra)
    assert 0 <= s["mIoU"] <= 100 and s["n_episodes"] == 8


def test_support_aug_d2_flips_masks_with_images():
    from tabpfnseg.methods.feature_segmenter import augment_supports
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    m = np.zeros((6, 8), bool)
    m[0, 0] = True  # top-left pixel
    ims, ms, ks = augment_supports([img], [m], ["a"], "d2", 0.0, rng)
    assert len(ims) == len(ms) == 4 and ks == ["a", "a#hflip", "a#vflip", "a#hvflip"]
    assert ms[1][0, -1] and ms[2][-1, 0] and ms[3][-1, -1]
    assert (ims[3] == img[::-1, ::-1]).all()
    ims_j, _, ks_j = augment_supports([img], [m], ["a"], "d2", 0.2, rng)
    assert (ims_j[0] == img).all() and ks_j[1:] == [None, None, None]  # original untouched, jittered not cached


def test_select_context_no_cap():
    rng = np.random.default_rng(0)
    fracs = [rng.random((64, 64)) for _ in range(5)]
    idx, _, _ = select_context(fracs, "all", 0, rng)
    assert sum(len(i) for i in idx) == 5 * 64 * 64
    idx, _, _ = select_context(fracs, "all", 10000, rng)
    assert sum(len(i) for i in idx) == 10000


def test_run_support_aug_end_to_end(tmp_path):
    main(["--dataset", "synthetic", "--episodes", "3", "--shots", "1", "--backbone", "dummy", "--device", "cpu",
          "--img_size", "64", "--method", "knn", "--features", "layers=1,2,3,4", "--max_ctx", "0",
          "--support_aug", "d2", "--jitter", "0.2", "--out", str(tmp_path)])


def _fake_aquabench(src):
    """Tiny AQUABENCH-like HF layout: 3 classes (0 = background), parquet with PNG bytes."""
    import io
    import json
    import os

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from PIL import Image

    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(src, "_metadata"))
    json.dump({"num_classes": 3, "id2label": "{'0': 'background', '1': 'fish', '2': 'rock'}"},
              open(os.path.join(src, "_metadata", "toy.json"), "w"))
    for split, n in [("train", 8), ("validation", 3), ("test", 4)]:
        rows = []
        for i in range(n):
            img = rng.integers(0, 255, (32, 48, 3), dtype=np.uint8)
            m = np.zeros((32, 48), np.uint8)
            m[:16, :16] = 1                      # fish in every image (1/6 of the pixels)
            if i % 2 == 0:
                m[30:, 47:] = 2                  # tiny rock (2 px) -> below min_frac
            b1, b2 = io.BytesIO(), io.BytesIO()
            Image.fromarray(img).save(b1, "PNG")
            Image.fromarray(m).save(b2, "PNG")
            rows.append({"image": {"bytes": b1.getvalue(), "path": None}, "mask": {"bytes": b2.getvalue(), "path": None}})
        os.makedirs(os.path.join(src, "toy", split))
        pq.write_table(pa.Table.from_pylist(rows), os.path.join(src, "toy", split, "00000.parquet"))


def test_aquabench_supports_from_train_queries_from_test(tmp_path):
    import importlib.util

    from tabpfnseg.data.datasets import AquabenchDataset

    src, root = tmp_path / "hf", tmp_path / "data"
    _fake_aquabench(str(src))
    spec = importlib.util.spec_from_file_location("prep", "scripts/prepare_aquabench.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    prep.convert(str(src), str(root / "aquabench"), "toy")
    ds = AquabenchDataset("toy", str(root), "test", min_frac=0.01, min_support=5)
    assert ds.classes == ["fish"]                     # background never a target, tiny rock filtered out
    assert all("/test/" in i for i, _ in ds.items["fish"]) and len(ds.items["fish"]) == 4
    assert all("/train/" in i for i, _ in ds.support_items["fish"])
    img, mask = ds.load(*ds.items["fish"][0])
    assert img.shape == (32, 48, 3) and mask.sum() == 256
    eps = make_episodes(ds, 5, None, seed=0)
    assert len(eps) == 4
    assert all(all("/train/" in s[0] for s in e.supports) and "/test/" in e.query[0] for e in eps)


def test_aquabench_full_uses_every_pair_once(tmp_path):
    import json
    import os

    from tabpfnseg.data.datasets import AquabenchDataset, build_dataset

    base = tmp_path / "aquabench" / "suim"
    for sp, n in (("validation", 130), ("train", 20)):
        os.makedirs(base / sp)
        (base / sp / "pairs.tsv").write_text("".join(f"1\t{i}\t0.5\n" for i in range(n)))
    (base / "meta.json").write_text(json.dumps({"id2label": {"1": "fish"}}))
    assert AquabenchDataset("suim", str(tmp_path), "val").num_images() == 100      # cap per class
    ds = build_dataset("aqbfull_suim", str(tmp_path), "val")
    assert ds.name == "aqbfull_suim" and ds.num_images() == 130
    for n in (None, 130):
        eps = make_episodes(ds, 5, n, seed=2)
        assert sorted(e.query[0] for e in eps) == sorted(i for i, _ in ds.items["fish"])
        assert all("/train/" in s[0] for e in eps for s in e.supports)


def test_resume_after_kill(tmp_path):
    import json
    import os

    args = ["--dataset", "synthetic", "--episodes", "6", "--shots", "1", "--backbone", "dummy", "--device", "cpu",
            "--img_size", "64", "--method", "knn", "--features", "layers=1", "--out", str(tmp_path), "--name", "r"]
    full = main(args)
    ep_file = os.path.join(tmp_path, "r", "episodes.jsonl")
    lines = open(ep_file).read().splitlines()
    assert len(lines) == 6 and all("fg_i" in json.loads(l) for l in lines)
    # simulate a run killed after 3 episodes (incl. a torn last line), then resume
    open(ep_file, "w").write("\n".join(lines[:3]) + "\n" + lines[3][:10])
    os.remove(os.path.join(tmp_path, "r", "summary.json"))
    resumed = main(args)
    assert abs(resumed["mIoU"] - full["mIoU"]) < 1e-9
    assert len(open(ep_file).read().splitlines()) == 6


def test_external_baseline_export_and_score(tmp_path):
    import importlib.util
    import json

    from PIL import Image

    spec = importlib.util.spec_from_file_location("ext", "scripts/external_baseline.py")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    from tabpfnseg.run import get_args

    a = get_args(["--dataset", "synthetic", "--episodes", "5", "--shots", "1", "--out", str(tmp_path / "res"),
                  "--episode_dir", str(tmp_path / "eps")])
    ext.export(a, str(tmp_path / "x"))
    rows = json.load(open(tmp_path / "x" / "episodes.json"))["episodes"]
    assert len(rows) == 5 and all(len(r["supports"]) == 1 for r in rows)
    pred = tmp_path / "pred"
    pred.mkdir()
    for r in rows:  # a perfect "external method": copy the query ground truth
        Image.open(r["query"]["mask"]).save(pred / f"{r['idx']}.png")
    s = ext.score(a, str(pred), "perfect", "copy_gt")
    assert abs(s["mIoU"] - 100.0) < 1e-6


def test_saved_probs_reproduce_run_and_posthoc_crf_hook(tmp_path):
    import importlib.util
    import os

    out = tmp_path / "res"
    s = main(["--dataset", "synthetic", "--episodes", "5", "--shots", "1", "--backbone", "dummy", "--device", "cpu",
              "--img_size", "64", "--method", "knn", "--features", "layers=1", "--out", str(out), "--name", "r",
              "--episode_dir", str(tmp_path / "eps")])
    assert len(os.listdir(out / "r" / "probs")) == 5
    spec = importlib.util.spec_from_file_location("crf", "scripts/crf_eval.py")
    crf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(crf)
    before, after = crf.evaluate(str(out / "r"), backend=lambda img, p: p)   # identity "CRF"
    assert abs(before["mIoU"] - s["mIoU"]) < 0.05 and abs(after["mIoU"] - before["mIoU"]) < 1e-9
    assert (out / "r_crf" / "summary.json").exists()


def test_extra_encoders_blocks_and_late_fusion(tmp_path):
    """Extra VFM blocks are appended, PCA runs per block, late fusion averages one fit per block."""
    from tabpfnseg.run import main

    base = ["--dataset", "synthetic", "--episodes", "4", "--shots", "2", "--backbone", "dummy", "--device", "cpu",
            "--img_size", "160", "--native_aspect", "1", "--method", "knn", "--features", "layers=-1",
            "--out", str(tmp_path), "--episode_dir", str(tmp_path / "eps")]
    for extra in (["--extra_encoders", "dummyx", "--pca_blocks", "4"],
                  ["--extra_encoders", "dummyx", "--pca_blocks", "4", "--fusion", "late"]):
        s = main(base + extra)
        assert 0 <= s["mIoU"] <= 100
    names = sorted(p.name for p in tmp_path.iterdir() if p.name != "eps")
    assert any(n.endswith("x-dummyx_pcab4") for n in names) and any(n.endswith("x-dummyx_pcab4_late") for n in names)


def test_coco20i_folds_keep_training_and_test_classes_apart(tmp_path, monkeypatch):
    import json

    import numpy as np
    from PIL import Image

    from tabpfnseg.data.datasets import build_dataset

    (tmp_path / "annotations").mkdir()
    ids = [i * 2 + 1 for i in range(80)]                                       # like COCO: ids with gaps, not in name order
    box = [10, 10, 50, 10, 50, 50, 10, 50]
    for part in ("train2014", "val2014"):
        (tmp_path / part).mkdir()
        imgs = [{"id": n, "file_name": f"{part}_{n}.jpg", "width": 100, "height": 80} for n in range(2)]
        for im in imgs:
            Image.fromarray(np.zeros((80, 100, 3), np.uint8)).save(tmp_path / part / im["file_name"])
        anns = [{"image_id": n, "category_id": c, "segmentation": [box], "area": 1600} for c in ids for n in range(2)]
        json.dump({"images": imgs, "annotations": anns, "categories": [{"id": c, "name": f"c{(c * 7) % 163}"} for c in reversed(ids)]},
                  open(tmp_path / "annotations" / f"instances_{part}.json", "w"))
    monkeypatch.setenv("TABPFNSEG_COCO2014", str(tmp_path))
    tests = []
    for f in range(4):
        trn, val = (build_dataset(f"coco20i_f{f}", str(tmp_path), s) for s in ("trn", "val"))
        assert len(trn.classes) == 60 and len(val.classes) == 20 and not set(trn.classes) & set(val.classes)
        assert set(val.classes) == {f"c{(c * 7) % 163}" for c in ids[f::4]} and set(trn.items) == set(trn.classes)
        tests += val.classes
    assert len(set(tests)) == 80
    img, m = trn.load(*trn.items[trn.classes[0]][0])
    assert "train2014" in trn.items[trn.classes[0]][0][0] and m.shape == (80, 100) and 1500 < m.sum() < 1800
    crowd = np.zeros((80, 100), bool)                                           # crowd regions come as run lengths
    crowd[5:9, 70:73] = True
    runs = np.flatnonzero(np.diff(np.r_[0, crowd.T.reshape(-1), 0, 1])) + 0
    counts = np.diff(np.r_[0, runs]).tolist()
    counts[-1] += 80 * 100 - sum(counts)
    key = next(k for k in trn.anns if k[1] == int(trn.items[trn.classes[0]][0][1].split("::")[2]) and k[0] == 0)
    trn.anns[key] = [{"segmentation": {"counts": counts, "size": [80, 100]}}]
    assert (trn.load(trn.items[trn.classes[0]][0][0], f"coco::0::{key[1]}")[1] == crowd).all()
