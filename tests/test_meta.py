"""CPU tests for tabpfnseg.meta. The TabPFN tests need TABPFN_TEST_CKPT=<a v3.5 checkpoint>."""
import json
import os

import numpy as np
import pytest
import torch

from tabpfnseg.meta import cache, dups, evaluate, train
from tabpfnseg.meta.model import build_arm, load_arm, trainable_state

CKPT = os.environ.get("TABPFN_TEST_CKPT")
needs_ckpt = pytest.mark.skipif(not CKPT, reason="TABPFN_TEST_CKPT not set")


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    from tabpfnseg.data.datasets import SyntheticDataset

    root = tmp_path_factory.mktemp("c")
    full = SyntheticDataset(n_classes=8)
    for name, cl in (("syn_trn", full.classes[:5]), ("syn_val", full.classes[5:])):
        ds = SyntheticDataset(n_classes=8)
        ds.classes = cl
        old, cache.build_dataset = cache.build_dataset, lambda *_, ds=ds: ds
        cache.main(["--dataset", "synthetic", "--split", "val", "--out", str(root / name), "--backbone", "dummy",
                    "--img_size", "160", "--patches", "300", "--device", "cpu", "--min_free_gb", "0"])
        cache.build_dataset = old
    return root


def test_episode_rows(caches):
    c = cache.CachedPairs(str(caches / "syn_trn"))
    rng = np.random.default_rng(0)
    for shots in (1, 3, None):
        xc, yc, xq, yq = c.episode(rng, 200, 100, shots=shots)
        assert xc.shape == (200, 64) and xq.shape == (100, 64) and yc.any() and not yc.all() and len(yq) == 100
    # same-image rows never overlap between context and query, also when one image is too small
    for n_ctx, shots in ((200, 1), (400, 1), (200, 3)):
        xc, yc, xq, yq = c.episode(rng, n_ctx, 100, shots=shots, same_image=True)
        assert len(xc) == n_ctx and len(xq) == 100
        assert not {r.tobytes() for r in xc} & {r.tobytes() for r in xq}


def test_real_context_sizes(caches, tmp_path):
    c = cache.CachedPairs(str(caches / "syn_trn"))
    rng = np.random.default_rng(0)
    for k in (1, 2):
        assert all(len(c.episode(rng, 100 * k, 50, shots=k, exact=True)[0]) == 100 * k for _ in range(10))
    with pytest.raises(AssertionError, match="no class with"):
        c.episode(rng, 100, 50, shots=10 ** 6, exact=True)
    log = _train(caches, tmp_path / "r", "--rows_per_image", "40")
    assert log[-1]["step"] == 6 and np.isfinite(log[-1]["loss"])


def test_shift_moves_whole_images(caches):
    c = cache.CachedPairs(str(caches / "syn_trn"))
    a = c.episode(np.random.default_rng(3), 100, 50, shots=1)
    b = c.episode(np.random.default_rng(3), 100, 50, shots=1, shift=1.0)
    assert (a[1] == b[1]).all() and not np.allclose(a[0], b[0])
    assert np.allclose(np.linalg.norm(b[0].astype(np.float32), axis=1), 1, atol=1e-2)


def test_otsu_and_propagation():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.normal(0.1, 0.02, 300), rng.normal(0.3, 0.02, 60)])
    assert ((evaluate.otsu(p) >= 0.5) == (np.arange(360) >= 300)).mean() > 0.99
    x = torch.randn(2, 16)[(torch.arange(360) >= 300).long()] + 0.1 * torch.randn(360, 16)
    noisy = (np.arange(360) >= 300) * 0.6 + rng.random(360) * 0.4
    q = evaluate.propagate(noisy, x)
    assert q[300:].min() > q[:300].max() and 0 <= q.min() and q.max() <= 1


def test_other_supports_have_another_class():
    from types import SimpleNamespace as E

    eps = [E(cls=c, query=(f"q{i}", "m"), supports=[(f"s{i}", "m")]) for i, c in enumerate("aabbc")]
    eps[2].supports = [("q1", "m")]                                # shows the query of episode 1: must be skipped there
    assert [evaluate.other_supports(eps, j)[0][0] for j in range(5)] == ["q1", "s3", "s4", "s4", "s0"]
    with pytest.raises(ValueError):
        evaluate.other_supports(eps[:2], 0)


def test_centring_removes_a_constant_shift_per_image():
    x = torch.nn.functional.normalize(torch.randn(120, 16), dim=1)
    seen = []
    w = evaluate.Wrapped("ce:knn", lambda xc, yc, xq, memo: seen.append((xc, xq)))
    for shift in (0.0, 3.0):
        s = shift * torch.randn(3, 16)
        w(torch.cat([x[:50] + s[0], x[50:80] + s[1]]), None, x[80:] + s[2], {"rows per image": [50, 30]})
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(*seen))


def test_ensemble_averages_min_max_scores():
    class M:
        def __init__(self, name, p):
            self.name, self.p = name, np.array(p, np.float32)

        def __call__(self, *_):
            return self.p

    e = evaluate.Ensemble("en:a/x_F1/best.pt+b/y_F1/last.pt", [M("a", [0, 5, 10]), M("b", [1, 1, 3])])
    assert e.name == "en-x_F1+y_F1_last" and np.allclose(e(None, None, None, {}), [0, 0.25, 1])


def test_paired_bootstrap():
    import importlib.util
    from pathlib import Path

    sp = importlib.util.spec_from_file_location("meta_ci", Path(__file__).parents[1] / "scripts/meta_ci.py")
    ci = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(ci)
    rng = np.random.default_rng(0)
    y = {i: ("ab"[i % 2], 50.0 + rng.normal(0, 5), 100.0) for i in range(100)}
    x = {i: (c, v + 10, u) for i, (c, v, u) in y.items()}
    p, b = ci.paired(x, y, 500, rng)
    assert abs(p - 10) < 1e-6 and np.allclose(b, 10)            # paired: a constant gain has no spread
    p, b = ci.paired(y, y, 500, rng)
    assert p == 0 and not b.any()


def test_otsu_with_almost_constant_scores():
    p = np.full(100, 0.3, np.float32)
    p[0] = np.nextafter(p[0], np.float32(1))
    assert (evaluate.otsu(p) == p).all()
    p[:50] += 2e-6
    assert ((evaluate.otsu(p) >= 0.5) == (np.arange(100) < 50)).all()


def test_flip_swaps_the_labels_of_context_and_query(caches, tmp_path, monkeypatch):
    seen = {}
    real = train.to_batch
    for flip in ("0", "1"):
        monkeypatch.setattr(train, "to_batch", lambda b, dev, U=None, k=flip: seen.setdefault(k, []).append(b) or real(b, dev, U))
        _train(caches, tmp_path / flip, "--flip", flip)
    swapped = 0
    assert len(seen["0"]) == len(seen["1"])
    for a, b in zip(seen["0"], seen["1"]):                         # training and validation batches in call order
        for x, y in zip(a, b):
            assert (x[0] == y[0]).all() and (x[2] == y[2]).all()
            same = [(x[i] == y[i]).all() for i in (1, 3)]
            assert all(same) or ((x[1] == ~y[1]).all() and (x[3] == ~y[3]).all())
            swapped += not all(same)
    assert swapped == 6 * 2                                        # every training episode, no validation episode


def _train(caches, out, *extra):
    args = ["--arm", "scratch", "--cache", str(caches / "syn_trn"), "--val", str(caches / "syn_val"), "--out", str(out),
            "--k", "16", "--steps", "6", "--batch", "2", "--n_ctx", "128", "--n_query", "64", "--val_every", "3",
            "--val_episodes", "4", "--warmup", "1", "--device", "cpu", *extra]
    train.main(args)
    return [json.loads(l) for l in open(out / "log.jsonl")]


def test_scratch_learns_and_resumes(caches, tmp_path):
    log = _train(caches, tmp_path / "s", "--steps", "60", "--val_every", "20", "--lr", "1e-3", "--dice", "0.5",
                 "--shift", "0.3")
    assert log[-1]["val_auroc"] > log[0]["val_auroc"] and log[-1]["val_loss"] < log[0]["val_loss"]
    full = _train(caches, tmp_path / "a")
    real, calls = train.validate, []

    def boom(*x):                                          # killed right after the checkpoint of step 3
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*x)

    train.validate = boom
    with pytest.raises(KeyboardInterrupt):
        _train(caches, tmp_path / "b")
    train.validate = real
    res = _train(caches, tmp_path / "b")
    assert res[-1]["step"] == 6 and abs(res[-1]["val_loss"] - full[-1]["val_loss"]) < 1e-5


def test_val_overlap_is_refused(caches, tmp_path):
    with pytest.raises(AssertionError, match="training classes"):
        _train(caches, tmp_path / "x", "--val", str(caches / "syn_trn"))


@needs_ckpt
def test_lora_starts_as_the_untuned_model_and_only_adapters_move(caches, tmp_path):
    torch.manual_seed(0)
    xc, xq, yc = torch.randn(2, 60, 64), torch.randn(2, 20, 64), torch.arange(60).expand(2, 60) % 3 == 0
    xc = xc + yc[..., None] * 0.8
    c, b = build_arm("C", CKPT, 16, dim=64).eval(), build_arm("trnpca", CKPT, 16, dim=64).eval()
    for m in (c, b):
        torch.manual_seed(1)
        m.init_proj(xc[0])
    with torch.no_grad():
        assert torch.allclose(c(xc, yc, xq), b(xc, yc, xq), atol=1e-4)
    before = {n: p.clone() for n, p in c.named_parameters()}
    c.train()
    opt = torch.optim.SGD([p for p in c.parameters() if p.requires_grad], 0.1)
    c(xc, yc, xq).square().mean().backward()
    assert c.W.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in c.parameters() if p.grad is not None)
    grads = [n for n, p in c.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert any("heads" in n for n in grads) and any("icl_blocks.0." in n for n in grads)
    opt.step()
    moved = {n for n, p in c.named_parameters() if not torch.equal(p, before[n])}
    assert moved and all(n == "W" or n.endswith((".A", ".B")) for n in moved)
    f = tmp_path / "c.pt"
    torch.save({"state": trainable_state(c), "cfg": {"arm": "C", "k": 16, "r": 8, "alpha": 8.0, "dim": 64}}, f)
    c.eval()
    with torch.no_grad():
        assert torch.allclose(load_arm(str(f), CKPT)(xc, yc, xq), c(xc, yc, xq), atol=1e-4)


@needs_ckpt
def test_raw_columns_go_in_unchanged_and_train(caches, tmp_path):
    """No PCA: TabPFN sees every feature column; chunked rows in training give the same scores and gradients."""
    torch.manual_seed(0)
    xc, xq, yc = torch.randn(2, 60, 64), torch.randn(2, 20, 64), torch.arange(60).expand(2, 60) % 3 == 0
    xc = xc + yc[..., None] * 0.8
    raw, d = build_arm("raw", CKPT, dim=64).eval(), build_arm("D", CKPT, dim=64).eval()
    assert torch.equal(raw.table(xc, xq), torch.cat([xc, xq], 1))
    with torch.no_grad():
        want = raw(xc, yc, xq)
        assert want.std() > 0.1 and torch.allclose(d(xc, yc, xq), want, atol=1e-4)
    grads = []
    for cells in (10 ** 9, 2 * 64 * 16):                           # all rows at once, then 16 rows per chunk
        d.train()
        d.net.inference_chunk_cells = cells
        d.zero_grad()
        z = d(xc, yc, xq)
        z.square().mean().backward()
        assert torch.allclose(z.detach(), want, atol=1e-3)
        grads.append(torch.cat([p.grad.flatten() for p in d.parameters() if p.grad is not None]))
    assert grads[0].abs().sum() > 0 and torch.allclose(*grads, atol=1e-3 * float(grads[0].abs().max()) + 1e-6)
    log = _train(caches, tmp_path / "d", "--arm", "D", "--steps", "2", "--val_every", "1", "--val_episodes", "2", "--batch", "1",
                 "--tabpfn", CKPT)
    assert log[-1]["step"] == 2 and np.isfinite(log[-1]["loss"])
    evaluate.main(["--dataset", "synthetic", "--episodes", "2", "--backbone", "dummy", "--img_size", "160", "--device", "cpu",
                   "--tabpfn", CKPT, "--out", str(tmp_path / "ev"), "--episode_dir", str(tmp_path / "eps"),
                   "--arms", f"raw,{tmp_path}/d/last.pt"])
    assert {p.name for p in (tmp_path / "ev" / "synthetic_val_1shot").iterdir()} == {"raw", "d_last"}


@needs_ckpt
def test_layer_probe_starts_as_the_projection_and_uses_the_other_layers(caches, tmp_path):
    import shutil

    from tabpfnseg.data.datasets import SyntheticDataset
    from tabpfnseg.features.backbone import DummyBackbone
    from tabpfnseg.meta.cells import recover

    for n, sl in (("syn_trn", slice(0, 5)), ("syn_val", slice(5, 8))):         # caches with two more layers
        shutil.copytree(caches / n, tmp_path / n)
        ds = SyntheticDataset(n_classes=8)
        ds.classes = ds.classes[sl]
        np.save(tmp_path / n / "cells.npy", recover(str(tmp_path / n), ds, DummyBackbone()))
        cache.add_layers(str(tmp_path / n), [1, 3], "", "cpu", 0, ds, DummyBackbone())
    c = cache.CachedPairs(str(tmp_path / "syn_trn"), layers=[1, 3])
    o = np.arange(20)
    assert c.dim == 64 and c.rows(3, o).shape == (20, 192) and (c.rows(3, o)[:, 128:] == c.feat[3][o]).all()
    im = sorted({p[1] for p in json.load(open(tmp_path / "syn_trn" / "meta.json"))["pairs"]})
    assert len(im) == len(c.feat)
    f = np.load(tmp_path / "syn_trn" / "feat.npy")
    np.save(tmp_path / "syn_trn" / "feat.npy", f[::-1])                        # a cache of other images is refused
    ds = SyntheticDataset(n_classes=8)
    ds.classes = ds.classes[:5]
    with pytest.raises(AssertionError, match="differs from the cache"):
        cache.add_layers(str(tmp_path / "syn_trn"), [2], "", "cpu", 0, ds, DummyBackbone())
    np.save(tmp_path / "syn_trn" / "feat.npy", f)

    torch.manual_seed(0)
    X = torch.from_numpy(c.sample_rows(np.random.default_rng(0), 640)).float()
    xc, yc, xq, _, pos = (torch.from_numpy(z)[None] for z in c.episode(np.random.default_rng(1), 60, 20, pos=True))
    m, last = build_arm("P", CKPT, 16, dim=64, mix=2, layers=3).eval(), build_arm("trnpca", CKPT, 16, dim=64).eval()
    for x, d in ((m, X), (last, X[:, 128:])):
        torch.manual_seed(1)
        x.init_proj(d)
    h = (X.view(-1, 3, 64) - m.probe.mean) / m.probe.scale
    assert h.mean((0, 2)).abs().max() < 1e-3 and (h.square().mean((0, 2)) - 1).abs().max() < 1e-3
    with torch.no_grad():
        assert torch.allclose(m(xc.float(), yc, xq.float(), pos), last(xc[..., 128:].float(), yc, xq[..., 128:].float()), atol=1e-4)
        a = m.table(xc.float(), xq.float())
        torch.nn.init.normal_(m.probe.out.weight)
        b, xo = m.table(xc.float(), xq.float()), xq.float().clone()
        xo[..., :64] = -xo[..., :64]                                           # another first layer, same last layer
        assert (a - b).abs().max() > 1e-3 and (m.table(xc.float(), xo)[:, 60:] - b[:, 60:]).abs().max() > 1e-3
    assert {"W", "probe.down", "probe.mean", "probe.scale", "probe.out.weight"} <= set(trainable_state(m))

    log = _train(tmp_path, tmp_path / "p", "--arm", "P", "--layers", "1,3", "--mix", "2", "--recompute", "1", "--steps", "2", "--val_every", "1",
                 "--val_episodes", "2", "--batch", "1", "--tabpfn", CKPT)
    assert log[-1]["step"] == 2 and np.isfinite(log[-1]["loss"])
    ev = ["--dataset", "synthetic", "--episodes", "2", "--backbone", "dummy", "--img_size", "160", "--k", "16", "--device", "cpu",
          "--tabpfn", CKPT, "--episode_dir", str(tmp_path / "eps")]
    evaluate.main(ev + ["--out", str(tmp_path / "ev"), "--arms", f"knn,lp:{tmp_path}/p/last.pt,{tmp_path}/p/last.pt"])
    # PCA over all layers: scaling one layer changes nothing, its content does; trains and evaluates, also untuned
    b = build_arm("B", CKPT, 16, dim=64, layers=3)

    def t(x):                                                              # Gram matrix: the signs of a PCA are arbitrary
        torch.manual_seed(1)                                               # the PCA starts from random directions
        z = b.table(xc.float() * x, xq.float() * x)
        return z @ z.transpose(1, 2)

    one = torch.ones(192)
    scaled, dropped = one.clone(), one.clone()
    scaled[:64], dropped[:64] = 5, 0
    full = t(one)
    assert torch.allclose(t(scaled), full, atol=1e-3 * float(full.abs().max()))
    assert (t(dropped) - full).abs().max() > 0.1 * full.abs().max()
    log = _train(tmp_path, tmp_path / "m", "--arm", "B", "--layers", "1,3", "--mix", "2", "--steps", "2", "--val_every", "1",
                 "--val_episodes", "2", "--batch", "1", "--tabpfn", CKPT)
    assert log[-1]["step"] == 2 and np.isfinite(log[-1]["loss"])
    evaluate.main(ev + ["--out", str(tmp_path / "ev"), "--arms", f"base,base@1-3,{tmp_path}/m/last.pt"])
    auc = {a: json.load(open(tmp_path / "ev" / "synthetic_val_1shot" / a / "summary.json"))["auroc"] for a in ("base", "base@1-3", "m_last")}
    assert auc["base"] != auc["base@1-3"]
    evaluate.main(ev + ["--out", str(tmp_path / "ev1"), "--arms", "knn"])      # other arms still see the last layer only
    knn = [json.load(open(tmp_path / e / "synthetic_val_1shot" / "knn" / "summary.json")) for e in ("ev", "ev1")]
    assert knn[0]["auroc"] == knn[1]["auroc"] and (tmp_path / "ev" / "synthetic_val_1shot" / "lp-p_last").exists()


def test_dups_finds_the_copy(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    ims = [np.kron(rng.integers(0, 255, (12, 12, 3), np.uint8), np.ones((20, 20, 1), np.uint8)) for _ in range(5)]
    for i, im in enumerate(ims + [np.clip(ims[3].astype(int) + 4, 0, 255).astype(np.uint8)]):
        Image.fromarray(im).save(tmp_path / f"{i}.png")
    d = [dups.describe(str(tmp_path / f"{i}.png")) for i in range(6)]
    pack = lambda r: (np.array([h for h, _ in r], np.uint64), np.stack([t for _, t in r]))
    assert dups.matches(pack(d[:5]), pack(d[5:]), 6, 0.95).tolist() == [[3, 0]]


def test_views_of_the_example():
    m = np.zeros((40, 60), np.uint8)
    m[2:10, 45:58] = 1
    img = np.repeat(np.arange(2400).reshape(40, 60, 1), 3, 2)
    a, b = evaluate.mirror(img, m)
    assert (a[:, ::-1] == img).all() and b[5, 5] and not b[5, 50]
    a, b = evaluate.zoom(img, m)
    assert b.shape == (28, 42) and b.sum() == m.sum() and (a[..., 0][b > 0] == img[..., 0][m > 0]).all()      # object kept, still aligned
    assert evaluate.zoom(img, 0 * m)[1].shape == (28, 42)

    seen = []

    class Inner:
        name = "x"

        def __call__(self, xc, yc, xq, memo):
            seen.append((len(xc), len(yc)))
            return xq[:, 0].numpy()

    q = torch.arange(6.0).view(2, 3)                                           # a 2 x 3 image; the mirrored one holds other scores
    memo = {"pos": None, "views": lambda f: (torch.zeros(5, 1), torch.zeros(5, dtype=torch.bool)),
            "mirrored query": lambda: (10 + q.flip(1).reshape(-1, 1), np.arange(6).reshape(2, 3)[:, ::-1].reshape(-1))}
    out = evaluate.Wrapped("qm:zo:x", evaluate.Wrapped("zo:x", Inner()))(torch.zeros(4, 1), torch.zeros(4, dtype=torch.bool), q.reshape(-1, 1), memo)
    assert np.allclose(out, q.reshape(-1) + 5) and seen == [(14, 14)] * 2


def test_position_part_is_removed():
    from tabpfnseg.meta.evaluate import Wrapped, without_position

    U = torch.linalg.qr(torch.randn(16, 4, generator=torch.Generator().manual_seed(0)))[0]
    x = torch.randn(30, 16, generator=torch.Generator().manual_seed(1))
    y = without_position(x, U)
    assert (y @ U).abs().max() < 1e-5 and torch.allclose(y.norm(dim=1), torch.ones(30))
    assert torch.allclose(without_position(y, U), y, atol=1e-5)
    one = lambda xc, yc, xq, memo: xq[:, 0].numpy()                             # noqa: E731
    class Inner:                                                                # noqa: E306
        name = "x"
        __call__ = staticmethod(one)
    memo, lab = {"position basis": lambda: U}, torch.zeros(30, dtype=torch.bool)
    raw, alone = x[:, 0].numpy(), y[:, 0].numpy()
    assert np.allclose(Wrapped("do:x", Inner(), 16)(x, lab, x, dict(memo)), alone, atol=1e-5)
    assert np.allclose(Wrapped("db:x", Inner(), 16)(x, lab, x, dict(memo)), (raw + alone) / 2, atol=1e-5)


def test_slots_and_copies():
    from tabpfnseg.meta.views import copy, slots

    assert slots(5, 2) == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)] and slots(10, 1)[-1] == (0, 9)
    with pytest.raises(AssertionError):
        slots(3, 5)
    m = np.zeros((40, 60), np.uint8)
    m[2:10, 45:58] = 1
    img = np.repeat(np.arange(2400).reshape(40, 60, 1), 3, 2)
    for c in range(1, 10):
        a, b = copy(img, m, c, np.random.default_rng(c))
        assert b.any() and a.shape[:2] == b.shape and set(a[..., 0][b > 0]) <= set(img[..., 0][m > 0])        # still aligned
        assert set(a[..., 0][b == 0]) <= set(img[..., 0][m == 0]) and (a[0, 0, 0] > a[0, 1, 0]) == bool(c % 2)


def test_back_check_finds_the_right_cut():
    """The new image has three groups of patches; only the cut between group 1 and 2 gives back the example's mask."""
    xq = torch.eye(3).repeat_interleave(20, 0)
    m = np.repeat([0.0, 0.45, 1.0], 20).astype(np.float32)                      # true object: the last group only
    xc, yc = torch.eye(3).repeat_interleave(10, 0), torch.arange(30) >= 20
    asked = []

    class Net:
        def batch(self, x, labels, q, pos):                                    # nearest rows vote
            asked.append(labels.shape)
            w = (100 * q @ x.T).softmax(-1)
            return torch.stack([w @ y.float() for y in labels])

    memo = {"rows per image": [15, 15], "support pos": [torch.zeros(15, 2)] * 2}
    fit = evaluate.back_check(Net(), xc, yc, xq, m, memo)
    for k in ("bc", "b2", "b3"):
        assert evaluate.CUTS[int(np.argmax(fit[k]))] > 0.45 and np.allclose(fit[k][:3], fit[k][0]) and fit[k][0] < fit[k][3]
    assert asked == [(7, 60)] * 2
    fit = evaluate.back_check(Net(), xc, yc, xq, np.zeros(60, np.float32), memo)      # no cut gives two classes
    assert np.isneginf(fit["bc"]).all()


def test_slots_in_training_episodes(caches, tmp_path):
    import shutil

    from tabpfnseg.data.datasets import SyntheticDataset
    from tabpfnseg.features.backbone import DummyBackbone

    p = str(tmp_path / "syn_trn")
    shutil.copytree(caches / "syn_trn", p)
    with pytest.raises(AssertionError, match="add_views"):
        cache.CachedPairs(p).episode(np.random.default_rng(0), 100, 50, n_slots=10)
    ds = SyntheticDataset(n_classes=8)
    ds.classes = ds.classes[:5]
    cache.add_views(p, 9, 32, "", "cpu", 0, ds, DummyBackbone())
    c = cache.CachedPairs(p)
    assert c.views.shape == (len(json.load(open(p + "/meta.json"))["pairs"]), 9, 32, c.dim) and c.view_fg.any()
    for k in (1, 3, 5):
        xc, yc, xq, yq, pos = c.episode(np.random.default_rng(k), 205, 50, shots=k, pos=True, n_slots=10)
        assert xc.shape == (205, c.dim) and yc.shape == (205,) and yc.any() and not yc.all() and len(xq) == len(yq) == len(pos) == 50
    plain = [c.episode(np.random.default_rng(4), 100, 50), c.episode(np.random.default_rng(4), 100, 50, n_slots=0)]
    assert all((a == b).all() for a, b in zip(*plain))
    cos = lambda a, b: (a.astype(np.float32) * b).sum(-1).max()                # noqa: E731
    j, i = c.by_class[c.classes[0]][0]
    assert cos(np.asarray(c.views[j, 0])[:1], np.asarray(c.feat[i])) > 0.5     # a mirrored patch looks like one of the image


@needs_ckpt
def test_evaluate_all_arms(caches, tmp_path):
    out = tmp_path / "fss_scratch"
    _train(caches, out)
    base = ["--dataset", "synthetic", "--episodes", "4", "--backbone", "dummy", "--img_size", "160", "--k", "16",
            "--device", "cpu", "--tabpfn", CKPT, "--proj_from", str(caches / "syn_trn"), "--out", str(tmp_path / "ev"),
            "--episode_dir", str(tmp_path / "eps")]
    evaluate.main(base + ["--arms", f"knn,base,trnpca,knn_trnpca,{out}/best.pt,knn@{out}/best.pt,2r:base,lp:base,lp:knn,ce:knn,lp:ce:base,lp:en:knn+base,su:base,mi:knn,zo:knn,qm:base,lp:qm:zo:knn,v5:knn,do:knn,lp:qm:v5:db:knn"])
    evaluate.main(base + ["--arms", f"knn,base,{out}/last.pt", "--control", "same_image"])
    evaluate.main(base + ["--arms", "knn", "--control", "wrong_support"])
    w = json.load(open(tmp_path / "ev" / "synthetic_val_1shot_wrong_support" / "knn" / "summary.json"))
    assert w["auroc"] < json.load(open(tmp_path / "ev" / "synthetic_val_1shot" / "knn" / "summary.json"))["auroc"]
    cfg = json.load(open(out / "config.json"))
    json.dump({**cfg, "cache": "x/synthetic"}, open(out / "config.json", "w"))
    with pytest.raises(AssertionError, match="was trained on"):
        evaluate.main(base + ["--shots", "2", "--arms", f"{out}/best.pt"])
    d = tmp_path / "ev" / "synthetic_val_1shot"
    assert {p.name for p in d.iterdir()} == {"knn", "base", "trnpca", "knn_trnpca", "fss_scratch", "knn@fss_scratch",
                                             "2r-base", "lp-base", "lp-knn", "ce-knn", "lp-ce-base", "lp-en-knn+base", "su-base", "mi-knn", "zo-knn", "qm-base", "lp-qm-zo-knn", "v5-knn", "do-knn", "lp-qm-v5-db-knn"}
    s = json.load(open(d / "base" / "summary.json"))
    assert s["raw"]["n_episodes"] == 4 and s["auroc"] > 60


@needs_ckpt
def test_back_check_in_evaluate(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "CUTS", np.array([0.4, 0.6]))                # two cuts: every cut is one more pass
    evaluate.main(["--dataset", "synthetic", "--episodes", "1", "--shots", "2", "--backbone", "dummy", "--img_size", "160", "--k", "16",
                   "--device", "cpu", "--tabpfn", CKPT, "--out", str(tmp_path / "ev"), "--episode_dir", str(tmp_path / "eps"),
                   "--arms", "base,bc:base,b3:lp:qm:vX:base"])
    d = tmp_path / "ev" / "synthetic_val_2shot"
    p, q = (np.load(d / n / "scores.npz")["0"].astype(np.float32) for n in ("base", "bc-base"))
    p = evaluate.minmax(p)
    assert min(abs(q - p - x).max() for x in (0.1, -0.1)) < 5e-3               # the scores only move, by 0.5 - cut
    assert (d / "b3-lp-qm-vX-base" / "summary.json").exists()


@needs_ckpt
def test_safe_attention_keeps_the_scores():
    torch.manual_seed(0)
    yc = (torch.arange(300) % 3 == 0)[None]
    xc, xq = torch.randn(1, 300, 64) + yc[..., None] * 0.5, torch.randn(1, 200, 64)
    m = build_arm("trnpca", CKPT, 16, dim=64).eval()
    m.init_proj(xc[0])
    with torch.no_grad():
        a = m(xc, yc, xq)
        evaluate.safe_attention(m.net, 64 * 16)            # 8 chunks instead of 1
        b = m(xc, yc, xq)
    assert a.std() > 0.1 and torch.allclose(a, b, atol=1e-3)


def test_ci_by_class():
    import importlib.util
    spec = importlib.util.spec_from_file_location("meta_ci", os.path.join(os.path.dirname(__file__), "..", "scripts", "meta_ci.py"))
    ci = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci)
    y = {i: (i, 50, 100) for i in range(40)}                                    # one episode per class
    x = {i: (i, 50 + (10 if i % 2 else 0), 100) for i in range(40)}
    p, b = ci.paired(x, y, 500, np.random.default_rng(0))
    q, d = ci.paired(x, y, 500, np.random.default_rng(0), by_class=True)
    assert abs(p - 5) < 1e-6 and abs(q - 5) < 1e-6
    assert b.std() < 1e-6 and 0.4 < d.std() < 1.3                               # within classes: no spread at all


def test_cells_recovers_the_patch_positions(caches, tmp_path):
    import shutil

    from tabpfnseg.data.datasets import SyntheticDataset
    from tabpfnseg.features.backbone import DummyBackbone
    from tabpfnseg.meta.cells import recover

    d = tmp_path / "syn"
    shutil.copytree(caches / "syn_trn", d)
    ds = SyntheticDataset(n_classes=8)
    ds.classes = ds.classes[:5]
    c = recover(str(d), ds, DummyBackbone())
    assert c.shape == np.load(d / "feat.npy").shape[:2] + (2,)
    assert (c == np.load(d / "cells.npy")).all()                               # as written with the cache
    fb = evaluate_builder(DummyBackbone())
    im = sorted({p[1] for p in cache.collect(ds, 0, 0)})[7]                    # features at these positions = cached ones
    f = fb.features(ds.load(im, im)[0]).numpy()
    y, x = (c[7] - 0.5).astype(int).T
    assert np.allclose(f[:, y, x].T, np.load(d / "feat.npy")[7], atol=2e-3)
    frac = np.load(d / "frac.npy")
    np.save(d / "frac.npy", frac[:, ::-1])
    with pytest.raises(AssertionError, match="does not match"):
        recover(str(d), ds, DummyBackbone())


def evaluate_builder(bb):
    from tabpfnseg.features.builder import FeatureBuilder, FeatureSpec, ResSpec

    return FeatureBuilder(bb, FeatureSpec.parse("layers=-1"), ResSpec.parse("patch"), 160, native=True)


@needs_ckpt
def test_query_attention_starts_neutral_and_connects_the_query_patches():
    torch.manual_seed(0)
    xc, xq, yc = torch.randn(2, 60, 64), torch.randn(2, 20, 64), torch.arange(60).expand(2, 60) % 3 == 0
    xc, pos = xc + yc[..., None] * 0.8, torch.rand(2, 20, 2) * 30
    xq = torch.randn(2, 2, 64).repeat_interleave(10, 1) + 0.2 * xq             # two groups of similar patches
    plain, m = build_arm("trnpca", CKPT, 16, dim=64).eval(), build_arm("B", CKPT, 16, dim=64, mix=3).eval()
    m.mode = plain.mode = "pca"                                                # the same table for both
    table = plain.table(xc, xq)
    m.table = plain.table = lambda *_: table
    z = lambda model, q=xq, p=pos: model(xc, yc, q, p)
    with torch.no_grad():
        assert torch.allclose(z(m), z(plain), atol=1e-4)
    z(m).square().mean().backward()
    mixers = [b.mixer for b in m.net.icl_blocks if hasattr(b, "mixer")]
    assert len(mixers) == 3 and hasattr(m.net.icl_blocks[-1], "mixer") and all(x.out.weight.grad.abs().sum() > 0 for x in mixers)
    with torch.no_grad():
        for x in mixers:
            torch.nn.init.normal_(x.out.weight, std=0.2)
        a = z(m)
        q = xq.clone()
        q[:, 0] = -q[:, 0]                                                    # another patch changes its image features
        assert (z(m, q)[:, 1:] - a[:, 1:]).abs().max() > 1e-3
        assert torch.allclose(z(m, xq, pos + 7), a, atol=1e-4)                # only relative positions count
        assert (z(m, xq, pos.flip(1)) - a).abs().max() > 1e-3
        with pytest.raises(AssertionError, match="positions"):
            m(xc, yc, xq)
    assert {n.split(".")[-2] for n in trainable_state(m) if ".mixer." in n} >= {"qkv", "val", "out", "norm", "mixer"}


@needs_ckpt
def test_query_attention_trains_saves_and_evaluates(caches, tmp_path):
    import shutil

    from tabpfnseg.data.datasets import SyntheticDataset
    from tabpfnseg.features.backbone import DummyBackbone
    from tabpfnseg.meta.cells import recover

    args = ["--arm", "B", "--mix", "2", "--refine", "2", "--mix_use", "nopos", "--hard", "0.5", "--steps", "2", "--val_every", "1", "--val_episodes", "2", "--batch", "1", "--tabpfn", CKPT]
    for n in ("syn_trn", "syn_val"):                                           # an old cache without positions
        shutil.copytree(caches / n, tmp_path / "old" / n)
        os.remove(tmp_path / "old" / n / "cells.npy")
    with pytest.raises(AssertionError, match="cells.npy"):
        _train(tmp_path / "old", tmp_path / "x", *args)
    for n, sl in (("syn_trn", slice(0, 5)), ("syn_val", slice(5, 8))):
        shutil.copytree(caches / n, tmp_path / n)
        ds = SyntheticDataset(n_classes=8)
        ds.classes = ds.classes[sl]
        np.save(tmp_path / n / "cells.npy", recover(str(tmp_path / n), ds, DummyBackbone()))
    log = _train(tmp_path, tmp_path / "q", *args)
    assert log[-1]["step"] == 2 and np.isfinite(log[-1]["loss"])
    only = [*args[2:4], "--steps", "1", "--val_every", "1", "--val_episodes", "2", "--batch", "1", "--tabpfn", CKPT, "--arm"]
    _train(tmp_path, tmp_path / "m", *only, "base")                            # TabPFN frozen, only the attention is trained
    assert all(".mixer." in n for n in torch.load(tmp_path / "m" / "last.pt", weights_only=False)["state"])
    with pytest.raises(AssertionError, match="--mix"):
        _train(tmp_path, tmp_path / "n", *only[2:], "base")
    free = _train(tmp_path, tmp_path / "f", *only, "base", "--no_position", "1")
    assert free[0]["val_loss"] != json.loads(open(tmp_path / "m" / "log.jsonl").readline())["val_loss"]  # other features, same model
    evaluate.main(["--dataset", "synthetic", "--episodes", "2", "--backbone", "dummy", "--img_size", "160", "--k", "16", "--device",
                   "cpu", "--tabpfn", CKPT, "--out", str(tmp_path / "ev"), "--episode_dir", str(tmp_path / "eps"),
                   "--arms", f"{tmp_path}/m/last.pt,{tmp_path}/q/last.pt,su:{tmp_path}/q/last.pt,lp:{tmp_path}/q/last.pt,do:{tmp_path}/f/last.pt"])
    assert (tmp_path / "ev" / "synthetic_val_1shot" / "lp-q_last" / "summary.json").exists()


def test_score_refiner_is_neutral_at_the_start_and_does_what_it_says():
    from tabpfnseg.meta.model import ScoreRefiner

    torch.manual_seed(0)
    a, b = torch.eye(8)[0], torch.eye(8)[1]                                    # two kinds of patches
    fc, yc = torch.stack([a] * 6 + [b] * 6)[None], torch.tensor([[True] * 6 + [False] * 6])
    fq = torch.stack([a] * 10 + [b] * 10)[None] + 0.05 * torch.randn(1, 20, 8)
    z, pos = torch.randn(1, 20), torch.rand(1, 20, 2) * 30
    r = ScoreRefiner(3)
    assert torch.allclose(r(z, fc, yc, fq, pos), z, atol=1e-6)
    r(z, fc, yc, fq, pos).square().mean().backward()
    assert all(x.grad.abs().sum() > 0 for x in (r.evidence, r.rate, r.level))
    with torch.no_grad():
        r.rate.fill_(0.9)
        out = r(z, fc, yc, fq, pos)[0]
        assert out[:10].std() < 0.1 * z[0, :10].std() and out[10:].std() < 0.1 * z[0, 10:].std()       # similar patches agree
        assert abs(out[:10].mean() - z[0, :10].mean()) < 0.05                  # nothing leaks between the two kinds
        r.rate.zero_()
        r.evidence.fill_(1.0)
        d = (r(z, fc, yc, fq, pos) - z)[0]
        assert d[:10].min() > 1 and d[10:].max() < -1                          # the example's foreground goes up
    r.zero_grad()
    out = r(z, fc, torch.ones_like(yc), fq, pos)                               # an example with one class only
    out.sum().backward()
    assert torch.allclose(out, z) and all(torch.isfinite(x.grad).all() for x in r.parameters() if x.grad is not None)


@pytest.mark.parametrize("use", ["both", "attn", "sim", "nopos"])
def test_parts_of_the_query_mixer(use):
    from tabpfnseg.meta.model import QueryMixer

    torch.manual_seed(0)
    m = QueryMixer(32, use, inner=32, heads=2)
    x, f, pos = torch.randn(1, 12, 32), torch.randn(1, 12, 16), torch.rand(1, 12, 2) * 30
    assert m(x, f, pos).abs().max() == 0                                       # no effect at the start
    torch.nn.init.normal_(m.out.weight)
    a = m(x, f, pos)
    changes = lambda b: bool((b - a).abs().max() > 1e-3)
    assert changes(m(x, f.flip(1), pos)) == (use != "attn")                    # which inputs each version uses
    assert changes(m(x, f, pos.flip(1))) == (use in ("both", "attn"))


def test_hard_episodes_query_images_with_another_class(tmp_path):
    n, P = 10, 32                                                              # images 0-7: class a, 6-9: class b
    pairs = [["a", i] for i in range(8)] + [["b", i] for i in range(6, 10)]
    feat = np.repeat(np.eye(n, 16, dtype=np.float16)[:, None], P, 1)           # every patch names its image
    np.save(tmp_path / "feat.npy", feat)
    np.save(tmp_path / "frac.npy", np.tile(np.arange(P) % 2, (len(pairs), 1)).astype(np.float16))
    (tmp_path / "meta.json").write_text(json.dumps({"pairs": pairs, "args": {}}))
    d = cache.CachedPairs(str(tmp_path))
    assert np.flatnonzero(d.crowded).tolist() == [6, 7]
    rng = np.random.default_rng(0)
    image = lambda x: set(x.argmax(1).tolist())
    for hard, crowded in ((1.0, 40), (0.0, None)):
        q = []
        for _ in range(40):
            xc, yc, xq, yq = d.episode(rng, 16, 8, shots=2, hard=hard)
            assert len(xc) == 16 and len(image(xc)) == 2 and not image(xc) & image(xq)
            q += list(image(xq))
        assert crowded is None and set(q) - {6, 7} or sum(i in (6, 7) for i in q) == crowded


def test_test_split_needs_report_purpose(tmp_path):
    """A test split is opened only with --purpose report."""
    args = ["--dataset", "synthetic", "--split", "test", "--episodes", "2", "--backbone", "dummy", "--img_size", "160",
            "--device", "cpu", "--episode_dir", str(tmp_path / "eps"), "--out", str(tmp_path / "ev"), "--arms", "knn,lp:qm:v5:do:knn"]
    with pytest.raises(AssertionError, match="validation splits only"):
        evaluate.main(args)
    evaluate.main(args + ["--purpose", "report"])
    for arm in ("knn", "lp-qm-v5-do-knn"):
        assert (tmp_path / "ev" / "synthetic_test_1shot" / arm / "summary.json").exists()
