"""tabpfnseg.meta.refine on the CPU, with SegPFN's real pipeline code and stand-ins for its encoder, classifier and CRF.
Needs SEGPFN_REPO=<checkout of nyu-shenlab/SegPFN> and TABPFN_TEST_CKPT."""
import json
import os
import sys
from threading import Lock

import numpy as np
import pytest
import torch
from PIL import Image

from tabpfnseg.meta import refine
from tabpfnseg.meta.model import build_arm

REPO, CKPT = os.environ.get("SEGPFN_REPO"), os.environ.get("TABPFN_TEST_CKPT")
pytestmark = pytest.mark.skipif(not (REPO and CKPT), reason="SEGPFN_REPO or TABPFN_TEST_CKPT not set")


def stand_in():
    sys.path.insert(0, os.path.join(REPO, "src"))
    from segpfn.geometry import MEAN, STD
    from segpfn.model import Encoded, SegPFN

    class Fake(SegPFN):
        def __init__(self, *_):
            self.device, self._classifier_lock = torch.device("cpu"), Lock()
            self.W = torch.randn(1024, 6, generator=torch.Generator().manual_seed(0))
            self.crf = lambda rgb, mask: np.roll(mask, 3, 0)            # visible effect, so a missing CRF is noticed

        def _encode(self, canvas):
            rgb = torch.from_numpy(((canvas - MEAN) / STD).transpose(2, 0, 1).copy()).float()
            m = torch.nn.functional.avg_pool2d(rgb[None], 16)[0]
            f = (self.W @ torch.cat([m, m ** 2]).flatten(1)).reshape(1024, 64, 64)
            n = torch.nn.functional.normalize
            return Encoded(f.flatten(1).T.contiguous().numpy(), n(f, dim=0), n(f - f.mean((1, 2), keepdim=True), dim=0)), rgb

        def _predict_patches(self, views, query_rows, query_rgbxy, episode_id):
            assert (query_rgbxy is not None) == (len({v.group for v in views if v.original}) > 1)
            x, y = np.concatenate([v.rows[0] for v in views]), np.concatenate([v.labels for v in views])
            d = query_rows[0] @ (x[y == 1].mean(0) - x[y == 0].mean(0))
            return (1 / (1 + np.exp(-d / d.std()))).astype(np.float32)

    return Fake


def picture(seed, w=160, h=112):
    """A red disc on a noisy blue ground."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    m = (yy - rng.integers(35, h - 35)) ** 2 + (xx - rng.integers(35, w - 35)) ** 2 < 25 ** 2
    im = np.where(m[..., None], [200, 60, 50], [40, 80, 160]) + rng.integers(-25, 25, (h, w, 3))
    return Image.fromarray(im.clip(0, 255).astype(np.uint8)), Image.fromarray(m.astype(np.uint8) * 255)


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


class Net(torch.nn.Module):
    """Nearest class mean on the table, in the place of TabPFN."""
    net, mix, layers, refiner = None, 0, 1, None

    def __init__(self, mode):
        super().__init__()
        self.mode, self.sizes = mode, []
        self.mean, self.W = torch.zeros(1, 1024), torch.linalg.qr(torch.randn(1024, 128, generator=torch.Generator().manual_seed(1)))[0]

    def classify(self, t, y):
        c, q = t[0, : y.shape[1]], t[0, y.shape[1]:]
        self.sizes.append(tuple(t.shape[1:]) + (len(c),))
        z = q @ (c[y[0]].mean(0) - c[~y[0]].mean(0))
        return (z / z.std())[None]


@pytest.mark.parametrize("shots", [1, 2])
def test_same_masks_as_segpfn_and_tuned_arms_work(shots, tmp_path):
    sp = stand_in()()
    q, gt = picture(9)
    refs = [picture(i) for i in range(shots)]
    arms = {"B": refine.Tuned(Net("pca"), "cpu"), "C": refine.Tuned(Net("proj"), "cpu"), "own-B": refine.Tuned(Net("pca"), "cpu")}
    crf = ["full+crf-segpfn", "none+crf-segpfn", "cluster+crf-segpfn", "lp+crf-en-segpfn+B"]
    out = refine.run_episode(sp, arms, ["segpfn+B"], refine.MODES, crf, q, refs, str(tmp_path / "0.npz"))
    for ours, theirs in (("full", "full"), ("none", "crf-only"), ("cluster", "no-refinement")):
        assert (out[ours + "+crf-segpfn"] == sp.predict(q, refs, mode=theirs, foreground_value=255)).all()
    assert (out["none-segpfn"] != out["none+crf-segpfn"]).any()
    gt = np.asarray(gt) > 0
    assert set(out) == {f"{m}-{n}" for m in refine.MODES for n in ("segpfn", "B", "C", "own-B", "en-segpfn+B")} | set(crf)
    assert all(iou(out["none-" + n], gt) > 0.6 for n in ("B", "C", "own-B")), {n: iou(m, gt) for n, m in out.items()}
    n = len(np.load(tmp_path / "0.npz")["idx"])
    assert arms["B"].model.sizes == [(1024 + n, 128, 1024)] * 4 and arms["C"].model.sizes == [(1024 + n, 128, 1024)] * 2
    assert arms["own-B"].model.sizes == [((shots + 1) * n, 128, shots * n)]
    z = np.load(tmp_path / "0.npz")
    assert len(z["p_B"]) == len(z["clusters"]) == len(z["prior"]) == n


@pytest.mark.parametrize("mix", [0, 2])                            # 2: with query attention
def test_the_real_network_gives_the_scores_of_the_evaluation(mix):
    torch.manual_seed(0)                                           # some random draws give almost constant scores
    x, y = torch.randn(80, 16), (torch.arange(60) % 3 == 0)
    x[:60] += y[:, None] * 0.8
    m = build_arm("trnpca", CKPT, 16, dim=16, mix=mix).eval()
    m.W.data.copy_(torch.eye(16))
    pos = torch.rand(20, 2) * 30
    for b in m.net.icl_blocks:
        if hasattr(b, "mixer"):
            torch.nn.init.normal_(b.mixer.out.weight, std=0.1)
    with torch.no_grad():
        want = torch.sigmoid(m(x[None, :60], y[None], x[None, 60:], pos[None])[0]).numpy()
    got = refine.Tuned(m, "cpu")(x.numpy(), y.numpy().astype(np.int64), (x[60:].numpy(), pos.numpy()))
    assert np.abs(got - want).max() < 1e-3 and want.std() > 0.05, (np.abs(got - want).max(), want.std())


def test_command_line_and_restart(tmp_path, monkeypatch):
    Fake = stand_in()
    monkeypatch.setattr("segpfn.model.SegPFN", Fake)
    eps = []
    for i in range(3):
        for j, (im, m) in enumerate((picture(i), picture(i + 50))):
            im.save(tmp_path / f"{i}_{j}.png"), m.save(tmp_path / f"{i}_{j}_m.png")
        f = lambda j, i=i: {"image": str(tmp_path / f"{i}_{j}.png"), "mask": str(tmp_path / f"{i}_{j}_m.png")}
        eps.append({"idx": i, "cls": "ab"[i % 2], "query": f(0), "supports": [f(1)]})
    spec = {"dataset": "syn", "split": "val", "shots": 1, "episodes": eps}
    json.dump(spec, open(tmp_path / "e.json", "w"))
    args = ["--episodes", str(tmp_path / "e.json"), "--modes", "none,full", "--segpfn", REPO, "--out", str(tmp_path / "r")]
    d = tmp_path / "r" / "syn_val_1shot"
    refine.main(args)
    want = (d / "episodes.jsonl").read_text()
    (d / "done.json").unlink()
    (d / "episodes.jsonl").write_text(want.splitlines(True)[0] + want.splitlines(True)[1][:40])      # killed in episode 2
    refine.main(args)
    assert (d / "episodes.jsonl").read_text() == want
    s = json.load(open(d / "full-segpfn" / "summary.json"))
    assert s["minmax"]["n_episodes"] == 3 and s["minmax"]["mIoU"] > 50
    json.dump({**spec, "split": "test"}, open(tmp_path / "t.json", "w"))
    with pytest.raises(AssertionError, match="validation"):
        refine.main(["--episodes", str(tmp_path / "t.json")] + args[2:])
