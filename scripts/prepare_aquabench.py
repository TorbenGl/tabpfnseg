"""One-time conversion of AQUABENCH (HF dataset TorbenGl/AQUABENCH, gated) into the layout tabpfnseg reads.

    hf download TorbenGl/AQUABENCH --repo-type dataset --revision <rev> --local-dir datasets/AQUABENCH_hf
    python scripts/prepare_aquabench.py datasets/AQUABENCH_hf datasets/aquabench            # all configs
    python scripts/prepare_aquabench.py datasets/AQUABENCH_hf datasets/aquabench --configs suim deepfish

Output per config <cfg> and split <s> in {train, validation, test}:
    <out>/<cfg>/<s>/img/<row:05d>.png      RGB, as shipped (already at the AQUABENCH size, e.g. 576x1024)
    <out>/<cfg>/<s>/mask/<row:05d>.png     uint8 class-index map (0 = background, 255 = ignore)
    <out>/<cfg>/<s>/pairs.tsv              one line per (row, class present): class_id, row, fraction of valid pixels
    <out>/<cfg>/meta.json                  copy of _metadata/<cfg>.json + the source revision (if given)
Nothing is filtered here; thresholds (min_frac, excluded classes) are applied when episodes are built.
"""
import argparse
import glob
import io
import json
import os

import numpy as np
from PIL import Image

CONFIGS = ["coralscapes", "cou", "deepfish", "l4s", "liaci", "seaclear", "suim", "trashcan", "uiis10k"]
SPLITS = ["train", "validation", "test"]


def _bytes(cell):
    return cell["bytes"] if isinstance(cell, dict) else cell


def convert(src, out, cfg, revision=None):
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(out, cfg), exist_ok=True)
    meta = json.load(open(os.path.join(src, "_metadata", f"{cfg}.json")))
    meta["source_revision"] = revision
    json.dump(meta, open(os.path.join(out, cfg, "meta.json"), "w"), indent=1)
    for split in SPLITS:
        files = sorted(glob.glob(os.path.join(src, cfg, split, "*.parquet")))
        if not files:
            print(f"[aquabench] {cfg}/{split}: no parquet files, skipped")
            continue
        d = os.path.join(out, cfg, split)
        os.makedirs(os.path.join(d, "img"), exist_ok=True)
        os.makedirs(os.path.join(d, "mask"), exist_ok=True)
        lines, row = [], 0
        for f in files:
            t = pq.read_table(f, columns=["image", "mask"]).to_pylist()
            for r in t:
                ip, mp = os.path.join(d, "img", f"{row:05d}.png"), os.path.join(d, "mask", f"{row:05d}.png")
                if not os.path.exists(ip):
                    with open(ip, "wb") as fh:
                        fh.write(_bytes(r["image"]))
                m = np.asarray(Image.open(io.BytesIO(_bytes(r["mask"]))))
                if m.ndim == 3:
                    m = m[..., 0]
                m = m.astype(np.uint8)
                if not os.path.exists(mp):
                    Image.fromarray(m).save(mp)
                valid = m != 255
                n = max(int(valid.sum()), 1)
                ids, counts = np.unique(m[valid], return_counts=True)
                for c, k in zip(ids.tolist(), counts.tolist()):
                    lines.append(f"{c}\t{row:05d}\t{k / n:.6f}")
                row += 1
        open(os.path.join(d, "pairs.tsv"), "w").write("\n".join(lines) + "\n")
        print(f"[aquabench] {cfg}/{split}: {row} images, {len(lines)} (image, class) pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="local copy of the HF dataset repo (contains _metadata/ and <cfg>/<split>/*.parquet)")
    ap.add_argument("out")
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--revision", default=None, help="HF revision that was downloaded (recorded in meta.json)")
    a = ap.parse_args()
    for cfg in a.configs:
        convert(a.src, a.out, cfg, a.revision)
