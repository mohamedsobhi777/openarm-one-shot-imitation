"""Frozen-encoder token cache for a sorting dataset (variable number of key frames per pair).

Every frame of every pair (demo after 0..K steps, execution after 0..J steps) becomes one row of
`tokens/{cam}_patch.npy` (rows, tokens, dim) and `tokens/{cam}_cls.npy`; `tokens/meta.json` maps each pair to its
demo and execution row ids. Same encoder and pooling as cache_tokens.py.

Usage: python -m icl.cache_sort_tokens <dataset_dir>
"""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

from .encode import CAMS, ENCODER, FrozenEncoder


def main(root: Path, encoder: str = ENCODER, batch: int = 32):
    pairs = [json.loads(l) for l in open(root / "index.jsonl")]
    rows = []          # (pair index, half, k)
    index = {}
    for i, p in enumerate(pairs):
        index[i] = {}
        for half in ("demo", "execution"):
            index[i][half] = []
            for k in range(len(p[half]["frames"])):
                index[i][half].append(len(rows)); rows.append((i, half, k))
    n = len(rows)
    enc = FrozenEncoder(encoder)
    out_dir = root / "tokens"; out_dir.mkdir(exist_ok=True)
    meta = {"encoder": encoder, "n_pairs": len(pairs), "n_rows": n, "rows": index, "cams": {}, "dim": enc.dim}
    t0 = time.perf_counter()
    for cam, px, pool in CAMS:
        g = enc.grids[cam]
        meta["cams"][cam] = {"px": px, "grid": g, "tokens": g * g}
        tok = np.lib.format.open_memmap(out_dir / f"{cam}_patch.npy", mode="w+", dtype=np.float16, shape=(n, g * g, enc.dim))
        cls = np.lib.format.open_memmap(out_dir / f"{cam}_cls.npy", mode="w+", dtype=np.float16, shape=(n, enc.dim))
        for b0 in range(0, n, batch):
            ims = np.stack([np.asarray(Image.open(root / pairs[i][half]["frames"][k][cam]).convert("RGB")) for i, half, k in rows[b0:b0 + batch]])
            p, c = enc(cam, ims)
            tok[b0:b0 + len(ims)] = p.cpu().numpy(); cls[b0:b0 + len(ims)] = c.cpu().numpy()
        tok.flush(); cls.flush()
        print(f"{cam}: {n} images -> {g}x{g} tokens, {time.perf_counter() - t0:.0f}s", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(Path(args[0]))
