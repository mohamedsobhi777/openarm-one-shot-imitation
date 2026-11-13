"""Mean colour of every token cell, aligned with an existing token cache.

DINOv2 is trained with colour-jitter and grayscale augmentation, so its patch tokens are partly colour-invariant.
These raw cell colours give the model an explicit colour channel: for each pair, frame and camera, the image is
box-averaged to the camera's token grid (28x28-pixel cells for the 16x16 external and 8x8 wrist grids), stored as
(n_pairs, n_frames, g*g, 3) float16 in [0, 1], row-major (v, u) like the patch tokens.

Usage: python -m icl.cache_rgb <dataset_dir> [--tokens-dir tokens_pool2]
"""
from __future__ import annotations

import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image


def cell_rgb(img, grid: int) -> np.ndarray:
    """(g*g, 3) mean colour per cell of a square image (PIL image or HxWx3 uint8 array)."""
    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8))
    a = np.asarray(im.convert("RGB").resize((grid, grid), Image.BOX), dtype=np.float32) / 255.0
    return a.reshape(grid * grid, 3)


def _work(args):
    root, rec, frames, cams = args
    return {cam: np.stack([cell_rgb(Image.open(root / rec[h]["frames"][f][cam]), g) for h, f in frames]) for cam, g in cams}


def main(root: Path, tokens_dir: str = "tokens_pool2", workers: int = 12):
    meta = json.loads((root / tokens_dir / "meta.json").read_text())
    pairs = [json.loads(l) for l in open(root / "index.jsonl")]
    cams = [(c, meta["cams"][c]["grid"]) for c in meta["cams"]]
    frames = [tuple(f) for f in meta["frames"]]
    arrs = {c: np.lib.format.open_memmap(root / tokens_dir / f"{c}_rgb.npy", mode="w+", dtype=np.float16,
                                         shape=(len(pairs), len(frames), g * g, 3)) for c, g in cams}
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        for i, out in enumerate(pool.imap(_work, [(root, p, frames, cams) for p in pairs], chunksize=8)):
            for c in arrs:
                arrs[c][i] = out[c]
    for a in arrs.values():
        a.flush()
    print(f"{root.name}: cell colours for {len(pairs)} pairs x {len(frames)} frames x {len(cams)} cameras, {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    td = sys.argv[sys.argv.index("--tokens-dir") + 1] if "--tokens-dir" in sys.argv else "tokens_pool2"
    main(Path(args[0]), td)
