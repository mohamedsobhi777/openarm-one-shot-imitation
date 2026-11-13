"""Frozen-encoder token cache for a generated dataset.

For each pair and frame (demo start, demo end, execution start) the DINOv2 ViT-S/14 (reg4) patch tokens of the
external camera (448 px -> 32x32 patches, average-pooled to 16x16) and of both wrist cameras (224 px -> 16x16,
pooled to 8x8) are stored as float16 memmaps, plus the CLS token per image. Patch grids are kept in row-major
(v, u) order so a patch index maps back to a pixel location.

Usage: python -m icl.cache_tokens <dataset_dir> [--out tokens] [--overhead-grid 16|32] [--encoder vit_small_patch14_reg4_dinov2.lvd142m]
The runs in this project use --out tokens_pool2 (16x16 external grid); the 32x32 cache is --out tokens --overhead-grid 32.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

from .encode import CAMS, ENCODER, FrozenEncoder

FRAMES = [("demo", "start"), ("demo", "end"), ("execution", "start")]


def main(root: Path, encoder: str = ENCODER, batch: int = 32, out: str = "tokens", overhead_grid: int = 16):
    pairs = [json.loads(l) for l in open(root / "index.jsonl")]
    n = len(pairs)
    enc = FrozenEncoder(encoder, grids={"overhead": overhead_grid})
    out_dir = root / out; out_dir.mkdir(exist_ok=True)
    meta = {"encoder": encoder, "n_pairs": n, "frames": FRAMES, "cams": {}, "dim": enc.dim}
    t0 = time.perf_counter()
    for cam, px, pool in CAMS:
        g = enc.grids[cam]
        meta["cams"][cam] = {"px": px, "grid": g, "tokens": g * g}
        tok = np.lib.format.open_memmap(out_dir / f"{cam}_patch.npy", mode="w+", dtype=np.float16, shape=(n, len(FRAMES), g * g, enc.dim))
        cls = np.lib.format.open_memmap(out_dir / f"{cam}_cls.npy", mode="w+", dtype=np.float16, shape=(n, len(FRAMES), enc.dim))
        for fi, (half, frame) in enumerate(FRAMES):
            for b0 in range(0, n, batch):
                ims = np.stack([np.asarray(Image.open(root / pairs[i][half]["frames"][frame][cam]).convert("RGB")) for i in range(b0, min(n, b0 + batch))])
                p, c = enc(cam, ims)
                tok[b0:b0 + len(ims), fi] = p.cpu().numpy(); cls[b0:b0 + len(ims), fi] = c.cpu().numpy()
        tok.flush(); cls.flush()
        print(f"{cam}: {n * len(FRAMES)} images -> {g}x{g} tokens, {time.perf_counter() - t0:.0f}s", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    main(Path(args[0]), opt("--encoder", ENCODER), out=opt("--out", "tokens"), overhead_grid=int(opt("--overhead-grid", 16)))
