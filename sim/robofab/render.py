"""Render an episode headlessly: GIF, MP4 and a key-frame filmstrip.

    uv run python -m robofab.render --seed 3 --distractors 2 --relation left --out runs/demo
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .rollout import Env
from .tasks import sample_relational_scene

KEYFRAMES = ["pregrasp", "grasped", "lifted", "above_goal", "released", "final"]


class FrameRecorder:
    def __init__(self, model: mujoco.MjModel, camera: str, width: int, height: int, fps: int, ctrl_dt: float):
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = camera
        self.every = max(1, round(1.0 / (fps * ctrl_dt)))
        self.ticks = 0
        self.frames: list[np.ndarray] = []
        self.keyframes: dict[str, np.ndarray] = {}

    def _shot(self, data: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(data, camera=self.camera)
        return self.renderer.render().copy()

    def on_tick(self, data: mujoco.MjData) -> None:
        self.ticks += 1
        if self.ticks % self.every == 0:
            self.frames.append(self._shot(data))

    def on_phase(self, label: str, data: mujoco.MjData) -> None:
        if label in KEYFRAMES:
            self.keyframes[label] = self._shot(data)


def filmstrip(frames: list[np.ndarray], labels: list[str], width: int = 480, cols: int | None = None) -> Image.Image:
    """Labelled key frames in a grid (one row by default)."""
    h0, w0, _ = frames[0].shape
    w, h = width, round(width * h0 / w0)
    cols = cols or len(frames)
    rows = -(-len(frames) // cols)
    font = ImageFont.load_default(size=30)
    sheet = Image.new("RGB", (w * cols, h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (f, lab) in enumerate(zip(frames, labels)):
        x, y = (i % cols) * w, (i // cols) * h
        sheet.paste(Image.fromarray(f).resize((w, h), Image.LANCZOS), (x, y))
        box = draw.textbbox((x + 10, y + 8), lab, font=font)
        draw.rectangle([box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3], fill=(255, 255, 255))
        draw.text((x + 10, y + 8), lab, fill=(0, 0, 0), font=font)
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", type=int, default=2)
    ap.add_argument("--relation", default="left")
    ap.add_argument("--camera", default="iso")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default="runs/demo")
    args = ap.parse_args()

    env = Env()
    scene = sample_relational_scene(np.random.default_rng(args.seed), args.distractors, args.relation)
    rec = FrameRecorder(env.model, args.camera, args.width, args.height, args.fps, env.cfg.ctrl_dt)
    result = env.run(scene, on_tick=rec.on_tick, on_phase=rec.on_phase)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result.items()})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out.with_suffix(".mp4"), rec.frames, fps=args.fps)
    small = [np.asarray(Image.fromarray(f).resize((args.width // 2, args.height // 2))) for f in rec.frames]
    imageio.mimsave(out.with_suffix(".gif"), small, duration=1.0 / args.fps, loop=0)
    Image.fromarray(rec.frames[0]).save(out.parent / f"{out.name}_scene.png")
    got = [k for k in KEYFRAMES if k in rec.keyframes]
    if got:
        frames = [rec.keyframes[k] for k in got]
        names = [k.replace("_", " ") for k in got]
        filmstrip(frames, names).save(out.parent / f"{out.name}_filmstrip.png")
        filmstrip(frames, names, cols=3).save(out.parent / f"{out.name}_grid.png")
    print(f"wrote {out}.mp4, {out}.gif and {out.name}_filmstrip.png ({len(rec.frames)} frames, keyframes: {got})")


if __name__ == "__main__":
    main()
