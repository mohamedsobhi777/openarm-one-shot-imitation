"""Dataset of demo/execution pairs on top of the token cache.

Labels are in the execution start image of the external camera: the pick target's pixel (mask centroid at
mid-height) and the goal's pixel (projection of goal_xy at the cylinder's mid height). Both are expressed as a
patch index on the 16x16 grid plus a continuous offset inside the patch (in patch units, [0, 1)).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import CAM, CYL_HEIGHT, TABLE_Z

COLOURS = ["red", "green", "blue", "yellow", "purple", "orange"]
RELATIONS = ["left", "right", "front", "behind"]
# Held-out (target colour, relation) combinations: never in training, reported separately at test time.
HELD_OUT = {("red", "front"), ("blue", "left"), ("green", "right"), ("yellow", "behind")}


# scene geometry for label augmentation (mirrors openarm_isaac.layout / tasks)
BOX_X = (0.16, 0.36); BOX_Y = {"right": (-0.40, -0.04), "left": (0.04, 0.40)}
MIN_MOVE = 0.10; OFFSET_MID = 0.13
REL_DIR = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0), "behind": (1.0, 0.0)}
MAX_CYL = 5


def side_of(y: float) -> str:
    return "left" if y >= 0 else "right"


def in_box(p) -> bool:
    (y0, y1) = BOX_Y[side_of(p[1])]
    return BOX_X[0] <= p[0] <= BOX_X[1] and y0 <= p[1] <= y1


def feasible_cyls(rec: dict, goal) -> list[int]:
    """Cylinders of a scene that could be moved to `goal` by the goal's arm: on the goal's side and at least MIN_MOVE
    away (the constraints of the generator and of the label augmentation). A colour-blind policy picks among these."""
    goal = np.asarray(goal, float); out = []
    for c in range(MAX_CYL):
        o = rec["objects"].get(f"cyl{c}")
        if o and side_of(o["xy"][1]) == side_of(goal[1]) and np.linalg.norm(np.array(o["xy"]) - goal) >= MIN_MOVE:
            out.append(c)
    return out


def object_pixel(root: Path, rec: dict, name: str, mask=None, labels=None) -> np.ndarray:
    """Pixel of an object's mask centroid in the start frame (projection of its known position if occluded)."""
    fr = rec["frames"]["start"]
    if mask is None:
        mask = np.asarray(Image.open(root / fr["overhead_mask"]))
        labels = {int(k): v for k, v in fr["mask_labels"].items()}
    prim = rec["objects"][name]["prim"]
    ids = [k for k, v in labels.items() if f"/World/Objects/{prim}/" in v or v.endswith(f"/World/Objects/{prim}")]
    m = np.isin(mask, ids)
    if m.sum() < 5:
        xy = rec["objects"][name]["xy"]
        return CAM.project([xy[0], xy[1], TABLE_Z + CYL_HEIGHT / 2])
    vv, uu = np.nonzero(m)
    return np.array([uu.mean(), vv.mean()])


def target_pixel(root: Path, rec: dict) -> np.ndarray:
    return object_pixel(root, rec, rec["target"])


class PairDataset(torch.utils.data.Dataset):
    """Query scenes with labels, each served with a demo (start, end) context.

    repair=True: the demo is drawn at random from any pair of the same (target colour, relation) class instead of
    the scene's own pair, since the label only depends on that class (demo and execution scenes are independent
    samples). demo_scenes=True: the demo start frames are also used as query scenes (their own goal is the label).
    augment=True (implies repair): every feasible (cylinder, relation) of a scene is a training label, so the same
    query frame appears with different labels and only the demo tells them apart (a demo of the matching class is
    drawn each time). Goals of augmented labels sit OFFSET_MID from the cup. Held-out classes are never used.
    All off for validation/test so evaluation uses the fixed generated pairs.
    """

    def __init__(self, root: str | Path, split: str = "all", cams=("overhead", "wrist_left", "wrist_right"), max_pairs: int | None = None,
                 repair: bool = False, demo_scenes: bool = False, augment: bool = False, tokens_dir: str = "tokens", rgb: bool = False):
        self.root = Path(root)
        self.tok = self.root / tokens_dir
        with (self.root / "index.jsonl").open() as index_file:
            self.pairs = [json.loads(line) for line in index_file]
        self.meta = json.loads((self.tok / "meta.json").read_text())
        self.cams = list(cams)
        self.patch = {c: np.load(self.tok / f"{c}_patch.npy", mmap_mode="r") for c in self.cams}
        self.cls = {c: np.load(self.tok / f"{c}_cls.npy", mmap_mode="r") for c in self.cams}
        # optional mean colour per token cell (icl.cache_rgb), appended to every token as 3 extra channels
        self.rgb = {c: np.load(self.tok / f"{c}_rgb.npy", mmap_mode="r") for c in self.cams} if rgb else None
        self.grid = self.meta["cams"]["overhead"]["grid"]
        self.ppx = CAM.res / self.grid    # pixels per patch
        self.frame_of = {h: fi for fi, (h, f) in enumerate(self.meta["frames"]) if f == "start"}   # half -> frame index of its start
        self.demo_end = [fi for fi, (h, f) in enumerate(self.meta["frames"]) if (h, f) == ("demo", "end")][0]
        idx = np.arange(len(self.pairs))
        self.combo = [(p["demo"]["objects"][p["demo"]["target"]]["colour"], p["demo"]["relation"]) for p in self.pairs]
        held = np.array([c in HELD_OUT for c in self.combo])
        if split == "seen":
            idx = idx[~held]
        elif split == "held_out":
            idx = idx[held]
        if max_pairs is not None:
            idx = idx[:max_pairs]
        self.idx = idx
        self.held = held
        self.repair = repair or augment
        self.augment = augment
        halves = ("execution", "demo") if demo_scenes else ("execution",)
        self.demo_pool = {}
        for k in idx:
            self.demo_pool.setdefault(self.combo[k], []).append(int(k))
        # per (pair, half) pixel of every cylinder cyl0..cyl4 (NaN if absent)
        cache = self.root / "labels_objects.npz"
        if cache.exists():
            self.obj_px = np.load(cache)["obj_px"]
        else:
            self.obj_px = np.full((len(self.pairs), 2, MAX_CYL, 2), np.nan)
            for k, p in enumerate(self.pairs):
                for hi, h in enumerate(("demo", "execution")):
                    fr = p[h]["frames"]["start"]
                    mask = np.asarray(Image.open(self.root / fr["overhead_mask"])); labels = {int(a): b for a, b in fr["mask_labels"].items()}
                    for c in range(MAX_CYL):
                        if f"cyl{c}" in p[h]["objects"]:
                            self.obj_px[k, hi, c] = object_pixel(self.root, p[h], f"cyl{c}", mask, labels)
            np.savez(cache, obj_px=self.obj_px)
        # samples: (pair, half, cylinder index, relation, goal_xy)
        self.scenes = []
        for k in idx:
            for h in halves:
                rec = self.pairs[k][h]
                if not augment:
                    self.scenes.append((int(k), h, int(rec["target"][3:]), rec["relation"], np.array(rec["goal_xy"], np.float32)))
                    continue
                cup = np.array(rec["objects"][rec["ref"]]["xy"])
                for r, d in REL_DIR.items():
                    goal = np.array(rec["goal_xy"]) if r == rec["relation"] else cup + OFFSET_MID * np.array(d)
                    if not in_box(goal):
                        continue
                    for c in range(MAX_CYL):
                        o = rec["objects"].get(f"cyl{c}")
                        if o is None or (o["colour"], r) in HELD_OUT or (o["colour"], r) not in self.demo_pool:
                            continue
                        if side_of(o["xy"][1]) != side_of(goal[1]) or np.linalg.norm(np.array(o["xy"]) - goal) < MIN_MOVE:
                            continue
                        self.scenes.append((int(k), h, c, r, goal.astype(np.float32)))
        # labels per (pair, half), computed once; masks are read from disk
        cache = self.root / "labels2.npz"
        if cache.exists():
            z = np.load(cache); self.pick_px = {h: z[f"pick_{h}"] for h in ("demo", "execution")}; self.goal_px = {h: z[f"goal_{h}"] for h in ("demo", "execution")}
        else:
            self.pick_px = {h: np.stack([target_pixel(self.root, p[h]) for p in self.pairs]) for h in ("demo", "execution")}
            self.goal_px = {h: np.stack([CAM.project([*p[h]["goal_xy"], TABLE_Z + CYL_HEIGHT / 2]) for p in self.pairs]) for h in ("demo", "execution")}
            np.savez(cache, **{f"pick_{h}": self.pick_px[h] for h in self.pick_px}, **{f"goal_{h}": self.goal_px[h] for h in self.goal_px})

    def __len__(self):
        return len(self.scenes)

    def px_to_label(self, px):
        g = np.clip(np.floor(px / self.ppx), 0, self.grid - 1).astype(np.int64)   # (u_patch, v_patch)
        off = px / self.ppx - g
        return int(g[1] * self.grid + g[0]), off.astype(np.float32)

    def context(self, k: int, half: str, d: int) -> dict:
        """Tokens (3 frames, T, D[+3]) per camera: demo start and end of pair d, then the start frame of (k, half)."""
        rows = [(d, 0), (d, self.demo_end), (k, self.frame_of[half])]
        tokens = {}
        for cam in self.cams:
            t = np.stack([self.patch[cam][p][f] for p, f in rows]).astype(np.float32)
            if self.rgb is not None:
                t = np.concatenate([t, np.stack([self.rgb[cam][p][f] for p, f in rows]).astype(np.float32)], axis=-1)
            tokens[cam] = torch.from_numpy(t)
        return tokens

    def demo_labels(self, d: int):
        """Patch indices of the demonstrated cylinder in the demo start frame (mask centroid) and end frame (its goal)."""
        dt = int(self.pairs[d]["demo"]["target"][3:])
        return self.px_to_label(self.obj_px[d, 0, dt])[0], self.px_to_label(self.goal_px["demo"][d])[0]

    def __getitem__(self, i):
        k, half, c, rel, goal_xy = self.scenes[i]
        colour = self.pairs[k][half]["objects"][f"cyl{c}"]["colour"]
        pool = self.demo_pool[(colour, rel)]
        d = pool[int(torch.randint(len(pool), (1,)))] if self.repair else k
        qf = self.frame_of[half]
        tokens = self.context(k, half, d)
        cls = {cam: torch.from_numpy(np.stack([self.cls[cam][d][0], self.cls[cam][d][self.demo_end], self.cls[cam][k][qf]]).astype(np.float32)) for cam in self.cams}
        demo_start_idx, demo_end_idx = self.demo_labels(d)
        hi = 0 if half == "demo" else 1
        pick_px = self.obj_px[k, hi, c]
        goal_px = CAM.project([goal_xy[0], goal_xy[1], TABLE_Z + CYL_HEIGHT / 2])
        pick_idx, pick_off = self.px_to_label(pick_px)
        goal_idx, goal_off = self.px_to_label(goal_px)
        p = self.pairs[k]
        return {"tokens": tokens, "cls": cls, "pick_idx": pick_idx, "pick_off": torch.from_numpy(pick_off),
                "goal_idx": goal_idx, "goal_off": torch.from_numpy(goal_off),
                "pick_px": torch.from_numpy(pick_px.astype(np.float32)), "goal_px": torch.from_numpy(goal_px.astype(np.float32)),
                "goal_xy": torch.from_numpy(np.asarray(goal_xy, np.float32)), "pair": k, "demo_pair": d,
                "half_i": hi, "cyl": c, "demo_start_idx": demo_start_idx, "demo_end_idx": demo_end_idx,
                "held_out": bool((colour, rel) in HELD_OUT)}
