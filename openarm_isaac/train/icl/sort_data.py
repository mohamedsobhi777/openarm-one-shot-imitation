"""Step-level dataset for the sorting task on top of the sorting token cache.

A sample is (pair, j): the demo key frames 0..K (padded to MAX_DEMO_FRAMES, with a validity mask) and the
execution frame after j steps as the query. Label: stop if j == J (every sortable object is in its bin), else the
next object to move (pixel of its mask centroid in the query frame, as patch index + in-patch offset) and its bin
slot (pixel of the slot at the object's mid height).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import CAM, TABLE_Z

MAX_DEMO_FRAMES = 5          # demo start + up to 4 steps
QUERY_ID = MAX_DEMO_FRAMES   # frame-type id of the query frame
N_FRAME_TYPES = MAX_DEMO_FRAMES + 1
HEIGHTS = {"short": 0.05, "tall": 0.07, "cylinder": 0.05}   # layout.CYL_HEIGHT, CYL_TALL_HEIGHT (tall became 7 cm)
PLACE_DZ = 0.006             # tray floor thickness (task_env.TaskEnv.place_dz with bins)
# Held-out (type -> bin) assignments: a pair is held out if its rule contains any of them.
HELD_OUT_SORT = {("red", "short", "A"), ("blue", "tall", "B"), ("green", "tall", "A"), ("yellow", "short", "B")}


def mask_centroid(root: Path, frame: dict, prim: str):
    mask = np.asarray(Image.open(root / frame["overhead_mask"]))
    labels = {int(k): v for k, v in frame["mask_labels"].items()}
    ids = [k for k, v in labels.items() if f"/World/Objects/{prim}/" in v or v.endswith(f"/World/Objects/{prim}")]
    m = np.isin(mask, ids)
    if m.sum() < 5:
        return None
    vv, uu = np.nonzero(m)
    return np.array([uu.mean(), vv.mean()])


def is_held_out(pair: dict) -> bool:
    return any((c, s, o) in HELD_OUT_SORT for c, s, o in pair["rule"])


def assignment(half: dict) -> dict:
    return {(o["colour"], o["kind"]): o["outcome"] for o in half["objects"].values()}


def compatible(demo_assign: dict, exec_assign: dict) -> bool:
    """A demo can serve an execution scene if it shows every type of the scene with the same outcome."""
    return all(t in demo_assign and demo_assign[t] == o for t, o in exec_assign.items())


class SortStepDataset(torch.utils.data.Dataset):
    """repair=True: the demo is drawn from any pair whose demo is compatible with the query scene (same outcome for
    every type in the scene); demo_scenes=True: demo scenes (with their own step labels) also serve as query scenes.
    Both off for validation/test (fixed generated pairs)."""

    def __init__(self, root: str | Path, split: str = "all", cams=("overhead", "wrist_left", "wrist_right"), max_pairs: int | None = None,
                 repair: bool = False, demo_scenes: bool = False):
        self.root = Path(root)
        self.pairs = [json.loads(l) for l in open(self.root / "index.jsonl")]
        self.meta = json.loads((self.root / "tokens" / "meta.json").read_text())
        self.rows = {int(k): v for k, v in self.meta["rows"].items()}
        self.cams = list(cams)
        self.patch = {c: np.load(self.root / "tokens" / f"{c}_patch.npy", mmap_mode="r") for c in self.cams}
        self.cls = {c: np.load(self.root / "tokens" / f"{c}_cls.npy", mmap_mode="r") for c in self.cams}
        self.grid = self.meta["cams"]["overhead"]["grid"]
        self.ppx = CAM.res / self.grid
        self.dims = {c: self.meta["cams"][c]["tokens"] for c in self.cams}
        held = np.array([is_held_out(p) for p in self.pairs])
        pidx = np.arange(len(self.pairs))
        if split == "seen":
            pidx = pidx[~held]
        elif split == "held_out":
            pidx = pidx[held]
        if max_pairs is not None:
            pidx = pidx[:max_pairs]
        # samples: (pair, half, j) for j in 0..J
        halves = ("execution", "demo") if demo_scenes else ("execution",)
        self.samples = [(int(i), h, j) for i in pidx for h in halves for j in range(len(self.pairs[i][h]["order"]) + 1)]
        self.held = held
        self.repair = repair
        self.demo_assign = [assignment(p["demo"]) for p in self.pairs]
        self.pool = {}
        if repair:
            for i in pidx:
                for h in halves:
                    ex = assignment(self.pairs[i][h])
                    self.pool[(int(i), h)] = [int(j) for j in pidx if compatible(self.demo_assign[j], ex)]
        cache = self.root / "tokens" / "labels_sort.npz"
        if cache.exists():
            z = np.load(cache); self.pick_px, self.goal_px = z["pick_px"], z["goal_px"]
        else:   # labels for every (pair, half, j<J) of the whole file, indexed by frame row
            n_rows = self.meta["n_rows"]
            self.pick_px = np.full((n_rows, 2), np.nan); self.goal_px = np.full((n_rows, 2), np.nan)
            for i, p in enumerate(self.pairs):
                for h in ("execution", "demo"):
                    ex = p[h]
                    for j, obj in enumerate(ex["order"]):
                        row = self.rows[i][h][j]
                        o = ex["objects"][obj]
                        hh = HEIGHTS[o["kind"]]
                        px = mask_centroid(self.root, ex["frames"][j], o["prim"])
                        if px is None:
                            px = CAM.project([o["xy"][0], o["xy"][1], TABLE_Z + hh / 2])
                        self.pick_px[row] = px
                        g = ex["goals"][obj]
                        self.goal_px[row] = CAM.project([g[0], g[1], TABLE_Z + PLACE_DZ + hh / 2])
            np.savez(cache, pick_px=self.pick_px, goal_px=self.goal_px)

    def __len__(self):
        return len(self.samples)

    def px_to_label(self, px):
        g = np.clip(np.floor(px / self.ppx), 0, self.grid - 1).astype(np.int64)
        off = px / self.ppx - g
        return int(g[1] * self.grid + g[0]), off.astype(np.float32)

    def frames_for(self, i: int, j: int, demo_rows=None, half: str = "execution", demo_pair: int | None = None):
        """Token tensors (F, T, D) per camera for demo rows (default: the demo frames of pair demo_pair, or i) + frame j of (i, half)."""
        demo_rows = self.rows[i if demo_pair is None else demo_pair]["demo"] if demo_rows is None else demo_rows
        q_row = self.rows[i][half][j]
        tokens, valid = {}, np.zeros(MAX_DEMO_FRAMES + 1, dtype=bool)
        ids = np.full(MAX_DEMO_FRAMES + 1, QUERY_ID, dtype=np.int64)
        for c in self.cams:
            t = np.zeros((MAX_DEMO_FRAMES + 1, self.dims[c], self.meta["dim"]), dtype=np.float32)
            for f, r in enumerate(demo_rows[:MAX_DEMO_FRAMES]):
                t[f] = self.patch[c][r]
            t[-1] = self.patch[c][q_row]
            tokens[c] = torch.from_numpy(t)
        valid[: min(len(demo_rows), MAX_DEMO_FRAMES)] = True; valid[-1] = True
        ids[: len(demo_rows)] = np.arange(len(demo_rows))[:MAX_DEMO_FRAMES] if len(demo_rows) <= MAX_DEMO_FRAMES else np.arange(MAX_DEMO_FRAMES)
        return tokens, torch.from_numpy(ids), torch.from_numpy(valid)

    def __getitem__(self, n):
        i, half, j = self.samples[n]
        p = self.pairs[i]; ex = p[half]
        d = i
        if self.repair:
            pool = self.pool[(i, half)]
            d = pool[int(torch.randint(len(pool), (1,)))]
        tokens, ids, valid = self.frames_for(i, j, half=half, demo_pair=d)
        stop = j == len(ex["order"])
        if stop:
            pick_idx, pick_off, goal_idx, goal_off = 0, np.zeros(2, np.float32), 0, np.zeros(2, np.float32)
            pick_px = goal_px = np.zeros(2, np.float32); goal_xy = np.zeros(2, np.float32); h = 0.0
        else:
            row = self.rows[i][half][j]
            pick_px, goal_px = self.pick_px[row], self.goal_px[row]
            pick_idx, pick_off = self.px_to_label(pick_px); goal_idx, goal_off = self.px_to_label(goal_px)
            obj = ex["order"][j]
            goal_xy = np.array(ex["goals"][obj], np.float32); h = HEIGHTS[ex["objects"][obj]["kind"]]
        # demo pointer labels: in demo frame f, the object moved at step f (frames 0..K-1, and f+1 must be a demo frame)
        dptr = np.full(MAX_DEMO_FRAMES, -100, dtype=np.int64)
        for f in range(min(len(self.pairs[d]["demo"]["order"]), MAX_DEMO_FRAMES - 1)):
            dptr[f] = self.px_to_label(self.pick_px[self.rows[d]["demo"][f]])[0]
        return {"tokens": tokens, "frame_ids": ids, "valid": valid, "stop": float(stop), "dptr_idx": torch.from_numpy(dptr),
                "pick_idx": pick_idx, "pick_off": torch.from_numpy(pick_off), "goal_idx": goal_idx, "goal_off": torch.from_numpy(goal_off),
                "pick_px": torch.from_numpy(np.asarray(pick_px, np.float32)), "goal_px": torch.from_numpy(np.asarray(goal_px, np.float32)),
                "goal_xy": torch.from_numpy(goal_xy), "obj_h": float(h), "pair": i, "j": j, "demo_pair": d, "is_demo_scene": half == "demo",
                "held_out": bool(self.held[i])}
