"""Step-level dataset for the sorting task on top of the sorting token cache.

A sample is (pair, j): the demo key frames 0..K (padded to MAX_DEMO_FRAMES, with a validity mask) and the
execution frame after j steps as the query. Label: stop if j == J (every sortable object is in its bin), else the
next object to move (pixel of its mask centroid in the query frame, as patch index + in-patch offset) and its bin
slot (pixel of the slot at the object's mid height).
"""
from __future__ import annotations

import json, os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .camera import CAM, TABLE_Z

MAX_DEMO_FRAMES = 5          # demo start + up to 4 steps
MAX_OBJECTS = 8        # objects per scene in the type-match labels (the generator makes 2 to 7)
QUERY_ID = MAX_DEMO_FRAMES   # frame-type id of the query frame
N_FRAME_TYPES = MAX_DEMO_FRAMES + 1
HEIGHTS = {"short": 0.05, "tall": 0.07, "cylinder": 0.05}   # layout.CYL_HEIGHT, CYL_TALL_HEIGHT (tall became 7 cm)
PLACE_DZ = 0.006             # tray floor thickness (task_env.TaskEnv.place_dz with bins)
BIN_XY = {"A": (0.20, 0.0), "B": (0.34, 0.0)}   # layout.SORT_BIN_XY
SLOT_DY = 0.06               # layout.SORT_SLOT_DY: a bin's slot for the left / right arm side is at y = +- SLOT_DY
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


def mask_centroids(root: Path, frame: dict, prims: dict) -> dict:
    """name -> mask centroid (or None) for several objects of one frame, reading the mask once."""
    mask = np.asarray(Image.open(root / frame["overhead_mask"]))
    labels = {int(k): v for k, v in frame["mask_labels"].items()}
    out = {}
    for name, prim in prims.items():
        ids = [k for k, v in labels.items() if f"/World/Objects/{prim}/" in v or v.endswith(f"/World/Objects/{prim}")]
        m = np.isin(mask, ids)
        if m.sum() < 5:
            out[name] = None
        else:
            vv, uu = np.nonzero(m); out[name] = np.array([uu.mean(), vv.mean()])
    return out


def slot_xy(bin_name: str, side: str) -> np.ndarray:
    bx, by = BIN_XY[bin_name]
    return np.array([bx, by + (SLOT_DY if side == "left" else -SLOT_DY)])


def relabel(half: dict, demo_assign: dict):
    """Outcome of every object of a scene under the rule another demonstration shows, or None if that demonstration
    does not show every type in the scene or sends two objects to the same (bin, side) slot. A rule that sorts
    nothing in the scene is kept: the right first decision is then to stop."""
    out = {}
    for n, o in half["objects"].items():
        t = (o["colour"], o["kind"])
        if t not in demo_assign:
            return None
        out[n] = demo_assign[t]
    slots = [(b, half["objects"][n]["side"]) for n, b in out.items() if b != "leave"]
    return out if len(set(slots)) == len(slots) else None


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
    Both off for validation/test (fixed generated pairs).
    rule_aug=p: with probability p a frame is relabelled under the rule of another demonstration that shows every
    type in the scene, agrees with the steps already taken in the frame (so the frame is also a state of that rule)
    and differs on what remains: any remaining object that rule sorts is the pick (drawn at random), its slot in
    that rule's bin is the goal, and if that rule sorts nothing more the label is to stop. The same frame then
    carries different labels under different demonstrations, so the scene alone cannot predict the decision.
    stay_labels=True: every sample also carries the patches of the objects its demonstration leaves on the table
    (stay_mask, for SortICLModel(stay_pointer=True)); without it the mask is empty and has_stay is False.
    type_labels=True: every sample also carries the patch of every object still on the table in the query frame, the
    patch of every object in the first frame of its demonstration, and for every such pair whether the two have the
    same colour and size (tm_q, tm_d, tm_qmask, tm_dmask, tm_same; for SortICLModel(type_match=True)). Without it the
    masks are empty.
    nodemo_aug=p: with probability p a sample is shown a demonstration without a step, one frame only (the query frame
    itself, or the first or the last frame of its demonstration, drawn at random), and its label is to stop. Without
    it no training sample has such a demonstration, so what a model does with one (the controls without a
    demonstration and with the final image only) is not trained. Such a sample carries no pointer or match labels.
    nodemo_keep_id=True: when that one frame is the last frame of the demonstration, it keeps the frame index it has
    in the full demonstration (1 to 4), which is how scripts/eval_sort.py passes the final image; otherwise the one
    frame always has index 0, and a model trained so stops on a single frame with index 0 only."""

    def __init__(self, root: str | Path, split: str = "all", cams=("overhead", "wrist_left", "wrist_right"), max_pairs: int | None = None,
                 repair: bool = False, demo_scenes: bool = False, rule_aug: float = 0.0, stay_labels: bool = False,
                 type_labels: bool = False, nodemo_aug: float = 0.0, nodemo_keep_id: bool = False):
        self.root = Path(root)
        self.nodemo_aug = nodemo_aug; self.nodemo_keep_id = nodemo_keep_id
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
        self.rule_aug, self.aug_pool, self.obj_px = rule_aug, {}, {}
        if rule_aug > 0:
            for i in pidx:
                for h in halves:
                    half = self.pairs[i][h]; order = half["order"]
                    own = {n: o["outcome"] for n, o in half["objects"].items()}
                    pools = [[] for _ in range(len(order) + 1)]          # one pool per frame j (after j steps)
                    for d in pidx:
                        r = relabel(half, self.demo_assign[d])
                        if r is None or r == own:
                            continue
                        for j in range(len(order) + 1):
                            if j and r[order[j - 1]] != own[order[j - 1]]:
                                break                                    # that rule would not have taken step j-1
                            pools[j].append(int(d))                      # agrees on the moved objects, so differs on the rest
                    for j, pool in enumerate(pools):
                        self.aug_pool[(int(i), h, j)] = pool
        self.type_labels = type_labels
        if rule_aug > 0 or stay_labels or type_labels:
            # pixel of every object in the first frame of every scene (mask centroid, projected centre as fallback)
            ocache = self.root / "tokens" / "labels_sort_objects.json"
            if ocache.exists():
                self.obj_px = {tuple(k.split("/")): v for k, v in json.loads(ocache.read_text()).items()}
            else:
                for i, p in enumerate(self.pairs):
                    for h in ("execution", "demo"):
                        ex = p[h]
                        cen = mask_centroids(self.root, ex["frames"][0], {n: o["prim"] for n, o in ex["objects"].items()})
                        self.obj_px[(str(i), h)] = {n: (cen[n] if cen[n] is not None else CAM.project([o["xy"][0], o["xy"][1], TABLE_Z + HEIGHTS[o["kind"]] / 2])).tolist()
                                                    for n, o in ex["objects"].items()}
                tmp = ocache.with_name(f"{ocache.name}.{os.getpid()}.tmp")   # atomic: parallel runs may build it at once
                tmp.write_text(json.dumps({"/".join(k): v for k, v in self.obj_px.items()})); tmp.replace(ocache)
        self.stay_labels = stay_labels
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
        aug = None
        if self.rule_aug > 0 and self.aug_pool[(i, half, j)] and float(torch.rand(())) < self.rule_aug:
            pool = self.aug_pool[(i, half, j)]
            d = pool[int(torch.randint(len(pool), (1,)))]
            aug = relabel(ex, self.demo_assign[d])
        nostep = self.nodemo_aug > 0 and float(torch.rand(())) < self.nodemo_aug
        if nostep:   # a demonstration without a step: one frame, and the label is to stop
            k = int(torch.randint(3, (1,)))
            one = self.rows[i][half][j] if k == 0 else self.rows[d]["demo"][0 if k == 1 else -1]
            tokens, ids, valid = self.frames_for(i, j, demo_rows=[one], half=half)
            if self.nodemo_keep_id and k == 2:   # the final image with its own frame index
                ids[0] = min(len(self.rows[d]["demo"]), MAX_DEMO_FRAMES) - 1
            aug = None
        else:
            tokens, ids, valid = self.frames_for(i, j, half=half, demo_pair=d)
        cands = [n for n, b in aug.items() if b != "leave" and n not in ex["order"][:j]] if aug is not None else []
        stop = nostep or (j == len(ex["order"]) if aug is None else not cands)
        if cands:   # frame under another demonstrated rule: any remaining object that rule sorts, to its slot in that rule's bin
                    # (objects not yet moved are where they were in the first frame)
            obj = cands[int(torch.randint(len(cands), (1,)))]; o = ex["objects"][obj]; h = HEIGHTS[o["kind"]]
            pick_px = np.asarray(self.obj_px[(str(i), half)][obj])
            goal_xy = slot_xy(aug[obj], o["side"]).astype(np.float32)
            goal_px = CAM.project([goal_xy[0], goal_xy[1], TABLE_Z + PLACE_DZ + h / 2])
            pick_idx, pick_off = self.px_to_label(pick_px); goal_idx, goal_off = self.px_to_label(goal_px)
        elif stop:
            pick_idx, pick_off, goal_idx, goal_off = 0, np.zeros(2, np.float32), 0, np.zeros(2, np.float32)
            pick_px = goal_px = np.zeros(2, np.float32); goal_xy = np.zeros(2, np.float32); h = 0.0
        else:
            row = self.rows[i][half][j]
            pick_px, goal_px = self.pick_px[row], self.goal_px[row]
            pick_idx, pick_off = self.px_to_label(pick_px); goal_idx, goal_off = self.px_to_label(goal_px)
            obj = ex["order"][j]
            goal_xy = np.array(ex["goals"][obj], np.float32); h = HEIGHTS[ex["objects"][obj]["kind"]]
        # demo pointer labels for step f (frames 0..K-1, and f+1 must be a demo frame): the object moved, in frame f,
        # and where it was put, in frame f+1
        dptr = np.full(MAX_DEMO_FRAMES, -100, dtype=np.int64); gdst = dptr.copy()
        for f in range(0 if nostep else min(len(self.pairs[d]["demo"]["order"]), MAX_DEMO_FRAMES - 1)):
            r = self.rows[d]["demo"][f]
            dptr[f] = self.px_to_label(self.pick_px[r])[0]; gdst[f] = self.px_to_label(self.goal_px[r])[0]
        # the objects the demonstration leaves on the table: they do not move, so their patch is the same in every demo frame
        stay = np.zeros(self.grid * self.grid, dtype=np.float32)
        if self.stay_labels and not nostep:
            dpx = self.obj_px[(str(d), "demo")]
            for nm, o in self.pairs[d]["demo"]["objects"].items():
                if o["outcome"] == "leave":
                    stay[self.px_to_label(np.asarray(dpx[nm]))[0]] = 1.0
        # pairs of objects for the type-match loss: on the table in the query frame (objects not yet moved are where they
        # were in the first frame) against the first frame of the demonstration
        tq = np.zeros(MAX_OBJECTS, np.int64); td = np.zeros(MAX_OBJECTS, np.int64)
        tqm = np.zeros(MAX_OBJECTS, bool); tdm = np.zeros(MAX_OBJECTS, bool); same = np.zeros((MAX_OBJECTS, MAX_OBJECTS), np.float32)
        if self.type_labels and not nostep:
            qpx = self.obj_px[(str(i), half)]; dpx = self.obj_px[(str(d), "demo")]; dob = self.pairs[d]["demo"]["objects"]
            qn = [nm for nm in ex["objects"] if nm not in ex["order"][:j]][:MAX_OBJECTS]; dn = list(dob)[:MAX_OBJECTS]
            for a_, nm in enumerate(qn):
                tq[a_] = self.px_to_label(np.asarray(qpx[nm]))[0]; tqm[a_] = True
            for b_, nm in enumerate(dn):
                td[b_] = self.px_to_label(np.asarray(dpx[nm]))[0]; tdm[b_] = True
            for a_, nm in enumerate(qn):
                o = ex["objects"][nm]
                for b_, dm_ in enumerate(dn):
                    same[a_, b_] = float(o["colour"] == dob[dm_]["colour"] and o["kind"] == dob[dm_]["kind"])
        return {"tokens": tokens, "frame_ids": ids, "valid": valid, "stop": float(stop), "dptr_idx": torch.from_numpy(dptr),
                "tm_q": torch.from_numpy(tq), "tm_d": torch.from_numpy(td), "tm_qmask": torch.from_numpy(tqm), "tm_dmask": torch.from_numpy(tdm),
                "tm_same": torch.from_numpy(same),
                "gdst_idx": torch.from_numpy(gdst), "aug": aug is not None, "nostep": bool(nostep), "stay_mask": torch.from_numpy(stay),
                "has_stay": self.stay_labels and not nostep,
                "pick_idx": pick_idx, "pick_off": torch.from_numpy(pick_off), "goal_idx": goal_idx, "goal_off": torch.from_numpy(goal_off),
                "pick_px": torch.from_numpy(np.asarray(pick_px, np.float32)), "goal_px": torch.from_numpy(np.asarray(goal_px, np.float32)),
                "goal_xy": torch.from_numpy(goal_xy), "obj_h": float(h), "pair": i, "j": j, "demo_pair": d, "is_demo_scene": half == "demo",
                "n_demo": 0 if nostep else len(self.pairs[d]["demo"]["order"]),   # steps of the demonstration shown with this frame
                "held_out": bool(self.held[i])}
