"""Offline switch tests: does the prediction change when only the demonstration changes?

On fixed validation or test pairs, the query scene is kept and the demonstration is swapped:
- pick swap: a demonstration of the same relation whose moved cylinder has the colour of another cylinder that can
  legally reach the goal. A policy that uses the demonstrated object moves its pick to that cylinder ("follow");
  a colour-blind policy keeps picking among the legal cylinders regardless.
- relation swap: a demonstration of the same colour with another relation that is feasible for the target. The goal
  should move to the new relation (within 3 cm of it).
Picks are scored per object: the decoded pick pixel is snapped to the nearest cylinder, as the evaluator does.
"""
from __future__ import annotations

import collections

import numpy as np
import torch

from .camera import CAM, CYL_HEIGHT, TABLE_Z
from .data import MIN_MOVE, OFFSET_MID, REL_DIR, feasible_cyls, in_box, side_of
from .model import decode


def snap(ds, k: int, hi: int, px) -> int:
    """Index of the cylinder of (pair k, half hi) whose start-frame pixel is nearest to px."""
    P = ds.obj_px[k, hi]
    d = np.where(~np.isnan(P[:, 0]), np.linalg.norm(P - np.asarray(px), axis=1), np.inf)
    return int(np.argmin(d))


@torch.no_grad()
def predict(model, ds, dev, queries, batch: int = 64):
    """queries: list of (k, half, demo pair d) -> decoded pick and goal pixels, (N, 2) each."""
    picks, goals = [], []
    for i in range(0, len(queries), batch):
        items = [ds.context(k, h, d) for k, h, d in queries[i:i + batch]]
        toks = {c: torch.stack([it[c] for it in items]).to(dev) for c in items[0]}
        device_type = torch.device(dev).type
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            o = model(toks)
        dd = decode({k: v.float() for k, v in o.items()}, ds.grid, ds.ppx)
        picks.append(dd["pick"].cpu().numpy()); goals.append(dd["goal"].cpu().numpy())
    return np.concatenate(picks), np.concatenate(goals)


def swap_tests(model, ds, dev) -> dict:
    was_training = model.training
    model.eval()
    ks = list(ds.idx)
    pool = collections.defaultdict(list)
    for d in ks:
        pool[ds.combo[d]].append(d)
    out = {}
    # pick swap
    q, meta = [], []
    for k in ks:
        rec = ds.pairs[k]["execution"]; t = int(rec["target"][3:]); rel = ds.pairs[k]["demo"]["relation"]
        for c in feasible_cyls(rec, rec["goal_xy"]):
            if c == t:
                continue
            cands = [d for d in pool[(rec["objects"][f"cyl{c}"]["colour"], rel)] if d != k]
            if cands:
                q.append((k, "execution", cands[0])); meta.append((k, t, c))
    if q:
        px, _ = predict(model, ds, dev, q)
        sn = [snap(ds, k, 1, p) for (k, _, _), p in zip(meta, px)]
        out.update(pick_swaps=len(q), pick_follow=float(np.mean([s == c for s, (_, _, c) in zip(sn, meta)])),
                   pick_stay=float(np.mean([s == t for s, (_, t, _) in zip(sn, meta)])))
    # relation swap
    q, meta = [], []
    for k in ks:
        rec = ds.pairs[k]["execution"]; t = int(rec["target"][3:]); o = rec["objects"][f"cyl{t}"]
        rel = ds.pairs[k]["demo"]["relation"]; cup = np.array(rec["objects"][rec["ref"]]["xy"])
        for r2, dv in REL_DIR.items():
            g2 = cup + OFFSET_MID * np.array(dv)
            if r2 == rel or not (in_box(g2) and side_of(g2[1]) == side_of(o["xy"][1]) and np.linalg.norm(np.array(o["xy"]) - g2) >= MIN_MOVE):
                continue
            cands = [d for d in pool[(o["colour"], r2)] if d != k]
            if cands:
                q.append((k, "execution", cands[0])); meta.append((np.array(rec["goal_xy"]), g2))
    if q:
        _, gp = predict(model, ds, dev, q)
        gxy = CAM.unproject(gp, TABLE_Z + CYL_HEIGHT / 2)[:, :2]
        out.update(rel_swaps=len(q), rel_follow=float(np.mean([np.linalg.norm(g - g2) < 0.03 for g, (_, g2) in zip(gxy, meta)])),
                   rel_stay=float(np.mean([np.linalg.norm(g - g1) < 0.03 for g, (g1, _) in zip(gxy, meta)])))
    model.train(was_training)
    return out
