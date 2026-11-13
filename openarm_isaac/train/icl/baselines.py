"""Scripted lower bars on a generated dataset (no learning).

offset_copy: pick the object with the demo target's colour; place at exec_ref + (demo_goal - demo_ref), using exact
poses from the index (privileged). This is the "offset-copy on exact poses" bar from the review: it captures the
relation exactly, so its only error is the per-episode offset jitter (0.12-0.14 m).
"""
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
pairs = [json.loads(l) for l in open(root / "index.jsonl")]
errs, pick_ok = [], []
for p in pairs:
    d, e = p["demo"], p["execution"]
    off = np.array(d["goal_xy"]) - np.array(d["objects"][d["ref"]]["xy"])
    pred = np.array(e["objects"][e["ref"]]["xy"]) + off
    errs.append(np.linalg.norm(pred - np.array(e["goal_xy"])))
    colour = d["objects"][d["target"]]["colour"]
    pick_ok.append(e["objects"][e["target"]]["colour"] == colour)
errs = np.array(errs)
print(f"{root.name}: offset-copy n={len(pairs)} pick acc {np.mean(pick_ok):.3f} goal err cm median {100*np.median(errs):.2f} max {100*errs.max():.2f} within 2 cm {np.mean(errs < 0.02):.3f}")
