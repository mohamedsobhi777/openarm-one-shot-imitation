"""Reachability over the pick box when the approach tilt and azimuth may vary per target."""
import sys, itertools, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from openarm_isaac import kinematics as K, layout as L
K.ISAAC_TCP_OFFSET = 0.1931
TRANSIT, CRUISE = 0.12, 0.16
TILTS = (30, 45, 60, 20)
AZIS = (0, 30, -30, 60, -60, 90, -90)

def approach(tilt, azi):
    t, a = np.deg2rad(tilt), np.deg2rad(azi)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])

def feasible(side, xy, tilt, azi):
    ap = approach(tilt, azi)
    z = L.TABLE_Z + 0.55 * L.CYL_HEIGHT
    poses = []
    g = K.approach_goal([xy[0], xy[1], z], ap); poses.append(g)
    p = g.copy(); p[:3, 3] -= TRANSIT * ap; poses.append(p)
    c = p.copy(); c[2, 3] = L.TABLE_Z + CRUISE + 0.5 * L.CYL_HEIGHT; poses.append(c)
    seed = None; worst = 0
    for pose in poses:
        q, pe, re, ok = K.solve_ik(side, pose, seeds=None if seed is None else [seed] + K.DEFAULT_SEEDS[side])
        if not ok: return False, pe
        seed = q; worst = max(worst, pe)
    return True, worst

t0 = time.time()
for side, ybox in (("right", L.RIGHT_BOX_Y), ("left", L.LEFT_BOX_Y)):
    xs = np.linspace(L.RIGHT_BOX_X[0], L.RIGHT_BOX_X[1], 6); ys = np.linspace(ybox[0], ybox[1], 8)
    print(f"{side}: best (tilt,azi) per cell, x {xs[0]:.2f}..{xs[-1]:.2f}")
    for y in ys:
        row = []
        for x in xs:
            found = None
            for tilt, azi in itertools.product(TILTS, AZIS):
                azi_s = azi if side == "right" else -azi
                ok, _ = feasible(side, (x, y), tilt, azi_s)
                if ok: found = f"{tilt:2d}/{azi_s:+03d}"; break
            row.append(found or "  ----  ")
        print(f"  y={y:+.2f} " + " ".join(row))
print(f"{time.time()-t0:.0f}s")
