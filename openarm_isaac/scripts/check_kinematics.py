"""Pure-numpy check: FK agrees with Hongyi's module at the URDF offset, and IK reaches layout targets."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scene" / "extracted" / "isaac"))
import numpy as np
from openarm_isaac import kinematics as K, layout as L
import openarm_fk as H

rng = np.random.default_rng(0)
worst = 0.0
for side in ("left", "right"):
    for _ in range(200):
        q = rng.uniform(K.LIMITS[side][:, 0], K.LIMITS[side][:, 1])
        mine = K.tcp_frame(side, q, tcp_offset=K.URDF_TCP_OFFSET)
        theirs = H.tcp_frame(side, q)
        worst = max(worst, float(np.abs(mine - theirs).max()))
print(f"FK vs Hongyi's module, max abs difference over 400 random joint vectors: {worst:.2e}")

# IK on the verified layout: cups (forward grasp at mid height) and cylinders in each arm's box (forward-down approach).
t0 = time.time(); n_ok = 0; n = 0; worst_pe = 0
for side, ybox in (("right", L.RIGHT_BOX_Y), ("left", L.LEFT_BOX_Y)):
    cup = L.CUP_HOME[side]
    goal = K.approach_goal([cup[0], cup[1], L.TABLE_Z + 0.5 * L.CUP_HEIGHT], [1, 0, 0])
    q, pe, re, ok = K.solve_ik(side, goal)
    print(f"{side} cup grasp: pos_err {pe*1000:.1f} mm rot_err {re:.3f} ok={ok} q={np.round(q,2)}")
    for _ in range(40):
        x = rng.uniform(*L.RIGHT_BOX_X); y = rng.uniform(*ybox)
        tilt = np.deg2rad(30.0)
        goal = K.approach_goal([x, y, L.TABLE_Z + L.CYL_HEIGHT * 0.5], [np.sin(tilt), 0.0, -np.cos(tilt)])
        q, pe, re, ok = K.solve_ik(side, goal)
        n += 1; n_ok += ok; worst_pe = max(worst_pe, pe)
print(f"cylinder pick poses: {n_ok}/{n} solved, worst position error {worst_pe*1000:.1f} mm, {(time.time()-t0)/max(n,1)*1000:.0f} ms per solve")
