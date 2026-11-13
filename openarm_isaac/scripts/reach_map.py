"""Offline reachability of the expert's waypoints over the pick box, per arm, with the multi-seed IK."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from openarm_isaac import kinematics as K, layout as L
from openarm_isaac import expert as E
K.ISAAC_TCP_OFFSET = 0.1931
approach = E._approach_vec(E.TILT_DEG)
for side, ybox in (("right", L.RIGHT_BOX_Y), ("left", L.LEFT_BOX_Y)):
    xs = np.linspace(L.RIGHT_BOX_X[0], L.RIGHT_BOX_X[1], 6); ys = np.linspace(ybox[0], ybox[1], 8)
    for name, dz, back in (("grasp", 0.55 * L.CYL_HEIGHT, 0.0), ("pre_grasp", 0.55 * L.CYL_HEIGHT, E.TRANSIT), ("cruise", E.CRUISE_Z + 0.5 * L.CYL_HEIGHT, 0.0)):
        grid = []
        for y in ys:
            row = ""
            for x in xs:
                pos = np.array([x, y, L.TABLE_Z + dz]) - back * approach
                if name == "cruise":
                    pos = np.array([x, y, L.TABLE_Z + dz]) - E.TRANSIT * approach; pos[2] = L.TABLE_Z + dz
                goal = K.approach_goal(pos, approach, finger_axis=[0, 1, 0])
                q, pe, re, ok = K.solve_ik(side, goal)
                row += "#" if ok else ("+" if pe < 0.01 else ".")
            grid.append(f"y={y:+.2f} {row}")
        print(f"{side} {name} (x {xs[0]:.2f}..{xs[-1]:.2f} left->right; # ok, + <1cm, . fail)"); print("\n".join(grid))
