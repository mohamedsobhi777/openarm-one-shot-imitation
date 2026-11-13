"""Verified tabletop layout, in the robot base frame (metres).

Numbers come from the kinematic and mesh checks of 2026-10-31 (project memory):
table top at 0.45 m, near edge at x~0.10, cups at x 0.42 and y +/-0.16, forward grasp
(+x approach, fingers along y), right-arm pick box x 0.16-0.36 and y -0.40..-0.04 for
cubes (0.28 x 0.52 m for round objects with up to 30 deg hand tilt). The layout is still a
proposal until the team confirms it.
"""

from __future__ import annotations

import numpy as np

TABLE_Z = 0.45            # table top height
TABLE_X = (0.10, 0.62)    # near and far edge
TABLE_Y = (-0.46, 0.46)
TABLE_THICKNESS = 0.03

# Reachable pick/place boxes per arm (object centres). Mirrored in y for the left arm.
RIGHT_BOX_X = (0.16, 0.36)
RIGHT_BOX_Y = (-0.40, -0.04)
LEFT_BOX_X = RIGHT_BOX_X
LEFT_BOX_Y = (0.04, 0.40)

CUP_RADIUS = 0.032
CUP_HEIGHT = 0.105
CUP_HOME = {"left": np.array([0.42, 0.16]), "right": np.array([0.42, -0.16])}

CYL_RADIUS = 0.02
CYL_HEIGHT = 0.05
MIN_OBJECT_GAP = 0.09     # centre-to-centre spacing when sampling cylinders

BIN_SIZE = (0.12, 0.12, 0.03)

# Sorting: two low open trays on the table centre line (near = A, far = B), each with one slot per arm side so
# either arm can feed either bin. Slots are 2*SORT_SLOT_DY apart (>= tasks.MIN_SEP) and inside both pick boxes.
CYL_TALL_HEIGHT = 0.07   # 9 cm put the rim of a mid-height pinch under the tilted palm; near-top grasps pivot to 90 deg
SORT_BIN_SIZE = (0.12, 0.24, 0.015)
SORT_BIN_XY = {"A": (0.20, 0.0), "B": (0.34, 0.0)}
SORT_SLOT_DY = 0.06

OBJECT_COLOURS = {
    "red": (0.85, 0.15, 0.12),
    "green": (0.15, 0.65, 0.25),
    "blue": (0.15, 0.35, 0.85),
    "yellow": (0.90, 0.80, 0.15),
    "purple": (0.55, 0.25, 0.70),
    "orange": (0.95, 0.50, 0.10),
}

# Cameras. The "overhead" external camera is near-top-down: it sits ahead of the table (far side from the
# robot) and looks back at the table centre, 20 deg off vertical, so the robot body never hides the workspace
# (a true top-down view above a bimanual OpenArm had the torso and arms covering the near third of the table).
OVERHEAD_RES = 448
OVERHEAD_EYE = np.array([0.70, 0.0, TABLE_Z + 1.00])
OVERHEAD_TARGET = np.array([0.34, 0.0, TABLE_Z])
OVERHEAD_FIELD_M = 1.05   # table-plane width covered by the image at the target distance
WRIST_RES = 224
# Wrist camera pose in the hand frame: behind the fingers, looking along the approach axis (+z of the hand).
WRIST_LOCAL_POS = np.array([0.0, -0.07, 0.02])
WRIST_PITCH_DEG = -25.0   # tilt towards the fingertips


def arm_for_y(y: float) -> str:
    """Arm choice rule from the plan: sign of y picks the arm."""
    return "left" if y >= 0.0 else "right"
