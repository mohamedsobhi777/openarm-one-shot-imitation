"""OpenArm v1 bimanual kinematics from the URDF numbers (enactic/openarm_description v10).

Chain constants are the same as Hongyi's scene/extracted/isaac/openarm_fk.py (2026-10-27 share).
Differences from that module: rotation error uses the matrix log (no false zero at 180 deg),
IK runs from several seeds and reports the best, and the TCP offset is calibrated against
Isaac's `openarm_*_ee_tcp` prim (ISAAC_TCP_OFFSET) rather than the URDF fingertip guess.
Everything is in the robot base frame: x forward, y left, z up.
"""

from __future__ import annotations

import math

import numpy as np

# Body-frame mounts. Left roll -90 deg sends the arm's local +Z toward world +Y.
BASE = {
    "left": (np.array([0.0, 0.031, 0.698]), np.array([-math.pi / 2, 0.0, 0.0])),
    "right": (np.array([0.0, -0.031, 0.698]), np.array([math.pi / 2, 0.0, 0.0])),
}

# origin xyz, origin rpy, axis, (lower, upper)
CHAIN = {
    "left": [
        ([0.0, 0.0, 0.0625], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-3.490659, 1.396263)),
        ([-0.0301, 0.0, 0.06], [-1.57079632679, 0.0, 0.0], [-1.0, 0.0, 0.0], (-3.316125, 0.174533)),
        ([0.0301, 0.0, 0.06625], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-1.570796, 1.570796)),
        ([0.0, 0.0315, 0.15375], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], (0.0, 2.443461)),
        ([0.0, -0.0315, 0.0955], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-1.570796, 1.570796)),
        ([0.0375, 0.0, 0.1205], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (-0.785398, 0.785398)),
        ([-0.0375, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], (-1.570796, 1.570796)),
    ],
    "right": [
        ([0.0, 0.0, 0.0625], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-1.396263, 3.490659)),
        ([-0.0301, 0.0, 0.06], [1.57079632679, 0.0, 0.0], [-1.0, 0.0, 0.0], (-0.174533, 3.316125)),
        ([0.0301, 0.0, 0.06625], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-1.570796, 1.570796)),
        ([0.0, 0.0315, 0.15375], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], (0.0, 2.443461)),
        ([0.0, -0.0315, 0.0955], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], (-1.570796, 1.570796)),
        ([0.0375, 0.0, 0.1205], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (-0.785398, 0.785398)),
        ([-0.0375, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], (-1.570796, 1.570796)),
    ],
}

URDF_TCP_OFFSET = 0.1801   # link7 origin to the fingertip, Hongyi's value
ISAAC_TCP_OFFSET = 0.1931  # measured in Isaac Sim 6.1 (scripts/render_check.py); URDF says 0.1801  # overwritten by calibrate_tcp_offset() once Isaac has reported ee_tcp
JOINT_NAMES = {side: [f"openarm_{side}_joint{i}" for i in range(1, 8)] for side in ("left", "right")}
FINGER_NAMES = {side: [f"openarm_{side}_finger_joint1", f"openarm_{side}_finger_joint2"] for side in ("left", "right")}
LIMITS = {side: np.array([c[3] for c in CHAIN[side]]) for side in CHAIN}


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def xform(xyz, rpy) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rpy_matrix(*rpy)
    m[:3, 3] = xyz
    return m


def axis_rotation(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    return m


def link_frames(side: str, q, tcp_offset: float | None = None) -> list[np.ndarray]:
    """Frames of link1..link7 followed by the TCP, in the robot base frame."""
    world = xform(*BASE[side])
    frames = []
    for (xyz, rpy, axis, _), angle in zip(CHAIN[side], q):
        world = world @ xform(xyz, rpy) @ axis_rotation(axis, float(angle))
        frames.append(world)
    off = ISAAC_TCP_OFFSET if tcp_offset is None else tcp_offset
    frames.append(world @ xform([0.0, 0.0, off], [0, 0, 0]))
    return frames


def tcp_frame(side: str, q, tcp_offset: float | None = None) -> np.ndarray:
    return link_frames(side, q, tcp_offset)[-1]


def clip_q(side: str, q) -> np.ndarray:
    lim = LIMITS[side]
    return np.clip(np.asarray(q, float), lim[:, 0], lim[:, 1])


def rotation_log(r: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix. Well defined up to 180 deg."""
    cos_t = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    theta = math.acos(cos_t)
    if theta < 1e-9:
        return np.zeros(3)
    if math.pi - theta < 1e-6:
        # Near 180 deg: axis from the symmetric part.
        a = np.sqrt(np.maximum(np.diag(r) + 1.0, 0.0) / 2.0)
        i = int(np.argmax(a))
        axis = np.array([r[i, 0], r[i, 1], r[i, 2]])
        axis[i] = a[i] * a[i] * 2.0 - 1.0 + 1.0  # placeholder keeps sign handling simple
        axis = np.array([(r[0, i] + r[i, 0]) / 2, (r[1, i] + r[i, 1]) / 2, (r[2, i] + r[i, 2]) / 2])
        axis[i] = 1.0 + r[i, i]
        axis = axis / np.linalg.norm(axis)
        return theta * axis
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * math.sin(theta))
    return theta * w


def pose_error(current: np.ndarray, goal: np.ndarray, free_roll: bool) -> np.ndarray:
    """6-vector (dp, dtheta). With free_roll the rotation about the goal's approach axis (+z) is ignored."""
    dp = goal[:3, 3] - current[:3, 3]
    r_err = goal[:3, :3] @ current[:3, :3].T
    w = rotation_log(r_err)
    if isinstance(free_roll, np.ndarray):      # rotation about this world axis is free
        z = free_roll / np.linalg.norm(free_roll)
        w = w - np.dot(w, z) * z
    elif free_roll:                            # rotation about the goal's approach axis is free
        z = goal[:3, 2]
        w = w - np.dot(w, z) * z
    return np.concatenate([dp, w])


def approach_goal(position, approach, finger_axis=None) -> np.ndarray:
    """Goal frame whose +z is the approach direction (hand pointing along it) and +y the finger-opening axis."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    if finger_axis is None:
        finger_axis = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.asarray(finger_axis, float) - np.dot(finger_axis, z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    goal = np.eye(4)
    goal[:3, 0], goal[:3, 1], goal[:3, 2] = x, y, z
    goal[:3, 3] = position
    return goal


def _ik_from_seed(side: str, goal: np.ndarray, seed: np.ndarray, free_roll: bool, steps: int, rot_weight: float):
    q = clip_q(side, seed)
    eye = np.eye(6)
    w = np.array([1, 1, 1, rot_weight, rot_weight, rot_weight], float)
    for _ in range(steps):
        err = pose_error(tcp_frame(side, q), goal, free_roll)
        if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
            break
        jac = np.zeros((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-5
            jac[:, j] = (pose_error(tcp_frame(side, q + dq), goal, free_roll) - err) / 1e-5
        jw = jac * w[:, None]
        delta = jw.T @ np.linalg.solve(jw @ jw.T + 1e-3 * eye, w * err)
        step = -delta
        max_step = 0.25
        n = np.linalg.norm(step)
        if n > max_step:
            step *= max_step / n
        q = clip_q(side, q + step)
    err = pose_error(tcp_frame(side, q), goal, free_roll)
    return q, float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))


DEFAULT_SEEDS = {
    "right": [
        np.array([0.3, 0.8, 0.0, 1.4, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.5, 0.3, 1.8, 0.0, 0.3, 0.0]),
        np.array([0.6, 1.0, -0.3, 1.0, 0.3, -0.2, 0.3]),
        np.array([-0.3, 0.3, 0.0, 2.0, 0.0, 0.0, -0.3]),
        np.array([1.2, 0.2, 0.0, 2.2, 0.0, 0.0, 0.0]),
        np.array([0.9, 0.6, 0.5, 2.3, -0.5, 0.0, 0.5]),
        np.array([1.5, 0.4, -0.4, 1.9, 0.4, 0.3, -0.4]),
        np.array([0.6, 1.3, 0.0, 2.4, 0.0, -0.4, 0.0]),
    ],
}
DEFAULT_SEEDS["left"] = [np.array([-s[0], -s[1], -s[2], s[3], -s[4], s[5], -s[6]]) for s in DEFAULT_SEEDS["right"]]


# Table clearance: link origins (link2..link7) must stay above this height once they are over the table.
CLEARANCE_Z = 0.45 + 0.04
CLEARANCE_X_FROM = 0.10 - 0.04


def link_clearance(side: str, q) -> float:
    """Smallest (z - CLEARANCE_Z) over the link origins that sit over the table; positive means clear."""
    frames = link_frames(side, q)
    worst = 1.0
    for f in frames[1:7]:
        if f[0, 3] > CLEARANCE_X_FROM:
            worst = min(worst, float(f[2, 3] - CLEARANCE_Z))
    return worst


def solve_ik(side: str, goal: np.ndarray, seeds=None, free_roll: bool = True, steps: int = 120, rot_weight: float = 0.3,
             pos_tol: float = 0.003, rot_tol: float = 0.05, clearance: bool = True):
    """Best IK solution across seeds that keeps the links clear of the table. Returns (q, pos_err, rot_err, ok)."""
    best = None
    for seed in (DEFAULT_SEEDS[side] if seeds is None else seeds):
        q, pe, re = _ik_from_seed(side, goal, np.asarray(seed, float), free_roll, steps, rot_weight)
        clear = (not clearance) or link_clearance(side, q) >= 0.0
        score = pe + 0.05 * re + (0.0 if clear else 1.0)
        if best is None or score < best[0]:
            best = (score, q, pe, re, clear)
        if pe < pos_tol and re < rot_tol and clear:
            break
    _, q, pe, re, clear = best
    return q, pe, re, (pe < pos_tol and re < rot_tol and clear)


def calibrate_tcp_offset(side: str, q, isaac_tcp_position) -> float:
    """Fit the link7->TCP offset so that FK matches the ee_tcp position Isaac reports at joint vector q."""
    global ISAAC_TCP_OFFSET
    link7 = link_frames(side, q)[6]
    d = np.asarray(isaac_tcp_position, float) - link7[:3, 3]
    off = float(np.dot(d, link7[:3, 2]))
    ISAAC_TCP_OFFSET = off
    return off
