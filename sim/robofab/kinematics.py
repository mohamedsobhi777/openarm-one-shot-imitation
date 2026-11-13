"""Forward and inverse kinematics for the Panda's TCP (damped least squares with joint limits)."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import HOME_Q, SceneInfo


def tcp_rotation(phi: float) -> np.ndarray:
    """Top-down TCP orientation whose finger-closing axis (y) points along world angle `phi`.

    z points down; at the home pose phi = 0 (fingers close along the world x axis).
    """
    y = np.array([np.cos(phi), np.sin(phi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def closing_angle(R: np.ndarray) -> float:
    """World angle of the TCP's finger-closing axis."""
    return float(np.arctan2(R[1, 1], R[0, 1]))


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_err: float
    rot_err: float
    iters: int


class ArmIK:
    def __init__(self, model: mujoco.MjModel, info: SceneInfo, pos_tol: float = 5e-4, rot_tol: float = 5e-3,
                 damping: float = 0.05, posture_gain: float = 0.0, max_iters: int = 100):
        self.model, self.info = model, info
        self.data = mujoco.MjData(model)  # scratch copy: kinematics only, never stepped
        self.pos_tol, self.rot_tol = pos_tol, rot_tol
        self.damping, self.posture_gain, self.max_iters = damping, posture_gain, max_iters
        self.lo, self.hi = info.arm_range[:, 0], info.arm_range[:, 1]
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def _update(self, q: np.ndarray) -> None:
        self.data.qpos[self.info.arm_qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._update(q)
        s = self.info.tcp_site
        return self.data.site_xpos[s].copy(), self.data.site_xmat[s].reshape(3, 3).copy()

    def solve(self, pos: np.ndarray, R: np.ndarray, q_seed: np.ndarray) -> IKResult:
        q = np.clip(np.asarray(q_seed, dtype=float).copy(), self.lo, self.hi)
        s, dadr = self.info.tcp_site, self.info.arm_dadr
        pos_err = rot_err = np.inf
        for it in range(self.max_iters):
            self._update(q)
            cur_pos = self.data.site_xpos[s]
            cur_R = self.data.site_xmat[s].reshape(3, 3)
            e_pos = pos - cur_pos
            e_rot = Rotation.from_matrix(R @ cur_R.T).as_rotvec()
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pos_err < self.pos_tol and rot_err < self.rot_tol:
                return IKResult(q, True, pos_err, rot_err, it)
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, s)
            J = np.vstack([self._jacp[:, dadr], self._jacr[:, dadr]])
            err = np.concatenate([e_pos, e_rot])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + self.damping ** 2 * np.eye(6))
            dq = J_pinv @ err
            if self.posture_gain:
                # Off by default: with damping the projector leaks the posture pull into the task and stalls convergence.
                dq += (np.eye(7) - J_pinv @ J) @ (self.posture_gain * (HOME_Q - q))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return IKResult(q, False, pos_err, rot_err, self.max_iters)
