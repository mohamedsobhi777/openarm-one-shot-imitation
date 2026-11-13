"""Waypoint pick-and-place controller for the Panda: IK paths, joint-space timing, gripper and grasp checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from .kinematics import ArmIK, closing_angle, tcp_rotation
from .scene import ObjectSlot, SceneInfo, object_pos


@dataclass
class ControllerConfig:
    ctrl_dt: float = 0.02  # control period (s); physics steps at model.opt.timestep in between
    max_joint_speed: float = 1.5  # rad/s, peak per-joint speed of the minimum-jerk profile
    min_segment_time: float = 0.5
    cart_step: float = 0.02  # spacing of IK waypoints along straight Cartesian segments (m)
    servo_lag: float = 0.1  # kv/kp of the Menagerie position servos; commanded as velocity feed-forward
    approach_z: float = 0.14  # TCP height above the pick/place point before descending
    clearance_z: float = 0.20  # TCP height during transit
    place_margin: float = 0.003  # release this far above the table
    hold_time: float = 0.35  # settle time after each motion
    grip_time: float = 0.7
    release_time: float = 0.5
    settle_time: float = 0.6
    min_grip_width: float = 0.03  # closed fingers narrower than this mean the block was missed (m)
    hold_dist: float = 0.04  # a held block must stay this close to the TCP (m)


class PickPlaceController:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, info: SceneInfo, ik: ArmIK,
                 cfg: ControllerConfig | None = None, on_tick: Callable[[mujoco.MjData], None] | None = None,
                 on_phase: Callable[[str, mujoco.MjData], None] | None = None):
        self.model, self.data, self.info, self.ik = model, data, info, ik
        self.cfg = cfg or ControllerConfig()
        self.on_tick = on_tick
        self.on_phase = on_phase  # called with a label when a phase of the pick-and-place completes
        self.n_sub = max(1, round(self.cfg.ctrl_dt / model.opt.timestep))
        self.ctrl_lo = model.actuator_ctrlrange[:7, 0]
        self.ctrl_hi = model.actuator_ctrlrange[:7, 1]
        self.q_target = data.qpos[info.arm_qadr].copy()
        self.last_ik_failure: str | None = None

    # ---- low level -------------------------------------------------------------------------------
    def current_q(self) -> np.ndarray:
        return self.data.qpos[self.info.arm_qadr].copy()

    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.info.tcp_site].copy()

    def _tick(self, q_cmd: np.ndarray) -> None:
        self.data.ctrl[:7] = np.clip(q_cmd, self.ctrl_lo, self.ctrl_hi)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        if self.on_tick is not None:
            self.on_tick(self.data)

    def hold(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / self.cfg.ctrl_dt))):
            self._tick(self.q_target)

    def set_gripper(self, open_: bool, wait: float) -> None:
        self.data.ctrl[7] = 255.0 if open_ else 0.0
        self.hold(wait)

    def grip_width(self) -> float:
        return float(self.data.qpos[self.info.finger_qadr].sum())

    # ---- motion ----------------------------------------------------------------------------------
    def plan_linear(self, q_start: np.ndarray, pos: np.ndarray, phi: float) -> np.ndarray | None:
        """Chain IK along a straight TCP line (orientation interpolated in yaw); None if any waypoint fails."""
        p0, R0 = self.ik.fk(q_start)
        phi0 = closing_angle(R0)
        n = max(2, int(np.ceil(np.linalg.norm(pos - p0) / self.cfg.cart_step)) + 1)
        path, q = [q_start], q_start
        for s in np.linspace(0.0, 1.0, n)[1:]:
            r = self.ik.solve(p0 + s * (pos - p0), tcp_rotation(phi0 + s * (phi - phi0)), q)
            if not r.ok:
                self.last_ik_failure = f"pos_err={r.pos_err:.4f} rot_err={r.rot_err:.4f} at s={s:.2f} target={np.round(pos, 3)}"
                return None
            path.append(r.q)
            q = r.q
        return np.array(path)

    def execute(self, path: np.ndarray, hold: float | None = None) -> None:
        """Follow a joint-space polyline with a minimum-jerk time law and servo-lag feed-forward."""
        cfg = self.cfg
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        length = cum[-1]
        if length > 1e-6:
            travel = np.abs(np.diff(path, axis=0)).sum(axis=0).max()
            duration = max(cfg.min_segment_time, 1.875 * travel / cfg.max_joint_speed)
            n_ticks = int(np.ceil(duration / cfg.ctrl_dt))

            def q_ref(u: float) -> np.ndarray:
                u = min(max(u, 0.0), 1.0)
                s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
                return np.array([np.interp(s * length, cum, path[:, j]) for j in range(path.shape[1])])

            for k in range(1, n_ticks + 1):
                u, du = k / n_ticks, 1e-3
                qd = (q_ref(u + du) - q_ref(u - du)) / (2 * du * duration)
                self.q_target = q_ref(u)
                self._tick(self.q_target + cfg.servo_lag * qd)
        self.q_target = path[-1].copy()
        self.hold(cfg.hold_time if hold is None else hold)

    def move_linear(self, pos, phi: float) -> bool:
        path = self.plan_linear(self.current_q(), np.asarray(pos, dtype=float), phi)
        if path is None:
            return False
        self.execute(path)
        return True

    # ---- task ------------------------------------------------------------------------------------
    def feasible(self, pick_xy, goal_xy, z_grasp: float, z_place: float, phi: float) -> bool:
        """Cheap pre-flight check: IK has a solution at every key pose of the pick-and-place for this grasp yaw."""
        cfg, q = self.cfg, self.current_q()
        for xy, z in [(pick_xy, cfg.approach_z), (pick_xy, z_grasp), (pick_xy, cfg.clearance_z),
                      (goal_xy, cfg.clearance_z), (goal_xy, z_place)]:
            r = self.ik.solve(np.array([xy[0], xy[1], z]), tcp_rotation(phi), q)
            if not r.ok:
                return False
            q = r.q
        return True

    def grasp_candidates(self, block_yaw: float) -> list[float]:
        """Finger-closing angles that grip a cube's parallel faces, most natural wrist angle first."""
        cands = [block_yaw + k * np.pi / 2 for k in (-1, 0, 1)]
        return sorted(cands, key=lambda a: abs(a))

    def _holding(self, block: ObjectSlot) -> bool:
        return float(np.linalg.norm(object_pos(self.data, block) - self.tcp_pos())) < self.cfg.hold_dist

    def pick_and_place(self, block: ObjectSlot, pick_xy, block_yaw: float, goal_xy) -> str:
        """Pick `block` and put it down at `goal_xy`, keeping its yaw. Returns a status string ('done' on success)."""
        cfg = self.cfg
        z_grasp, z_place = block.half_height, block.half_height + cfg.place_margin
        phi = next((a for a in self.grasp_candidates(block_yaw)
                    if self.feasible(pick_xy, goal_xy, z_grasp, z_place, a)), None)
        if phi is None:
            return "no_feasible_grasp"

        self.set_gripper(True, wait=0.0)
        # (target, phase label, check after the phase)
        steps = [([*pick_xy, cfg.approach_z], "pregrasp", None), ([*pick_xy, z_grasp], "descended", "close"),
                 ([*pick_xy, cfg.clearance_z], "lifted", "grasp_slip"),
                 ([*goal_xy, cfg.clearance_z], "above_goal", "drop_in_transit"),
                 ([*goal_xy, z_place], "placed", "release"), ([*goal_xy, cfg.clearance_z], "retreated", None)]
        for target, label, after in steps:
            if not self.move_linear(target, phi):
                return "ik_fail"
            self._mark(label)
            if after == "close":
                self.set_gripper(False, wait=cfg.grip_time)
                self._mark("grasped")
                if self.grip_width() < cfg.min_grip_width:
                    return "grasp_miss"
            elif after in ("grasp_slip", "drop_in_transit") and not self._holding(block):
                return after
            elif after == "release":
                self.set_gripper(True, wait=cfg.release_time)
                self._mark("released")
        self.hold(cfg.settle_time)
        self._mark("final")
        return "done"

    def _mark(self, label: str) -> None:
        if self.on_phase is not None:
            self.on_phase(label, self.data)
