"""Scripted pick-and-place expert for one OpenArm arm in the Isaac scene.

Long transfers are joint-space ramps between IK-solved endpoints (no branch flips mid-path);
the short approach and retreat segments are straight Cartesian lines solved with a single
continuity seed. Grasp: approach tilted TILT_DEG from vertical; the horizontal azimuth of the
approach is chosen per target from AZIMUTHS so that grasp, pre-grasp and cruise poses are all
reachable with the links clear of the table (see scripts/reach_map2.py).
"""

from __future__ import annotations

import numpy as np

from . import kinematics as K, layout as L
ROBOT_PATH = "/World/Robot"  # same as isaac_scene.ROBOT_PATH; not imported so this module stays Isaac-free

TILT_DEG = 30.0
AZIMUTHS = (0, 30, -30, 60, -60, 90, -90)   # degrees, mirrored for the left arm
TRANSIT = 0.12        # pre-grasp / lift distance along the approach axis
CRUISE_Z = 0.16       # TCP height above the table for transfers
JOINT_SPEED = 1.2     # rad/s, joint-space ramps
LINE_SPEED = 0.10     # m/s, Cartesian approach segments
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.0
GRIP_SETTLE_STEPS = 40
# Home: hand above the arm's box, pointing forward-down. Solved once per side with the clearance rule.
HOME_XY = {"right": (0.08, -0.32), "left": (0.08, 0.32)}
HOME_DZ = 0.32          # TCP height above the table at home
HOME_TILT_DEG = 60.0    # hands tucked near the body, pointing forward-down: keeps the arms out of the camera views


def approach_vec(tilt_deg: float, azi_deg: float) -> np.ndarray:
    t, a = np.deg2rad(tilt_deg), np.deg2rad(azi_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])


def _approach_vec(tilt_deg: float) -> np.ndarray:  # kept for reach_map.py
    return approach_vec(tilt_deg, 0.0)


SHADOW_ALONG = (0.02, 0.115)   # hand-body footprint behind the fingertips (m along the tilt direction) ...
SHADOW_HALF_WIDTH = 0.08       # ... and to the sides; obstacles taller than SHADOW_TALL inside it get hit
SHADOW_TALL = 0.06


def grasp_height(obj_height: float) -> float:
    """Pinch just above mid-height (no gravity lever in the grasp; a near-top pinch let 9 cm cylinders pivot to 90 deg)."""
    return 0.55 * obj_height


def hand_blocked(xy, azi_world_deg: float, obstacles) -> bool:
    """True if a tall obstacle ((xy, height) pairs) stands where the tilted hand body would be for this azimuth."""
    a = np.deg2rad(azi_world_deg)
    body = -np.array([np.cos(a), np.sin(a)])      # the hand body lies opposite to the horizontal approach component
    for oxy, oh in obstacles or []:
        if oh <= SHADOW_TALL:
            continue
        d = np.asarray(oxy)[:2] - np.asarray(xy)[:2]
        along = float(d @ body); lat = abs(float(d[0] * body[1] - d[1] * body[0]))
        if SHADOW_ALONG[0] <= along <= SHADOW_ALONG[1] and lat <= SHADOW_HALF_WIDTH:
            return True
    return False


def waypoints_for(xy, approach: np.ndarray, obj_height: float, z_extra: float = 0.0):
    """grasp, pre-grasp and cruise poses for a target at xy."""
    z = L.TABLE_Z + grasp_height(obj_height) + z_extra
    grasp = K.approach_goal([xy[0], xy[1], z], approach)
    pre = grasp.copy(); pre[:3, 3] -= TRANSIT * approach
    cruise = pre.copy(); cruise[2, 3] = L.TABLE_Z + CRUISE_Z + 0.5 * obj_height
    return grasp, pre, cruise


def solve_chain(side: str, poses, seed=None):
    """IK for a sequence of poses, each seeded with the previous solution. Returns (qs, ok, worst_mm)."""
    qs, worst, ok = [], 0.0, True
    for pose in poses:
        q, pe, re, solved = K.solve_ik(side, pose, seeds=None if seed is None else [seed] + K.DEFAULT_SEEDS[side])
        qs.append(q); worst = max(worst, pe); ok = ok and solved; seed = q
    return qs, ok, 1000 * worst


def choose_approach(side: str, xy, obj_height: float = L.CYL_HEIGHT, z_extra: float = 0.0, obstacles=None):
    """First approach direction (by AZIMUTHS order) whose three waypoints the IK solves and whose hand body does not
    sweep a tall obstacle; falls back to ignoring obstacles. Returns (approach, azi, qs)."""
    for check_obstacles in ((True, False) if obstacles else (False,)):
        for azi in AZIMUTHS:
            azi_w = azi if side == "right" else -azi
            if check_obstacles and hand_blocked(xy, azi_w, obstacles):
                continue
            ap = approach_vec(TILT_DEG, azi_w)
            qs, ok, _ = solve_chain(side, waypoints_for(xy, ap, obj_height, z_extra))
            if ok:
                return ap, azi, qs
    return None, None, None


def home_q(side: str) -> np.ndarray:
    ap = approach_vec(HOME_TILT_DEG, 0.0)
    pose = K.approach_goal([HOME_XY[side][0], HOME_XY[side][1], L.TABLE_Z + HOME_DZ], ap)
    q, pe, re, ok = K.solve_ik(side, pose)
    if not ok:
        raise RuntimeError(f"home pose for {side} unreachable: {pe * 1000:.1f} mm")
    return q


class ArmController:
    def __init__(self, scene, side: str):
        self.scene = scene
        self.side = side
        self.art = scene.articulation
        self.arm_idx = scene.dof_indices(K.JOINT_NAMES[side])
        self.finger_idx = scene.dof_indices(K.FINGER_NAMES[side])
        self.q = self.current_q()
        self.home = home_q(side)

    # -- state
    def current_q(self) -> np.ndarray:
        q = np.asarray(self.art.get_dof_positions().numpy()).reshape(-1)
        return q[self.arm_idx].copy()

    def finger_opening(self) -> float:
        q = np.asarray(self.art.get_dof_positions().numpy()).reshape(-1)
        return float(q[self.finger_idx[0]])

    def lag_deg(self) -> float:
        return float(np.rad2deg(np.abs(self.current_q() - self.q).max()))

    # -- low level
    def command_q(self, q: np.ndarray):
        self.art.set_dof_position_targets(np.asarray(q, float)[None, :], dof_indices=self.arm_idx)
        self.q = np.asarray(q, float)

    def set_fingers(self, opening: float, steps: int = GRIP_SETTLE_STEPS):
        self.art.set_dof_position_targets(np.array([[opening]]), dof_indices=[self.finger_idx[0]])
        self.scene.step(steps)

    def ramp_to_q(self, q_goal: np.ndarray, speed: float = JOINT_SPEED, settle: int = 10) -> float:
        """Joint-space ramp from the commanded q to q_goal. Returns the tracking lag (deg) at the end."""
        q0 = self.q.copy()
        n = max(2, int(np.ceil(np.abs(q_goal - q0).max() / speed * self.scene.physics_hz)))
        for i in range(1, n + 1):
            a = i / n
            self.command_q((1 - a) * q0 + a * q_goal)
            self.scene.step(1)
        self.scene.step(settle)
        return self.lag_deg()

    def line_to(self, goal_pos, approach, speed: float = LINE_SPEED) -> tuple[bool, float]:
        """Straight TCP line from the commanded pose to goal_pos with a fixed approach direction."""
        start = K.tcp_frame(self.side, self.q)[:3, 3]
        goal_pos = np.asarray(goal_pos, float)
        n = max(2, int(np.ceil(np.linalg.norm(goal_pos - start) / speed * self.scene.physics_hz)))
        worst, ok = 0.0, True
        for i in range(1, n + 1):
            a = i / n
            q, pe, re, solved = K.solve_ik(self.side, K.approach_goal((1 - a) * start + a * goal_pos, approach),
                                           seeds=[self.q], steps=30, clearance=False)
            worst = max(worst, pe)
            ok = ok and pe < 0.005
            self.command_q(q)
            self.scene.step(1)
        self.scene.step(10)
        return ok, 1000 * worst

    # -- skills
    def tcp_matrix(self) -> np.ndarray:
        return self.scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_{self.side}_ee_tcp")

    def move_pose(self, goal_pose: np.ndarray, speed: float = LINE_SPEED, min_steps: int = 30) -> tuple[bool, float]:
        """Move the TCP along a straight line with slerped orientation to a full 6-DoF pose (roll not free)."""
        start = K.tcp_frame(self.side, self.q)
        R0, p0 = start[:3, :3], start[:3, 3]
        R1, p1 = goal_pose[:3, :3], goal_pose[:3, 3]
        w = K.rotation_log(R1 @ R0.T)
        ang = float(np.linalg.norm(w))
        n = max(min_steps, int(np.ceil(np.linalg.norm(p1 - p0) / speed * self.scene.physics_hz)))
        worst, ok = 0.0, True
        for i in range(1, n + 1):
            a = i / n
            pose = np.eye(4)
            pose[:3, :3] = (K.axis_rotation(w / ang, ang * a)[:3, :3] @ R0) if ang > 1e-6 else R1
            pose[:3, 3] = (1 - a) * p0 + a * p1
            q, pe, re, solved = K.solve_ik(self.side, pose, seeds=[self.q], steps=30, free_roll=False, clearance=False)
            worst = max(worst, pe)
            ok = ok and pe < 0.005 and re < 0.1
            self.command_q(q)
            self.scene.step(1)
        self.scene.step(10)
        return ok, 1000 * worst

    @staticmethod
    def _object_axis(quat) -> np.ndarray:
        w_, x, y, z = quat
        a = np.array([2 * (x * z + w_ * y), 2 * (y * z - w_ * x), 1 - 2 * (x * x + y * y)])
        return a / np.linalg.norm(a)

    def upright_above(self, target_xy, obj_pose, obj_height, height_above=0.5 * TRANSIT, place_dz: float = 0.0):
        """Joint configuration that holds the object upright over target_xy, `height_above` above its final height;
        rotation about the vertical axis is left free. None when unreachable."""
        T = self.tcp_matrix()
        pos = np.asarray(obj_pose[0], float)
        axis = self._object_axis(obj_pose[1])
        up = np.array([0.0, 0.0, 1.0])
        c = float(np.clip(np.dot(axis, up), -1, 1)); ang = float(np.arccos(c))
        Rot = np.eye(3)
        if ang > 1e-4:
            k = np.cross(axis, up); k /= np.linalg.norm(k)
            Rot = K.axis_rotation(k, ang)[:3, :3]
        centre = np.array([target_xy[0], target_xy[1], L.TABLE_Z + place_dz + 0.5 * obj_height + 0.004 + height_above])
        pose = np.eye(4)
        pose[:3, :3] = Rot @ T[:3, :3]
        pose[:3, 3] = centre - Rot @ (pos - T[:3, 3])
        q, pe, re, ok = K.solve_ik(self.side, pose, seeds=[self.q] + K.DEFAULT_SEEDS[self.side], free_roll=up)
        return q if ok else None

    def translate_place(self, target_xy, obj_pose, obj_height, obj_radius, clearance=0.004, place_dz: float = 0.0):
        """TCP pose (same orientation as now) that puts the held object's centre over target_xy with its lowest
        point `clearance` above the table."""
        T = self.tcp_matrix()
        pos = np.asarray(obj_pose[0], float)
        az = abs(float(self._object_axis(obj_pose[1])[2]))
        drop = 0.5 * obj_height * az + obj_radius * np.sqrt(max(0.0, 1 - az * az))
        centre = np.array([target_xy[0], target_xy[1], L.TABLE_Z + place_dz + drop + clearance])
        pose = T.copy(); pose[:3, 3] = T[:3, 3] + (centre - pos)
        return pose

    def pick_and_place(self, obj_xy, target_xy, obj_height: float = L.CYL_HEIGHT, obj_radius: float = L.CYL_RADIUS,
                       object_pose=None, on_phase=None, place_dz: float = 0.0, obstacles=None) -> dict:
        """Pick the cylinder at obj_xy and put it down at target_xy (on a surface place_dz above the table). Returns a phase log.
        object_pose: optional callable -> (pos, quat_wxyz) of the object; when given, the place pose is corrected
        for where the object actually sits in the hand (privileged-state expert)."""
        info = {"phases": {}}
        ap_pick, azi_pick, q_pick = choose_approach(self.side, obj_xy, obj_height, obstacles=obstacles)
        ap_place, azi_place, q_place = choose_approach(self.side, target_xy, obj_height, z_extra=0.004 + place_dz, obstacles=obstacles)
        info["azimuths"] = (azi_pick, azi_place)
        if ap_pick is None or ap_place is None:
            info.update(ik_ok=False, worst_ik_mm=float("nan"), finger_after_close=float("nan"), reason="no_approach")
            return info
        grasp, pre, cruise_a = waypoints_for(obj_xy, ap_pick, obj_height)
        place, pre_place, cruise_b = waypoints_for(target_xy, ap_place, obj_height, z_extra=0.004 + place_dz)
        q_grasp, q_pre, q_cruise_a = q_pick
        q_place_, q_pre_place, q_cruise_b = q_place
        ph = info["phases"]
        hook = on_phase or (lambda name: None)
        self.set_fingers(FINGER_OPEN, steps=10)
        hook("start")
        ph["to_cruise"] = self.ramp_to_q(q_cruise_a)
        ph["pre_grasp"] = self.ramp_to_q(q_pre)
        hook("pre_grasp")
        ph["grasp"] = self.line_to(grasp[:3, 3], ap_pick)
        self.scene.step(10)
        self.set_fingers(FINGER_CLOSED)
        info["finger_after_close"] = self.finger_opening()
        hook("grasped")
        ph["lift"] = self.line_to(pre[:3, 3], ap_pick)
        hook("lifted")
        ph["cruise"] = self.ramp_to_q(q_cruise_b)
        ph["pre_place"] = self.ramp_to_q(q_pre_place)
        if object_pose is not None:
            op = object_pose()
            info["held_tilt_deg"] = float(np.rad2deg(np.arccos(np.clip(self._object_axis(op[1])[2], -1, 1))))
            q_above = self.upright_above(target_xy, op, obj_height, place_dz=place_dz)
            info["place_mode"] = "upright" if q_above is not None else "translate"
            if q_above is not None:   # joint ramp with the object held well above the table
                ph["pre_place2"] = self.ramp_to_q(q_above, speed=0.6)
            op = object_pose()        # re-measure, then a straight descent with a translation-only correction
            info["place_tilt_deg"] = float(np.rad2deg(np.arccos(np.clip(self._object_axis(op[1])[2], -1, 1))))
            pose = self.translate_place(target_xy, op, obj_height, obj_radius, place_dz=place_dz)
            hook("pre_place")
            ph["place"] = self.move_pose(pose)
            retreat_pos = pose[:3, 3] + np.array([0.0, 0.0, TRANSIT])
        else:
            ph["place"] = self.line_to(place[:3, 3], ap_place)
            retreat_pos = pre_place[:3, 3]
        self.scene.step(10)
        hook("placed")
        self.set_fingers(FINGER_OPEN)
        if object_pose is not None:
            up_pose = K.tcp_frame(self.side, self.q).copy(); up_pose[:3, 3] = retreat_pos
            ph["retreat"] = self.move_pose(up_pose)
        else:
            ph["retreat"] = self.line_to(retreat_pos, ap_place)
        ph["up"] = self.ramp_to_q(q_cruise_b)
        hook("end")
        lags = [v for v in ph.values() if isinstance(v, float)]
        lines = [v for v in ph.values() if isinstance(v, tuple)]
        info["ik_ok"] = all(v[0] for v in lines)
        info["worst_ik_mm"] = max(v[1] for v in lines)
        info["worst_lag_deg"] = max(lags)
        return info

    def go_home(self) -> float:
        return self.ramp_to_q(self.home, settle=20)
