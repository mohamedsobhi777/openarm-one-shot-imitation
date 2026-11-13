"""Tabletop scene: Franka Panda (MuJoCo Menagerie) on a table with a cup and block slots.

Table frame: origin at the robot base on the table surface (z = 0), +x points away from the
robot, +y points to the robot's left. The model is compiled once; episodes only reset slot poses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANDA_XML = ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"

# Region in front of the robot where objects are placed (table frame, metres).
WORKSPACE_X = (0.36, 0.64)
WORKSPACE_Y = (-0.28, 0.28)

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
TCP_Z = 0.1034  # pinch point along the hand z axis (Franka flange-to-TCP distance)

BLOCK_HALF = 0.025  # 5 cm cubes
CUP_RADIUS = 0.035
CUP_HALF_HEIGHT = 0.0275  # short cup: the palm clears it when grasping next to it
N_BLOCK_SLOTS = 6

# Gripper servo: the Menagerie default grips with ~1 N per finger; this gives a firmer hold.
GRIP_KP = 400.0
GRIP_KD = 40.0

ARM_BODIES = [f"link{i}" for i in range(1, 8)] + ["hand", "left_finger", "right_finger"]


@dataclass
class ObjectSlot:
    name: str
    body_id: int
    geom_id: int
    qadr: int  # first qpos index of the free joint (x, y, z, qw, qx, qy, qz)
    dadr: int  # first dof index of the free joint
    half_height: float  # height of the object's centre when resting on the table
    radius: float  # footprint radius, used for spacing checks


@dataclass
class SceneInfo:
    arm_qadr: np.ndarray
    arm_dadr: np.ndarray
    arm_range: np.ndarray  # (7, 2) joint limits
    finger_qadr: np.ndarray
    tcp_site: int
    home_key: int
    slots: dict[str, ObjectSlot]
    block_names: list[str]
    goal_marker: int  # visual-only geom drawn at the goal, for renders


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """xyaxes for a MuJoCo camera at `pos` looking at `target`."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return [*x, *y]


def _park_pose(i: int) -> tuple[float, float]:
    """Where unused slots wait, well outside the workspace and camera views."""
    return 1.7 + 0.15 * i, 1.1


def build_scene(n_blocks: int = N_BLOCK_SLOTS) -> tuple[mujoco.MjModel, SceneInfo]:
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.30, 0.30, 0.30]
    spec.visual.headlight.diffuse = [0.30, 0.30, 0.30]
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.86, 0.90, 0.95], rgb2=[0.55, 0.62, 0.70], width=512, height=3072)

    # Robot: gravity compensation (as an industrial arm controller would) and a firmer gripper.
    for name in ARM_BODIES:
        spec.body(name).gravcomp = 1.0
    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_Z], size=[0.004] * 3, rgba=[1, 0, 0, 0])
    grip = spec.actuator("actuator8")
    gain = np.zeros(10)
    gain[0] = GRIP_KP * 0.04 / 255.0  # ctrl 255 -> target tendon length 0.04 (fully open)
    bias = np.zeros(10)
    bias[1], bias[2] = -GRIP_KP, -GRIP_KD
    grip.gainprm = gain
    grip.biasprm = bias

    # World: an invisible collision plane at the table height plus a visible table top.
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], group=3,
                friction=[1.0, 0.005, 0.0001])
    wb.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.45, 0, -0.02],
                size=[0.55, 0.65, 0.02], rgba=[0.62, 0.55, 0.46, 1], contype=0, conaffinity=0)
    wb.add_geom(name="goal_marker", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[1.7, 1.3, 0.0006],
                size=[BLOCK_HALF, BLOCK_HALF, 0.0005], rgba=[0.85, 0.47, 0.24, 0.45], contype=0, conaffinity=0)
    wb.add_light(name="sun", pos=[0.3, 0, 2.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                 diffuse=[0.40, 0.40, 0.40], specular=[0.05, 0.05, 0.05])
    wb.add_camera(name="top", pos=[0.50, 0, 1.15], xyaxes=[0, -1, 0, 1, 0, 0])
    wb.add_camera(name="iso", pos=[1.20, -0.90, 0.80], xyaxes=look_at([1.20, -0.90, 0.80], [0.46, 0.0, 0.10]))

    # Objects: one cup and `n_blocks` blocks, each on a free joint. Roles and colours are set per episode.
    cup = wb.add_body(name="cup", pos=[*_park_pose(0), CUP_HALF_HEIGHT])
    cup.add_freejoint()
    cup.add_geom(name="cup_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CUP_RADIUS, CUP_HALF_HEIGHT, 0],
                 rgba=[0.09, 0.42, 0.52, 1], density=600, friction=[1.0, 0.01, 0.001])
    for i in range(n_blocks):
        b = wb.add_body(name=f"block{i}", pos=[*_park_pose(i + 1), BLOCK_HALF])
        b.add_freejoint()
        b.add_geom(name=f"block{i}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BLOCK_HALF] * 3,
                   rgba=[0.55, 0.55, 0.55, 1], density=500, friction=[1.5, 0.01, 0.001])

    model = spec.compile()

    slots: dict[str, ObjectSlot] = {}
    specs = [("cup", CUP_HALF_HEIGHT, CUP_RADIUS)] + [
        (f"block{i}", BLOCK_HALF, BLOCK_HALF * np.sqrt(2)) for i in range(n_blocks)]
    for name, half_h, radius in specs:
        body = model.body(name)
        jid = int(model.body_jntadr[body.id])
        slots[name] = ObjectSlot(name, body.id, int(model.body_geomadr[body.id]), int(model.jnt_qposadr[jid]),
                                 int(model.jnt_dofadr[jid]), half_h, radius)

    arm_j = [model.joint(f"joint{i}") for i in range(1, 8)]
    info = SceneInfo(
        arm_qadr=np.array([model.jnt_qposadr[j.id] for j in arm_j]),
        arm_dadr=np.array([model.jnt_dofadr[j.id] for j in arm_j]),
        arm_range=np.array([model.jnt_range[j.id] for j in arm_j]),
        finger_qadr=np.array([model.jnt_qposadr[model.joint(f"finger_joint{i}").id] for i in (1, 2)]),
        tcp_site=model.site("tcp").id,
        home_key=model.key("home").id,
        slots=slots,
        block_names=[f"block{i}" for i in range(n_blocks)],
        goal_marker=model.geom("goal_marker").id,
    )
    return model, info


def set_object_pose(data: mujoco.MjData, slot: ObjectSlot, x: float, y: float, yaw: float = 0.0) -> None:
    data.qpos[slot.qadr:slot.qadr + 3] = (x, y, slot.half_height + 1e-3)
    data.qpos[slot.qadr + 3:slot.qadr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    data.qvel[slot.dadr:slot.dadr + 6] = 0.0


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData, info: SceneInfo,
                placements: dict[str, tuple[float, float, float]] | None = None) -> None:
    """Reset to the home pose; `placements` maps slot name -> (x, y, yaw). Other slots are parked."""
    mujoco.mj_resetDataKeyframe(model, data, info.home_key)
    for i, slot in enumerate(info.slots.values()):
        px, py = _park_pose(i)
        set_object_pose(data, slot, px, py)
    for name, (x, y, yaw) in (placements or {}).items():
        set_object_pose(data, info.slots[name], x, y, yaw)
    mujoco.mj_forward(model, data)


def object_pos(data: mujoco.MjData, slot: ObjectSlot) -> np.ndarray:
    return data.xpos[slot.body_id].copy()


def object_up(data: mujoco.MjData, slot: ObjectSlot) -> float:
    """z component of the object's z axis in the world frame (1.0 when upright)."""
    return float(data.xmat[slot.body_id].reshape(3, 3)[2, 2])
