"""Stage construction, articulation control and rendering for the OpenArm tabletop scene.

Import only after `isaacsim.SimulationApp` has been created (see scripts/). Pure geometry and
IK live in layout.py and kinematics.py so they can be tested without Isaac.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import carb.settings
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from . import layout as L

OPENARM_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/"
    "Isaac/Robots/OpenArm/openarm_bimanual/openarm_bimanual.usd"
)
ROBOT_PATH = "/World/Robot"
PHYSICS_HZ = 120
ARM_STIFFNESS = 2.0e5
ARM_DAMPING = 2.0e3


# ----------------------------------------------------------------------------- USD helpers
def usd_matrix(rotation: np.ndarray, translation: np.ndarray) -> Gf.Matrix4d:
    m = np.eye(4)
    m[:3, :3] = rotation.T
    m[3, :3] = translation
    return Gf.Matrix4d(*m.flatten().tolist())


def set_transform(prim, rotation, translation):
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform else None
    if op is None:
        xf.ClearXformOpOrder()
        op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
    op.Set(usd_matrix(np.asarray(rotation, float), np.asarray(translation, float)))


def look_at(eye, target) -> np.ndarray:
    """Rotation whose columns are camera right, up and backward (USD cameras look down -Z)."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, up, -forward])


def preview_material(stage, path, rgb, roughness=0.6, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def physics_material(prim, friction=0.8, restitution=0.0):
    m = UsdPhysics.MaterialAPI.Apply(prim)
    m.CreateStaticFrictionAttr(float(friction))
    m.CreateDynamicFrictionAttr(float(friction))
    m.CreateRestitutionAttr(float(restitution))


def collider(prim, approximation: str | None = None):
    UsdPhysics.CollisionAPI.Apply(prim)
    if approximation:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    px = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    px.CreateContactOffsetAttr(0.002)
    px.CreateRestOffsetAttr(0.0)


def rigid_body(prim, mass: float, ccd: bool = True):
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    px.CreateEnableCCDAttr(bool(ccd))
    px.CreateLinearDampingAttr(0.05)
    px.CreateAngularDampingAttr(0.05)


def add_box(stage, path, size, position, material, rotation=None, static=True, mass=0.0):
    """Axis-aligned box with separate translate/orient/scale ops (PhysX keeps the dimensions)."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, position)))
    q = Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0))
    if rotation is not None:
        q = Gf.Quatd(*_wxyz(rotation))
        q = Gf.Quatd(q.GetReal(), Gf.Vec3d(*q.GetImaginary()))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q)
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, size)))
    bind(cube.GetPrim(), material)
    collider(cube.GetPrim())
    physics_material(cube.GetPrim())
    if not static:
        rigid_body(cube.GetPrim(), mass)
    return cube.GetPrim()


def add_cylinder(stage, path, radius, height, position, material, mass=0.05, static=False):
    xform = UsdGeom.Xform.Define(stage, path)
    body = xform.GetPrim()
    xf = UsdGeom.Xformable(body)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, position)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, Gf.Vec3d(0, 0, 0)))
    geom = UsdGeom.Cylinder.Define(stage, f"{path}/geom")
    geom.CreateRadiusAttr(float(radius))
    geom.CreateHeightAttr(float(height))
    geom.CreateAxisAttr(UsdGeom.Tokens.z)
    geom.CreateExtentAttr([Gf.Vec3f(-radius, -radius, -height / 2), Gf.Vec3f(radius, radius, height / 2)])
    bind(geom.GetPrim(), material)
    collider(geom.GetPrim())
    physics_material(geom.GetPrim())
    if not static:
        rigid_body(body, mass)
    return body


def _wxyz(rotation: np.ndarray):
    r = np.asarray(rotation, float)
    t = np.trace(r)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        return (0.25 / s, (r[2, 1] - r[1, 2]) * s, (r[0, 2] - r[2, 0]) * s, (r[1, 0] - r[0, 1]) * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
    q = [0.0] * 4
    q[0] = (r[k, j] - r[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (r[j, i] + r[i, j]) / s
    q[1 + k] = (r[k, i] + r[i, k]) / s
    return tuple(q)


# ----------------------------------------------------------------------------- scene
class TableScene:
    """Builds the stage: lights, table, OpenArm, objects, cups and cameras."""

    def __init__(self, app):
        self.app = app
        self.stage = omni.usd.get_context().get_stage()
        self.materials = {}
        self.objects: dict[str, Usd.Prim] = {}
        self.cameras: dict[str, UsdGeom.Camera] = {}
        self.render_products = {}
        self.annotators = {}
        self.articulation = None
        self.physics_running = False
        self.physics_hz = PHYSICS_HZ

    # -- stage basics
    def build_world(self):
        stage = self.stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateEnableCCDAttr(True)
        px.CreateTimeStepsPerSecondAttr(float(PHYSICS_HZ))
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateSolverTypeAttr("TGS")
        dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
        dome.CreateIntensityAttr(250.0)
        dome.CreateColorAttr(Gf.Vec3f(0.96, 0.95, 0.92))
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(900.0)
        sun.CreateAngleAttr(1.5)
        set_transform(sun.GetPrim(), look_at(np.zeros(3), np.array([0.3, -0.6, -1.0])), np.zeros(3))
        mats = self.materials
        mats["floor"] = preview_material(stage, "/World/Looks/Floor", (0.35, 0.35, 0.37), 0.9)
        mats["table"] = preview_material(stage, "/World/Looks/Table", (0.42, 0.36, 0.30), 0.7)   # mid-brown: white cup and colours stay visible
        mats["cup"] = preview_material(stage, "/World/Looks/Cup", (0.92, 0.92, 0.95), 0.4)
        mats["bin"] = preview_material(stage, "/World/Looks/Bin", (0.25, 0.25, 0.28), 0.8)
        for name, rgb in L.OBJECT_COLOURS.items():
            mats[name] = preview_material(stage, f"/World/Looks/Obj_{name}", rgb, 0.5)
        add_box(stage, "/World/Floor", (4.0, 4.0, 0.02), (0.0, 0.0, -0.01), mats["floor"])
        cx = 0.5 * (L.TABLE_X[0] + L.TABLE_X[1])
        add_box(
            stage, "/World/Table",
            (L.TABLE_X[1] - L.TABLE_X[0], L.TABLE_Y[1] - L.TABLE_Y[0], L.TABLE_THICKNESS),
            (cx, 0.0, L.TABLE_Z - L.TABLE_THICKNESS / 2), mats["table"],
        )

    def load_robot(self, max_updates: int = 300):
        xf = UsdGeom.Xform.Define(self.stage, ROBOT_PATH)
        xf.GetPrim().GetReferences().AddReference(OPENARM_USD)
        set_transform(xf.GetPrim(), np.eye(3), np.zeros(3))
        omni.timeline.get_timeline_interface().stop()
        t0 = time.perf_counter()
        for i in range(max_updates):
            self.app.update()
            if self.stage.GetPrimAtPath(f"{ROBOT_PATH}/openarm_left_link7").IsValid():
                print(f"OpenArm loaded after {i + 1} updates, {time.perf_counter() - t0:.1f}s", flush=True)
                return
        raise RuntimeError("OpenArm USD did not load")

    # -- objects
    def add_cylinder_object(self, name: str, colour: str, xy, yaw: float = 0.0, height: float = L.CYL_HEIGHT):
        path = f"/World/Objects/{name}"
        prim = add_cylinder(
            self.stage, path, L.CYL_RADIUS, height,
            (xy[0], xy[1], L.TABLE_Z + height / 2 + 0.002), self.materials[colour], mass=0.05 * height / L.CYL_HEIGHT,
        )
        self.objects[name] = prim
        return prim

    def add_cup(self, name: str, xy):
        """Solid cylinder stand-in for a cup; the hollow cup with marbles comes with the pour task."""
        path = f"/World/Objects/{name}"
        prim = add_cylinder(
            self.stage, path, L.CUP_RADIUS, L.CUP_HEIGHT,
            (xy[0], xy[1], L.TABLE_Z + L.CUP_HEIGHT / 2 + 0.002), self.materials["cup"], mass=0.12,
        )
        self.objects[name] = prim
        return prim

    def add_bin(self, name: str, xy, size=L.BIN_SIZE, wall=0.006):
        """Open-top tray: a floor and four thin walls, static."""
        root = f"/World/Objects/{name}"
        UsdGeom.Xform.Define(self.stage, root)
        sx, sy, sz = size
        z0 = L.TABLE_Z
        add_box(self.stage, f"{root}/floor", (sx, sy, wall), (xy[0], xy[1], z0 + wall / 2), self.materials["bin"])
        add_box(self.stage, f"{root}/wall_xp", (wall, sy, sz), (xy[0] + sx / 2 - wall / 2, xy[1], z0 + sz / 2), self.materials["bin"])
        add_box(self.stage, f"{root}/wall_xn", (wall, sy, sz), (xy[0] - sx / 2 + wall / 2, xy[1], z0 + sz / 2), self.materials["bin"])
        add_box(self.stage, f"{root}/wall_yp", (sx, wall, sz), (xy[0], xy[1] + sy / 2 - wall / 2, z0 + sz / 2), self.materials["bin"])
        add_box(self.stage, f"{root}/wall_yn", (sx, wall, sz), (xy[0], xy[1] - sy / 2 + wall / 2, z0 + sz / 2), self.materials["bin"])
        self.objects[name] = self.stage.GetPrimAtPath(root)

    # -- cameras
    def add_camera(self, name: str, path: str, resolution: int, focal_px: float, eye=None, target=None, local=None,
                   instance_masks: bool = False):
        cam = UsdGeom.Camera.Define(self.stage, path)
        ha = 20.955
        cam.CreateHorizontalApertureAttr(ha)
        cam.CreateVerticalApertureAttr(ha)
        cam.CreateFocalLengthAttr(focal_px * ha / resolution)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
        if local is not None:
            set_transform(cam.GetPrim(), local[0], local[1])
        else:
            set_transform(cam.GetPrim(), look_at(eye, target), np.asarray(eye, float))
        self.cameras[name] = cam
        rp = rep.create.render_product(path, (resolution, resolution))
        self.render_products[name] = rp
        rgb = rep.annotators.get("rgb")
        rgb.attach(rp)
        self.annotators[name] = {"rgb": rgb}
        if instance_masks:
            seg = rep.annotators.get("instance_id_segmentation_fast", init_params={"colorize": False})
            seg.attach(rp)
            self.annotators[name]["seg"] = seg
        return cam

    def add_overhead_camera(self, instance_masks: bool = False):
        dist = float(np.linalg.norm(L.OVERHEAD_EYE - L.OVERHEAD_TARGET))
        focal_px = L.OVERHEAD_RES * dist / L.OVERHEAD_FIELD_M
        return self.add_camera("overhead", "/World/Cameras/Overhead", L.OVERHEAD_RES, focal_px,
                               eye=L.OVERHEAD_EYE, target=L.OVERHEAD_TARGET, instance_masks=instance_masks)

    def add_wrist_camera(self, side: str, back: float = 0.13, up: float = 0.065):
        """Camera rigidly attached to the hand, placed from the measured hand and ee_tcp frames.

        It sits `back` metres behind the TCP along the approach axis and `up` metres off to the side
        of the hand (away from the finger plane), looking at a point 4 cm beyond the TCP.
        """
        hand = self.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_hand")
        tcp = self.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_ee_tcp")
        approach = tcp[:3, 3] - hand[:3, 3]
        approach /= np.linalg.norm(approach)
        # Finger opening axis: the two finger prims are offset along it.
        f1 = self.prim_world_position(f"{ROBOT_PATH}/openarm_{side}_left_finger")
        f2 = self.prim_world_position(f"{ROBOT_PATH}/openarm_{side}_right_finger")
        finger_axis = f2 - f1
        finger_axis -= np.dot(finger_axis, approach) * approach
        finger_axis /= np.linalg.norm(finger_axis)
        side_axis = np.cross(approach, finger_axis)
        eye = tcp[:3, 3] - back * approach + up * side_axis
        target = tcp[:3, 3] + 0.04 * approach
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, side_axis)
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, forward)
        rot_world = np.column_stack([right, cam_up, -forward])
        cam_world = np.eye(4)
        cam_world[:3, :3] = rot_world
        cam_world[:3, 3] = eye
        local = np.linalg.inv(hand) @ cam_world
        return self.add_camera(f"wrist_{side}", f"{ROBOT_PATH}/openarm_{side}_hand/WristCam", L.WRIST_RES,
                               focal_px=L.WRIST_RES * 0.8, local=(local[:3, :3], local[:3, 3]))

    def render(self, rt_subframes: int = 2) -> dict[str, np.ndarray]:
        # pause_timeline=False: the default pauses the timeline after the capture, which silently freezes physics
        # (joint targets stop having any effect) once physics is running.
        rep.orchestrator.step(delta_time=0.0, rt_subframes=rt_subframes, pause_timeline=False)
        tl = omni.timeline.get_timeline_interface()
        if self.physics_running and not tl.is_playing():
            tl.play()
        out = {}
        for name, ann in self.annotators.items():
            raw = ann["rgb"].get_data()
            if isinstance(raw, dict):
                raw = raw.get("data", raw)
            img = np.asarray(raw)
            out[name] = img[..., :3].astype(np.uint8) if img.ndim == 3 else img
            if "seg" in ann:
                raw = ann["seg"].get_data()
                data = raw["data"] if isinstance(raw, dict) else raw
                info = raw.get("info", {}) if isinstance(raw, dict) else {}
                out[name + "_seg"] = np.asarray(data)
                out[name + "_seg_info"] = info
        return out

    # -- articulation
    def start_physics(self, warmup_updates: int = 2):
        from isaacsim.core.experimental.prims import Articulation

        carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        self.physics_running = True
        for _ in range(warmup_updates):
            self.app.update()
        self.articulation = Articulation(ROBOT_PATH)
        names = list(self.articulation.dof_names)
        self.dof_index = {n: i for i, n in enumerate(names)}
        # The USD drives (stiffness ~2.3e4) let joint1 sag 5.7 deg under the arm's weight; 2e5 holds within 0.3 deg.
        arm = [self.dof_index[f"openarm_{s}_joint{i}"] for s in ("left", "right") for i in range(1, 8)]
        self.articulation.set_dof_gains(ARM_STIFFNESS, ARM_DAMPING, dof_indices=arm)
        return names

    def dof_indices(self, names):
        return [self.dof_index[n] for n in names]

    def step(self, n: int = 1):
        for _ in range(n):
            self.app.update()

    def prim_world_position(self, path: str) -> np.ndarray:
        prim = self.stage.GetPrimAtPath(path)
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array([m[3][0], m[3][1], m[3][2]], float)

    def prim_world_matrix(self, path: str) -> np.ndarray:
        prim = self.stage.GetPrimAtPath(path)
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        out = np.eye(4)
        out[:3, :3] = np.array([[m[r][c] for c in range(3)] for r in range(3)], float).T
        out[:3, 3] = [m[3][0], m[3][1], m[3][2]]
        return out
