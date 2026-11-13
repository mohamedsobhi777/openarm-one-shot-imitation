"""One study-desk scene: OpenArm pours marbles from one cup into the other.

Local copy of Hongyi's isaac/pour_marbles_scene.py (share of 2026-10-27) that renders each
captured moment from several cameras (VIEWS) into scene/renders/pour_marbles/. The scene,
trajectory and physics are unchanged.

DuoBench pour_marbles (RobotControlStack/duobench) treats each marble as a free
rigid sphere and the teacup as a free body whose collision is a floor plus a ring
of thin boxes. A grasp is finger contact, and the marbles leave the cup only
because the cup tilts. This scene keeps that marble physics. The arm path is
scripted, and the cups are kinematic colliders that follow the hands, so the
demonstration does not depend on a learned grasp. Nothing here writes a marble path.

Read-only inputs:
  Isaac Sim 6.1 interpreter and the OpenArm bimanual USD on the Isaac 6.1 asset root.
Nothing is written into any other project. Kit caches stay under this project's .isaac_home.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCENE = Path(__file__).resolve().parents[1]
PROJ = SCENE / "extracted"
sys.path.insert(0, str(PROJ / "isaac"))
sys.argv += ["--portable-root", str(PROJ / ".isaac_home" / "kit_portable")]

from openarm_fk import CUP_H, CUP_HOME, CUP_R, N_MARBLES, PHASE, TABLE_Z, chain_frames, cup_pose, finger_opening, trajectory  # noqa: E402

# Solved once, before SimulationApp. Physics playback lerps these joint samples.
FRAMES = trajectory(31)
for frame in FRAMES[::6]:
    print(
        f"ik u={frame['u']:.2f} left={frame['left_err_m'] * 100:.2f}cm right={frame['right_err_m'] * 100:.2f}cm",
        flush=True,
    )

from isaacsim import SimulationApp  # noqa: E402

WIDTH, HEIGHT, FX = 1280, 800, 1350.0
app = SimulationApp({"headless": True, "width": WIDTH, "height": HEIGHT})

import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils, Vt  # noqa: E402

OPENARM_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/"
    "Isaac/Robots/OpenArm/openarm_bimanual/openarm_bimanual.usd"
)
ROOM = PROJ / "assets" / "room"
OUT = SCENE / "renders" / "pour_marbles"
ROBOT_POS = np.array([-0.42, 0.0, 0.0])
# High three-quarter view: both arms, both cup mouths and the marbles, looking down into the cups.
EYE = np.array([0.60, -0.95, 1.80])
TARGET = np.array([-0.02, 0.00, 0.85])
# Extra cameras: name -> (eye, target). "main" is Hongyi's original view.
VIEWS = {
    "main": (EYE, TARGET),
    "front": (np.array([1.35, 0.0, 1.25]), np.array([0.05, 0.0, 0.80])),
    "side": (np.array([0.20, -1.35, 1.10]), np.array([0.10, 0.0, 0.82])),
    "closeup": (np.array([0.55, -0.42, 1.08]), np.array([0.16, 0.0, 0.76])),
}
MARBLE_R = 0.006
DURATION = 8.0
SETTLE = 0.8


def usd_matrix(rotation: np.ndarray, translation: np.ndarray):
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


def preview_material(stage, path, rgb, roughness=0.6, texture=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    if texture is None:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgb)))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/ST")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, f"{path}/Tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def add_mesh(stage, path, verts, faces, material, uvs=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(np.asarray(faces, np.int32).reshape(-1).tolist()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    if uvs is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [tuple(map(float, p)) for p in uvs]
        )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def quad(stage, path, corners, material, uv_scale):
    verts = np.asarray(corners, float)
    uvs = [(0, 0), (uv_scale, 0), (uv_scale, uv_scale), (0, uv_scale)]
    return add_mesh(stage, path, verts, [[0, 1, 2], [0, 2, 3]], material, uvs)


def box(stage, path, size, translation, material, rotation=None):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    set_transform(cube.GetPrim(), np.diag(size) if rotation is None else rotation @ np.diag(size), translation)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    return cube


def _orient_quat(rotation: np.ndarray):
    quat = rotation_to_xyzw(rotation)
    return Gf.Quatd(float(quat[3]), Gf.Vec3d(float(quat[0]), float(quat[1]), float(quat[2])))


def add_physics_material(prim, friction=0.04, restitution=0.0):
    material = UsdPhysics.MaterialAPI.Apply(prim)
    material.CreateStaticFrictionAttr(float(friction))
    material.CreateDynamicFrictionAttr(float(friction))
    material.CreateRestitutionAttr(float(restitution))


def add_collision_box(stage, path, size, translation, rotation=None):
    """Separate translate / orient / scale ops so PhysX keeps the box dimensions."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, translation)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        _orient_quat(np.eye(3) if rotation is None else rotation)
    )
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, size)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    physx = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    physx.CreateContactOffsetAttr(0.002)
    physx.CreateRestOffsetAttr(0.0)
    add_physics_material(cube.GetPrim())
    return cube


def add_collision_disk(stage, path, radius, z_center, height):
    """Convex cylinder. A primitive cylinder with a mesh approximation does not cook."""
    count = 16
    verts = []
    for z in (z_center - height / 2, z_center + height / 2):
        for i in range(count):
            angle = 2 * np.pi * i / count
            verts.append([radius * np.cos(angle), radius * np.sin(angle), z])
    verts = np.asarray(verts, np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts)))
    indices = []
    for i in range(count):
        j = (i + 1) % count
        indices += [i, j, count + j, i, count + j, count + i]
    for i in range(1, count - 1):
        indices += [0, i + 1, i, count, count + i, count + i + 1]
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(indices) // 3)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    physx = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
    physx.CreateContactOffsetAttr(0.002)
    physx.CreateRestOffsetAttr(0.0)
    add_physics_material(mesh.GetPrim())
    return mesh


def cup_collision(stage, root):
    """DuoBench teacup collision: a round floor plus a ring of thin boxes, scaled to this cup."""
    floor_z = -CUP_H / 2 + 0.004
    add_collision_disk(stage, f"{root}/Floor", 0.036, floor_z, 0.006)
    radius = 0.040
    count = 12
    wall_h = CUP_H - 0.010
    for i in range(count):
        angle = 2 * np.pi * i / count
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
        )
        half_chord = radius * np.tan(np.pi / count) + 0.0015
        add_collision_box(
            stage,
            f"{root}/Wall{i}",
            (0.004, 2 * half_chord, wall_h),
            rotation @ np.array([radius, 0.0, floor_z + wall_h / 2]),
            rotation,
        )


def make_kinematic(prim):
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(True)
    physx = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physx.CreateDisableGravityAttr(True)


def make_dynamic_sphere(prim, mass):
    UsdPhysics.CollisionAPI.Apply(prim)
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    physx = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physx.CreateEnableCCDAttr(True)
    physx.CreateSleepThresholdAttr(0.0)
    physx.CreateLinearDampingAttr(0.05)
    physx.CreateAngularDampingAttr(0.05)
    add_physics_material(prim)


def marble_spawn_locals() -> np.ndarray:
    """Hex packing, same idea as DuoBench hexagonal_tiling_in_circle. Radius is 6 mm."""
    limit = CUP_R - 0.006 - MARBLE_R
    spacing = 2 * MARBLE_R + 0.001
    points = []
    row = 0
    y = -limit
    while y <= limit + 1e-9 and len(points) < N_MARBLES:
        x = -limit + (spacing / 2 if row % 2 else 0.0)
        while x <= limit + 1e-9 and len(points) < N_MARBLES:
            if x * x + y * y <= limit * limit:
                points.append([x, y])
            x += spacing
        y += spacing * np.sqrt(3) / 2
        row += 1
    if not points:
        raise RuntimeError("cup packing produced no marble positions")
    floor = -CUP_H / 2 + 0.008 + MARBLE_R
    layers = []
    z = floor
    while len(layers) < N_MARBLES:
        for xy in points:
            layers.append([xy[0], xy[1], z])
            if len(layers) == N_MARBLES:
                break
        z += spacing
    return np.asarray(layers, float)


def cup_mesh():
    """Open cylinder: outer wall, inner wall, rim and a floor, centered on the origin."""
    n = 32
    h = CUP_H
    outer, inner = CUP_R, CUP_R - 0.004
    z0, z1 = -h / 2, h / 2
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    verts = []
    for radius, z in ((outer, z0), (outer, z1), (inner, z1), (inner, z0)):
        for xy in ring:
            verts.append([radius * xy[0], radius * xy[1], z])
    floor = [0.0, 0.0, z0 + 0.004]
    verts.append(floor)
    verts = np.asarray(verts, float)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, n + j], [i, n + j, n + i]]  # outer
        faces += [[2 * n + i, 2 * n + j, 3 * n + j], [2 * n + i, 3 * n + j, 3 * n + i]]  # inner
        faces += [[n + i, n + j, 2 * n + j], [n + i, 2 * n + j, 2 * n + i]]  # rim
        faces += [[3 * n + j, 3 * n + i, 4 * n], [i, 4 * n, j]]  # inner floor, outer bottom
    return verts, np.asarray(faces, np.int32)


def sphere_mesh(radius=0.012, lat=10, lon=16):
    verts = [[0.0, 0.0, radius], [0.0, 0.0, -radius]]
    for i in range(1, lat):
        theta = np.pi * i / lat
        for j in range(lon):
            phi = 2 * np.pi * j / lon
            verts.append(
                [
                    radius * np.sin(theta) * np.cos(phi),
                    radius * np.sin(theta) * np.sin(phi),
                    radius * np.cos(theta),
                ]
            )
    faces = []
    for j in range(lon):
        faces.append([0, 2 + j, 2 + (j + 1) % lon])
        base = 2 + (lat - 2) * lon
        faces.append([1, base + (j + 1) % lon, base + j])
    for i in range(lat - 2):
        for j in range(lon):
            a = 2 + i * lon + j
            b = 2 + i * lon + (j + 1) % lon
            c = a + lon
            d = b + lon
            faces += [[a, c, b], [b, c, d]]
    return np.asarray(verts, float), np.asarray(faces, np.int32)


def look_at(eye, target):
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, -up, forward])


def build_room(stage):
    wall = preview_material(stage, "/World/Looks/Wall", (1, 1, 1), 0.9, ROOM / "wall.png")
    floor = preview_material(stage, "/World/Looks/Floor", (1, 1, 1), 0.75, ROOM / "floor.png")
    desk = preview_material(stage, "/World/Looks/Desk", (1, 1, 1), 0.55, ROOM / "desk.png")
    wood = preview_material(stage, "/World/Looks/Wood", (0.45, 0.30, 0.18), 0.6)
    green = preview_material(stage, "/World/Looks/Green", (0.15, 0.55, 0.22), 0.7)
    ceramic = preview_material(stage, "/World/Looks/Ceramic", (0.93, 0.94, 0.95), 0.25)
    frame_mat = preview_material(stage, "/World/Looks/Frame", (0.28, 0.20, 0.12), 0.5)
    canvas = preview_material(stage, "/World/Looks/Canvas", (0.35, 0.48, 0.62), 0.8)
    shade = preview_material(stage, "/World/Looks/Shade", (0.95, 0.90, 0.75), 0.7)
    glass = preview_material(stage, "/World/Looks/Glass", (0.65, 0.78, 0.88), 0.15)
    marble_colors = [
        (0.15, 0.35, 0.75),
        (0.80, 0.25, 0.18),
        (0.20, 0.62, 0.32),
        (0.90, 0.75, 0.20),
        (0.55, 0.25, 0.65),
    ]
    marble_mats = [
        preview_material(stage, f"/World/Looks/Marble{i}", rgb, 0.2) for i, rgb in enumerate(marble_colors)
    ]

    quad(stage, "/World/Floor", [(-2.2, -2.2, 0), (2.2, -2.2, 0), (2.2, 2.2, 0), (-2.2, 2.2, 0)], floor, 5)
    quad(
        stage,
        "/World/Ceiling",
        [(-2.2, -2.2, 2.45), (-2.2, 2.2, 2.45), (2.2, 2.2, 2.45), (2.2, -2.2, 2.45)],
        wall,
        2,
    )
    quad(
        stage,
        "/World/WallBack",
        [(-1.15, -1.7, 0), (-1.15, 1.7, 0), (-1.15, 1.7, 2.45), (-1.15, -1.7, 2.45)],
        wall,
        2,
    )
    quad(
        stage,
        "/World/WallSide",
        [(-1.15, 1.55, 0), (1.7, 1.55, 0), (1.7, 1.55, 2.45), (-1.15, 1.55, 2.45)],
        wall,
        2,
    )
    # Window on the side wall, so the desk reads as a room with daylight.
    box(stage, "/World/WindowFrame", (1.05, 0.04, 0.72), np.array([0.35, 1.53, 1.45]), frame_mat)
    box(stage, "/World/WindowPane", (0.88, 0.02, 0.55), np.array([0.35, 1.51, 1.45]), glass)
    box(stage, "/World/PictureFrame", (0.04, 0.55, 0.38), np.array([-1.12, -0.15, 1.45]), frame_mat)
    box(stage, "/World/Picture", (0.02, 0.46, 0.29), np.array([-1.10, -0.15, 1.45]), canvas)

    top_z = TABLE_Z
    quad(
        stage,
        "/World/DeskTop",
        [(-0.02, -0.42, top_z), (0.92, -0.42, top_z), (0.92, 0.42, top_z), (-0.02, 0.42, top_z)],
        desk,
        2,
    )
    box(stage, "/World/DeskBody", (0.90, 0.78, 0.035), np.array([0.45, 0.0, top_z - 0.02]), wood)
    for i, (x, y) in enumerate(((0.08, -0.32), (0.08, 0.32), (0.82, -0.32), (0.82, 0.32))):
        box(stage, f"/World/Leg{i}", (0.05, 0.05, top_z - 0.035), np.array([x, y, (top_z - 0.035) / 2]), wood)
    # Lamp at the far corner of the desk.
    box(stage, "/World/LampBase", (0.08, 0.08, 0.02), np.array([0.78, 0.28, top_z + 0.01]), wood)
    box(stage, "/World/LampStem", (0.015, 0.015, 0.28), np.array([0.78, 0.28, top_z + 0.16]), frame_mat)
    box(stage, "/World/LampShade", (0.12, 0.12, 0.08), np.array([0.78, 0.28, top_z + 0.32]), shade)

    pads = {}
    cups = {}
    verts, faces = cup_mesh()
    spawn = marble_spawn_locals()
    home_center, _ = cup_pose("left", 0.0)
    for side, y in (("left", 0.16), ("right", -0.16)):
        pads[side] = box(
            stage,
            f"/World/Pad{side}",
            (0.18, 0.18, 0.008),
            ROBOT_POS + np.array([0.58, y, top_z + 0.004]),
            green,
        )
        root = UsdGeom.Xform.Define(stage, f"/World/Cup{side}")
        cups[side] = root
        add_mesh(stage, f"/World/Cup{side}/Visual", verts, faces, ceramic)
        cup_collision(stage, f"/World/Cup{side}")
        make_kinematic(root.GetPrim())
    marbles = []
    for i in range(N_MARBLES):
        sphere = UsdGeom.Sphere.Define(stage, f"/World/Marble{i}")
        sphere.CreateRadiusAttr(MARBLE_R)
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(marble_mats[i % len(marble_mats)])
        set_transform(sphere.GetPrim(), np.eye(3), ROBOT_POS + home_center + spawn[i])
        make_dynamic_sphere(sphere.GetPrim(), mass=0.002)
        marbles.append(sphere)
    # Static table and floor, so a marble that misses the cup stops on the desk.
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/World/DeskBody"))
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    set_transform(ground.GetPrim(), np.diag([6.0, 6.0, 0.1]), np.array([0.0, 0.0, -0.05]))
    UsdGeom.Imageable(ground.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    return cups, marbles


def aim(cam, eye, target):
    rotation = look_at(np.asarray(eye, float), np.asarray(target, float)) @ np.diag([1.0, -1.0, -1.0])
    set_transform(cam.GetPrim(), rotation, np.asarray(eye, float))


def as_rgb(raw):
    if isinstance(raw, dict):
        raw = raw.get("data", raw.get("rgb"))
    rgb = np.asarray(raw)
    if rgb.ndim == 3 and rgb.shape[-1] >= 3 and rgb.size:
        image = rgb[..., :3]
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image
    return None


def wait_frame(annot, label, attempts=200):
    import time

    started = time.perf_counter()
    for i in range(attempts):
        rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        raw = annot.get_data()
        image = as_rgb(raw)
        if image is not None and (int(image.mean()) > 0 or i > 20):
            print(f"{label} ready step={i} mean={float(image.mean()):.1f} t={time.perf_counter() - started:.1f}s", flush=True)
            return image
        if i % 20 == 0:
            print(f"waiting {label} step={i} type={type(raw).__name__}", flush=True)
        if i == 40:
            app.update()
    raise RuntimeError(f"renderer returned an empty image during {label}")


def render_snapshot(annot, label):
    rep.orchestrator.step(delta_time=0.0, rt_subframes=3)
    image = as_rgb(annot.get_data())
    if image is None or int(image.mean()) == 0:
        return wait_frame(annot, label, attempts=20)
    print(f"{label} mean={float(image.mean()):.1f}", flush=True)
    return image


def gf_to_np(matrix) -> np.ndarray:
    """USD row-vector matrix to a column-vector robotics matrix."""
    out = np.eye(4)
    rotation = np.array([[matrix[r][c] for c in range(3)] for r in range(3)], float)
    out[:3, :3] = rotation.T
    out[:3, 3] = [matrix[3][0], matrix[3][1], matrix[3][2]]
    return out


def set_matrix(prim, matrix):
    set_transform(prim, matrix[:3, :3], matrix[:3, 3])


def local_matrix(prim) -> np.ndarray:
    return gf_to_np(UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default()))


def capture_attachments(stage):
    """Remember how the hand and fingers sit on link7 in the authored rest pose.

    Those prims are siblings under the robot root, so moving only the arm links
    would leave the grippers behind. Physics joint writes do not reach the renderer,
    so the pictured pose is this USD transform.
    """
    attachments = {}
    for side in ("left", "right"):
        link7 = stage.GetPrimAtPath(f"/World/Robot/openarm_{side}_link7")
        hand = stage.GetPrimAtPath(f"/World/Robot/openarm_{side}_hand")
        if not link7.IsValid() or not hand.IsValid():
            raise RuntimeError(f"OpenArm {side} link7/hand prims were not loaded")
        link7_rest = local_matrix(link7)
        hand_rest = local_matrix(hand)
        fingers = []
        for name in (f"openarm_{side}_left_finger", f"openarm_{side}_right_finger"):
            prim = stage.GetPrimAtPath(f"/World/Robot/{name}")
            if not prim.IsValid():
                raise RuntimeError(f"missing gripper prim /World/Robot/{name}")
            relative = np.linalg.inv(hand_rest) @ local_matrix(prim)
            # Finger slide is along the hand Y axis, outward from the palm center.
            axis = np.array([0.0, 1.0 if relative[1, 3] >= 0.0 else -1.0, 0.0])
            rest_open = abs(float(relative[1, 3])) - 0.006
            fingers.append((prim, relative, axis, rest_open))
            print(f"{name} rest_open={rest_open:.4f}", flush=True)
        attachments[side] = {
            "hand": hand,
            "hand_in_link7": np.linalg.inv(link7_rest) @ hand_rest,
            "fingers": fingers,
        }
    return attachments


def freeze_robot_physics(stage):
    """Keep the timeline from pulling the links back to the joint drive targets.

    The fixed root joint joins two static bodies and stops PhysX from attaching,
    which is what the kinematic-target API needs. The pictured pose is the USD
    transform written from FK, so the joints are not used.
    """
    root_joint = stage.GetPrimAtPath("/World/Robot/root_joint")
    if root_joint.IsValid():
        stage.RemovePrim(root_joint.GetPath())
    joints = stage.GetPrimAtPath("/World/Robot/joints")
    if joints.IsValid():
        joints.SetActive(False)
    robot_prims = [prim for prim in stage.Traverse() if str(prim.GetPath()).startswith("/World/Robot")]
    for prim in robot_prims:
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            # The pictured grippers follow the USD pose. Leaving their colliders on
            # would park them in the pour and knock marbles onto the desk.
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)


def pose_robot(stage, attachments, frame):
    for side, angles in (("left", frame["left_q"]), ("right", frame["right_q"])):
        frames = chain_frames(side, angles)
        for index in range(7):
            link = stage.GetPrimAtPath(f"/World/Robot/openarm_{side}_link{index + 1}")
            set_matrix(link, frames[index])
        hand = frames[6] @ attachments[side]["hand_in_link7"]
        set_matrix(attachments[side]["hand"], hand)
        tcp = stage.GetPrimAtPath(f"/World/Robot/openarm_{side}_ee_tcp")
        if tcp.IsValid():
            set_matrix(tcp, frames[7])
        for prim, relative, axis, rest_open in attachments[side]["fingers"]:
            delta = np.eye(4)
            delta[:3, 3] = axis * float(frame["fingers"] - rest_open)
            set_matrix(prim, hand @ delta @ relative)


def script_at(u: float) -> dict:
    """Joint angles follow the solved samples. Cup pose is evaluated exactly."""
    times = [frame["u"] for frame in FRAMES]
    x = float(np.clip(u, 0.0, 1.0))
    if x >= times[-1]:
        left_q = FRAMES[-1]["left_q"]
        right_q = FRAMES[-1]["right_q"]
    else:
        index = max(i for i, t in enumerate(times) if t <= x)
        span = times[index + 1] - times[index]
        weight = 0.0 if span <= 1e-8 else (x - times[index]) / span
        left_q = (1.0 - weight) * FRAMES[index]["left_q"] + weight * FRAMES[index + 1]["left_q"]
        right_q = (1.0 - weight) * FRAMES[index]["right_q"] + weight * FRAMES[index + 1]["right_q"]
    return {
        "u": x,
        "left_q": left_q,
        "right_q": right_q,
        "left_cup": cup_pose("left", x),
        "right_cup": cup_pose("right", x),
        "fingers": finger_opening(x),
    }


def rotation_to_xyzw(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, float)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quat = np.array(
            [
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            ]
        )
    else:
        scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quat = np.array(
            [
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    quat = quat / np.linalg.norm(quat)
    return quat.astype(np.float32)


def quat_xyzw_to_matrix(quat) -> np.ndarray:
    x, y, z, w = (float(value) for value in quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def view_rows(view) -> np.ndarray:
    value = view.get_transforms()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1, 7)


def write_view_to_usd(view, prims) -> np.ndarray:
    """PhysX does not push dynamic poses back to USD unless we copy them."""
    rows = view_rows(view)
    for prim, row in zip(prims, rows):
        set_trs(prim, quat_xyzw_to_matrix(row[3:]), row[:3])
    return rows


def push_cups(cup_views, frame):
    """PhysX only carries dynamic marbles when the cup is a kinematic target, not a teleport."""
    index = np.zeros(1, np.uint32)
    for side, view in cup_views.items():
        center, rotation = frame[f"{side}_cup"]
        target = np.zeros((1, 7), np.float32)
        target[0, :3] = (ROBOT_POS + center).astype(np.float32)
        target[0, 3:] = rotation_to_xyzw(rotation)
        view.set_kinematic_targets(target, index)


def set_trs(prim, rotation, translation):
    """Translate plus orient in float precision, which is what PhysX writes back."""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    quat = _orient_quat(rotation)
    imag = quat.GetImaginary()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(*map(float, translation)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(
        Gf.Quatf(float(quat.GetReal()), Gf.Vec3f(float(imag[0]), float(imag[1]), float(imag[2])))
    )


def pose_scene(stage, attachments, cups, u: float, cup_views=None):
    frame = script_at(u)
    pose_robot(stage, attachments, frame)
    for side in ("left", "right"):
        center, rotation = frame[f"{side}_cup"]
        set_trs(cups[side].GetPrim(), rotation, ROBOT_POS + center)
    if cup_views is not None:
        push_cups(cup_views, frame)
    return frame


def marble_world_positions(marbles) -> np.ndarray:
    cache = UsdGeom.XformCache()
    points = []
    for marble in marbles:
        matrix = cache.GetLocalToWorldTransform(marble.GetPrim())
        translation = matrix.ExtractTranslation()
        points.append([translation[0], translation[1], translation[2]])
    return np.asarray(points, float)


def count_inside(points, center, rotation) -> int:
    local = (points - center) @ rotation
    radial = np.hypot(local[:, 0], local[:, 1])
    inside = (radial < CUP_R - 0.004) & (local[:, 2] > -CUP_H / 2) & (local[:, 2] < CUP_H / 2 + 0.015)
    return int(np.count_nonzero(inside))


def apply_frame(stage, attachments, cups, u: float):
    pose_scene(stage, attachments, cups, u)


def main():
    import carb.settings

    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    carb.settings.get_settings().set("/exts/omni.replicator.core/maxAssetLoadingTime", 60.0)
    rep.orchestrator.set_capture_on_play(False)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    physics = UsdPhysics.Scene.Define(stage, "/physicsScene")
    physics.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr().Set(9.81)
    scene_api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    scene_api.CreateEnableCCDAttr(True)
    scene_api.CreateBounceThresholdAttr(0.2)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(450.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.93, 0.88))
    sun = UsdLux.DistantLight.Define(stage, "/World/WindowLight")
    sun.CreateIntensityAttr(2800.0)
    sun.CreateAngleAttr(2.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    set_transform(sun.GetPrim(), look_at(np.zeros(3), np.array([0.2, -1.0, -0.35])), np.zeros(3))
    lamp = UsdLux.SphereLight.Define(stage, "/World/LampLight")
    lamp.CreateIntensityAttr(6000.0)
    lamp.CreateRadiusAttr(0.03)
    lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.82, 0.58))
    set_transform(lamp.GetPrim(), np.eye(3), np.array([0.78, 0.28, TABLE_Z + 0.30]))
    cups, marbles = build_room(stage)
    robot_xf = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot_xf.GetPrim().GetReferences().AddReference(OPENARM_USD)
    set_transform(robot_xf.GetPrim(), np.eye(3), ROBOT_POS)
    omni.timeline.get_timeline_interface().stop()
    loaded = False
    for i in range(40):
        app.update()
        if stage.GetPrimAtPath("/World/Robot/openarm_left_link7").IsValid():
            loaded = True
            break
        if i % 10 == 0:
            print(f"waiting for OpenArm payload step={i}", flush=True)
    if not loaded:
        raise RuntimeError("OpenArm USD did not load")
    attachments = capture_attachments(stage)
    pose_scene(stage, attachments, cups, 0.0)

    cam = UsdGeom.Camera.Define(stage, "/World/Cam")
    ha = 20.955
    cam.CreateHorizontalApertureAttr(ha)
    cam.CreateVerticalApertureAttr(ha * HEIGHT / WIDTH)
    cam.CreateFocalLengthAttr(FX * ha / WIDTH)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 30.0))
    aim(cam, EYE, TARGET)
    rp = rep.create.render_product(cam.GetPath().pathString, (WIDTH, HEIGHT))
    annot = rep.annotators.get("rgb")
    annot.attach(rp)
    wait_frame(annot, "warmup")
    freeze_robot_physics(stage)
    pose_scene(stage, attachments, cups, 0.0)

    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    carb.settings.get_settings().set_bool("/physics/updateVelocitiesToUsd", True)
    timeline = omni.timeline.get_timeline_interface()
    stage.SetTimeCodesPerSecond(60.0)
    if hasattr(timeline, "set_time_codes_per_second"):
        timeline.set_time_codes_per_second(60.0)
    timeline.play()
    for _ in range(12):
        pose_scene(stage, attachments, cups, 0.0)
        app.update()
    import omni.physics.tensors as tensors

    stage_cache = UsdUtils.StageCache.Get()
    stage_id = stage_cache.GetId(stage).ToLongInt()
    if stage_id < 0:
        stage_id = stage_cache.Insert(stage).ToLongInt()
    physx = omni.physx.get_physx_interface()
    physx_sim = omni.physx.get_physx_simulation_interface()
    print(f"stage_id={stage_id}", flush=True)
    # The kit startup view is empty. Reload this stage, then open a view on its id.
    try:
        if not physx_sim.get_attached_stage():
            physx_sim.attach_stage(stage_id)
            print("attached stage", flush=True)
    except Exception as exc:
        print(f"attach_stage skipped: {exc}", flush=True)
    physx.force_load_physics_from_usd()
    try:
        physx.start_simulation()
        physx.update_simulation(1.0 / 60.0, 0.0)
        fetch = getattr(physx_sim, "fetch_results", None)
        if fetch is not None:
            fetch()
    except Exception as exc:
        print(f"manual physics step skipped: {exc}", flush=True)
    sim_view = tensors.create_simulation_view("numpy", stage_id=stage_id)
    for path in ("/World/Cupleft", "/World/Cupright", "/World/Marble0"):
        print(f"object {path} type={sim_view.get_object_type(path)}", flush=True)
    sim_view.initialize_kinematic_bodies()
    try:
        everything = sim_view.create_rigid_body_view("/World/**")
        paths = list(everything.prim_paths)
        print(f"rigid bodies={everything.count} sample={paths[:16]}", flush=True)
    except Exception as exc:
        print(f"no rigid bodies under /World: {exc}", flush=True)
    cup_views = {}
    for side in ("left", "right"):
        view = sim_view.create_rigid_body_view(f"/World/Cup{side}")
        cup_views[side] = view
        print(f"cup {side} bodies={view.count} paths={list(view.prim_paths)}", flush=True)
    marble_view = sim_view.create_rigid_body_view("/World/Marble*")
    marble_prims = [stage.GetPrimAtPath(path) for path in marble_view.prim_paths]
    print(f"marbles={marble_view.count}", flush=True)
    # Drive PhysX directly. app.update() while the timeline plays does not apply kinematic targets.
    timeline.stop()
    fetch = getattr(physx_sim, "fetch_results", None)

    def step_physics(sim_time: float):
        physx.update_simulation(1.0 / 60.0, float(sim_time))
        if fetch is not None:
            fetch()

    for i in range(int(round(SETTLE * 60))):
        pose_scene(stage, attachments, cups, 0.0, cup_views)
        step_physics(i / 60.0)
    settled = write_view_to_usd(marble_view, marble_prims)
    cup_now = view_rows(cup_views["left"])[0, :3]
    print(
        f"settled marble z min={settled[:, 2].min():.3f} max={settled[:, 2].max():.3f} "
        f"cup={cup_now[0]:.3f},{cup_now[1]:.3f},{cup_now[2]:.3f}",
        flush=True,
    )

    steps = int(round(DURATION * 60))
    capture_at = {int(round(u * (steps - 1))): u for u in (0.0, 0.25, 0.5, 0.75, 1.0)}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    frame_index = 1
    for step in range(steps):
        u = step / (steps - 1)
        pose_scene(stage, attachments, cups, u, cup_views)
        step_physics((SETTLE + step) / 60.0)
        points = write_view_to_usd(marble_view, marble_prims)[:, :3]
        if u >= 0.20:
            cup_z = float(view_rows(cup_views["left"])[0, 2])
            target_z = float((ROBOT_POS + cup_pose("left", u)[0])[2])
            if abs(cup_z - target_z) > 0.04:
                raise RuntimeError(f"kinematic cup stayed at z={cup_z:.3f}, target z={target_z:.3f}")
        if step not in capture_at and step % 60 != 0:
            continue
        left_c, left_r = cup_pose("left", u)
        right_c, right_r = cup_pose("right", u)
        in_left = count_inside(points, ROBOT_POS + left_c, left_r)
        in_right = count_inside(points, ROBOT_POS + right_c, right_r)
        print(
            f"u={u:.2f} in_left={in_left} in_right={in_right} z={points[:, 2].min():.3f}..{points[:, 2].max():.3f}",
            flush=True,
        )
        if step not in capture_at:
            continue
        phase = PHASE.get(round(capture_at[step], 2), "")
        images = {}
        for view, (eye, target) in VIEWS.items():
            aim(cam, eye, target)
            render_snapshot(annot, f"frame{frame_index}-{view}-settle")  # path tracer catches up after the move
            image = render_snapshot(annot, f"frame{frame_index}-{view}")
            path = OUT / f"frame_{frame_index:02d}_{view}.png"
            Image.fromarray(image).save(path)
            images[view] = str(path)
            print(f"wrote {path} {phase}", flush=True)
        aim(cam, EYE, TARGET)
        manifest.append({"frame": frame_index, "u": capture_at[step], "phase": phase, "images": images,
                         "marbles_in_left": in_left, "marbles_in_right": in_right})
        frame_index += 1
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done", flush=True)
    app.close()


if __name__ == "__main__":
    main()
