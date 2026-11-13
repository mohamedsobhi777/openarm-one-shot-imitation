"""Does creating a RigidPrim view after the Articulation break articulation control? And does a slow ramp track?"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from openarm_isaac.isaac_scene import TableScene, set_transform, ROBOT_PATH
mode = [a for a in sys.argv[1:] if not a.startswith("--")][0]
scene = TableScene(app); scene.build_world(); scene.load_robot()
scene.add_cylinder_object("obj_r", "red", (0.30, -0.30))
if mode == "raised":
    set_transform(scene.stage.GetPrimAtPath(ROBOT_PATH), np.eye(3), np.array([0.0, 0.0, 0.6]))
from isaacsim.core.experimental.prims import RigidPrim
if mode == "view_before":
    body = RigidPrim("/World/Objects/obj_r")
names = scene.start_physics(); art = scene.articulation
if mode in ("view_after", "raised"):
    body = RigidPrim("/World/Objects/obj_r")
home = {}; tilt = np.deg2rad(55.0)
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
for side, y in (("right", -0.22), ("left", 0.22)):
    home[side] = K.solve_ik(side, K.approach_goal([0.20, y, L.TABLE_Z + 0.24], [np.sin(tilt), 0.0, -np.cos(tilt)]))[0]
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :]); scene.step(60)
def lag(tag):
    q = np.asarray(art.get_dof_positions().numpy()).reshape(-1); t = np.asarray(art.get_dof_position_targets().numpy()).reshape(-1)
    d = np.rad2deg(q - t); print(f"[{mode}] {tag}: max lag {np.abs(d).max():.2f} deg", {n: round(float(v), 1) for n, v in zip(names, d) if abs(v) > 1}, flush=True)
lag("home hold")
# slow joint-space ramp from home to the cruise pose above (0.30, +/-0.30), 2 s, per arm
ap = np.array([0.5, 0.0, -0.866])
for side, y in (("right", -0.30), ("left", 0.30)):
    idx = scene.dof_indices(K.JOINT_NAMES[side])
    goal_pose = K.approach_goal([0.30 - 0.12 * 0.5, y, L.TABLE_Z + 0.16 + 0.025], ap)
    qg, pe, re, ok = K.solve_ik(side, goal_pose)
    print(f"[{mode}] {side} ramp goal ik ok={ok} pe={pe*1000:.1f}mm clear={K.link_clearance(side, qg):+.3f} q={np.round(qg,2)}", flush=True)
    q0 = home[side]
    for i in range(1, 121):
        a = i / 120
        art.set_dof_position_targets(((1 - a) * q0 + a * qg)[None, :], dof_indices=idx); scene.step(2)
    scene.step(30); lag(f"{side} after 2 s ramp")
    qa = np.asarray(art.get_dof_positions().numpy()).reshape(-1)[idx]
    print(f"[{mode}]   actual {np.round(qa,2)} vs goal {np.round(qg,2)}", flush=True)
app.close()
