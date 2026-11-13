import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from openarm_isaac.isaac_scene import TableScene, ROBOT_PATH
from openarm_isaac import expert as E
scene = TableScene(app); scene.build_world(); scene.load_robot()
scene.add_cylinder_object("obj_r", "red", (0.30, -0.30))
names = scene.start_physics(); art = scene.articulation
from isaacsim.core.experimental.prims import RigidPrim
body = RigidPrim("/World/Objects/obj_r")
ctrl = {s: E.ArmController(scene, s) for s in ("left", "right")}
raw = art.get_dof_positions()
print("type", type(raw), "device", getattr(raw, "device", None), flush=True)
a = np.asarray(raw.numpy()).reshape(-1); b = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
print("same buffer across calls:", np.shares_memory(a, b), "owns data:", a.flags.owndata, flush=True)
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1).copy()
for side in ("left", "right"):
    for n, v in zip(K.JOINT_NAMES[side], ctrl[side].home): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
print("q_full right arm:", np.round(q_full[ctrl["right"].arm_idx], 2), flush=True)
art.set_dof_positions(q_full[None, :].copy()); art.set_dof_position_targets(q_full[None, :].copy())
print("immediately: right arm", np.round(ctrl["right"].current_q(), 2), "tcp prim", np.round(scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_right_ee_tcp")[:3,3],3), flush=True)
scene.step(1)
print("after 1 step: right arm", np.round(ctrl["right"].current_q(), 2), "tcp prim", np.round(scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_right_ee_tcp")[:3,3],3), flush=True)
scene.step(60)
print("after 61 steps: right arm", np.round(ctrl["right"].current_q(), 2), "tcp prim", np.round(scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_right_ee_tcp")[:3,3],3), "FK", np.round(K.tcp_frame("right", ctrl["right"].home)[:3,3],3), flush=True)
# now set via the object-placement path as in expert_check, then try again
body.set_world_poses(np.array([[0.30, -0.30, L.TABLE_Z + 0.028]]), np.array([[1.0, 0, 0, 0]])); body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
scene.step(5)
print("after placing object: right arm", np.round(ctrl["right"].current_q(), 2), flush=True)
# ramp test from actual
ctrl["right"].q = ctrl["right"].current_q()
lag = ctrl["right"].ramp_to_q(ctrl["right"].home, speed=0.6)
print("ramp to home lag", round(lag, 2), "arm", np.round(ctrl["right"].current_q(), 2), flush=True)
app.close()
