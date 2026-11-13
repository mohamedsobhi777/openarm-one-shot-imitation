"""Bisect which setup step in expert_debug stops the home pose from being applied."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
flags = set(a for a in sys.argv[1:] if not a.startswith("--"))
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac import expert as E
scene = TableScene(app); scene.build_world(); scene.load_robot()
scene.add_cylinder_object("obj_r", "red", (0.30, -0.30)); scene.add_cylinder_object("obj_l", "blue", (0.30, 0.30))
if "cams" in flags:
    scene.add_overhead_camera()
if "wrist" in flags:
    scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
if "cams" in flags or "wrist" in flags:
    scene.render(rt_subframes=4)
names = scene.start_physics(); art = scene.articulation
if "views" in flags:
    from isaacsim.core.experimental.prims import RigidPrim
    bodies = {"right": RigidPrim("/World/Objects/obj_r"), "left": RigidPrim("/World/Objects/obj_l")}
if "ctrl" in flags:
    ctrl = {s: E.ArmController(scene, s) for s in ("left", "right")}
home = {}; tilt = np.deg2rad(55.0)
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
for side, y in (("right", -0.22), ("left", 0.22)):
    home[side] = K.solve_ik(side, K.approach_goal([0.20, y, L.TABLE_Z + 0.24], [np.sin(tilt), 0.0, -np.cos(tilt)]))[0]
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :]); scene.step(60)
q = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
print(f"[{' '.join(sorted(flags)) or 'none'}] home applied: max |q-home| {np.rad2deg(np.abs(q - q_full).max()):.2f} deg", flush=True)
app.close()
