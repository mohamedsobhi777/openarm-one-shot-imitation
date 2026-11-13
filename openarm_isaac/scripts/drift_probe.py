"""Why does joint1 drift? Print drive limits, then hold the home pose with the robot raised clear of the table."""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from openarm_isaac.isaac_scene import ROBOT_PATH, TableScene, set_transform
scene = TableScene(app); scene.build_world(); scene.load_robot()
raise_m = float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 0.0
set_transform(scene.stage.GetPrimAtPath(ROBOT_PATH), np.eye(3), np.array([0.0, 0.0, raise_m]))
names = scene.start_physics(); art = scene.articulation
me = np.asarray(art.get_dof_max_efforts().numpy()).reshape(-1)
mv = np.asarray(art.get_dof_max_velocities().numpy()).reshape(-1)
print("max efforts:", {n: round(float(v), 2) for n, v in zip(names, me)}, flush=True)
print("max velocities:", {n: round(float(v), 2) for n, v in zip(names, mv)}, flush=True)
print("drive types:", art.get_dof_drive_types(), flush=True)
print("self collisions:", art.get_enabled_self_collisions(), flush=True)
masses = np.asarray(art.get_link_masses().numpy()).reshape(-1)
print("link masses:", {n: round(float(v), 3) for n, v in zip(art.link_names, masses)}, flush=True)
home = {}
tilt = np.deg2rad(55.0)
for side, y in (("right", -0.22), ("left", 0.22)):
    goal = K.approach_goal([0.24, y, L.TABLE_Z + 0.22], [np.sin(tilt), 0.0, -np.cos(tilt)])
    home[side] = K.solve_ik(side, goal)[0]
q_full = np.zeros(len(names))
for side in ("left", "right"):
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :])
scene.step(120)
d = np.rad2deg(np.asarray(art.get_dof_positions().numpy()).reshape(-1) - q_full)
print(f"raised {raise_m} m: per-joint drift deg:", {n: round(float(v), 2) for n, v in zip(names, d) if abs(v) > 0.3}, flush=True)
eff = np.asarray(art.get_dof_efforts().numpy()).reshape(-1) if hasattr(art, "get_dof_efforts") else None
if eff is not None: print("dof efforts:", {n: round(float(v), 2) for n, v in zip(names, eff) if abs(v) > 0.1}, flush=True)
app.close()
