import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from openarm_isaac.isaac_scene import TableScene
scene = TableScene(app); scene.build_world(); scene.load_robot()
names = scene.start_physics(); art = scene.articulation
g = art.get_dof_gains(); print("gains readback stiff:", np.round(np.asarray(g[0].numpy()).reshape(-1), 0).tolist(), flush=True)
print("gains readback damp:", np.round(np.asarray(g[1].numpy()).reshape(-1), 0).tolist(), flush=True)
home = {}; tilt = np.deg2rad(55.0)
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
for side, y in (("right", -0.22), ("left", 0.22)):
    home[side] = K.solve_ik(side, K.approach_goal([0.20, y, L.TABLE_Z + 0.24], [np.sin(tilt), 0.0, -np.cos(tilt)]))[0]
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :]); scene.step(60)
def lag(tag):
    q = np.asarray(art.get_dof_positions().numpy()).reshape(-1); t = np.asarray(art.get_dof_position_targets().numpy()).reshape(-1)
    d = np.rad2deg(q - t); print(f"{tag}: max lag {np.abs(d).max():.2f} deg", {n: round(float(v), 1) for n, v in zip(names, d) if abs(v) > 1}, flush=True)
lag("after home hold")
for side in ("right", "left"):
    idx = scene.dof_indices(K.JOINT_NAMES[side])
    q = home[side].copy(); q[3] += 0.3
    art.set_dof_position_targets(q[None, :], dof_indices=idx); scene.step(120); lag(f"{side} joint4 +0.3 via dof_indices")
    t = np.asarray(art.get_dof_position_targets().numpy()).reshape(-1)
    print("   targets readback for", side, np.round(t[idx], 3).tolist(), "expected", np.round(q, 3).tolist(), flush=True)
    fi = scene.dof_indices(K.FINGER_NAMES[side])
    art.set_dof_position_targets(np.array([[0.0]]), dof_indices=[fi[0]]); scene.step(40); lag(f"{side} finger close")
    art.set_dof_position_targets(np.array([[0.04]]), dof_indices=[fi[0]]); scene.step(40); lag(f"{side} finger open")
app.close()
