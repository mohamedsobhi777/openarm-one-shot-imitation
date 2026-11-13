"""Hold the home pose under different drive settings and report joint1 sag."""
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
arm_idx = [scene.dof_index[n] for s in ("left", "right") for n in K.JOINT_NAMES[s]]
home = {}
tilt = np.deg2rad(55.0)
for side, y in (("right", -0.22), ("left", 0.22)):
    home[side] = K.solve_ik(side, K.approach_goal([0.24, y, L.TABLE_Z + 0.22], [np.sin(tilt), 0.0, -np.cos(tilt)]))[0]
q_full = np.zeros(len(names))
for side in ("left", "right"):
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
g0 = art.get_dof_gains(); s0 = np.asarray(g0[0].numpy()).reshape(1, -1); d0 = np.asarray(g0[1].numpy()).reshape(1, -1)
e0 = np.asarray(art.get_dof_max_efforts().numpy()).reshape(1, -1)

def trial(label, stiff=None, damp=None, max_eff=None, kinematic=False):
    art.set_dof_gains(s0, d0); art.set_dof_max_efforts(e0)
    if stiff is not None:
        art.set_dof_gains(stiff, damp, dof_indices=arm_idx)
    if max_eff is not None:
        art.set_dof_max_efforts(max_eff, dof_indices=arm_idx)
    art.set_dof_velocities(np.zeros((1, len(names))))
    art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :])
    for _ in range(120):
        if kinematic:
            art.set_dof_positions(q_full[None, :]); art.set_dof_velocities(np.zeros((1, len(names))))
        scene.step(1)
    d = np.rad2deg(np.asarray(art.get_dof_positions().numpy()).reshape(-1) - q_full)
    print(f"{label}: max drift {np.abs(d).max():.2f} deg; >0.3 deg joints: {{" + ", ".join(f"{n}: {v:.2f}" for n, v in zip(names, d) if abs(v) > 0.3) + "}", flush=True)

for st, da in ((2e5, 2e3), (5e5, 5e3), (1e6, 1e4), (2e6, 2e4)):
    trial(f"stiff {st:.0e} / damp {da:.0e}", st, da)
    v = np.asarray(art.get_dof_velocities().numpy()).reshape(-1)
    print(f"   max |dof velocity| after hold: {np.abs(v).max():.4f} rad/s", flush=True)
app.close()
