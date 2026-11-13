"""Scripted pick-and-place on the OpenArm under full physics: N episodes per arm, success and timing."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.expert import ArmController
N_EP = int([a for a in sys.argv[1:] if a.isdigit()][0]) if any(a.isdigit() for a in sys.argv[1:]) else 4
OUT = ROOT / "openarm_isaac" / "out"; OUT.mkdir(exist_ok=True)

scene = TableScene(app); scene.build_world(); scene.load_robot()
scene.add_cup("cup_left", L.CUP_HOME["left"]); scene.add_cup("cup_right", L.CUP_HOME["right"])
obj = {"right": scene.add_cylinder_object("obj_r", "red", (0.26, -0.22)), "left": scene.add_cylinder_object("obj_l", "blue", (0.26, 0.22))}
scene.add_overhead_camera()
scene.render(rt_subframes=4)
names = scene.start_physics(); art = scene.articulation
from pxr import Gf, UsdGeom
from isaacsim.core.experimental.prims import RigidPrim
bodies = {s: RigidPrim(f"/World/Objects/{'obj_r' if s == 'right' else 'obj_l'}") for s in ("left", "right")}

def place_object(side, xy):
    pos = np.array([[xy[0], xy[1], L.TABLE_Z + L.CYL_HEIGHT / 2 + 0.003]])
    bodies[side].set_world_poses(pos, np.array([[1.0, 0, 0, 0]]))
    bodies[side].set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

def object_pose(side):
    p, q = bodies[side].get_world_poses()
    return np.asarray(p.numpy()).reshape(-1), np.asarray(q.numpy()).reshape(-1)

ctrl = {s: ArmController(scene, s) for s in ("left", "right")}
# NB: get_dof_positions() returns a view of a buffer that physics rewrites every step -> copy before editing.
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1).copy()
for side in ("left", "right"):
    for n, v in zip(K.JOINT_NAMES[side], ctrl[side].home): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :].copy()); art.set_dof_position_targets(q_full[None, :].copy()); scene.step(60)
for s in ctrl.values():
    s.q = s.home.copy()
    print(f"{s.side} home lag {s.lag_deg():.2f} deg, TCP {np.round(K.tcp_frame(s.side, s.home)[:3, 3], 3)}", flush=True)

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 3)
results = []
for ep in range(N_EP):
    side = "right" if ep % 2 == 0 else "left"
    ybox = L.RIGHT_BOX_Y if side == "right" else L.LEFT_BOX_Y
    xb = (L.RIGHT_BOX_X[0] + 0.02, L.RIGHT_BOX_X[1] - 0.02); yb = (ybox[0] + 0.04, ybox[1] - 0.02)
    while True:
        start = np.array([rng.uniform(*xb), rng.uniform(*yb)]); goal = np.array([rng.uniform(*xb), rng.uniform(*yb)])
        if np.linalg.norm(goal - start) > 0.10: break
    place_object(side, start); scene.step(30)
    t0 = time.perf_counter(); n0 = scene.steps_done if hasattr(scene, "steps_done") else 0
    info = ctrl[side].pick_and_place(start, goal, object_pose=lambda: object_pose(side))
    home_lag = ctrl[side].go_home()
    wall = time.perf_counter() - t0
    p, q = object_pose(side)
    err = float(np.linalg.norm(p[:2] - goal))
    # upright: rotate z axis by quaternion wxyz
    w, x, y, z = q
    up_z = 1 - 2 * (x * x + y * y)
    ok = err < 0.02 and up_z > 0.95 and p[2] > L.TABLE_Z
    results.append({"ep": ep, "side": side, "start": start.tolist(), "goal": goal.tolist(), "final": p.tolist(), "err_m": err, "up_z": float(up_z),
                    "success": bool(ok), "finger_after_close": info["finger_after_close"], "ik_ok": info["ik_ok"], "worst_ik_mm": info["worst_ik_mm"], "wall_s": wall})
    print(f"ep {ep} {side}: azi {info.get('azimuths')} tilt {info.get('held_tilt_deg', float('nan')):.0f}->{info.get('place_tilt_deg', float('nan')):.0f} mode {info.get('place_mode')} lag {info.get('worst_lag_deg', float('nan')):.1f} err {err*100:.1f} cm up {up_z:.2f} grip {info['finger_after_close']:.3f} ik_ok {info['ik_ok']} worst_ik {info['worst_ik_mm']:.1f} mm {wall:.1f}s -> {'OK' if ok else 'FAIL'}", flush=True)
    img = scene.render()["overhead"]; Image.fromarray(img).save(OUT / f"expert_ep{ep}.png")
succ = sum(r["success"] for r in results)
print(f"success {succ}/{len(results)}", flush=True)
(OUT / "expert_check.json").write_text(json.dumps(results, indent=1))
app.close()
