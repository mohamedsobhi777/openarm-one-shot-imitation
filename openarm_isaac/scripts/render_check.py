"""First Isaac check: build the verified layout, hold a home pose, calibrate FK against ee_tcp, render, time.

Outputs in openarm_isaac/out/: overhead.png, wrist_left.png, wrist_right.png, render_check.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
OUT = ROOT / "openarm_isaac" / "out"
OUT.mkdir(exist_ok=True)

from openarm_isaac import kinematics as K, layout as L  # noqa: E402

T_START = time.perf_counter()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": 640, "height": 480})
print(f"SimulationApp up in {time.perf_counter() - T_START:.1f}s", flush=True)

from PIL import Image  # noqa: E402

from openarm_isaac.isaac_scene import ROBOT_PATH, TableScene  # noqa: E402

scene = TableScene(app)
scene.build_world()
scene.load_robot()

rng = np.random.default_rng(1)
scene.add_cup("cup_left", L.CUP_HOME["left"])
scene.add_cup("cup_right", L.CUP_HOME["right"])
placed = []
colours = list(L.OBJECT_COLOURS)
for i in range(6):
    side = "right" if i % 2 == 0 else "left"
    ybox = L.RIGHT_BOX_Y if side == "right" else L.LEFT_BOX_Y
    for _ in range(200):
        xy = np.array([rng.uniform(*L.RIGHT_BOX_X), rng.uniform(*ybox)])
        if all(np.linalg.norm(xy - p) > L.MIN_OBJECT_GAP for p in placed) and np.linalg.norm(xy - L.CUP_HOME[side]) > 0.09 and abs(xy[1]) < 0.30:
            break
    placed.append(xy)
    scene.add_cylinder_object(f"obj{i}", colours[i], xy)
scene.add_bin("bin_left", (0.30, 0.38))
scene.add_bin("bin_right", (0.30, -0.38))

scene.add_overhead_camera()
scene.add_wrist_camera("left")
scene.add_wrist_camera("right")
scene.render(rt_subframes=4)  # warm up the renderer before physics starts

names = scene.start_physics()
art = scene.articulation
print("dofs:", names, flush=True)
gains = art.get_dof_gains()
stiff = np.asarray(gains[0].numpy()).reshape(-1)
damp = np.asarray(gains[1].numpy()).reshape(-1)
print("stiffness:", np.round(stiff, 1).tolist(), flush=True)
print("damping:", np.round(damp, 1).tolist(), flush=True)
lim = art.get_dof_limits()
print("limits lower:", np.round(np.asarray(lim[0].numpy()).reshape(-1), 2).tolist(), flush=True)
print("limits upper:", np.round(np.asarray(lim[1].numpy()).reshape(-1), 2).tolist(), flush=True)

# Home pose by IK: hands above each arm's box, pointing forward-down.
home = {}
tilt = np.deg2rad(55.0)
for side, y in (("right", -0.22), ("left", 0.22)):
    goal = K.approach_goal([0.24, y, L.TABLE_Z + 0.22], [np.sin(tilt), 0.0, -np.cos(tilt)])
    q, pe, re, ok = K.solve_ik(side, goal)
    print(f"home {side}: pos_err {pe * 1000:.1f} mm rot_err {re:.3f} ok={ok}", flush=True)
    home[side] = q

q_full = np.zeros(len(names))
for side in ("left", "right"):
    for n, v in zip(K.JOINT_NAMES[side], home[side]):
        q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]:
        q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :])
art.set_dof_position_targets(q_full[None, :])
for k in (1, 10, 120):
    scene.step(k if k == 1 else (9 if k == 10 else 110))
    q_now = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
    tgt = np.asarray(art.get_dof_position_targets().numpy()).reshape(-1)
    d = np.rad2deg(q_now - q_full)
    worst = int(np.argmax(np.abs(d)))
    print(f"after {k} steps: max |q - home| {abs(d[worst]):.2f} deg at {names[worst]}; target readback max diff {np.abs(tgt - q_full).max():.4f}", flush=True)
    print("   per-joint deg:", {n: round(float(v), 2) for n, v in zip(names, d) if abs(v) > 0.5}, flush=True)

summary = {"dofs": names, "stiffness": stiff.tolist(), "damping": damp.tolist(), "home": {}}
for side in ("left", "right"):
    q_now = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
    q_arm = np.array([q_now[scene.dof_index[n]] for n in K.JOINT_NAMES[side]])
    tcp_isaac = scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_ee_tcp")
    link7 = scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_link7")
    fk_link7 = K.link_frames(side, q_arm)[6]
    link7_err = float(np.linalg.norm(fk_link7[:3, 3] - link7[:3, 3]))
    rot_err = float(np.linalg.norm(K.rotation_log(fk_link7[:3, :3] @ link7[:3, :3].T)))
    off = K.calibrate_tcp_offset(side, q_arm, tcp_isaac[:3, 3])
    tcp_fk = K.tcp_frame(side, q_arm)
    tcp_err = float(np.linalg.norm(tcp_fk[:3, 3] - tcp_isaac[:3, 3]))
    drift = float(np.abs(q_arm - home[side]).max())
    print(f"{side}: link7 FK-vs-Isaac {link7_err * 1000:.1f} mm, rot {np.rad2deg(rot_err):.2f} deg; "
          f"fitted TCP offset {off:.4f} m, residual {tcp_err * 1000:.1f} mm; joint drift after 1 s {np.rad2deg(drift):.2f} deg", flush=True)
    summary["home"][side] = {"q": home[side].tolist(), "link7_err_m": link7_err, "link7_rot_deg": float(np.rad2deg(rot_err)),
                              "tcp_offset_m": off, "tcp_residual_m": tcp_err, "drift_deg": float(np.rad2deg(drift)),
                              "tcp_isaac": tcp_isaac[:3, 3].tolist()}

# Objects should rest on the table.
obj_z = {n: float(scene.prim_world_position(p.GetPath().pathString)[2]) for n, p in scene.objects.items() if n.startswith(("obj", "cup"))}
print("object z after 1 s:", {k: round(v, 4) for k, v in obj_z.items()}, "(expected obj ~%.3f, cup ~%.3f)" % (L.TABLE_Z + L.CYL_HEIGHT / 2, L.TABLE_Z + L.CUP_HEIGHT / 2), flush=True)
summary["object_z"] = obj_z

# Timing: physics+app loop, and capture.
t0 = time.perf_counter(); scene.step(240); t_phys = (time.perf_counter() - t0) / 240
t0 = time.perf_counter()
for _ in range(10):
    imgs = scene.render(rt_subframes=2)
t_render = (time.perf_counter() - t0) / 10
print(f"app.update with physics: {t_phys * 1000:.1f} ms/step ({1 / t_phys:.0f} Hz); capture of 3 cameras: {t_render * 1000:.0f} ms", flush=True)
summary["ms_per_physics_update"] = t_phys * 1000
summary["ms_per_capture_3cams"] = t_render * 1000
for name, img in imgs.items():
    Image.fromarray(img).save(OUT / f"{name}.png")
    print(f"saved {name}.png {img.shape} mean={img.mean():.1f}", flush=True)
summary["elapsed_s"] = time.perf_counter() - T_START
(OUT / "render_check.json").write_text(json.dumps(summary, indent=1))
print("done", flush=True)
app.close()
