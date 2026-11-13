"""Diagnose the grasp: images and TCP/object numbers at the grasp moment, two episodes."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import kinematics as K, layout as L
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import ROBOT_PATH, TableScene
from openarm_isaac import expert as E
OUT = ROOT / "openarm_isaac" / "out"
scene = TableScene(app); scene.build_world(); scene.load_robot()
scene.add_cylinder_object("obj_r", "red", (0.30, -0.30)); scene.add_cylinder_object("obj_l", "blue", (0.30, 0.30))
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.add_camera("side", "/World/Cameras/Side", 448, 448 * 0.9, eye=np.array([0.30, -1.0, 0.70]), target=np.array([0.30, 0.0, 0.50]))
scene.add_camera("front", "/World/Cameras/Front", 448, 448 * 0.9, eye=np.array([1.2, 0.0, 0.75]), target=np.array([0.2, 0.0, 0.50]))
scene.render(rt_subframes=4)
names = scene.start_physics(); art = scene.articulation
from isaacsim.core.experimental.prims import RigidPrim
bodies = {"right": RigidPrim("/World/Objects/obj_r"), "left": RigidPrim("/World/Objects/obj_l")}
ctrl = {s: E.ArmController(scene, s) for s in ("left", "right")}
home = {}
tilt = np.deg2rad(55.0)
q_full = np.asarray(art.get_dof_positions().numpy()).reshape(-1)
for side, y in (("right", -0.22), ("left", 0.22)):
    home[side] = K.solve_ik(side, K.approach_goal([0.20, y, L.TABLE_Z + 0.24], [np.sin(tilt), 0.0, -np.cos(tilt)]))[0]
    for n, v in zip(K.JOINT_NAMES[side], home[side]): q_full[scene.dof_index[n]] = v
    for n in K.FINGER_NAMES[side]: q_full[scene.dof_index[n]] = 0.04
art.set_dof_positions(q_full[None, :]); art.set_dof_position_targets(q_full[None, :]); scene.step(60)
for s in ctrl.values(): s.q = s.current_q()

def snap(tag):
    imgs = scene.render()
    for n in ("overhead", "side", "front", "wrist_right", "wrist_left"):
        Image.fromarray(imgs[n]).save(OUT / f"dbg_{tag}_{n}.png")

def report(side, tag):
    c = ctrl[side]
    cmd = K.tcp_frame(side, c.q)[:3, 3]
    act_tcp = scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_ee_tcp")[:3, 3]
    hand = scene.prim_world_matrix(f"{ROBOT_PATH}/openarm_{side}_hand")[:3, 3]
    f1 = scene.prim_world_position(f"{ROBOT_PATH}/openarm_{side}_left_finger"); f2 = scene.prim_world_position(f"{ROBOT_PATH}/openarm_{side}_right_finger")
    obj = np.asarray(bodies[side].get_world_poses()[0].numpy()).reshape(-1)
    q_err = np.rad2deg(np.abs(c.current_q() - c.q).max())
    print(f"[{side} {tag}] cmdTCP {np.round(cmd,3)} isaacTCP {np.round(act_tcp,3)} hand {np.round(hand,3)} fingers {np.round(f1,3)} {np.round(f2,3)} obj {np.round(obj,3)} "
          f"finger_open {c.finger_opening():.3f} joint lag {q_err:.1f} deg", flush=True)

for side, xy in (("right", (0.30, -0.30)), ("left", (0.30, 0.30))):
    c = ctrl[side]
    ap, azi = E.choose_approach(side, xy)
    grasp, pre, cruise = E.waypoints_for(xy, ap, L.CYL_HEIGHT)
    c.set_fingers(E.FINGER_OPEN, steps=10)
    print(side, "approach", np.round(ap, 3), "azi", azi, "home q", np.round(c.current_q(), 2), "cmd q", np.round(c.q, 2), flush=True)
    # step-by-step tracking during the first move
    start = K.tcp_frame(side, c.q)[:3, 3]
    for i in range(1, 11):
        a = i / 10
        pose = K.approach_goal((1 - a) * start + a * cruise[:3, 3], ap)
        q, pe, re, ok = K.solve_ik(side, pose, seeds=[c.q] + K.DEFAULT_SEEDS[side], steps=40)
        c.command_q(q); scene.step(12)
        print(f"   wp{i}: ik_ok={ok} pe={pe*1000:.1f}mm clear={K.link_clearance(side, q):+.3f} cmd={np.round(q,2)} act={np.round(c.current_q(),2)} lag={np.rad2deg(np.abs(c.current_q()-q).max()):.1f}deg", flush=True)
    c.approach = ap
    print("pre move:", c.move_to(pre[:3, 3], ap), flush=True)
    report(side, "pre_grasp"); snap(f"{side}_pre")
    print("grasp move:", c.move_to(grasp[:3, 3], ap, speed=0.1), flush=True)
    c.settle(10); report(side, "at_grasp"); snap(f"{side}_grasp")
    c.settle(60); report(side, "at_grasp_settled")
    c.set_fingers(E.FINGER_CLOSED); report(side, "closed"); snap(f"{side}_closed")
    c.move_to(pre[:3, 3], ap, speed=0.1); c.settle(30); report(side, "lifted"); snap(f"{side}_lift")
    c.set_fingers(E.FINGER_OPEN); c.go_home(home[side])
app.close()
