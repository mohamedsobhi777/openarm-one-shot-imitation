"""Re-run chosen sorting episodes of sort_check (same seed) with full phase diagnostics and key-frame renders."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEED = int(args[0]); EPS = [int(a) for a in args[1].split(",")]
from openarm_isaac import layout as L, sorting as S
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
OUT = ROOT / "openarm_isaac" / "out" / "sorting"; OUT.mkdir(parents=True, exist_ok=True)
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene, n_copies=3, sizes=("short", "tall"), bins=True)   # up to 3 objects of one type per scene (5% of sampled scenes)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4); scene.start_physics(); env.start()
rng = np.random.default_rng(SEED)
for i in range(max(EPS) + 1):
    demo, execution = S.sample_sorting_pair(rng)
    if i not in EPS:
        continue
    task = execution if i % 2 else demo
    env.load_task(task)
    print(f"== ep {i}: objects", {n: (S.obj_type(p), np.round(p.xy, 3).tolist(), task.outcome(n)) for n, p in task.objects.items()}, flush=True)
    for si, (obj, goal) in enumerate(task.steps()):
        pos0, _ = env.object_pose(task, obj)
        def hook(name, obj=obj, si=si):
            imgs = scene.render(); Image.fromarray(imgs["overhead"]).save(OUT / f"dbg{i}_{si}_{name}_overhead.png")
            side = L.arm_for_y(float(pos0[1])); Image.fromarray(imgs[f"wrist_{side}"]).save(OUT / f"dbg{i}_{si}_{name}_wrist.png")
            p, _ = env.object_pose(task, obj); print(f"   phase {name}: obj at {np.round(p, 3).tolist()} tcp {np.round(env.ctrl[side].tcp_matrix()[:3, 3], 3).tolist()} fingers {env.ctrl[side].finger_opening():.4f}", flush=True)
        info = env.move_object(task, obj, goal, on_phase=hook)
        print(f" step {si} {obj} {S.obj_type(task.objects[obj])} from {np.round(pos0[:2], 3).tolist()} to {np.round(goal, 3).tolist()} side {info['side']} azi {info.get('azimuths')} "
              f"ik_ok {info.get('ik_ok')} worst_ik {info.get('worst_ik_mm')} finger {info.get('finger_after_close')} tilt {info.get('held_tilt_deg')} mode {info.get('place_mode')}", flush=True)
        print("   phases:", {k: (v if isinstance(v, float) else (v[0], round(v[1], 1))) for k, v in info["phases"].items()}, flush=True)
    print("  verdict", env.judge_sort(task), flush=True)
app.close()
