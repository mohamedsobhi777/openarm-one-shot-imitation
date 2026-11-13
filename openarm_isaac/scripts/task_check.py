"""Run N sampled relational-placement tasks with the scripted expert and judge them. Saves key-frame renders."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 4
SEED = int(args[1]) if len(args) > 1 else 0
RENDER = "--render" in sys.argv
from openarm_isaac import layout as L, tasks as T
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
OUT = ROOT / "openarm_isaac" / "out" / "tasks"; OUT.mkdir(parents=True, exist_ok=True)
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()
rng = np.random.default_rng(SEED)
results = []
for i in range(N):
    task = T.sample_relational_task(rng, n_distractors=2)
    env.load_task(task)
    frames = {}
    def hook(name, task=task, frames=frames):
        if RENDER:
            frames[name] = scene.render()
    t0 = time.perf_counter()
    info = env.run_expert(task, on_phase=hook)
    wall = time.perf_counter() - t0
    verdict = env.judge(task)
    if RENDER:
        for name, imgs in frames.items():
            Image.fromarray(imgs["overhead"]).save(OUT / f"t{i:03d}_{name}_overhead.png")
            Image.fromarray(imgs[f"wrist_{info['side']}"]).save(OUT / f"t{i:03d}_{name}_wrist.png")
    rec = {"i": i, "instruction": task.instruction(), "relation": task.relation, "side": info["side"], "goal": task.goal_xy.tolist(),
           "verdict": verdict, "azimuths": info.get("azimuths"), "place_mode": info.get("place_mode"), "held_tilt": info.get("held_tilt_deg"),
           "ik_ok": info.get("ik_ok"), "worst_lag_deg": info.get("worst_lag_deg"), "wall_s": wall}
    results.append(rec)
    v = verdict
    print(f"task {i} [{task.instruction()}] {info['side']} azi {info.get('azimuths')} mode {info.get('place_mode')} -> {v['reason']} "
          f"err {v['pos_err']*100:.1f} cm up {v['upright']:.2f} disturbed {v['disturbed']*100:.1f} cm {wall:.1f}s", flush=True)
succ = sum(r["verdict"]["success"] for r in results)
print(f"success {succ}/{N}; reasons {dict(zip(*np.unique([r['verdict']['reason'] for r in results], return_counts=True)))}; "
      f"mean wall {np.mean([r['wall_s'] for r in results]):.1f} s", flush=True)
(OUT / f"task_check_seed{SEED}.json").write_text(json.dumps(results, indent=1))
app.close()
