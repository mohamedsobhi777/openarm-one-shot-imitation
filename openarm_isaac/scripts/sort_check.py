"""Run N sampled sorting episodes (demo or execution scenes) with the scripted expert under physics and judge them."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 4
SEED = int(args[1]) if len(args) > 1 else 0
RENDER = "--render" in sys.argv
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
scene.render(rt_subframes=4)
scene.start_physics(); env.start()
rng = np.random.default_rng(SEED)
results = []
for i in range(N):
    demo, execution = S.sample_sorting_pair(rng)
    task = execution if i % 2 else demo
    env.load_task(task)
    if RENDER:
        Image.fromarray(scene.render()["overhead"]).save(OUT / f"s{i:03d}_start.png")
    t0 = time.perf_counter()
    infos = env.run_sort_expert(task)
    wall = time.perf_counter() - t0
    verdict = env.judge_sort(task)
    if RENDER:
        imgs = scene.render()
        Image.fromarray(imgs["overhead"]).save(OUT / f"s{i:03d}_end.png")
    steps = [{"obj": inf["obj"], "type": S.obj_type(task.objects[inf["obj"]]), "side": inf["side"], "bin": task.outcome(inf["obj"]),
              "azimuths": inf.get("azimuths"), "place_mode": inf.get("place_mode"), "held_tilt": inf.get("held_tilt_deg"),
              "ik_ok": inf.get("ik_ok"), "worst_lag_deg": inf.get("worst_lag_deg"), "finger": inf.get("finger_after_close")} for inf in infos]
    rec = {"i": i, "family": task.family, "instruction": task.instruction(), "n_objects": len(task.objects), "n_sortable": len(task.sortable),
           "verdict": verdict, "steps": steps, "wall_s": wall}
    results.append(rec)
    print(f"ep {i} [{task.family}] {len(task.sortable)}/{len(task.objects)} to sort: " + " | ".join(
          f"{s['type'][1]} {s['type'][0]}->{s['bin']} {s['side'][0]} {s['place_mode']} tilt {s['held_tilt'] or 0:.0f}" for s in steps)
          + f" -> {verdict['reason']} ({verdict['sorted']}/{verdict['n_sortable']}) {wall:.0f}s", flush=True)
succ = sum(r["verdict"]["success"] for r in results)
print(f"success {succ}/{N}; reasons {dict(zip(*np.unique([r['verdict']['reason'] for r in results], return_counts=True)))}; "
      f"steps {sum(len(r['steps']) for r in results)}; mean wall {np.mean([r['wall_s'] for r in results]):.1f} s", flush=True)
(OUT / f"sort_check_seed{SEED}.json").write_text(json.dumps(results, indent=1))
app.close()
