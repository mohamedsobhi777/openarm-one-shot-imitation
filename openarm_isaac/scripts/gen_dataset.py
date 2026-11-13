"""Render-only dataset generator for one-shot relational placement (demo/execution pairs).

Per pair: a demo task and its execution variant (same objects and relation, reference moved). For each half the
generator renders the scene before the action (`start`) and, for the demo, after it (`end`: the target teleported
to its goal, upright; no robot motion). Images are JPEG key frames (overhead 448 + both wrists 224); the overhead
instance-id mask of the start frame is saved as PNG for the object-token model variant. Labels are decision-level:
the target object (pointer over the objects present) and the goal xy in the robot base frame.

Usage: run_isaac.sh scripts/gen_dataset.py <out_dir> <n_pairs> [seed] [--distractors 1-4] [--cont]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(args[0]); N_PAIRS = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 0
DIST = sys.argv[sys.argv.index("--distractors") + 1] if "--distractors" in sys.argv else "1-4"
D_LO, D_HI = (int(DIST.split("-")[0]), int(DIST.split("-")[-1]))   # distractor count sampled per pair, inclusive
from openarm_isaac import layout as L, tasks as T
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv

OUT.mkdir(parents=True, exist_ok=True)
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera(instance_masks=True); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()


def task_record(task: T.RelationalTask) -> dict:
    return {"relation": task.relation, "instruction": task.instruction(), "target": task.target, "ref": task.ref,
            "side": task.side, "goal_xy": task.goal_xy.tolist(),
            "objects": {n: {"kind": p.kind, "colour": p.colour, "xy": p.xy.tolist(), "prim": env.prim_for(task, n)} for n, p in task.objects.items()}}


def save_frames(prefix: str, frames: dict, with_mask: bool) -> dict:
    rec = {}
    for cam in ("overhead", "wrist_left", "wrist_right"):
        f = f"{prefix}_{cam}.jpg"
        Image.fromarray(frames[cam]).save(OUT / f, quality=92)
        rec[cam] = f
    if with_mask:
        seg = frames["overhead_seg"]
        f = f"{prefix}_overhead_mask.png"
        Image.fromarray(seg.astype(np.uint16)).save(OUT / f)
        rec["overhead_mask"] = f
        rec["mask_labels"] = {str(k): str(v) for k, v in frames["overhead_seg_info"].get("idToLabels", {}).items()}
    return rec


def teleport_target_to_goal(task: T.RelationalTask):
    body = env.bodies[env.prim_for(task, task.target)]
    body.set_world_poses(np.array([[task.goal_xy[0], task.goal_xy[1], L.TABLE_Z + L.CYL_HEIGHT / 2 + 0.003]]),
                         np.array([[1.0, 0.0, 0.0, 0.0]]))
    body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))
    scene.step(10)


rng = np.random.default_rng(SEED)
index_path = OUT / "index.jsonl"
done = sum(1 for _ in open(index_path)) if index_path.exists() and "--cont" in sys.argv else 0
if done:
    for _ in range(done):   # advance the RNG deterministically
        t = T.sample_relational_task(rng, int(rng.integers(D_LO, D_HI + 1))); T.execution_variant(t, rng)
t_start = time.perf_counter()
with open(index_path, "a" if done else "w") as index:
    for k in range(done, N_PAIRS):
        demo = T.sample_relational_task(rng, int(rng.integers(D_LO, D_HI + 1)))
        execution = T.execution_variant(demo, rng)
        pair = {"pair": k, "seed": SEED, "demo": task_record(demo), "execution": task_record(execution)}
        # demo: start and end (target at goal)
        env.load_task(demo)
        pair["demo"]["frames"] = {"start": save_frames(f"p{k:05d}_demo_start", scene.render(), with_mask=True)}
        teleport_target_to_goal(demo)
        pair["demo"]["frames"]["end"] = save_frames(f"p{k:05d}_demo_end", scene.render(), with_mask=False)
        # execution: start only (the label is the decision; physics execution is for evaluation)
        env.load_task(execution)
        pair["execution"]["frames"] = {"start": save_frames(f"p{k:05d}_exec_start", scene.render(), with_mask=True)}
        index.write(json.dumps(pair) + "\n"); index.flush()
        if (k + 1) % 10 == 0 or k == N_PAIRS - 1:
            el = time.perf_counter() - t_start
            print(f"{k + 1 - done} pairs in {el:.0f}s ({el / (k + 1 - done):.2f} s/pair)", flush=True)
app.close()
