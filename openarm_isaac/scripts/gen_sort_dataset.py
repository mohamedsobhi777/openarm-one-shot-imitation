"""Render-only dataset generator for one-shot selective sorting (demo/execution pairs).

Per pair (sorting.sample_sorting_pair): the demo scene is rendered after 0, 1, ..., K steps (each step teleports the
next sortable object into its bin slot, upright; no robot motion) and the execution scene after 0, ..., J steps.
Every frame has the overhead 448 px JPEG, both wrist 224 px JPEGs and the overhead instance mask. Labels are
decision-level: at execution frame j < J the next object to move (order[j]) and its slot; at frame J: stop.

Usage: run_isaac.sh scripts/gen_sort_dataset.py <out_dir> <n_pairs> [seed] [--cont] [--held-out]
--held-out keeps only pairs whose rule has an assignment that training never shows (HELD_OUT below): sampled pairs
without one are dropped before anything is rendered, so the kept pairs are distributed as the held-out pairs of
an ordinary split.
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(args[0]); N_PAIRS = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 0
from openarm_isaac import layout as L, sorting as S
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv

OUT.mkdir(parents=True, exist_ok=True)
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene, n_copies=3, sizes=("short", "tall"), bins=True)   # up to 3 objects of one type per scene (5% of sampled scenes)
scene.add_overhead_camera(instance_masks=True); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()


def task_record(task: S.SortingTask) -> dict:
    return {"instruction": task.instruction(), "order": list(task.order),
            "objects": {n: {"kind": p.kind, "colour": p.colour, "xy": p.xy.tolist(), "prim": env.prim_for(task, n),
                            "outcome": task.outcome(n), "side": task.side_of(n)} for n, p in task.objects.items()},
            "goals": {n: task.goal_xy(n).tolist() for n in task.sortable}}


def save_frames(prefix: str, frames: dict) -> dict:
    rec = {}
    for cam in ("overhead", "wrist_left", "wrist_right"):
        f = f"{prefix}_{cam}.jpg"
        Image.fromarray(frames[cam]).save(OUT / f, quality=92)
        rec[cam] = f
    seg = frames["overhead_seg"]
    f = f"{prefix}_overhead_mask.png"
    Image.fromarray(seg.astype(np.uint16)).save(OUT / f)
    rec["overhead_mask"] = f
    rec["mask_labels"] = {str(k): str(v) for k, v in frames["overhead_seg_info"].get("idToLabels", {}).items()}
    return rec


def render_steps(task: S.SortingTask, prefix: str) -> list[dict]:
    env.load_task(task)
    frames = [save_frames(f"{prefix}_k0", scene.render())]
    for i, (obj, goal) in enumerate(task.steps()):
        env.teleport(task, obj, goal, place_dz=env.place_dz)
        scene.step(10)
        frames.append(save_frames(f"{prefix}_k{i + 1}", scene.render()))
    return frames


rng = np.random.default_rng(SEED)
HELD_ONLY = "--held-out" in sys.argv
HELD_OUT = {("red", "short", "A"), ("blue", "tall", "B"), ("green", "tall", "A"), ("yellow", "short", "B")}   # = icl.sort_data.HELD_OUT_SORT


def sample_pair():
    while True:
        demo, execution = S.sample_sorting_pair(rng)
        if not HELD_ONLY or any((c, s, o) in HELD_OUT for (c, s), o in demo.rule.items()):
            return demo, execution


index_path = OUT / "index.jsonl"
done = sum(1 for _ in open(index_path)) if index_path.exists() and "--cont" in sys.argv else 0
if done:
    for _ in range(done):   # advance the RNG deterministically
        sample_pair()
t_start = time.perf_counter()
n_frames = 0
with open(index_path, "a" if done else "w") as index:
    for k in range(done, N_PAIRS):
        demo, execution = sample_pair()
        pair = {"pair": k, "seed": SEED, "family": demo.family, "consistent_families": demo.consistent_families,
                "rule": [[c, s, o] for (c, s), o in sorted(demo.rule.items())],
                "demo": task_record(demo), "execution": task_record(execution)}
        pair["demo"]["frames"] = render_steps(demo, f"p{k:05d}_demo")
        pair["execution"]["frames"] = render_steps(execution, f"p{k:05d}_exec")
        n_frames += len(pair["demo"]["frames"]) + len(pair["execution"]["frames"])
        index.write(json.dumps(pair) + "\n"); index.flush()
        if (k + 1) % 10 == 0 or k == N_PAIRS - 1:
            el = time.perf_counter() - t_start
            print(f"{k + 1 - done} pairs in {el:.0f}s ({el / (k + 1 - done):.2f} s/pair, {n_frames} frames)", flush=True)
app.close()
