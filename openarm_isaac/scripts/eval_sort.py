"""Closed-loop evaluation of a trained sorting model in Isaac Sim with the review's demo controls.

Per episode a (demo, execution) pair is sampled; the demo key frames are rendered by teleporting objects into their
slots (no robot motion) and encoded; the execution runs step by step: render -> model -> stop, or pick (resolved to
the nearest object with privileged positions) and goal xy (pixel unprojected at the object's mid height) -> scripted
pick-and-place by the arm on the object's side. Success = sorting.judge on the final physics state.

Modes: informative (full demo), no_demo (demo = the query frame), final_only (demo = its last frame only),
wrong_demo (demo of an unrelated pair with a different rule; records whether the wrong rule was followed),
scripted (rule-inference script with privileged types: the decision-level ceiling),
switch (not in the default list: the same execution scene run twice, with the pair's own demonstration and with the
demonstration of another rule that shows every type in the scene and sorts it differently; each half is judged
under the rule it was shown, and a pair succeeds if both halves do),
physics_demo (not in the default list: the demonstration is executed by the scripted expert under physics and its
key frames are rendered with the arm back home after every step, instead of teleporting the objects into their
slots; the verdict of the demonstration itself is recorded. Run it together with informative: the two modes then
use the same demonstration and execution tasks, so the pairs differ only in how the demonstration was produced).

--jpeg q: every rendered frame goes through the JPEG round trip of the datasets before it is encoded. The datasets
store their frames as JPEG files of quality 92 (gen_sort_dataset.py) and the training tokens are computed from those
files; without the flag the rendered image is encoded as it is, which is how every run before 2026-11-17 was made.
The stop logit of every decision is recorded per execution (stop_logits).

Usage: run_isaac.sh scripts/eval_sort.py <checkpoint> <n_episodes> [seed] [--modes a,b] [--out file.json] [--abstain-no-step] [--stay-gain g] [--jpeg q]
"""
import io, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPT = Path(args[0]); N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 0
MODES = (sys.argv[sys.argv.index("--modes") + 1] if "--modes" in sys.argv else "informative,no_demo,final_only,wrong_demo,scripted").split(",")
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else CKPT.parent / f"eval_sort_seed{SEED}.json"
JPEG = int(sys.argv[sys.argv.index("--jpeg") + 1]) if "--jpeg" in sys.argv else 0
from openarm_isaac import layout as L, sorting as S
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import HEIGHTS, TaskEnv
from icl.camera import CAM, TABLE_Z
from icl.encode import FrozenEncoder
from icl.sort_data import MAX_DEMO_FRAMES, QUERY_ID
from icl.sort_model import SortICLModel, decode

scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene, n_copies=3, sizes=("short", "tall"), bins=True)   # up to 3 objects of one type per scene (5% of sampled scenes)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()

ck = torch.load(CKPT, map_location="cuda", weights_only=False)
cfg = ck["config"]; cams = cfg["cams"].split(",")
enc = FrozenEncoder(grids=ck["grids"])   # same pooling as the training cache
model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=enc.dim, d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                     demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                     joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                     local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False),
                     type_match=cfg.get("type_match", False), stay_gain=cfg.get("stay_gain", 1.0)).cuda()
model.load_state_dict(ck["model"]); model.eval()
model.abstain_no_step = "--abstain-no-step" in sys.argv   # a demonstration without a step makes the model stop (a rule, see sort_model)
if "--stay-gain" in sys.argv:   # gate of the stay pointer multiplied by this at evaluation (default: as trained)
    model.stay_gain = float(sys.argv[sys.argv.index("--stay-gain") + 1])
grid = ck["grids"]["overhead"]; ppx = CAM.res / grid


def jpeg(img, q):
    """The image after the round trip of the datasets: saved as JPEG with quality q and read again."""
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def encode_frame(imgs):
    if JPEG:
        imgs = {c: jpeg(np.asarray(imgs[c]), JPEG) for c in cams}
    return {c: enc(c, imgs[c][None])[0][0] for c in cams}          # (T, D) per cam


def predict(demo, query, demo_ids):
    """demo: list of encoded frames (<= MAX_DEMO_FRAMES), demo_ids: their frame-type ids; query: encoded frame."""
    Fn = MAX_DEMO_FRAMES + 1
    tokens, ids, valid = {}, np.full(Fn, QUERY_ID), np.zeros(Fn, bool)
    for c in cams:
        t = torch.zeros(Fn, demo[0][c].shape[0], demo[0][c].shape[1], device="cuda")
        for f, fr in enumerate(demo):
            t[f] = fr[c].float()
        t[-1] = query[c].float()
        tokens[c] = t[None]
    ids[: len(demo)] = demo_ids; valid[: len(demo)] = True; valid[-1] = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(tokens, torch.from_numpy(ids)[None].cuda(), torch.from_numpy(valid)[None].cuda())
    out = {k: v.float() for k, v in out.items()}
    d = decode(out, grid, ppx)
    return bool(out["stop_logit"][0] > 0), d["pick"][0].cpu().numpy(), d["goal"][0].cpu().numpy(), float(out["stop_logit"][0])


def demo_frames(task):
    """Encoded key frames after 0..K steps (objects teleported into their slots)."""
    env.load_task(task)
    frames = [encode_frame(scene.render())]
    for obj, goal in task.steps():
        env.teleport(task, obj, goal, place_dz=env.place_dz); scene.step(10)
        frames.append(encode_frame(scene.render()))
    return frames


def demo_frames_physics(task):
    """Encoded key frames of a demonstration that the scripted expert executes under physics (the arm is home in
    every frame, as in the rendered demonstrations), and the verdict of that demonstration under its own rule."""
    env.load_task(task)
    frames, moved = [encode_frame(scene.render())], []
    for obj, goal in task.steps():
        env.move_object(task, obj, goal)
        moved.append(obj)
        frames.append(encode_frame(scene.render()))
    return frames, env.judge_sort(task, status="done", moved_order=moved)


def run_execution(task, demo, demo_ids, scripted=False):
    env.load_task(task)
    moved, decisions, status, logits = [], [], "done", []
    for step in range(len(task.objects) + 1):
        if scripted:
            todo = [n for n in task.order if n not in moved]
            if not todo:
                break
            obj = todo[0]; goal_xy = task.goal_xy(obj); stop = False
        else:
            q = encode_frame(scene.render())
            stop, pick_px, goal_px, logit = predict(demo, q, demo_ids)
            logits.append(round(logit, 3))
            if stop:
                break
            if step == len(task.objects):
                status = "no_stop"; break
            pos, _ = env.object_state(task)
            pick_xy = CAM.unproject(pick_px, TABLE_Z + L.CYL_HEIGHT / 2)[:2]
            obj = min(task.objects, key=lambda n: np.linalg.norm(pos[n][:2] - pick_xy))
            h = HEIGHTS[task.objects[obj].kind]
            goal_xy = CAM.unproject(goal_px, TABLE_Z + env.place_dz + h / 2)[:2]
        if obj in moved:
            status = "repeat"; break
        info = env.move_object(task, obj, goal_xy)
        moved.append(obj)
        decisions.append({"obj": obj, "type": S.obj_type(task.objects[obj]), "should": task.outcome(obj), "goal": np.asarray(goal_xy).tolist(),
                          "goal_err_cm": float(100 * np.linalg.norm(np.asarray(goal_xy) - task.goal_xy(obj))) if task.outcome(obj) != "leave" else None,
                          "side": info["side"], "ik_ok": info.get("ik_ok"), "place_mode": info.get("place_mode")})
    verdict = env.judge_sort(task, status=status, moved_order=moved)
    correct_set = set(moved) == set(task.sortable)
    return {"verdict": verdict, "moved": moved, "decisions": decisions, "status": status, "correct_set": correct_set,
            "n_sortable": len(task.sortable), "n_objects": len(task.objects), "stop_logits": logits}


rng = np.random.default_rng(SEED)
results = {m: [] for m in MODES}
t0 = time.perf_counter()
PARTIAL = OUT_FILE.with_name(OUT_FILE.stem + ".partial.json")   # rewritten after every episode; removed at the end


def save(path, summary=None):
    """Write the results so far (atomic). If the disk refuses, fall back to /dev/shm and say so; never stop the run."""
    doc = json.dumps({"checkpoint": str(CKPT), "seed": SEED, "abstain_no_step": bool(model.abstain_no_step), "stay_gain": float(model.stay_gain), "jpeg": JPEG, "summary": summary, "episodes": results}, indent=1)
    try:
        tmp = path.with_name(path.name + ".tmp"); tmp.write_text(doc); tmp.replace(path)
        return path
    except OSError as e:
        alt = Path("/dev/shm") / f"{CKPT.parent.name}_{path.name}"
        try:
            alt.write_text(doc)
            print(f"could not write {path} ({e}); wrote {alt}", flush=True)
            return alt
        except OSError as e2:
            print(f"could not write {path} ({e}) nor {alt} ({e2})", flush=True)
            return None


for ep in range(N):
    demo, execution = S.sample_sorting_pair(rng)
    frames = ids = None
    for mode in MODES:
        if mode in ("informative", "final_only") and frames is None:
            frames = demo_frames(demo); ids = list(range(len(frames)))
        if mode == "informative":
            r = run_execution(execution, frames, ids)
        elif mode == "no_demo":
            env.load_task(execution); q = encode_frame(scene.render())
            r = run_execution(execution, [q], [0])
        elif mode == "final_only":
            r = run_execution(execution, [frames[-1]], [ids[-1]])
        elif mode == "wrong_demo":
            for _ in range(50):
                other, _ex = S.sample_sorting_pair(rng)
                if {t for t, o in other.rule.items() if o != "leave"} != {t for t, o in demo.rule.items() if o != "leave"}:
                    break
            of = demo_frames(other)
            r = run_execution(execution, of, list(range(len(of))))
            wrong_moves = {n for n, p in execution.objects.items() if other.rule.get(S.obj_type(p), "leave") != "leave"}
            r["followed_wrong_demo"] = set(r["moved"]) == wrong_moves and wrong_moves != set(execution.sortable)
            r["wrong_rule_differs_here"] = wrong_moves != set(execution.sortable)
        elif mode == "scripted":
            r = run_execution(execution, None, None, scripted=True)
        elif mode == "physics_demo":
            pf, dv = demo_frames_physics(demo)
            r = run_execution(execution, pf, list(range(len(pf))))
            r["demo_verdict"] = dv
        elif mode == "switch":
            for _ in range(5000):
                other, _ex = S.sample_sorting_pair(rng)
                execution_b = S.under_rule(execution, other, rng)
                if execution_b is not None:
                    break
            else:
                print(f"ep {ep} switch: no second rule found, skipped", flush=True); continue
            if frames is None:
                frames = demo_frames(demo); ids = list(range(len(frames)))
            ra = run_execution(execution, frames, ids)
            of = demo_frames(other)
            rb = run_execution(execution_b, of, list(range(len(of))))
            va, vb = ra["verdict"], rb["verdict"]
            shared = {(n, execution.outcome(n)) for n in execution.sortable} & {(n, execution_b.outcome(n)) for n in execution_b.sortable}
            r = {"a": ra, "b": rb, "instruction_b": other.instruction(), "family_b": other.family, "shared_decisions": len(shared),
                 "verdict": {"success": bool(va["success"] and vb["success"]), "reason": f"{va['reason']}/{vb['reason']}",
                             "sorted": va["sorted"] + vb["sorted"], "n_sortable": va["n_sortable"] + vb["n_sortable"]},
                 "moved": [ra["moved"], rb["moved"]], "correct_set": bool(ra["correct_set"] and rb["correct_set"]),
                 "n_sortable": ra["n_sortable"], "n_objects": ra["n_objects"]}
        results[mode].append({"ep": ep, "family": demo.family, "instruction": demo.instruction(), **r})
        v = r["verdict"]
        print(f"ep {ep} {mode}: {'OK' if v['success'] else 'FAIL'} {v['reason']} sorted {v['sorted']}/{v['n_sortable']} moved {r['moved']} "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    save(PARTIAL)


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


summary = {}
for mode, rs in results.items():
    k = sum(r["verdict"]["success"] for r in rs); p, lo, hi = wilson(k, len(rs))
    summary[mode] = {"n": len(rs), "success": k, "rate": p, "wilson95": [lo, hi],
                     "correct_object_set": float(np.mean([r["correct_set"] for r in rs])) if rs else None,
                     "reasons": {str(a): int(b) for a, b in zip(*np.unique([r["verdict"]["reason"] for r in rs], return_counts=True))} if rs else {}}
    if mode == "wrong_demo" and rs:
        summary[mode]["followed_wrong_demo"] = float(np.mean([r["followed_wrong_demo"] for r in rs]))
    if mode == "physics_demo" and rs:   # the executed demonstration can itself fail (a toppled cylinder)
        good = [r for r in rs if r["demo_verdict"]["success"]]
        summary[mode]["demo_success"] = len(good)
        summary[mode]["success_given_demo_success"] = float(np.mean([r["verdict"]["success"] for r in good])) if good else None
        summary[mode]["correct_set_given_demo_success"] = float(np.mean([r["correct_set"] for r in good])) if good else None
    if mode == "switch" and rs:
        for h in ("a", "b"):   # a: the pair's own demonstration, b: the demonstration of the other rule
            summary[mode][f"half_{h}_success"] = float(np.mean([r[h]["verdict"]["success"] for r in rs]))
            summary[mode][f"half_{h}_correct_set"] = float(np.mean([r[h]["correct_set"] for r in rs]))
            summary[mode][f"half_{h}_reasons"] = {str(a): int(b) for a, b in zip(*np.unique([r[h]["verdict"]["reason"] for r in rs], return_counts=True))}
print("SUMMARY", json.dumps(summary), flush=True)
if save(OUT_FILE, summary) == OUT_FILE:
    PARTIAL.unlink(missing_ok=True)
app.close()
