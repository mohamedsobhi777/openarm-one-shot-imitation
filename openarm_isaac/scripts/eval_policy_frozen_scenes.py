"""Evaluate a trained in-context policy inside Isaac Sim with the scripted executor.

Per episode: sample a demo task and an execution variant, render the demo (start, end-by-teleport) and the
execution start frame, run the frozen encoder + model, map the predicted pick/goal pixels to the table, pick the
cylinder nearest the predicted pick point (privileged state resolves the pointer to an object), run the expert
to the predicted goal and judge against the execution task's true goal.

Controls (--modes): informative (normal demo), no_demo (demo frames replaced by the execution frame), final_only
(demo start replaced by demo end), wrong_demo (demo of an unrelated task: different relation and target colour,
records which goal the policy went for), switch (paired: the same execution scene run with two demos of
different relations; the scene passes only if both goals are achieved), switch_obj (paired: one demo scene shown with
two different cylinders moved to the same goal, then the same execution scene run with each demo; passes only if
the policy moves the demonstrated cylinder both times, the closed-loop version of the offline pick swap test),
scripted (ceiling: the expert executes the true decision, the true target to the true goal, on the same task
distribution; separates decision errors from execution errors),
physics_demo (not in the default list: the demonstration is executed by the scripted expert under physics, arm
motion, grasp and release included, and its end frame is rendered after the arm has returned home; the same task
as the informative mode with a demonstration produced by another process, i.e. a meaning-preserving change. The
verdict of the demonstration itself is recorded, and the summary also gives the success among episodes whose
demonstration succeeded).

Usage: run_isaac.sh scripts/eval_policy.py <checkpoint> <n_episodes> [seed] [--modes informative,no_demo,...] [--out file.json] [--flow-noise zero|random --flow-steps 10]
"""
import json, sys, time, hashlib, os
from pathlib import Path
from dataclasses import asdict
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", os.environ.get("ROBO5240_KIT_PORTABLE_ROOT", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable"))]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPT = Path(args[0]); N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 100
MODES = (sys.argv[sys.argv.index("--modes") + 1] if "--modes" in sys.argv else "informative,no_demo,final_only,wrong_demo,switch,switch_obj").split(",")
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else CKPT.parent / f"eval_seed{SEED}.json"
from openarm_isaac import layout as L, tasks as T
# Frozen-scene replay adapter. Base evaluator SHA256: 051b3605adf5c9dca5e63981f58bf167e9204c99d010f8f23e0b7bf9b50cbd87
# Only scene input and provenance differ; model, rendering, executor and judge are unchanged.
if MODES != ["informative"]:
    raise ValueError("Frozen replay entry supports only informative mode")
FROZEN_PATH = Path(sys.argv[sys.argv.index("--scene-manifest") + 1])
FROZEN_SHA = hashlib.sha256(FROZEN_PATH.read_bytes()).hexdigest()
if FROZEN_SHA != "10d56b45665a040b754e5231151b5475d907831c5aa39f4c0cb919f70734af5c":
    raise ValueError("Seed0 scene manifest checksum mismatch")
FROZEN_SCENES = json.loads(FROZEN_PATH.read_text())
if N != 50 or SEED != 100 or FROZEN_SCENES["n"] != N or FROZEN_SCENES["scene_seed"] != SEED:
    raise ValueError("Require exactly50 frozen Seed0 scenes, scene seed100")

def task_from_frozen(data):
    return T.RelationalTask(relation=data["relation"], target=data["target"], ref=data["ref"],
                            objects={name:T.Placement(kind=o["kind"], colour=o["colour"], xy=np.asarray(o["xy"], dtype=float))
                                     for name,o in data["objects"].items()},
                            goal_xy=np.asarray(data["goal_xy"], dtype=float), distractors=list(data["distractors"]))

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
from icl.camera import CAM, CYL_HEIGHT, TABLE_Z
from icl.encode import FrozenEncoder
from icl.cache_rgb import cell_rgb
from icl.model import build_model, decode

scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()

ck = torch.load(CKPT, map_location="cuda", weights_only=False)
cfg = dict(ck["config"])
# Evaluation-only overrides preserve the original checkpoint and make the Node7 Flow protocol reproducible.
for flag, key, convert in (("--flow-noise", "flow_noise", str), ("--flow-steps", "flow_steps", int)):
    if flag in sys.argv:
        if cfg.get("action_head", "pointer") != "flow":
            raise ValueError(f"{flag} is only valid for a Flow checkpoint")
        cfg[key] = convert(sys.argv[sys.argv.index(flag) + 1])
cams = cfg["cams"].split(",")
enc = FrozenEncoder(grids=ck["grids"])   # same pooling as the training cache
model = build_model(cfg, {c: ck["grids"][c] for c in cams}, in_dim=enc.dim).cuda()
model.load_state_dict(ck["model"]); model.eval()
grid = ck["grids"]["overhead"]; ppx = CAM.res / grid


RGB = cfg.get("rgb", False)   # the model also reads the mean colour of every token cell (icl.cache_rgb)


def encode_frame(imgs):
    """(1, T, D[+3]) tokens per camera, built exactly like the training cache."""
    out = {}
    for c in cams:
        t = enc(c, imgs[c][None])[0].float()
        if RGB:
            t = torch.cat([t, torch.from_numpy(cell_rgb(imgs[c], ck["grids"][c]))[None].to(t)], dim=-1)
        out[c] = t
    return out


def predict(frames):
    """frames: list of 3 encoded frames [demo_start, demo_end, query] -> (pick_xy, goal_xy) on the table."""
    tokens = {c: torch.stack([f[c][0] for f in frames], 0)[None].float() for c in cams}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(tokens)
    d = decode({k: v.float() for k, v in out.items()}, grid, ppx)
    pick = CAM.unproject(d["pick"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
    goal = CAM.unproject(d["goal"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
    return pick, goal


def teleport(task, obj, xy, h):
    body = env.bodies[env.prim_for(task, obj)]
    body.set_world_poses(np.array([[xy[0], xy[1], TABLE_Z + h / 2 + 0.003]]), np.array([[1.0, 0, 0, 0]]))
    body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))


def demo_frames(task):
    env.load_task(task)
    start = encode_frame(scene.render())
    teleport(task, task.target, task.goal_xy, CYL_HEIGHT); scene.step(10)
    end = encode_frame(scene.render())
    return start, end


def demo_frames_physics(task):
    """Demonstration executed under physics by the scripted expert: (start frame, end frame after the arm is home
    again, verdict of the demonstration under the task's own judge)."""
    env.load_task(task)
    start = encode_frame(scene.render())
    env.ctrl[task.side].pick_and_place(task.objects[task.target].xy, task.goal_xy, object_pose=lambda: env.object_pose(task, task.target))
    env.ctrl[task.side].go_home()
    pos, up = env.object_state(task)
    verdict = T.judge(task, pos, up, {n: o.xy for n, o in task.objects.items()})
    end = encode_frame(scene.render())
    return start, end, verdict


def run_execution(exec_task, frames, judge_task, scripted=False):
    """Load exec_task, predict from frames (demo_start, demo_end, query encoded after loading), execute, judge.
    scripted=True replaces the prediction by the true target position and goal (the execution ceiling)."""
    env.load_task(exec_task)
    if scripted:
        pick_xy, goal_xy = exec_task.objects[exec_task.target].xy.copy(), exec_task.goal_xy.copy()
    else:
        query = encode_frame(scene.render())
        pick_xy, goal_xy = predict([frames[0], frames[1], query])
    cyls = {n: o.xy for n, o in exec_task.objects.items() if o.kind == "cylinder"}
    picked = min(cyls, key=lambda n: np.linalg.norm(cyls[n] - pick_xy))
    info = env.ctrl[exec_task.side if True else None].pick_and_place(cyls[picked], goal_xy, object_pose=lambda: env.object_pose(exec_task, picked))
    env.ctrl[exec_task.side].go_home()
    # judge against judge_task (its target / goal); the "disturbed" check must ignore the picked object only when it is the target
    pos, up = env.object_state(exec_task)
    start_xy = {n: o.xy for n, o in exec_task.objects.items()}
    verdict = T.judge(judge_task, pos, up, start_xy)
    return {"picked": picked, "pick_correct": picked == judge_task.target, "pred_goal": goal_xy.tolist(),
            "goal_err_cm": float(100 * np.linalg.norm(goal_xy - judge_task.goal_xy)), "verdict": verdict, "expert": {k: info.get(k) for k in ("azimuths", "place_mode", "ik_ok")}}


def with_relation(task, relation, rng, max_tries=200):
    """Copy of task with another relation (same reference position): goal = ref + relation offset. As in the task
    generator, the goal must lie in the box of the arm that holds the target (task.side), so one arm does the whole
    task; before 2026-11-14 any box was accepted and a goal across the centre line made the placement abort."""
    d = np.array(T.RELATIONS[relation])
    for _ in range(max_tries):
        goal = task.objects[task.ref].xy + d * rng.uniform(*T.OFFSET_RANGE)
        if T.in_box(goal, task.side) and np.linalg.norm(goal - task.objects[task.target].xy) >= T.MIN_MOVE \
                and all(np.linalg.norm(goal - o.xy) >= T.MIN_SEP for n, o in task.objects.items() if n not in (task.target, task.ref)):
            return T.RelationalTask(relation, task.target, task.ref, task.objects, goal, list(task.distractors))
    return None


def sample_switch(rng):
    """(demo, execution, demo_b, exec_b): a demo/execution pair for which a second relation is feasible in both scenes."""
    while True:
        demo = T.sample_relational_task(rng, int(rng.integers(1, 5)))
        execution = T.execution_variant(demo, rng)
        for other_rel in rng.permutation([x for x in T.RELATIONS if x != demo.relation]):
            demo_b = with_relation(demo, str(other_rel), rng); exec_b = with_relation(execution, str(other_rel), rng)
            if demo_b is not None and exec_b is not None:
                return demo, execution, demo_b, exec_b


def sample_switch_obj(rng, max_tries=1000):
    """(demo, execution, demo_b, exec_b) with the same scenes, relation and goals but another target cylinder: one
    that sits in the goal arm's box in both scenes, at least MIN_MOVE from the goal, with the original target at
    least MIN_SEP from the goal (it stays on the table as a distractor)."""
    def ok(task, n):
        side = task.side; xy = task.objects[n].xy; old = task.objects[task.target].xy
        return T.in_box(xy, side) and np.linalg.norm(xy - task.goal_xy) >= T.MIN_MOVE and np.linalg.norm(old - task.goal_xy) >= T.MIN_SEP
    for _ in range(max_tries):
        demo = T.sample_relational_task(rng, int(rng.integers(1, 5)))
        execution = T.execution_variant(demo, rng)
        cands = [n for n in demo.distractors if ok(demo, n) and ok(execution, n)]
        if not cands:
            continue
        n = str(cands[int(rng.integers(len(cands)))])
        rest = lambda task: [x for x in task.objects if x not in (n, task.ref)]
        demo_b = T.RelationalTask(demo.relation, n, demo.ref, demo.objects, demo.goal_xy, rest(demo))
        exec_b = T.RelationalTask(execution.relation, n, execution.ref, execution.objects, execution.goal_xy, rest(execution))
        return demo, execution, demo_b, exec_b
    raise RuntimeError("no object-switch pair found")


def serialize_scene_pair(demo, execution):
    """Record complete task geometry so paired evaluations can verify identical scenes."""
    data = {"demo": asdict(demo), "execution": asdict(execution)}
    text = json.dumps(data, default=lambda value: value.tolist(), sort_keys=True, separators=(",", ":"))
    return json.loads(text), hashlib.sha256(text.encode()).hexdigest()


rng = np.random.default_rng(SEED)
results = {m: [] for m in MODES}
t0 = time.perf_counter()
ep = 0
while ep < N:
    episode_wall_start = time.perf_counter()
    frozen = FROZEN_SCENES["scenes"][ep]
    assert frozen["episode"] == ep
    demo = task_from_frozen(frozen["scene"]["demo"])
    execution = task_from_frozen(frozen["scene"]["execution"])
    scene_data, scene_sha = serialize_scene_pair(demo, execution)
    assert scene_sha == frozen["scene_sha256"], "Frozen scene replay geometry changed"
    ds = de = None
    for mode in MODES:
        if mode not in ("switch", "switch_obj", "scripted", "physics_demo") and ds is None:
            ds, de = demo_frames(demo)
        if mode == "informative":
            r = run_execution(execution, (ds, de), execution)
        elif mode == "scripted":
            r = run_execution(execution, None, execution, scripted=True)
        elif mode == "physics_demo":
            ps, pe, dv = demo_frames_physics(demo)
            r = run_execution(execution, (ps, pe), execution)
            r["demo_verdict"] = dv
        elif mode == "no_demo":
            env.load_task(execution); q = encode_frame(scene.render())
            r = run_execution(execution, (q, q), execution)
        elif mode == "final_only":
            r = run_execution(execution, (de, de), execution)
        elif mode == "wrong_demo":
            other_rel = str(rng.choice([x for x in T.RELATIONS if x != demo.relation]))
            other = T.sample_relational_task(rng, int(rng.integers(1, 5)), relation=other_rel,
                                             colours=[c for c in L.OBJECT_COLOURS if c != demo.objects[demo.target].colour])
            os_, oe = demo_frames(other)
            r = run_execution(execution, (os_, oe), execution)
            # which goal did it go for? distance of the final target position to the true goal vs the "wrong" relation's goal
            alt = with_relation(execution, other_rel, rng)
            r["alt_goal_err_cm"] = None if alt is None else float(100 * np.linalg.norm(np.array(r["pred_goal"]) - alt.goal_xy))
            r["wrong_relation"] = other_rel
        elif mode == "switch":
            sd, se, demo_b, exec_b = sample_switch(rng)       # own scenes: only ~19% of random pairs allow a second relation
            sds, sde = demo_frames(sd)
            ra = run_execution(se, (sds, sde), se)
            bs, be = demo_frames(demo_b)
            rb = run_execution(exec_b, (bs, be), exec_b)
            r = {"a": ra, "b": rb, "relations": (sd.relation, demo_b.relation), "both": ra["verdict"]["success"] and rb["verdict"]["success"],
                 "verdict": {"success": ra["verdict"]["success"] and rb["verdict"]["success"], "reason": "paired"}}
        elif mode == "switch_obj":
            sd, se, demo_b, exec_b = sample_switch_obj(rng)
            sds, sde = demo_frames(sd)
            ra = run_execution(se, (sds, sde), se)
            bs, be = demo_frames(demo_b)
            rb = run_execution(exec_b, (bs, be), exec_b)
            r = {"a": ra, "b": rb, "targets": (sd.objects[sd.target].colour, demo_b.objects[demo_b.target].colour),
                 "both_picks": ra["pick_correct"] and rb["pick_correct"],
                 "verdict": {"success": ra["verdict"]["success"] and rb["verdict"]["success"], "reason": "paired"}}
        results[mode].append({"ep": ep, "demo": demo.instruction(),
                              "scene": scene_data if mode in ("informative", "scripted") else None,
                              "scene_sha256": scene_sha if mode in ("informative", "scripted") else None,
                              "elapsed_since_episode_start_s": time.perf_counter() - episode_wall_start, **r})
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        with OUT_FILE.with_suffix(".episodes.jsonl").open("a") as progress_file:
            progress_file.write(json.dumps({"mode": mode, **results[mode][-1]}) + "\n")
            progress_file.flush()
        print(f"ep {ep} {mode}: {'OK' if r['verdict']['success'] else 'FAIL'} {r['verdict'].get('reason')} "
              f"{'pick ' + str(r.get('pick_correct')) + ' goal_err %.1f cm' % r['goal_err_cm'] if 'goal_err_cm' in r else ''} {time.perf_counter() - t0:.0f}s", flush=True)
    ep += 1


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


summary = {}
for mode, rs in results.items():
    k = sum(r["verdict"]["success"] for r in rs); p, lo, hi = wilson(k, len(rs))
    summary[mode] = {"n": len(rs), "success": k, "rate": p, "wilson95": [lo, hi]}
    if mode in ("switch", "switch_obj") and rs:
        summary[mode]["half_success"] = float(np.mean([h["verdict"]["success"] for r in rs for h in (r["a"], r["b"])]))
        summary[mode]["half_pick_acc"] = float(np.mean([h["pick_correct"] for r in rs for h in (r["a"], r["b"])]))
    if mode not in ("switch", "switch_obj"):
        summary[mode]["pick_acc"] = float(np.mean([r["pick_correct"] for r in rs])) if rs else None
        summary[mode]["goal_err_cm_median"] = float(np.median([r["goal_err_cm"] for r in rs])) if rs else None
    if mode == "physics_demo" and rs:
        good = [r for r in rs if r["demo_verdict"]["success"]]
        summary[mode]["demo_success"] = len(good)
        summary[mode]["success_given_demo_success"] = float(np.mean([r["verdict"]["success"] for r in good])) if good else None
        summary[mode]["pick_acc_given_demo_success"] = float(np.mean([r["pick_correct"] for r in good])) if good else None
    if mode == "wrong_demo" and rs:
        summary[mode]["followed_wrong_demo"] = float(np.mean([r["alt_goal_err_cm"] is not None and r["alt_goal_err_cm"] < 2.0 for r in rs]))
print("SUMMARY", json.dumps(summary), flush=True)
with CKPT.open("rb") as checkpoint_file:
    checkpoint_sha256 = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
protocol = {"scene_manifest_sha256": FROZEN_SHA, "scene_input": str(FROZEN_PATH), "action_head": cfg.get("action_head", "pointer"), "training_seed": cfg.get("seed"),
            "scene_seed": SEED, "flow_steps": getattr(model, "flow_steps", None),
            "flow_noise": getattr(model, "flow_noise", None), "modes": MODES,
            "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "controller": "scripted expert with privileged pick-to-object resolution"}
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
OUT_FILE.write_text(json.dumps({"checkpoint": str(CKPT), "checkpoint_sha256": checkpoint_sha256,
                               "protocol": protocol, "seed": SEED, "summary": summary, "episodes": results}, indent=1))
app.close()
