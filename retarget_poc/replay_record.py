"""Route R1 of the retargeting proof of concept: run the frozen relational policy on a demonstration given as a
scene record (e.g. transcribed from an external video) instead of a sampled one.

A record is JSON with a "demo" task and either an "execution" task or an "execution_seed" (then the execution scene
is sampled from the demo with tasks.execution_variant, exactly like the dataset generator). A task is
  {"relation": "left|right|front|behind", "target": "cyl0", "ref": "cup",
   "goal_xy": [x, y],                         # end position of the target, robot base frame (m)
   "objects": {"cup": {"kind": "cup", "colour": "white", "xy": [x, y]},
               "cyl0": {"kind": "cylinder", "colour": "red", "xy": [x, y]}, ...}}
This is the same layout as pair["demo"] in a dataset index.jsonl, so `--from-index <index.jsonl> <k>` replays a
generated pair as a sanity check.

Per mode it renders the demo start/end frames (informative: end by teleport; physics_demo: the scripted expert
executes the demo), predicts pick/goal on the execution start frame, executes with the scripted expert and judges.
It also checks the record against the workspace limits of the training distribution (gap E of GAP_LIST.md) and
saves the rendered overhead frames next to the output file.

--video N saves an overhead frame every N app updates while the expert moves (demo in physics_demo, every execution) to
<out>/video_<mode>_{demo,exec}/f*.jpg (make_videos.py turns them into mp4).

Usage (from the repo root; several record files are run in one simulator session):
  openarm_isaac/run_isaac.sh retarget_poc/replay_record.py <ckpt> <record.json> [--modes informative,physics_demo,no_demo] [--out f.json]
  openarm_isaac/run_isaac.sh retarget_poc/replay_record.py <ckpt> --from-index openarm_isaac/data/rel_test/index.jsonl 0
"""
import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
flags = {"--modes", "--out", "--from-index", "--video"}
args, i = [], 1
while i < len(sys.argv):
    a = sys.argv[i]
    if a in flags:
        i += 2 if a != "--from-index" else 1
        continue
    if not a.startswith("--"):
        args.append(a)
    i += 1
CKPT = Path(args[0])
VIDEO_EVERY = int(sys.argv[sys.argv.index("--video") + 1]) if "--video" in sys.argv else 0   # overhead frame every N app updates
MODES = (sys.argv[sys.argv.index("--modes") + 1] if "--modes" in sys.argv else "informative,physics_demo,no_demo").split(",")
if "--from-index" in sys.argv:
    j = sys.argv.index("--from-index")
    index, k = Path(sys.argv[j + 1]), int(sys.argv[j + 2])
    with open(index) as f:
        pair = json.loads(f.readlines()[k])
    RECORD = {"name": f"{index.parent.name}_p{k}", "source": str(index), "demo": pair["demo"], "execution": pair["execution"]}
else:
    RECORD = json.loads(Path(args[1]).read_text())
EXTRA = [json.loads(Path(a).read_text()) for a in args[2:]] if "--from-index" not in sys.argv else []   # more records, same app
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else \
    ROOT / "retarget_poc" / "out" / f"{RECORD.get('name', 'record')}.json"
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]   # after parsing

from openarm_isaac import layout as L, tasks as T  # noqa: E402


def to_task(d: dict) -> T.RelationalTask:
    objs = {n: T.Placement(o["kind"], o["colour"], np.asarray(o["xy"], float)) for n, o in d["objects"].items()}
    distractors = [n for n in objs if n not in (d["target"], d["ref"])]
    return T.RelationalTask(d["relation"], d["target"], d["ref"], objs, np.asarray(d["goal_xy"], float), distractors)


def check_layout(task: T.RelationalTask) -> list[str]:
    """Violations of the generator's constraints (out-of-distribution layouts are allowed but reported)."""
    issues = []
    ref, goal = task.objects[task.ref].xy, task.goal_xy
    off = goal - ref; dist = float(np.linalg.norm(off))
    want = np.array(T.RELATIONS[task.relation])
    if not T.OFFSET_RANGE[0] - 1e-6 <= dist <= T.OFFSET_RANGE[1] + 1e-6:
        issues.append(f"goal offset {100 * dist:.1f} cm outside {100 * T.OFFSET_RANGE[0]:.0f}-{100 * T.OFFSET_RANGE[1]:.0f} cm")
    if dist > 0 and float(np.dot(off / dist, want)) < 0.99:
        issues.append(f"goal direction {np.degrees(np.arccos(np.clip(np.dot(off / dist, want), -1, 1))):.0f} deg off the '{task.relation}' axis")
    if not T.in_box(goal, task.side):
        issues.append("goal outside the pick/place box of its arm")
    tgt = task.objects[task.target].xy
    if not T.in_box(tgt, task.side):
        issues.append("target does not start in the goal arm's box")
    if np.linalg.norm(tgt - goal) < T.MIN_MOVE:
        issues.append(f"target starts {100 * np.linalg.norm(tgt - goal):.1f} cm from its goal (< {100 * T.MIN_MOVE:.0f})")
    for n in task.distractors:
        if not T.in_any_box(task.objects[n].xy):
            issues.append(f"distractor {n} outside both boxes")
    names = list(task.objects)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            d = np.linalg.norm(task.objects[names[a]].xy - task.objects[names[b]].xy)
            if d < T.MIN_SEP:
                issues.append(f"{names[a]}-{names[b]} only {100 * d:.1f} cm apart (< {100 * T.MIN_SEP:.0f})")
    for n in task.distractors:
        if np.linalg.norm(task.objects[n].xy - goal) < T.MIN_SEP:
            issues.append(f"distractor {n} within {100 * T.MIN_SEP:.0f} cm of the goal")
    if not 1 <= len(task.distractors) <= 4:
        issues.append(f"{len(task.distractors)} distractors (training: 1-4)")
    return issues


def prepare(record):
    demo = to_task(record["demo"])
    if "execution" in record:
        execution = to_task(record["execution"])
    else:
        execution = T.execution_variant(demo, np.random.default_rng(int(record.get("execution_seed", 0))))
    checks = {"demo": check_layout(demo), "execution": check_layout(execution)}
    for k, v in checks.items():
        print(f"[layout] {record.get('name')} {k}: {'ok' if not v else '; '.join(v)}", flush=True)
    return demo, execution, checks


JOBS = [(RECORD, OUT_FILE)] + [(r, OUT_FILE.parent / f"{r.get('name', 'record')}.json") for r in EXTRA]
PREPARED = [prepare(r) for r, _ in JOBS]

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": True})
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from openarm_isaac.isaac_scene import TableScene  # noqa: E402
from openarm_isaac.task_env import TaskEnv  # noqa: E402
from icl.camera import CAM, CYL_HEIGHT, TABLE_Z  # noqa: E402
from icl.encode import FrozenEncoder  # noqa: E402
from icl.cache_rgb import cell_rgb  # noqa: E402
from icl.model import build_model, decode  # noqa: E402

scene = TableScene(app); scene.build_world(); scene.load_robot()
REC = {"dir": None, "n": 0, "k": 0}
if VIDEO_EVERY:   # record overhead frames while the scripted expert moves (render uses delta_time 0, physics is not advanced)
    _step = scene.step

    def _step_rec(n: int = 1):
        for _ in range(n):
            _step(1); REC["k"] += 1
            if REC["dir"] is not None and REC["k"] % VIDEO_EVERY == 0:
                Image.fromarray(scene.render()["overhead"]).save(REC["dir"] / f"f{REC['n']:04d}.jpg", quality=90); REC["n"] += 1
    scene.step = _step_rec


def rec_start(tag, first=None):
    if VIDEO_EVERY:
        REC["dir"] = FRAME_DIR / f"video_{tag}"; REC["dir"].mkdir(parents=True, exist_ok=True); REC["n"] = 0
        for f in REC["dir"].glob("f*.jpg"):
            f.unlink()
        if first is not None:
            Image.fromarray(first).save(REC["dir"] / "f0000.jpg", quality=90); REC["n"] = 1


def rec_stop(last=None):
    if VIDEO_EVERY and REC["dir"] is not None:
        if last is not None:
            Image.fromarray(last).save(REC["dir"] / f"f{REC['n']:04d}.jpg", quality=90)
        REC["dir"] = None
env = TaskEnv(scene)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()

ck = torch.load(CKPT, map_location="cuda", weights_only=False)
cfg = ck["config"]; cams = cfg["cams"].split(",")
enc = FrozenEncoder(grids=ck["grids"])
model = build_model(cfg, {c: ck["grids"][c] for c in cams}, in_dim=enc.dim).cuda()
model.load_state_dict(ck["model"]); model.eval()
grid = ck["grids"]["overhead"]; ppx = CAM.res / grid
RGB = cfg.get("rgb", False)
FRAME_DIR = OUT_FILE.with_suffix("")


def encode_frame(imgs, save_as=None):
    if save_as:
        Image.fromarray(imgs["overhead"]).save(FRAME_DIR / f"{save_as}_overhead.jpg", quality=92)
    out = {}
    for c in cams:
        t = enc(c, imgs[c][None])[0].float()
        if RGB:
            t = torch.cat([t, torch.from_numpy(cell_rgb(imgs[c], ck["grids"][c]))[None].to(t)], dim=-1)
        out[c] = t
    return out


def predict(frames):
    tokens = {c: torch.stack([f[c][0] for f in frames], 0)[None].float() for c in cams}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(tokens)
    d = decode({k: v.float() for k, v in out.items()}, grid, ppx)
    pick = CAM.unproject(d["pick"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
    goal = CAM.unproject(d["goal"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
    return pick, goal


def demo_frames(task, tag):
    env.load_task(task)
    start = encode_frame(scene.render(), f"{tag}_demo_start")
    env.teleport(task, task.target, task.goal_xy); scene.step(10)
    end = encode_frame(scene.render(), f"{tag}_demo_end")
    return start, end, None


def demo_frames_physics(task, tag):
    env.load_task(task)
    im = scene.render(); start = encode_frame(im, f"{tag}_demo_start"); rec_start(f"{tag}_demo", im["overhead"])
    env.ctrl[task.side].pick_and_place(task.objects[task.target].xy, task.goal_xy, object_pose=lambda: env.object_pose(task, task.target))
    env.ctrl[task.side].go_home()
    pos, up = env.object_state(task)
    verdict = T.judge(task, pos, up, {n: o.xy for n, o in task.objects.items()})
    im = scene.render(); end = encode_frame(im, f"{tag}_demo_end"); rec_stop(im["overhead"])
    return start, end, verdict


def run_execution(exec_task, frames, tag):
    env.load_task(exec_task)
    im = scene.render(); query = encode_frame(im, f"{tag}_exec_start")
    if frames is None:
        frames = (query, query)
    pick_xy, goal_xy = predict([frames[0], frames[1], query])
    cyls = {n: o.xy for n, o in exec_task.objects.items() if o.kind == "cylinder"}
    picked = min(cyls, key=lambda n: np.linalg.norm(cyls[n] - pick_xy))
    rec_start(f"{tag}_exec", im["overhead"])
    info = env.ctrl[exec_task.side].pick_and_place(cyls[picked], goal_xy, object_pose=lambda: env.object_pose(exec_task, picked))
    env.ctrl[exec_task.side].go_home()
    pos, up = env.object_state(exec_task)
    verdict = T.judge(exec_task, pos, up, {n: o.xy for n, o in exec_task.objects.items()})
    im = scene.render(); Image.fromarray(im["overhead"]).save(FRAME_DIR / f"{tag}_exec_end_overhead.jpg", quality=92); rec_stop(im["overhead"])
    return {"picked": picked, "pick_correct": picked == exec_task.target, "pred_pick": pick_xy.tolist(), "pred_goal": goal_xy.tolist(),
            "goal_err_cm": float(100 * np.linalg.norm(goal_xy - exec_task.goal_xy)), "verdict": verdict,
            "expert": {k: info.get(k) for k in ("place_mode", "ik_ok")}}


t0 = time.perf_counter()
for (RECORD, OUT_FILE), (demo, execution, checks) in zip(JOBS, PREPARED):
    FRAME_DIR = OUT_FILE.with_suffix(""); FRAME_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in MODES:
        if mode == "informative":
            ds, de, dv = demo_frames(demo, mode)
            r = run_execution(execution, (ds, de), mode)
        elif mode == "physics_demo":
            ds, de, dv = demo_frames_physics(demo, mode)
            r = run_execution(execution, (ds, de), mode); r["demo_verdict"] = dv
        elif mode == "no_demo":
            r = run_execution(execution, None, mode)
        else:
            raise SystemExit(f"unknown mode {mode}")
        results[mode] = r
        print(f"{RECORD.get('name')} {mode}: {'OK' if r['verdict']['success'] else 'FAIL'} {r['verdict']['reason']} picked {r['picked']} "
              f"(right {r['pick_correct']}) goal_err {r['goal_err_cm']:.1f} cm ik_ok {r['expert'].get('ik_ok')} {time.perf_counter() - t0:.0f}s", flush=True)
    summary = {"record": RECORD, "execution_used": {"relation": execution.relation, "target": execution.target, "goal_xy": execution.goal_xy.tolist(),
               "objects": {n: {"kind": o.kind, "colour": o.colour, "xy": o.xy.tolist()} for n, o in execution.objects.items()}},
               "layout_checks": checks, "checkpoint": str(CKPT), "results": results}
    OUT_FILE.write_text(json.dumps(summary, indent=1))
    print(f"wrote {OUT_FILE}", flush=True)
app.close()
