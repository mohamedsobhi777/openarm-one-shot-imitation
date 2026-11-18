"""First decision of sorting models on closed-loop frames, with the arm exactly at home and after it has moved.

The datasets were rendered with the arm at the home pose it is teleported to at the start, and it never moves. In
closed loop (scripts/eval_sort.py) the arm returns home after every pick-and-place by a joint ramp, and nothing
resets it between episodes. For every episode (the pairs of eval_sort.py --modes informative with the same seed)
this probe renders the demonstration and the first frame of the execution scene twice:
  pristine    after the arm has been teleported home (TaskEnv.home_all(teleport=True)): the condition of the datasets;
  after_move  after the scripted expert has moved the first object of the execution scene and the arm has gone
              home: the condition of every closed-loop decision but the first of a run.
For each checkpoint it records the stop logit and the object that would be picked in both conditions, and with the
frames of the two conditions mixed (demonstration or query from one, the rest from the other; one group of cameras
from one, the rest from the other), to see which frames carry a difference. Nothing is executed with the models.

Usage: run_isaac.sh scripts/first_frame_probe.py <ckpt,ckpt,...> <n_episodes> [seed] [--out file.json]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPTS = [Path(p) for p in args[0].split(",")]; N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 100
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "openarm_isaac" / "runs" / f"first_frame_probe_seed{SEED}.json"
from openarm_isaac import layout as L, sorting as S
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import HEIGHTS, TaskEnv
from icl.camera import CAM, TABLE_Z
from icl.encode import FrozenEncoder
from icl.sort_data import MAX_DEMO_FRAMES, QUERY_ID
from icl.sort_model import SortICLModel, decode

scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene, n_copies=3, sizes=("short", "tall"), bins=True)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()

models, cams, grids, enc = {}, None, None, None
for p in CKPTS:
    ck = torch.load(p, map_location="cuda", weights_only=False); cfg = ck["config"]
    if cams is None:
        cams = cfg["cams"].split(","); grids = ck["grids"]
        enc = FrozenEncoder(grids=grids)   # same pooling as the training cache
    assert cfg["cams"].split(",") == cams and ck["grids"] == grids, f"{p}: other cameras or token grids than the first checkpoint"
    m = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=enc.dim, d=cfg["d"], grids={c: grids[c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                     demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                     joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                     local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False),
                     type_match=cfg.get("type_match", False), stay_gain=cfg.get("stay_gain", 1.0)).cuda()
    m.load_state_dict(ck["model"]); m.eval()
    models[p.parent.name] = m
grid = grids["overhead"]; ppx = CAM.res / grid
WRISTS = [c for c in cams if c != "overhead"]


def encode_frame(imgs):
    return {c: enc(c, imgs[c][None])[0][0] for c in cams}


def first_decision(task, demo, query):
    """Per model: stop logit and the object nearest to the predicted pick, for one demonstration and one query frame."""
    Fn = MAX_DEMO_FRAMES + 1
    tokens, ids, valid = {}, np.full(Fn, QUERY_ID), np.zeros(Fn, bool)
    for c in cams:
        t = torch.zeros(Fn, demo[0][c].shape[0], demo[0][c].shape[1], device="cuda")
        for f, fr in enumerate(demo):
            t[f] = fr[c].float()
        t[-1] = query[c].float()
        tokens[c] = t[None]
    ids[: len(demo)] = np.arange(len(demo)); valid[: len(demo)] = True; valid[-1] = True
    pos, _ = env.object_state(task)
    res = {}
    for name, m in models.items():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(tokens, torch.from_numpy(ids)[None].cuda(), torch.from_numpy(valid)[None].cuda())
        out = {k: v.float() for k, v in out.items()}
        pick_px = decode(out, grid, ppx)["pick"][0].cpu().numpy()
        pick_xy = CAM.unproject(pick_px, TABLE_Z + L.CYL_HEIGHT / 2)[:2]
        obj = min(task.objects, key=lambda n: np.linalg.norm(pos[n][:2] - pick_xy))
        res[name] = {"stop_logit": float(out["stop_logit"][0]), "pick": obj, "should": task.outcome(obj)}
    return res


def render_pair(demo, execution):
    """Encoded demonstration frames (objects teleported into their slots) and the first frame of the execution scene."""
    env.load_task(demo)
    frames = [encode_frame(scene.render())]
    for obj, goal in demo.steps():
        env.teleport(demo, obj, goal, place_dz=env.place_dz); scene.step(10)
        frames.append(encode_frame(scene.render()))
    env.load_task(execution)
    return frames, encode_frame(scene.render())


def arm_state():
    return {s: {"lag_deg": c.lag_deg(), "finger": c.finger_opening()} for s, c in env.ctrl.items()}


def mix(a, b, which):
    """Frame a with the tokens of the cameras in `which` taken from frame b."""
    return {c: (b[c] if c in which else a[c]) for c in cams}


def cos(a, b):
    return {c: float(torch.nn.functional.cosine_similarity(a[c].float(), b[c].float(), dim=-1).mean()) for c in cams}


rng = np.random.default_rng(SEED)
rows, t0 = [], time.perf_counter()
for ep in range(N):
    demo, execution = S.sample_sorting_pair(rng)
    env.home_all(teleport=True)
    arm_p = arm_state()
    dp, qp = render_pair(demo, execution)
    obj = execution.order[0]
    info = env.move_object(execution, obj, execution.goal_xy(obj))
    dm, qm = render_pair(demo, execution)       # the same sequence as a closed-loop episode that follows a move
    arm_m = arm_state()
    env.load_task(execution)                    # object positions for the nearest-object lookup of every variant
    variants = {"pristine": (dp, qp), "after_move": (dm, qm), "demo_after_move": (dm, qp), "query_after_move": (dp, qm),
                "overhead_after_move": ([mix(a, b, ["overhead"]) for a, b in zip(dp, dm)], mix(qp, qm, ["overhead"])),
                "wrists_after_move": ([mix(a, b, WRISTS) for a, b in zip(dp, dm)], mix(qp, qm, WRISTS))}
    dec = {v: first_decision(execution, d, q) for v, (d, q) in variants.items()}
    row = {"ep": ep, "instruction": demo.instruction(), "n_sortable": len(execution.sortable), "n_objects": len(execution.objects), "demo_steps": len(dp) - 1,
           "moved": obj, "move_side": info["side"], "home_lag_deg_after_move": info["home_lag_deg"], "arm_pristine": arm_p, "arm_after_move": arm_m,
           "token_cos_query": cos(qp, qm), "token_cos_demo_first": cos(dp[0], dm[0]), "decisions": dec}
    rows.append(row)
    tmp = OUT_FILE.with_name(OUT_FILE.name + ".tmp"); tmp.write_text(json.dumps({"checkpoints": [str(p) for p in CKPTS], "seed": SEED, "episodes": rows}, indent=1)); tmp.replace(OUT_FILE)
    line = "; ".join(f"{name} {dec['pristine'][name]['stop_logit']:+.1f} -> {dec['after_move'][name]['stop_logit']:+.1f}" for name in models)
    print(f"ep {ep} sortable {row['n_sortable']} stop logit pristine -> after a move: {line} | query token cos {row['token_cos_query']} "
          f"lag {max(a['lag_deg'] for a in arm_m.values()):.2f} deg {time.perf_counter() - t0:.0f}s", flush=True)
print("PROBE_DONE", OUT_FILE, flush=True)
for name in models:
    print(f"SUMMARY {name}: stops in the first frame, pristine {sum(r['decisions']['pristine'][name]['stop_logit'] > 0 for r in rows)}, "
          f"after a move {sum(r['decisions']['after_move'][name]['stop_logit'] > 0 for r in rows)} of {len(rows)}", flush=True)
app.close()
