"""Decisions of relational models on repeated renders of one pair, with the frames encoded as rendered and after the
JPEG round trip of the datasets.

gen_dataset.py stores every frame as a JPEG file of quality 92 and the training tokens are computed from those
files, whereas eval_policy.py encodes the rendered image directly (unless it is given --jpeg). This probe measures
what that difference does to the decisions, without any execution: for every pair (the pairs of
eval_policy.py --modes informative with the same seed: one rng, per episode a task and its execution variant) the
demonstration (start frame; end frame with the target teleported to its goal, 10 steps) and the start frame of the
execution scene are rendered PASSES times, as gen_dataset.py and eval_policy.py render them. Every checkpoint decides
once per render and per encoding. Recorded per decision: the cylinder nearest to the predicted pick, whether it is
the target, and the distance of the predicted goal from the true goal in cm (a decision counts as right in the
closed-loop tables if the cylinder is the target and the goal is within 2 cm). Recorded per pair: mean cosine of the
frozen tokens per camera between a frame and its compressed version, and between two renders (both as rendered,
both compressed).

Usage: run_isaac.sh scripts/rel_render_probe.py <ckpt,ckpt,...> <n_pairs> [seed] [--out file.json] [--passes 3] [--jpeg 92]
"""
import io, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
FLAGS = ("--out", "--passes", "--jpeg", "--portable-root")
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in FLAGS]
CKPTS = [Path(p) for p in args[0].split(",")]; N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 100
opt = lambda name, default: int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
PASSES = opt("--passes", 3); JPEG = opt("--jpeg", 92)
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "openarm_isaac" / "runs" / f"rel_render_probe_seed{SEED}.json"
from openarm_isaac import tasks as T
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import torch
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
from icl.camera import CAM, CYL_HEIGHT, TABLE_Z
from icl.encode import FrozenEncoder
from icl.model import build_model, decode

scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera(); scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
scene.render(rt_subframes=4)
scene.start_physics(); env.start()

models, cams, grids, enc = {}, None, None, None
for ckpt in CKPTS:
    ck = torch.load(ckpt, map_location="cuda", weights_only=False); cfg = ck["config"]
    assert not cfg.get("rgb", False), f"{ckpt}: models that read the cell colours are not supported by this probe"
    if cams is None:
        cams = cfg["cams"].split(","); grids = ck["grids"]
        enc = FrozenEncoder(grids=grids)   # same pooling as the training cache
    assert cfg["cams"].split(",") == cams and ck["grids"] == grids, f"{ckpt}: other cameras or token grids than the first checkpoint"
    m = build_model(cfg, {c: grids[c] for c in cams}, in_dim=enc.dim).cuda()
    m.load_state_dict(ck["model"]); m.eval()
    models[ckpt.parent.name] = m
grid = grids["overhead"]; ppx = CAM.res / grid


def jpeg(img, q):
    """The image after the round trip of the datasets: saved as JPEG with quality q and read again."""
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def shoot():
    """One rendered frame: tokens per camera, (T, D), of the image as rendered and of its compressed version."""
    imgs = scene.render()
    imgs = {c: np.asarray(imgs[c]).copy() for c in cams}
    return {"raw": {c: enc(c, imgs[c][None])[0][0].float() for c in cams},
            "jpeg": {c: enc(c, jpeg(imgs[c], JPEG)[None])[0][0].float() for c in cams}}


def teleport(task, obj, xy, h):
    body = env.bodies[env.prim_for(task, obj)]
    body.set_world_poses(np.array([[xy[0], xy[1], TABLE_Z + h / 2 + 0.003]]), np.array([[1.0, 0, 0, 0]]))
    body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))


def render_pair(demo, execution):
    """(demonstration start, demonstration end, execution start), rendered as eval_policy.py renders them."""
    env.load_task(demo)
    start = shoot()
    teleport(demo, demo.target, demo.goal_xy, CYL_HEIGHT); scene.step(10)
    end = shoot()
    env.load_task(execution)
    return start, end, shoot()


def decide(execution, frames, kind):
    """Per model: the decision for one rendered pair in one encoding ("raw" or "jpeg")."""
    tokens = {c: torch.stack([f[kind][c] for f in frames], 0)[None] for c in cams}   # (1, 3, T, D)
    cyls = {n: o.xy for n, o in execution.objects.items() if o.kind == "cylinder"}
    res = {}
    for name, m in models.items():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(tokens)
        d = decode({k: v.float() for k, v in out.items()}, grid, ppx)
        pick = CAM.unproject(d["pick"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
        goal = CAM.unproject(d["goal"][0].cpu().numpy(), TABLE_Z + CYL_HEIGHT / 2)[:2]
        picked = min(cyls, key=lambda n: np.linalg.norm(cyls[n] - pick))
        res[name] = {"picked": picked, "pick_correct": bool(picked == execution.target),
                     "goal_err_cm": round(float(100 * np.linalg.norm(goal - execution.goal_xy)), 3)}
    return res


def cos(a, b):
    """Mean token cosine per camera over the three frames of a pair."""
    return {c: round(float(np.mean([torch.nn.functional.cosine_similarity(x[c], y[c], dim=-1).mean().item() for x, y in zip(a, b)])), 4) for c in cams}


rng = np.random.default_rng(SEED)
rows, t0 = [], time.perf_counter()
for ep in range(N):
    demo = T.sample_relational_task(rng, int(rng.integers(1, 5)))
    execution = T.execution_variant(demo, rng)
    passes = [render_pair(demo, execution) for _ in range(PASSES)]
    dec = {kind: [decide(execution, fr, kind) for fr in passes] for kind in ("raw", "jpeg")}
    row = {"ep": ep, "instruction": demo.instruction(), "relation": demo.relation, "target": execution.target,
           "n_cylinders": sum(o.kind == "cylinder" for o in execution.objects.values()), "decisions": dec,
           "token_cos": {"raw_jpeg": cos([{c: f["raw"][c] for c in cams} for f in passes[0]], [{c: f["jpeg"][c] for c in cams} for f in passes[0]])}}
    if PASSES > 1:
        for kind in ("raw", "jpeg"):
            row["token_cos"][f"pass0_pass1_{kind}"] = cos([f[kind] for f in passes[0]], [f[kind] for f in passes[1]])
    rows.append(row)
    tmp = OUT_FILE.with_name(OUT_FILE.name + ".tmp")
    tmp.write_text(json.dumps({"checkpoints": [str(p) for p in CKPTS], "seed": SEED, "passes": PASSES, "jpeg": JPEG, "episodes": rows}, indent=1)); tmp.replace(OUT_FILE)
    ok = lambda r: r["pick_correct"] and r["goal_err_cm"] < 2.0
    print(f"ep {ep} " + "; ".join(f"{name} raw {''.join('+' if ok(dec['raw'][k][name]) else '-' for k in range(PASSES))} jpeg {''.join('+' if ok(dec['jpeg'][k][name]) else '-' for k in range(PASSES))}" for name in models)
          + f" | token cos raw/jpeg {row['token_cos']['raw_jpeg']['overhead']:.3f} {time.perf_counter() - t0:.0f}s", flush=True)
print("PROBE_DONE", OUT_FILE, flush=True)
ok = lambda r: r["pick_correct"] and r["goal_err_cm"] < 2.0
for name in models:
    for kind in ("raw", "jpeg"):
        n = sum(ok(r["decisions"][kind][k][name]) for r in rows for k in range(PASSES))
        print(f"SUMMARY {name} {kind}: {n} of {len(rows) * PASSES} decisions right (cylinder and goal within 2 cm); "
              f"right cylinder {sum(r['decisions'][kind][k][name]['pick_correct'] for r in rows for k in range(PASSES))}", flush=True)
app.close()
