"""How much the first decision of sorting models depends on the rendering of one and the same scene.

For every episode (the pairs of eval_sort.py --modes informative with the same seed) the demonstration and the first
frame of the execution scene are rendered PASSES times in a row, exactly as eval_sort.py and gen_sort_dataset.py
render them (objects placed, 30 physics steps, render; each demonstration step teleported, 10 steps, render). Nothing
is executed and the arm never moves, so the passes differ only in what the simulator and the renderer do differently
from one time to the next. Recorded per episode:
  per checkpoint and pass: the stop logit of the first decision and the object that would be picked;
  the same with the demonstration of one pass and the query frame of another;
  between the first pass and each later one: mean cosine of the frozen tokens per camera and frame, mean absolute
  pixel difference and share of pixels that differ by more than 24 grey levels (overhead camera), and how far each
  object's position is from where the first pass had it.
Overhead images of all frames are saved for the first IMG episodes and for every episode in which a stop logit
differs by more than 3 between two passes.

Usage: run_isaac.sh scripts/render_repeat_probe.py <ckpt,ckpt,...> <n_episodes> [seed] [--out file.json] [--img-dir dir]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPTS = [Path(p) for p in args[0].split(",")]; N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 100
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "openarm_isaac" / "runs" / f"render_repeat_probe_seed{SEED}.json"
IMG_DIR = Path(sys.argv[sys.argv.index("--img-dir") + 1]) if "--img-dir" in sys.argv else None
PASSES, IMG = 3, 4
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
for ckpt in CKPTS:
    ck = torch.load(ckpt, map_location="cuda", weights_only=False); cfg = ck["config"]
    if cams is None:
        cams = cfg["cams"].split(","); grids = ck["grids"]
        enc = FrozenEncoder(grids=grids)   # same pooling as the training cache
    assert cfg["cams"].split(",") == cams and ck["grids"] == grids, f"{ckpt}: other cameras or token grids than the first checkpoint"
    m = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=enc.dim, d=cfg["d"], grids={c: grids[c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                     demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                     joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                     local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False),
                     type_match=cfg.get("type_match", False), stay_gain=cfg.get("stay_gain", 1.0)).cuda()
    m.load_state_dict(ck["model"]); m.eval()
    models[ckpt.parent.name] = m
grid = grids["overhead"]; ppx = CAM.res / grid


def first_decision(task, pos, demo, query):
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


def shoot(task):
    """One rendered frame of the loaded task: images, encoded tokens, object positions and uprightness."""
    imgs = scene.render()
    pos, up = env.object_state(task)
    return {"img": np.asarray(imgs["overhead"]).copy(), "tok": {c: enc(c, imgs[c][None])[0][0] for c in cams},
            "pos": {n: p.copy() for n, p in pos.items()}, "up": dict(up)}


def render_pair(demo, execution):
    """Demonstration frames (objects teleported into their slots) and the first frame of the execution scene."""
    env.load_task(demo)
    frames = [shoot(demo)]
    for obj, goal in demo.steps():
        env.teleport(demo, obj, goal, place_dz=env.place_dz); scene.step(10)
        frames.append(shoot(demo))
    env.load_task(execution)
    return frames, shoot(execution)


def compare(a, b):
    """Differences between two renderings of one frame."""
    d = np.abs(a["img"].astype(np.int16) - b["img"].astype(np.int16)).max(axis=-1)
    return {"token_cos": {c: float(torch.nn.functional.cosine_similarity(a["tok"][c].float(), b["tok"][c].float(), dim=-1).mean()) for c in cams},
            "token_cos_min_overhead": float(torch.nn.functional.cosine_similarity(a["tok"]["overhead"].float(), b["tok"]["overhead"].float(), dim=-1).min()),
            "pixel_mean_abs": float(d.mean()), "pixel_share_over_24": float((d > 24).mean()),
            "object_shift_mm": {n: float(1000 * np.linalg.norm(a["pos"][n] - b["pos"][n])) for n in a["pos"]},
            "upright": {n: [round(float(a["up"][n]), 3), round(float(b["up"][n]), 3)] for n in a["up"]}}


def save_images(ep, passes):
    if IMG_DIR is None:
        return
    try:
        from PIL import Image
        IMG_DIR.mkdir(parents=True, exist_ok=True)
        for k, (frames, q) in enumerate(passes):
            row = np.concatenate([f["img"] for f in frames] + [q["img"]], axis=1)   # demonstration frames, then the query
            Image.fromarray(row).save(IMG_DIR / f"ep{ep:02d}_pass{k}.png")
    except Exception as e:   # images are an extra: never stop the probe for them
        print(f"ep {ep}: images not saved ({type(e).__name__}: {e})", flush=True)


rng = np.random.default_rng(SEED)
rows, t0 = [], time.perf_counter()
for ep in range(N):
    demo, execution = S.sample_sorting_pair(rng)
    passes = [render_pair(demo, execution) for _ in range(PASSES)]
    pos = passes[-1][1]["pos"]
    dec = {f"pass{k}": first_decision(execution, pos, [f["tok"] for f in fr], q["tok"]) for k, (fr, q) in enumerate(passes)}
    dec["demo0_query1"] = first_decision(execution, pos, [f["tok"] for f in passes[0][0]], passes[1][1]["tok"])
    dec["demo1_query0"] = first_decision(execution, pos, [f["tok"] for f in passes[1][0]], passes[0][1]["tok"])
    diffs = {f"pass0_pass{k}": {"demo": [compare(a, b) for a, b in zip(passes[0][0], passes[k][0])], "query": compare(passes[0][1], passes[k][1])} for k in range(1, PASSES)}
    logits = {name: [dec[f"pass{k}"][name]["stop_logit"] for k in range(PASSES)] for name in models}
    spread = max(max(v) - min(v) for v in logits.values())
    if ep < IMG or spread > 3:
        save_images(ep, passes)
    row = {"ep": ep, "instruction": demo.instruction(), "n_sortable": len(execution.sortable), "n_objects": len(execution.objects), "demo_steps": len(passes[0][0]) - 1,
           "decisions": dec, "differences": diffs, "stop_logit_spread": spread}
    rows.append(row)
    tmp = OUT_FILE.with_name(OUT_FILE.name + ".tmp"); tmp.write_text(json.dumps({"checkpoints": [str(p) for p in CKPTS], "seed": SEED, "passes": PASSES, "episodes": rows}, indent=1)); tmp.replace(OUT_FILE)
    q1 = diffs["pass0_pass1"]["query"]
    print(f"ep {ep} sortable {row['n_sortable']} stop logit by pass: " + "; ".join(f"{name} " + " ".join(f"{x:+.1f}" for x in v) for name, v in logits.items())
          + f" | query pass 0 against 1: overhead token cos {q1['token_cos']['overhead']:.3f}, pixels {q1['pixel_mean_abs']:.2f} mean, {100 * q1['pixel_share_over_24']:.2f}% over 24, "
          f"largest object shift {max(q1['object_shift_mm'].values()):.2f} mm | demo frames: "
          + " ".join(f"{d['token_cos']['overhead']:.3f}/{100 * d['pixel_share_over_24']:.2f}%/{max(d['object_shift_mm'].values()):.1f}mm" for d in diffs["pass0_pass1"]["demo"])
          + f" {time.perf_counter() - t0:.0f}s", flush=True)
print("PROBE_DONE", OUT_FILE, flush=True)
for name in models:
    flips = sum(len({r["decisions"][f"pass{k}"][name]["stop_logit"] > 0 for k in range(PASSES)}) > 1 for r in rows)
    picks = sum(len({r["decisions"][f"pass{k}"][name]["pick"] for k in range(PASSES)}) > 1 for r in rows)
    print(f"SUMMARY {name}: of {len(rows)} episodes, the stop decision differs between passes in {flips} and the picked object in {picks}; "
          f"stops in the first pass {sum(r['decisions']['pass0'][name]['stop_logit'] > 0 for r in rows)}", flush=True)
app.close()
