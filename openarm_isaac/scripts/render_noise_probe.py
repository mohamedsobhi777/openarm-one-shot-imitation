"""Test-retest of the sorting decisions when one and the same pair is rendered again.

For every episode (the pairs of eval_sort.py --modes informative with the same seed) the demonstration and the
execution are rendered PASSES times in a row as gen_sort_dataset.py renders a pair: objects placed, 30 physics steps,
render; then every step teleported into its slot, 10 steps, render. Nothing is executed by the arm, so the passes
differ only in what the simulator and the renderer do differently from one time to the next. In each pass every
checkpoint decides on every execution frame from the frames of that pass, and the episode counts as right if it
does not stop and picks an object still to be sorted in every frame before the last, and stops in the last (the
goal is not judged). Recorded: per pass, checkpoint and frame the stop logit and the picked object; per pass and
checkpoint whether the episode is right; between the first pass and the others the differences of the renderings.

For the first SUB episodes the renderer is also probed: the first frame of the execution scene is rendered twice
with 2, 8 and 32 subframes right after the scene has been loaded, and compared with a reference rendered with 32
subframes after 200 more updates of the application (frozen-token cosine, pixels, stop logit).

With --mean K every checkpoint also decides on frames whose frozen tokens are the mean over K of the passes, for
every choice of K passes (keys such as "0-1-2"): what a decision on several renders of each frame would give.

With --jpeg Q every rendered image is also encoded after the JPEG round trip of the datasets (gen_sort_dataset.py
saves the frames with quality 92 and the token caches are computed from those files, whereas scripts/eval_sort.py
encodes the rendered image itself), and every checkpoint decides on those frames too: the same renders, with and
without the compression that the training tokens went through.

Usage: run_isaac.sh scripts/render_noise_probe.py <ckpt,ckpt,...> <n_episodes> <seed> [--out file.json]
           [--passes 3] [--sub 10] [--mean 0] [--jpeg 0]
"""
import io, json, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "openarm_isaac" / "train"))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPTS = [Path(p) for p in args[0].split(",")]; N = int(args[1]); SEED = int(args[2]) if len(args) > 2 else 100
OUT_FILE = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "openarm_isaac" / "runs" / f"render_noise_probe_seed{SEED}.json"
def flag(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


PASSES, SUB, MEAN, JPEG = flag("--passes", 3), flag("--sub", 10), flag("--mean", 0), flag("--jpeg", 0)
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


def decide_many(task, samples, chunk=16):
    """samples: (object positions, demonstration frames, query frame), frames as token dicts. Per sample and model:
    the stop logit and the object nearest to the predicted pick."""
    Fn = MAX_DEMO_FRAMES + 1; res = [dict() for _ in samples]
    for b0 in range(0, len(samples), chunk):
        part = samples[b0:b0 + chunk]; B = len(part)
        ids, valid, tokens = np.full((B, Fn), QUERY_ID), np.zeros((B, Fn), bool), {}
        for c in cams:
            t = torch.zeros(B, Fn, part[0][2][c].shape[0], part[0][2][c].shape[1], device="cuda")
            for b, (_, demo, query) in enumerate(part):
                for f, fr in enumerate(demo):
                    t[b, f] = fr[c].float()
                t[b, -1] = query[c].float()
            tokens[c] = t
        for b, (_, demo, _) in enumerate(part):
            ids[b, : len(demo)] = np.arange(len(demo)); valid[b, : len(demo)] = True; valid[b, -1] = True
        for name, m in models.items():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(tokens, torch.from_numpy(ids).cuda(), torch.from_numpy(valid).cuda())
            out = {k: v.float() for k, v in out.items()}
            picks = decode(out, grid, ppx)["pick"].cpu().numpy(); stops = out["stop_logit"].cpu().numpy()
            for b, (pos, _, _) in enumerate(part):
                xy = CAM.unproject(picks[b], TABLE_Z + L.CYL_HEIGHT / 2)[:2]
                res[b0 + b][name] = {"stop_logit": round(float(stops[b]), 3), "pick": min(task.objects, key=lambda n: np.linalg.norm(pos[n][:2] - xy))}
    return res


def jpeg(img, q):
    """The image after the round trip of the datasets: saved as JPEG with quality q and read again."""
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def shoot(task, rt_subframes=2):
    """One rendered frame of the loaded task: overhead image, encoded tokens and object positions."""
    imgs = scene.render(rt_subframes=rt_subframes)
    pos, _ = env.object_state(task)
    fr = {"img": np.asarray(imgs["overhead"]).copy(), "tok": {c: enc(c, imgs[c][None])[0][0] for c in cams}, "pos": {n: p.copy() for n, p in pos.items()}}
    if JPEG:
        fr["tokj"] = {c: enc(c, jpeg(np.asarray(imgs[c]), JPEG)[None])[0][0] for c in cams}
    return fr


def render_steps(task):
    """Frames of a task after 0, 1, ... steps, as scripts/gen_sort_dataset.py renders them."""
    env.load_task(task)
    frames = [shoot(task)]
    for obj, goal in task.steps():
        env.teleport(task, obj, goal, place_dz=env.place_dz); scene.step(10)
        frames.append(shoot(task))
    return frames


def cos(a, b):
    return {c: float(torch.nn.functional.cosine_similarity(a[c].float(), b[c].float(), dim=-1).mean()) for c in cams}


def compare(a, b):
    d = np.abs(a["img"].astype(np.int16) - b["img"].astype(np.int16)).max(axis=-1)
    return {"token_cos": cos(a["tok"], b["tok"]), "pixel_mean_abs": float(d.mean()), "pixel_share_over_24": float((d > 24).mean()),
            "object_shift_mm": float(max(1000 * np.linalg.norm(a["pos"][n] - b["pos"][n]) for n in a["pos"]))}


def mean_tok(toks):
    """Tokens of one frame as the mean over several renders of it."""
    return {c: torch.stack([t[c].float() for t in toks]).mean(0) for c in cams}


def judge(task, frames_dec):
    """frames_dec: per execution frame the decision of one model. Returns (episode right, per-frame right)."""
    K, ok = len(task.order), []
    for j, d in enumerate(frames_dec):
        if j == K:
            ok.append(d["stop_logit"] > 0)
        else:
            ok.append(d["stop_logit"] <= 0 and d["pick"] in set(task.sortable) - set(task.order[:j]))
    return bool(all(ok)), [bool(x) for x in ok]


def pattern(v):
    return "".join("1" if x else "0" for x in v)


rng = np.random.default_rng(SEED)
rows, t0 = [], time.perf_counter()
for ep in range(N):
    demo, execution = S.sample_sorting_pair(rng)
    passes = [(render_steps(demo), render_steps(execution)) for _ in range(PASSES)]
    nd, nx = len(passes[0][0]), len(passes[0][1])
    # every version of the pair that is decided on: (kind, key, object positions, demonstration frames, execution frames)
    versions = [("raw", k, [x["pos"] for x in passes[k][1]], [f["tok"] for f in passes[k][0]], [x["tok"] for x in passes[k][1]]) for k in range(PASSES)]
    if JPEG:
        versions += [("jpeg", k, [x["pos"] for x in passes[k][1]], [f["tokj"] for f in passes[k][0]], [x["tokj"] for x in passes[k][1]]) for k in range(PASSES)]
    for combo in (combinations(range(PASSES), MEAN) if MEAN else ()):
        key = "-".join(map(str, combo))
        for kind, field in (("raw_mean", "tok"), ("jpeg_mean", "tokj"))[: 2 if JPEG else 1]:
            versions.append((kind, key, [x["pos"] for x in passes[combo[0]][1]], [mean_tok([passes[k][0][f][field] for k in combo]) for f in range(nd)],
                             [mean_tok([passes[k][1][j][field] for k in combo]) for j in range(nx)]))
    samples = [(pos[j], dfr, xfr[j]) for _, _, pos, dfr, xfr in versions for j in range(nx)]
    res = decide_many(execution, samples)
    if ep == 0:   # the batched decisions against the same sample decided alone
        alone = decide_many(execution, samples[:1], chunk=1)[0]
        print("batch check, stop logit of the first sample in a batch and alone: " + "; ".join(f"{name} {res[0][name]['stop_logit']:+.3f} {alone[name]['stop_logit']:+.3f}" for name in models), flush=True)
    dec, right = {}, {}
    for v, (kind, key, _, _, _) in enumerate(versions):
        per_frame = res[v * nx:(v + 1) * nx]
        dec.setdefault(kind, {})[key] = per_frame
        for name in models:
            right.setdefault(kind, {}).setdefault(name, {})[key] = judge(execution, [pf[name] for pf in per_frame])
    row = {"ep": ep, "instruction": demo.instruction(), "n_sortable": len(execution.sortable), "n_objects": len(execution.objects), "demo_steps": nd - 1,
           "decisions": [dec["raw"][k] for k in range(PASSES)],
           "episode_right": {name: [right["raw"][name][k][0] for k in range(PASSES)] for name in models},
           "frame_right": {name: [right["raw"][name][k][1] for k in range(PASSES)] for name in models},
           "differences": {f"pass0_pass{k}": {"demo": [compare(a, b) for a, b in zip(passes[0][0], passes[k][0])], "execution": [compare(a, b) for a, b in zip(passes[0][1], passes[k][1])]}
                           for k in range(1, PASSES)}}
    if JPEG:
        fr0 = passes[0][0] + passes[0][1]
        row["jpeg"] = {"quality": JPEG, "decisions": [dec["jpeg"][k] for k in range(PASSES)],
                       "episode_right": {name: [right["jpeg"][name][k][0] for k in range(PASSES)] for name in models},
                       "frame_right": {name: [right["jpeg"][name][k][1] for k in range(PASSES)] for name in models},
                       "token_cos_with_raw": {c: float(np.mean([cos(f["tok"], f["tokj"])[c] for f in fr0])) for c in cams},
                       "token_cos_between_passes": {c: float(np.mean([cos(a["tokj"], b["tokj"])[c] for a, b in zip(fr0, passes[1][0] + passes[1][1])])) for c in cams}}
    if MEAN:
        row["mean_episode_right"] = {name: {key: r[0] for key, r in right["raw_mean"][name].items()} for name in models}
        if JPEG:
            row["jpeg"]["mean_episode_right"] = {name: {key: r[0] for key, r in right["jpeg_mean"][name].items()} for name in models}
    if ep < SUB:   # the renderer: subframes at capture against a settled reference, on the first frame of the execution scene
        demo_tok = [f["tok"] for f in passes[0][0]]; sub = {}
        for s in (2, 8, 32):
            env.load_task(demo); env.load_task(execution)          # the same change of scene before every setting
            a = shoot(execution, rt_subframes=s); b = shoot(execution, rt_subframes=s)
            scene.step(200); ref = shoot(execution, rt_subframes=32)
            three = decide_many(execution, [(x["pos"], demo_tok, x["tok"]) for x in (a, b, ref)])
            sub[str(s)] = {"repeat": compare(a, b), "against_reference": compare(a, ref), "stop_logit": {name: [d[name]["stop_logit"] for d in three] for name in models}}
        row["subframes"] = sub
    rows.append(row)
    tmp = OUT_FILE.with_name(OUT_FILE.name + ".tmp")
    tmp.write_text(json.dumps({"checkpoints": [str(p) for p in CKPTS], "seed": SEED, "passes": PASSES, "mean": MEAN, "jpeg": JPEG, "episodes": rows}, separators=(",", ":"))); tmp.replace(OUT_FILE)
    print(f"ep {ep} sortable {row['n_sortable']} episode right by pass: " + "; ".join(f"{name} {pattern(v)}" for name, v in row["episode_right"].items())
          + (" | after JPEG: " + "; ".join(f"{name} {pattern(v)}" for name, v in row["jpeg"]["episode_right"].items()) if JPEG else "")
          + (f" | right on the mean of {MEAN} passes: " + "; ".join(f"{name} {sum(v.values())}/{len(v)}" for name, v in row["mean_episode_right"].items()) if MEAN else "")
          + (" | subframes token cos (repeat, against reference): " + " ".join(f"{s}: {v['repeat']['token_cos']['overhead']:.3f}, {v['against_reference']['token_cos']['overhead']:.3f}" for s, v in row["subframes"].items()) if "subframes" in row else "")
          + f" {time.perf_counter() - t0:.0f}s", flush=True)
print("PROBE_DONE", OUT_FILE, flush=True)
for name in models:
    r = np.array([row["episode_right"][name] for row in rows])
    line = f"SUMMARY {name}: episodes right by pass {r.sum(0).tolist()} of {len(rows)}; the outcome differs between passes in {int((r.min(1) != r.max(1)).sum())}"
    if JPEG:
        j = np.array([row["jpeg"]["episode_right"][name] for row in rows])
        line += f"; after JPEG {j.sum(0).tolist()}, renderings right only raw {int((r & ~j).sum())}, only after JPEG {int((j & ~r).sum())}"
    if MEAN:
        line += f"; right on the mean of {MEAN} passes {np.mean([list(row['mean_episode_right'][name].values()) for row in rows]):.3f}"
    print(line, flush=True)
app.close()
