"""Does the flow head's result depend on how its action is sampled? (icl.action_heads, head="flow")

A checkpoint of icl.train_heads is scored on a split with icl.train.evaluate (without the swap tests) for several
samplers: one noise draw integrated in `steps` Euler steps (the evaluation used in training has 10), the mean of `k`
draws, and the flow integrated from x_0 = 0, the mean of the noise. For the `k` draws of every query it also records
the spread of the goal (standard deviation over the draws, in cm on the table) and whether the draws' picks, snapped
to the nearest cylinder, fall on more than one cylinder.

python -m icl.eval_flow_samples <run>/best.pt [--data ../data/rel_test] [--steps 10,50] [--k 16]
    -> <run>/flowsamples_<split>.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from .action_heads import build_action_model
from .camera import CAM, CYL_HEIGHT, TABLE_Z
from .data import PairDataset
from .diag import snap
from .train import collate, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--data", default="../data/rel_test")
    ap.add_argument("--steps", default="10,50"); ap.add_argument("--k", type=int, default=16)
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    assert cfg["head"] == "flow", "a flow-head checkpoint is needed"
    ds = PairDataset(a.data, split="all", cams=cams, tokens_dir=cfg["tokens_dir"])
    model = build_action_model(cfg, ck["grids"], in_dim=ds.meta["dim"]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    one_draw = model.sample
    def mean_of_k(ctx):
        return torch.stack([one_draw(ctx) for _ in range(a.k)]).mean(0)
    def from_zero(ctx):
        x = torch.zeros(ctx.shape[0], 4, device=ctx.device)
        for i in range(model.flow_steps):
            x = x + model.velocity(ctx, x, torch.full((ctx.shape[0],), i / model.flow_steps, device=ctx.device)) / model.flow_steps
        return x
    keys = ("pick_obj_acc", "goal_within_2cm", "goal_err_cm_median", "both_obj_ok")
    res = {"checkpoint": str(a.ckpt), "step": ck["step"], "data": a.data, "k": a.k, "samplers": {}}
    for n in [int(s) for s in a.steps.split(",")]:
        model.flow_steps = n
        for name, fn in ((f"one draw, {n} steps", one_draw), (f"mean of {a.k} draws, {n} steps", mean_of_k), (f"from zero, {n} steps", from_zero)):
            model.sample = fn
            m, _ = evaluate(model, ds, dev, swaps=False)
            res["samplers"][name] = {"all": {k: m["all"][k] for k in keys}, "held_out": {k: m["held_out"][k] for k in keys}}
            print(f"{name}: " + ", ".join(f"{k} {m['all'][k]:.3f}" for k in keys), flush=True)
    model.sample = one_draw; model.flow_steps = cfg.get("flow_steps", 10); model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)
    spread, multi = [], []
    with torch.no_grad():
        for b in dl:
            tokens = {c: t.to(dev) for c, t in b["tokens"].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ctx, _ = model.context(tokens)
                xs = torch.stack([model.sample(ctx) for _ in range(a.k)])          # (k, B, 4)
            px = ((xs.float().clamp(-1, 1) + 1) / 2 * CAM.res).cpu().numpy()
            for i in range(xs.shape[1]):
                g = CAM.unproject(px[:, i, 2:], TABLE_Z + CYL_HEIGHT / 2)[:, :2]
                spread.append(float(100 * np.sqrt(g.var(0).sum())))
                multi.append(len({snap(ds, int(b["pair"][i]), int(b["half_i"][i]), px[j, i, :2]) for j in range(a.k)}) > 1)
    res["goal_spread_cm"] = {"median": float(np.median(spread)), "p90": float(np.percentile(spread, 90)), "max": float(np.max(spread))}
    res["pick_on_several_cylinders"] = float(np.mean(multi))
    print(f"spread of the goal over {a.k} draws (cm): median {res['goal_spread_cm']['median']:.2f}, 90th percentile {res['goal_spread_cm']['p90']:.2f}; "
          f"queries whose draws pick more than one cylinder {res['pick_on_several_cylinders']:.3f}", flush=True)
    (Path(a.ckpt).parent / f"flowsamples_{Path(a.data).name.replace('rel_', '')}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
