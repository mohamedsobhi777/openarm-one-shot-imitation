"""Offline evaluation of a sorting checkpoint on one split, with demo controls.

1. The trainer's step and episode metrics (icl.train_sort.evaluate) with the pair's own demonstration, and the same
   metrics with no demonstration (the query frame stands in as the only demo frame).
2. First-frame decisions under three demonstrations: the pair's own, none, and a swapped one (the demonstration of
   another pair that shows every type in the scene but sorts at least one of them differently). A first-frame
   decision is right under a rule iff the rule sorts nothing and the model stops, or the model picks an object the
   rule sorts (nearest object to the predicted pick pixel) and its goal lies in that object's bin. A swap is
   "exclusive" when no decision is right under both rules, so following the swapped demo and keeping the pair's own
   rule cannot both happen.

python -m icl.eval_sort_ckpt <ckpt> <data_dir> [--name test]   -> <run>/eval_<name>.json, summary JSON on stdout
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .camera import CAM, TABLE_Z
from .sort_data import HEIGHTS, PLACE_DZ, SortStepDataset
from .sort_model import SortICLModel, decode
from .train_sort import collate, evaluate, in_bin, snap_object


class NoDemo(SortStepDataset):
    """The query frame itself is the only demonstration frame."""
    def frames_for(self, i, j, demo_rows=None, half="execution", demo_pair=None):
        return super().frames_for(i, j, demo_rows=[self.rows[i][half][j]], half=half)


class FirstFrame(SortStepDataset):
    """First execution frame of each pair in `demos`, shown with the demonstration of pair demos[i] (None: no demo)."""
    def __init__(self, root, demos: dict, **kw):
        super().__init__(root, **kw)
        self.demos = demos
        self.samples = [(i, "execution", 0) for i in demos]

    def frames_for(self, i, j, demo_rows=None, half="execution", demo_pair=None):
        d = self.demos[i]
        if d is None:
            return super().frames_for(i, j, demo_rows=[self.rows[i][half][j]], half=half)
        return super().frames_for(i, j, half=half, demo_pair=d)


def outcomes(ds, i, d):
    """object -> outcome ('A', 'B' or 'leave') in pair i's execution scene under the rule of pair d's demonstration."""
    ex = ds.pairs[i]["execution"]
    if d == i:
        return {n: o["outcome"] for n, o in ex["objects"].items()}
    a = ds.demo_assign[d]
    return {n: a[(o["colour"], o["kind"])] for n, o in ex["objects"].items()}


def decision_set(out):
    return {(n, b) for n, b in out.items() if b != "leave"}   # empty: the right decision is to stop


def right(pred, dset):
    return pred is None if not dset else pred in dset


@torch.no_grad()
def first_frame_preds(model, ds, dev):
    """pair -> None (stop) or (object, bin of the predicted goal: 'A', 'B' or 'none')."""
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=48, shuffle=False, collate_fn=collate, num_workers=2)
    preds = {}
    for b in dl:
        tokens = {c: t.to(dev) for c, t in b["tokens"].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(tokens, b["frame_ids"].to(dev), b["valid"].to(dev))
        out = {k: v.float() for k, v in out.items()}
        px = decode(out, ds.grid, ds.ppx)
        for k in range(len(b["pair"])):
            i = int(b["pair"][k])
            if out["stop_logit"][k] > 0:
                preds[i] = None; continue
            ex = ds.pairs[i]["execution"]
            obj = snap_object(ex, 0, px["pick"][k].cpu().numpy())
            g = CAM.unproject(px["goal"][k].cpu().numpy(), TABLE_Z + PLACE_DZ + HEIGHTS[ex["objects"][obj]["kind"]] / 2)[:2]
            preds[i] = (obj, "A" if in_bin(g, "A", 0.0) else "B" if in_bin(g, "B", 0.0) else "none")
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("data_dir"); ap.add_argument("--name", default="test"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--abstain-no-step", action="store_true", help="a demonstration without a step makes the model stop (SortICLModel.abstain_no_step)")
    ap.add_argument("--stay-gain", type=float, default=None, help="multiply the gate of the stay pointer by this at evaluation (default: as trained)")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]; cams = cfg["cams"].split(",")
    ds = SortStepDataset(a.data_dir, split="all", cams=cams)
    model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"],
                         n_spatial=cfg["n_spatial"],
                     demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                     joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                     local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False),
                     type_match=cfg.get("type_match", False), stay_gain=cfg.get("stay_gain", 1.0)).to(dev)
    model.load_state_dict(ck["model"]); model.abstain_no_step = a.abstain_no_step
    if a.stay_gain is not None:
        model.stay_gain = a.stay_gain
    res = {"ckpt": str(a.ckpt), "step": ck["step"], "data": a.data_dir, "abstain_no_step": a.abstain_no_step, "stay_gain": model.stay_gain}
    res["informative"], rows = evaluate(model, ds, dev)
    res["no_demo"], _ = evaluate(model, NoDemo(a.data_dir, split="all", cams=cams), dev)

    pairs = range(len(ds.pairs))
    rng = np.random.default_rng(a.seed)
    swaps, exclusive = {}, {}
    for i in pairs:
        types = {(o["colour"], o["kind"]) for o in ds.pairs[i]["execution"]["objects"].values()}
        own = outcomes(ds, i, i)
        cand = [d for d in pairs if d != i and types <= set(ds.demo_assign[d]) and outcomes(ds, i, d) != own]
        excl = [d for d in cand if not decision_set(own) & decision_set(outcomes(ds, i, d))]
        pool = excl or cand
        if pool:
            swaps[i] = int(pool[rng.integers(len(pool))]); exclusive[i] = bool(excl)
    kw = dict(split="all", cams=cams)
    p_own = first_frame_preds(model, FirstFrame(a.data_dir, {i: i for i in pairs}, **kw), dev)
    p_none = first_frame_preds(model, FirstFrame(a.data_dir, {i: None for i in pairs}, **kw), dev)
    p_swap = first_frame_preds(model, FirstFrame(a.data_dir, swaps, **kw), dev)
    own_sets = {i: decision_set(outcomes(ds, i, i)) for i in pairs}
    swap_sets = {i: decision_set(outcomes(ds, i, d)) for i, d in swaps.items()}
    held = {i: bool(ds.held[i]) for i in pairs}

    def rate(xs):
        return float(np.mean(xs)) if xs else None

    def swap_summary(ids):
        return {"n": len(ids), "follow": rate([right(p_swap[i], swap_sets[i]) for i in ids]),
                "keep": rate([right(p_swap[i], own_sets[i]) for i in ids]),
                "stop": rate([p_swap[i] is None for i in ids])}

    ff = {"n": len(pairs), "informative": rate([right(p_own[i], own_sets[i]) for i in pairs]),
          "informative_held_out": rate([right(p_own[i], own_sets[i]) for i in pairs if held[i]]),
          "no_demo": rate([right(p_none[i], own_sets[i]) for i in pairs]),
          "swap": swap_summary(list(swaps)), "swap_exclusive": swap_summary([i for i in swaps if exclusive[i]])}
    res["first_frame"] = ff
    run = Path(a.ckpt).parent
    (run / f"eval_{a.name}.json").write_text(json.dumps(res, indent=1))
    (run / f"eval_{a.name}_rows.json").write_text(json.dumps({"rows": rows, "swaps": swaps,
        "pred": {str(i): {"own": p_own.get(i), "none": p_none.get(i), "swap": p_swap.get(i)} for i in pairs}}))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
