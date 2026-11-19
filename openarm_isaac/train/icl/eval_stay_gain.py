"""A sorting checkpoint with the gate of its stay pointer multiplied by a gain at evaluation (SortICLModel.stay_gain).

The gate lowers the pick evidence of a patch by log sigmoid(match with the moved objects - match with the left
objects). For a patch that matches a left object better this subtracts only the difference of the two matches, and
in the decision dumps of the models with the stay pointer and the loss on the match that is what most of the missing
stops are: the left object of the picked object's type matches better, and the pick stays above the stop. Here the
same weights are evaluated with the gate multiplied by each of several gains (1 = as trained), on a validation split
(to choose the gain) and on the evaluation splits, with the trainer's episode metric (icl.train_sort.evaluate).

python -m icl.eval_stay_gain <run>/best.pt [--gains 1,1.5,2,3,4] [--splits val,test,test2,test3,held]
    -> <run>/staygain.json: per split and gain, for every pair [every step right, an early stop, no stop after the
       last object, a wrong pick or goal]
"""
import argparse, json
from pathlib import Path
import torch
from .sort_data import SortStepDataset
from .sort_model import SortICLModel
from .train_sort import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--gains", default="1,1.5,2,3,4"); ap.add_argument("--splits", default="val,test,test2,test3,held")
    ap.add_argument("--data", default="../data")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    assert cfg.get("stay_pointer"), "the gate exists only with --stay-pointer"
    res = {"ckpt": str(a.ckpt), "step": ck["step"], "trained_gain": cfg.get("stay_gain", 1.0), "gains": [float(g) for g in a.gains.split(",")], "splits": {}}
    model = None
    for sp in a.splits.split(","):
        ds = SortStepDataset(Path(a.data) / f"sort_{sp}", split="all", cams=cams)
        if model is None:
            model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                                 demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False),
                                 dest_pointer=cfg.get("dest_pointer", False), joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                                 local_pick=cfg.get("local_pick", False), stay_pointer=True, type_match=cfg.get("type_match", False)).to(dev)
            model.load_state_dict(ck["model"])
        res["splits"][sp] = {}
        for g in res["gains"]:
            model.stay_gain = g
            _, rows = evaluate(model, ds, dev)
            by = {}
            for r in rows:
                by.setdefault(r["pair"], []).append(r)
            eps = {str(i): [bool(all(r["step_ok_set"] for r in rs)), bool(any((not r["stop"]) and r["stop_pred"] for r in rs)),
                            bool(any(r["stop"] and not r["stop_pred"] for r in rs)),
                            bool(any((not r["stop"]) and (not r["stop_pred"]) and not r["step_ok_set"] for r in rs))] for i, rs in by.items()}
            res["splits"][sp][f"{g:g}"] = eps
            print(f"{Path(a.ckpt).parent.name} {sp} gain {g:g}: {sum(e[0] for e in eps.values())}/{len(eps)} episodes right, early stop {sum(e[1] for e in eps.values())}, "
                  f"no last stop {sum(e[2] for e in eps.values())}, wrong pick or goal {sum(e[3] for e in eps.values())}", flush=True)
    (Path(a.ckpt).parent / "staygain.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
