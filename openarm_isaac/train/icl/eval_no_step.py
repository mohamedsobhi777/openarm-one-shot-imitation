"""In how many frames does a sorting checkpoint stop when its demonstration shows no step?

Demonstrations without a step, each a single frame: the query frame itself (the "no demonstration" control of
icl.eval_sort_ckpt and scripts/eval_sort.py) and the last frame of the pair's demonstration (the "final image only"
control). The closed-loop control passes that last frame with the index it has in the full demonstration (1 to 4),
and so does "final_only" here; "final_only_id0" passes it with index 0, the index of a first frame, which is what
--nodemo-aug shows in training unless --nodemo-keep-id is set. For every frame of the execution of every pair of the
evaluation splits the stop decision is recorded (icl.train_sort.evaluate); counted are all frames and the first
frames, in which stopping means that nothing is moved.

python -m icl.eval_no_step <run>/best.pt [--splits test,test2,test3,held] [--data ../data]
    -> <run>/nostep.json: {"no_demo" | "final_only" | "final_only_id0": {"frames", "stops", "first_frames", "first_stops"}}
"""
import argparse, json
from pathlib import Path
import torch
from .sort_data import SortStepDataset, MAX_DEMO_FRAMES
from .sort_model import SortICLModel
from .eval_sort_ckpt import NoDemo
from .train_sort import evaluate


class FinalOnlyId0(SortStepDataset):
    """The last frame of the pair's demonstration is the only demonstration frame, with frame index 0."""
    def frames_for(self, i, j, demo_rows=None, half="execution", demo_pair=None):
        return super().frames_for(i, j, demo_rows=[self.rows[i]["demo"][-1]], half=half)


class FinalOnly(FinalOnlyId0):
    """The same frame with the index it has in the full demonstration, as scripts/eval_sort.py passes it."""
    def frames_for(self, i, j, demo_rows=None, half="execution", demo_pair=None):
        tokens, ids, valid = super().frames_for(i, j, half=half)
        ids[0] = min(len(self.rows[i]["demo"]), MAX_DEMO_FRAMES) - 1
        return tokens, ids, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--splits", default="test,test2,test3,held"); ap.add_argument("--data", default="../data")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    res = {"ckpt": str(a.ckpt), "step": ck["step"], "splits": a.splits.split(",")}; model = None
    for sp in res["splits"]:
        for name, cls in (("no_demo", NoDemo), ("final_only", FinalOnly), ("final_only_id0", FinalOnlyId0)):
            ds = cls(Path(a.data) / f"sort_{sp}", split="all", cams=cams)
            if model is None:
                model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                                     demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False),
                                     dest_pointer=cfg.get("dest_pointer", False), joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                                     local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False), type_match=cfg.get("type_match", False),
                                     stay_gain=cfg.get("stay_gain", 1.0)).to(dev)
                model.load_state_dict(ck["model"])
            _, rows = evaluate(model, ds, dev)
            r = res.setdefault(name, {"frames": 0, "stops": 0, "first_frames": 0, "first_stops": 0})
            r["frames"] += len(rows); r["stops"] += sum(bool(x["stop_pred"]) for x in rows)
            r["first_frames"] += sum(x["j"] == 0 for x in rows); r["first_stops"] += sum(bool(x["stop_pred"]) for x in rows if x["j"] == 0)
    (Path(a.ckpt).parent / "nostep.json").write_text(json.dumps(res))
    print(f"{Path(a.ckpt).parent.name}: " + "; ".join(f"{k}: stops in {res[k]['stops']}/{res[k]['frames']} frames, in {res[k]['first_stops']}/{res[k]['first_frames']} first frames" for k in ("no_demo", "final_only", "final_only_id0")), flush=True)


if __name__ == "__main__":
    main()
