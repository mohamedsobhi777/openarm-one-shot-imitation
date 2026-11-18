"""Dump what the sorting pathway points at, for figures. For every pair and every execution frame (the scene after
0..K own steps, as recorded): the pick pointer of each demonstration step (in the frame before the step), the
destination pointer (in the frame after it), the weights the picked query patch gives to the steps, and the decoded
pick and goal with the stop decision, the pick evidence (log-sum-exp and maximum of the pick logits) and the step
scored as in train_sort.evaluate (snapped object, valid pick, goal error). With the stay pointer also the patches it
marks in the last demo frame (probability above 0.5) and, for every object of the scene that has not been moved, its
match with the moved and with the left demonstration objects at the patch of its centre.
Runs on the CPU, one sample at a time.

python -m icl.dump_sort_pointers <ckpt> <data_dir> <out.json> <pair> [<pair> ...] | all
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from .camera import CAM, TABLE_Z
from .sort_data import HEIGHTS, PLACE_DZ, SortStepDataset
from .sort_model import SortICLModel, decode
from .train_sort import snap_object


def main():
    ckpt, data_dir, out_file, pairs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    torch.set_num_threads(4)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    ds = SortStepDataset(data_dir, split="all", cams=cams)
    model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                         demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                         joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                         local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False),
                         type_match=cfg.get("type_match", False), stay_gain=cfg.get("stay_gain", 1.0))
    model.load_state_dict(ck["model"]); model.eval()
    g = ds.grid
    pairs = list(range(len(ds.pairs))) if pairs == ["all"] else [int(x) for x in pairs]

    def centre(idx):   # pixel centre of a patch
        return [float((idx % g + 0.5) * ds.ppx), float((idx // g + 0.5) * ds.ppx)]

    res = {"ckpt": ckpt, "step": ck["step"], "data": Path(data_dir).name, "grid": g, "patch_px": float(ds.ppx), "pairs": {}}
    for i in pairs:
        p = ds.pairs[i]; K = len(p["demo"]["order"]); frames = []
        for j in range(len(p["execution"]["order"]) + 1):
            tokens, ids, valid = ds.frames_for(i, j)
            with torch.no_grad():
                o = model({c: t[None].float() for c, t in tokens.items()}, ids[None], valid[None])
            d = decode(o, g, ds.ppx)
            fr = {"j": j, "stop": bool(o["stop_logit"][0] > 0), "stop_logit": float(o["stop_logit"][0]),
                  "pick_px": d["pick"][0].tolist(), "goal_px": d["goal"][0].tolist()}
            # the pick evidence (what a stop decision could read) and the step scored as in train_sort.evaluate
            pl = o["pick_logits"][0].float(); ex = p["execution"]
            fr["pick_lse"] = float(torch.logsumexp(pl, -1)); fr["pick_max"] = float(pl.max())
            obj = snap_object(ex, j, d["pick"][0].numpy())
            fr["pick_obj"] = obj; fr["pick_valid"] = obj in ex["order"][j:]
            if fr["pick_valid"]:
                gxy = CAM.unproject(d["goal"][0].numpy(), TABLE_Z + PLACE_DZ + HEIGHTS[ex["objects"][obj]["kind"]] / 2)[:2]
                fr["goal_err_set_m"] = float(np.linalg.norm(gxy - np.array(ex["goals"][obj])))
            if "dptr_logits" in o:
                fr["pick_pointer_px"] = [centre(int(o["dptr_logits"][0, f].argmax())) for f in range(K)]
                fr["pick_pointer_prob"] = [float(o["dptr_logits"][0, f].softmax(-1).max()) for f in range(K)]
            if "gptr_logits" in o:
                fr["dest_pointer_px"] = [centre(int(o["gptr_logits"][0, f].argmax())) for f in range(K)]
                fr["dest_pointer_prob"] = [float(o["gptr_logits"][0, f].softmax(-1).max()) for f in range(K)]
                fr["step_weights"] = o["step_weights"][0, :K].tolist()
            if "sptr_logits" in o:
                pr = o["sptr_logits"][0].float().sigmoid()
                fr["stay_pointer_px"] = [centre(int(t)) for t in torch.nonzero(pr > 0.5)[:, 0]]
                fr["stay_pointer_prob"] = [float(pr[int(t)]) for t in torch.nonzero(pr > 0.5)[:, 0]]
                fr["objects"] = {}
                for n, ob in ex["objects"].items():     # objects not yet moved are where the first frame shows them
                    if n in ex["order"][:j]:
                        continue
                    t = ds.px_to_label(CAM.project([ob["xy"][0], ob["xy"][1], TABLE_Z + HEIGHTS[ob["kind"]] / 2]))[0]
                    fr["objects"][n] = {"outcome": ob["outcome"], "move_match": float(o["move_match"][0, t]), "stay_match": float(o["stay_match"][0, t]),
                                        "pick_logit": float(pl[t])}
            frames.append(fr)
        res["pairs"][str(i)] = {"held_out": bool(ds.held[i]), "family": p["family"], "instruction": p["execution"]["instruction"], "demo_order": p["demo"]["order"],
                                "demo_labels_px": [ds.pick_px[ds.rows[i]["demo"][f]].tolist() for f in range(K)],
                                "demo_goal_labels_px": [ds.goal_px[ds.rows[i]["demo"][f]].tolist() for f in range(K)],
                                "demo_left_px": [CAM.project([ob["xy"][0], ob["xy"][1], TABLE_Z + HEIGHTS[ob["kind"]] / 2]).tolist()
                                                 for ob in p["demo"]["objects"].values() if ob["outcome"] == "leave"],   # projected centres
                                "exec_order": p["execution"]["order"], "frames": frames,
                                "exec_labels_px": [ds.pick_px[ds.rows[i]["execution"][j]].tolist() for j in range(len(p["execution"]["order"]))]}
    with open(out_file, "w") as fh:
        json.dump(res, fh)
    print("wrote", out_file, "pairs", len(pairs))


if __name__ == "__main__":
    main()
