"""Dump what the sorting pathway points at, for figures. For every pair and every execution frame (the scene after
0..K own steps, as recorded): the pick pointer of each demonstration step (in the frame before the step), the
destination pointer (in the frame after it), the weights the picked query patch gives to the steps, and the decoded
pick and goal with the stop decision. Runs on the CPU, one sample at a time.

python -m icl.dump_sort_pointers <ckpt> <data_dir> <out.json> <pair> [<pair> ...]
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from .sort_data import SortStepDataset
from .sort_model import SortICLModel, decode


def main():
    ckpt, data_dir, out_file, pairs = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
    torch.set_num_threads(4)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    ds = SortStepDataset(data_dir, split="all", cams=cams)
    model = SortICLModel(in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                         demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                         joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False))
    model.load_state_dict(ck["model"]); model.eval()
    g = ds.grid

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
            if "dptr_logits" in o:
                fr["pick_pointer_px"] = [centre(int(o["dptr_logits"][0, f].argmax())) for f in range(K)]
                fr["pick_pointer_prob"] = [float(o["dptr_logits"][0, f].softmax(-1).max()) for f in range(K)]
            if "gptr_logits" in o:
                fr["dest_pointer_px"] = [centre(int(o["gptr_logits"][0, f].argmax())) for f in range(K)]
                fr["dest_pointer_prob"] = [float(o["gptr_logits"][0, f].softmax(-1).max()) for f in range(K)]
                fr["step_weights"] = o["step_weights"][0, :K].tolist()
            frames.append(fr)
        res["pairs"][str(i)] = {"family": p["family"], "instruction": p["execution"]["instruction"], "demo_order": p["demo"]["order"],
                                "demo_labels_px": [ds.pick_px[ds.rows[i]["demo"][f]].tolist() for f in range(K)],
                                "demo_goal_labels_px": [ds.goal_px[ds.rows[i]["demo"][f]].tolist() for f in range(K)],
                                "exec_order": p["execution"]["order"], "frames": frames,
                                "exec_labels_px": [ds.pick_px[ds.rows[i]["execution"][j]].tolist() for j in range(len(p["execution"]["order"]))]}
    with open(out_file, "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", out_file, "pairs", len(pairs))


if __name__ == "__main__":
    main()
