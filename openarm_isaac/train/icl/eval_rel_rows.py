"""Per-pair decisions of a relational checkpoint on a fixed split: the rows of icl.train.evaluate, which
icl.eval_ckpt does not keep. They allow a comparison pair by pair with decisions on other frames of the same pairs,
for instance fresh renders of the split's own pairs (scripts/rel_render_probe.py with the seed of the split).

python -m icl.eval_rel_rows <run>/best.pt ../data/rel_test [--name test] [--tokens-dir DIR]
    -> <run>/eval_<name>_rows.json: {"rows": [{"pair", "pick_obj_ok", "goal_err_m", ...}]}; a decision is right if
       pick_obj_ok and goal_err_m < 0.02
"""
import json, sys
from pathlib import Path

import torch

from .data import PairDataset
from .model import build_model
from .train import evaluate


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")][:2]
    ck_path, data_dir = Path(args[0]), args[1]
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else Path(data_dir).name
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    cfg = ck["config"]; cams = cfg["cams"].split(",")
    td = sys.argv[sys.argv.index("--tokens-dir") + 1] if "--tokens-dir" in sys.argv else cfg.get("tokens_dir", "tokens")
    ds = PairDataset(data_dir, split="all", cams=cams, tokens_dir=td, rgb=cfg.get("rgb", False))
    model = build_model(cfg, ck["grids"], in_dim=ds.meta["dim"]).cuda()
    model.load_state_dict(ck["model"])
    m, rows = evaluate(model, ds, "cuda", swaps=False)
    (ck_path.parent / f"eval_{name}_rows.json").write_text(json.dumps({"checkpoint": str(ck_path), "step": ck["step"], "data": str(data_dir), "tokens_dir": td, "all": m["all"], "rows": rows}))
    print(f"{ck_path.parent.name} {name}: {sum(r['pick_obj_ok'] and r['goal_err_m'] < 0.02 for r in rows)} of {len(rows)} decisions right; both_obj_ok {m['all']['both_obj_ok']:.4f}")


if __name__ == "__main__":
    main()
