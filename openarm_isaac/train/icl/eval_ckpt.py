"""Re-score a checkpoint on a fixed split with the current metrics and swap tests; writes <run>/eval_<split>.json.

Usage: python -m icl.eval_ckpt <checkpoint.pt> <dataset_dir> [--name val] [--tokens-dir DIR]
(--tokens-dir overrides the config, for checkpoints trained before the config recorded it.)
"""
import json, sys
from pathlib import Path

import torch

from .data import PairDataset
from .model import build_model
from .train import evaluate

args = [a for a in sys.argv[1:] if not a.startswith("--")][:2]
ck_path, data_dir = Path(args[0]), args[1]
name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else Path(data_dir).name
ck = torch.load(ck_path, map_location="cuda", weights_only=False)
cfg = ck["config"]; cams = cfg["cams"].split(",")
td = sys.argv[sys.argv.index("--tokens-dir") + 1] if "--tokens-dir" in sys.argv else cfg.get("tokens_dir", "tokens")
ds = PairDataset(data_dir, split="all", cams=cams, tokens_dir=td, rgb=cfg.get("rgb", False))
model = build_model(cfg, ck["grids"], in_dim=ds.meta["dim"]).cuda()
model.load_state_dict(ck["model"])
m, rows = evaluate(model, ds, "cuda")
res = {"checkpoint": str(ck_path), "step": ck["step"], "data": str(data_dir), **m}
(ck_path.parent / f"eval_{name}.json").write_text(json.dumps(res, indent=1))
print(json.dumps({"step": ck["step"], "all": m["all"], "held_out": m["held_out"], "swap": m.get("swap")}))
