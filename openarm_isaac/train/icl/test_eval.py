"""Offline test-set evaluation of every run in a runs directory (best checkpoint), seen vs held-out combos."""
import json, sys
from pathlib import Path
import torch
from .data import PairDataset
from .model import ICLModel
from .train import evaluate

runs, test_dir = Path(sys.argv[1]), sys.argv[2]
out = {}
for ck_path in sorted(runs.glob("*/best.pt")):
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    cfg = ck["config"]; cams = cfg["cams"].split(",")
    ds = PairDataset(test_dir, split="all", cams=cams)
    model = ICLModel(in_dim=ds.meta["dim"], d=cfg["d"], grids=ck["grids"], n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"], diff_tokens=cfg.get("diff_tokens", False), pick_head=cfg.get("pick_head", "linear")).cuda()
    model.load_state_dict(ck["model"])
    m, rows = evaluate(model, ds, "cuda")
    out[ck_path.parent.name] = {"step": ck["step"], "n_train": cfg.get("max_pairs"), **m}
    json.dump(rows, open(ck_path.parent / "test_rows.json", "w"))
print(json.dumps(out, indent=1))
