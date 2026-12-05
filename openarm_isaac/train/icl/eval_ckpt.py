"""Score any relational prediction head on a fixed split with the existing metrics."""
import argparse
import json
from pathlib import Path

import torch

from .data import PairDataset
from .model import build_model
from .train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--tokens-dir")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--flow-noise", choices=["zero", "random"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    ck = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    cfg = dict(ck["config"])
    if args.flow_steps is not None:
        cfg["flow_steps"] = args.flow_steps
    if args.flow_noise is not None:
        cfg["flow_noise"] = args.flow_noise
    dataset = PairDataset(args.dataset_dir, split="all", cams=cfg["cams"].split(","),
                          tokens_dir=args.tokens_dir or cfg.get("tokens_dir", "tokens"),
                          rgb=cfg.get("rgb", False))
    model = build_model(cfg, ck["grids"], in_dim=dataset.meta["dim"]).to(args.device)
    model.load_state_dict(ck["model"])
    metrics, rows = evaluate(model, dataset, args.device, eval_seed=args.seed)
    result = {"checkpoint": str(args.checkpoint), "step": ck["step"],
              "data": str(args.dataset_dir), "inference_config": cfg,
              "seed": args.seed, **metrics}
    name = args.name or args.dataset_dir.name
    (args.checkpoint.parent / f"eval_{name}.json").write_text(json.dumps(result, indent=1))
    (args.checkpoint.parent / f"eval_{name}_rows.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps({"step": ck["step"], "all": metrics["all"],
                      "held_out": metrics["held_out"], "swap": metrics.get("swap")}))


if __name__ == "__main__":
    main()
