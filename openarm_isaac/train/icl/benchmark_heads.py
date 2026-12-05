"""Measure batch-one policy latency from cached DINOv2 tokens.

Image decoding, DINOv2 encoding, dataset access and device transfer are outside
these timings. Run every head on the same device and dataset.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import PairDataset
from .model import build_model, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--tokens-dir")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--flow-steps", type=int)
    parser.add_argument("--flow-noise", choices=["zero", "random"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.iterations, args.samples) < 1 or args.warmup < 0:
        parser.error("iterations and samples must be positive; warmup must be nonnegative")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = dict(checkpoint["config"])
    if args.flow_steps is not None:
        cfg["flow_steps"] = args.flow_steps
    if args.flow_noise is not None:
        cfg["flow_noise"] = args.flow_noise
    dataset = PairDataset(args.dataset_dir, cams=cfg["cams"].split(","),
                          tokens_dir=args.tokens_dir or cfg.get("tokens_dir", "tokens"),
                          rgb=cfg.get("rgb", False))
    if not len(dataset):
        parser.error("dataset has no evaluation samples")
    model = build_model(cfg, checkpoint["grids"], dataset.meta["dim"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    sample_ids = np.linspace(0, len(dataset) - 1, min(args.samples, len(dataset)), dtype=int)
    inputs = [{c: t.unsqueeze(0).to(device) for c, t in dataset[int(i)]["tokens"].items()}
              for i in sample_ids]

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16,
                                               enabled=device.type == "cuda"):
        for i in range(args.warmup):
            decode(model(inputs[i % len(inputs)]), dataset.grid, dataset.ppx)
        synchronize()
        for i in range(args.iterations):
            synchronize()
            start = time.perf_counter()
            decode(model(inputs[i % len(inputs)]), dataset.grid, dataset.ppx)
            synchronize()
            elapsed.append((time.perf_counter() - start) * 1000)
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "data": str(args.dataset_dir),
        "index_sha256": hashlib.sha256((args.dataset_dir / "index.jsonl").read_bytes()).hexdigest(),
        "head": cfg.get("action_head", "pointer"), "step": checkpoint["step"],
        "flow_steps": cfg.get("flow_steps", 10) if cfg.get("action_head") == "flow" else None,
        "flow_noise": cfg.get("flow_noise", "random") if cfg.get("action_head") == "flow" else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__, "batch": 1, "warmup": args.warmup,
        "iterations": args.iterations, "sample_ids": sample_ids.tolist(), "seed": args.seed,
        "cached_token_policy_ms": {
            "mean": float(np.mean(elapsed)), "median": float(np.median(elapsed)),
            "p95": float(np.percentile(elapsed, 95)), "std": float(np.std(elapsed)),
        },
        "excludes": ["image_loading", "vision_encoder", "device_transfer", "robot_execution"],
    }
    output = args.out or args.checkpoint.parent / "latency.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
