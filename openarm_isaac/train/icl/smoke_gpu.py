"""Check forward/backward, checkpoint loading and decoding inside a GPU allocation.

The synthetic mode checks code execution. It produces no task-accuracy estimate.
With --data, a small batch is read from an existing cached relational dataset.
"""
import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import torch

from .action_heads import action_targets
from .model import build_model, decode, loss_fn
from .train import collate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--tokens-dir", default="tokens_pool2")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--tiny", action="store_true", help="small synthetic graph for local CPU checks")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not os.environ.get("SLURM_JOB_ID"):
        parser.error("GPU smoke must run inside a Slurm allocation")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable inside the allocation")
    if args.tiny and args.data is not None:
        parser.error("--tiny uses synthetic inputs; omit it for real cached data")
    if device.type == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(0)
    batch_size = 2
    if args.data is not None:
        from .data import PairDataset
        dataset = PairDataset(args.data, split="seen", max_pairs=batch_size,
                              tokens_dir=args.tokens_dir)
        if len(dataset) < batch_size:
            parser.error("The selected dataset has fewer than two seen pairs")
        batch = collate([dataset[i] for i in range(batch_size)])
        tokens = {cam: value.to(device) for cam, value in batch["tokens"].items()}
        grids = {cam: dataset.meta["cams"][cam]["grid"] for cam in dataset.cams}
        in_dim = dataset.meta["dim"]
        target_names = ("pick_idx", "goal_idx", "pick_off", "goal_off",
                        "demo_start_idx", "demo_end_idx")
        target = {name: batch[name].to(device) for name in target_names}
    else:
        grids = {"overhead": 2} if args.tiny else {"overhead": 16, "wrist_left": 8, "wrist_right": 8}
        in_dim = 8 if args.tiny else 384
        tokens = {cam: torch.randn(batch_size, 3, grid * grid, in_dim, device=device)
                  for cam, grid in grids.items()}
        cells = grids["overhead"] ** 2
        target = {name: torch.randint(cells, (batch_size,), device=device)
                  for name in ("pick_idx", "goal_idx", "demo_start_idx", "demo_end_idx")}
        target.update({name: torch.rand(batch_size, 2, device=device)
                       for name in ("pick_off", "goal_off")})
    cfg = {"d": 16 if args.tiny else 256, "n_cross": 1 if args.tiny else 4,
           "n_spatial": 1 if args.tiny else 2, "demo_pointer": True,
           "cams": ",".join(grids), "tokens_dir": args.tokens_dir,
           "flow_steps": 10, "flow_noise": "random"}
    report = {"smoke_only": True, "status": "running",
              "data_source": str(args.data) if args.data else "synthetic",
              "python": platform.python_version(), "torch": torch.__version__,
              "cuda_build": torch.version.cuda, "device": str(device),
              "config": cfg, "heads": []}
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(0)
        report["bf16_supported"] = torch.cuda.is_bf16_supported()
        if not report["bf16_supported"]:
            parser.error("Current training uses BF16; return the allocation log for precision selection")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for head in ("pointer", "regression", "flow"):
            torch.manual_seed(0)
            config = {**cfg, "action_head": head}
            model = build_model(config, grids, in_dim).to(device).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            losses = []
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    if head == "pointer":
                        output = model(tokens)
                    else:
                        output = model(tokens, action_target=action_targets(target, grids["overhead"]))
                loss, _ = loss_fn({key: value.float() for key, value in output.items()}, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in {head}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
                checkpoint = Path(temporary) / "smoke.pt"
                torch.save({"model": model.state_dict(), "config": config, "grids": grids}, checkpoint)
                saved = torch.load(checkpoint, map_location=device, weights_only=False)
                restored = build_model(saved["config"], saved["grids"], in_dim).to(device).eval()
                restored.load_state_dict(saved["model"], strict=True)
                with torch.no_grad():
                    torch.manual_seed(31)
                    first = decode(model(tokens), grids["overhead"], 448 / grids["overhead"])
                    torch.manual_seed(31)
                    second = decode(restored(tokens), grids["overhead"], 448 / grids["overhead"])
                for name in ("pick", "goal"):
                    torch.testing.assert_close(first[name], second[name])
                    if first[name].shape != (batch_size, 2) or not torch.isfinite(first[name]).all():
                        raise RuntimeError(f"Invalid decoded {name} in {head}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            result = {"head": head, "losses": losses, "elapsed_seconds": time.perf_counter() - start,
                      "parameters": sum(parameter.numel() for parameter in model.parameters()),
                      "checkpoint_reload": "passed"}
            if device.type == "cuda":
                result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            report["heads"].append(result)
            print(json.dumps(result), flush=True)
            del model, restored, optimizer, saved, output, loss, first, second
            if device.type == "cuda":
                torch.cuda.empty_cache()
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        temporary_output = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary_output.write_text(json.dumps(report, indent=2))
        temporary_output.replace(args.out)
    print("Smoke report", args.out)


if __name__ == "__main__":
    main()
