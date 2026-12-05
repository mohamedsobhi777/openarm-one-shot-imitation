"""Evaluate the nine fixed best checkpoints serially on one allocated GPU."""
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def aggregate(rows):
    result = {}
    for head in ("pointer", "regression", "flow"):
        group = [r for r in rows if r["head"] == head]
        result[head] = {}
        for metric in ("both_obj_ok_pct", "pick_obj_acc_pct", "pick_within_2cm_pct",
                       "goal_within_2cm_pct", "held_out_both_obj_ok_pct",
                       "goal_err_cm_median", "latency_median_ms", "latency_p95_ms"):
            values = [r[metric] for r in group if r[metric] is not None]
            result[head][metric] = {"n_runs": len(values),
                                    "mean": statistics.mean(values) if values else None,
                                    "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    return result


def run(root):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run through Slurm, not on the login node")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required")
    ready_path = root / "logs/test-data-ready.json"
    ready = json.loads(ready_path.read_text())
    data = root / "openarm_isaac/data/rel_test"
    if ready["status"] != "ready" or sha256(data / "index.jsonl") != ready["index_sha256"]:
        raise ValueError("Test data are not ready or the test index changed")
    manifest = json.loads((root / "slurm/formal8000_manifest.json").read_text())
    runs = manifest["runs"]
    expected = {(head, seed) for head in ("pointer", "regression", "flow") for seed in range(3)}
    if len(runs) != 9 or {(r["head"], r["seed"]) for r in runs} != expected:
        raise ValueError("Manifest must contain each head and seed exactly once")
    checksum_manifest = root / "openarm_isaac/runs/head_comparison_8000/checkpoint_manifest.json"
    published = json.loads(checksum_manifest.read_text())["runs"]
    expected_hashes = {(r["head"], r["seed"]): r["checkpoint_sha256"] for r in published}
    if len(published) != len(expected) or expected_hashes.keys() != expected:
        raise ValueError("Checkpoint checksum manifest must contain each head and seed exactly once")
    frozen = []
    for record in runs:
        checkpoint = (root / record["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
            raise ValueError(f"Invalid checkpoint: {checkpoint}")
        digest = sha256(checkpoint)
        if digest != expected_hashes[record["head"], record["seed"]]:
            raise ValueError(f"Checkpoint SHA-256 differs from the published manifest: {checkpoint}")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if (cfg.get("action_head", "pointer") != record["head"]
                or cfg["seed"] != record["seed"] or cfg["steps"] != 8000
                or ck["step"] != record["best_checkpoint_validation"]["step"]):
            raise ValueError(f"Checkpoint config differs from recorded run: {checkpoint}")
        frozen.append({**record, "checkpoint_absolute": str(checkpoint),
                       "checkpoint_sha256": digest})
        del ck
    result_root = root / "openarm_isaac/runs/comparison_results"
    result_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"test_job{os.environ['SLURM_JOB_ID']}_", dir=result_root))
    source_files = [root / "slurm/formal_evaluation.py", root / "slurm/formal8000_manifest.json", checksum_manifest,
                    *sorted((root / "openarm_isaac/train/icl").glob("*.py"))]
    protocol = {"status": "started", "slurm_job_id": os.environ["SLURM_JOB_ID"],
                "hostname": os.environ.get("HOSTNAME"), "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "test_index_sha256": ready["index_sha256"],
                "test_archive_sha256": ready["verified_archives"],
                "flow_steps": 10, "flow_noise": "random", "eval_seed": 0,
                "selection": "validation both_obj_ok; latest step wins ties",
                "benchmark": {"batch": 1, "warmup": 20, "iterations": 100, "samples": 16},
                "excludes": ["image_loading", "vision_encoder", "device_transfer", "robot_execution"],
                "source_sha256": {str(p.relative_to(root)): sha256(p) for p in source_files},
                "runs": frozen}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"RESULT_DIR={output}", flush=True)
    rows, detailed = [], []
    for i, record in enumerate(frozen):
        checkpoint = Path(record["checkpoint_absolute"])
        tag = f"test_{output.name}"
        print(f"EVALUATING {i + 1}/9 {record['head']} seed={record['seed']}", flush=True)
        command = [sys.executable, "-m", "icl.eval_ckpt", str(checkpoint), str(data),
                   "--name", tag, "--flow-steps", "10", "--flow-noise", "random", "--seed", "0"]
        subprocess.run(command, check=True, cwd=root / "openarm_isaac/train")
        latency_path = output / f"{record['head']}_s{record['seed']}_latency.json"
        subprocess.run([sys.executable, "-m", "icl.benchmark_heads", str(checkpoint), str(data),
                        "--flow-steps", "10", "--flow-noise", "random", "--seed", "0",
                        "--warmup", "20", "--iterations", "100", "--samples", "16",
                        "--out", str(latency_path)], check=True, cwd=root / "openarm_isaac/train")
        metrics = json.loads((checkpoint.parent / f"eval_{tag}.json").read_text())
        latency = json.loads(latency_path.read_text())
        if (sha256(checkpoint) != record["checkpoint_sha256"]
                or latency["checkpoint_sha256"] != record["checkpoint_sha256"]):
            raise ValueError("Checkpoint changed during evaluation")
        if sha256(data / "index.jsonl") != ready["index_sha256"]:
            raise ValueError("Test index changed during evaluation")
        a = metrics["all"]
        row = {"head": record["head"], "seed": record["seed"], "best_step": metrics["step"],
               "n_test": a["n"], "both_obj_ok_pct": 100 * a["both_obj_ok"],
               "pick_obj_acc_pct": 100 * a["pick_obj_acc"],
               "pick_within_2cm_pct": 100 * a["pick_within_2cm"],
               "goal_within_2cm_pct": 100 * a["goal_within_2cm"],
               "held_out_n": metrics["held_out"].get("n", 0),
               "held_out_both_obj_ok_pct": (100 * metrics["held_out"]["both_obj_ok"]
                                            if metrics["held_out"] else None),
               "goal_err_cm_median": a["goal_err_cm_median"],
               "latency_median_ms": latency["cached_token_policy_ms"]["median"],
               "latency_p95_ms": latency["cached_token_policy_ms"]["p95"],
               "parameters": latency["parameters"], "checkpoint_sha256": record["checkpoint_sha256"]}
        rows.append(row)
        detailed.append({"run": record, "evaluation": metrics, "latency": latency})
        (output / "partial_results.json").write_text(json.dumps(detailed, indent=2))
        print("RUN_RESULT " + json.dumps(row), flush=True)
    summary = {"status": "complete", "offline_only": True, "split": "rel_test",
               "n_training_seeds": 3, "flow_sampling_seeds": [0],
               "std_definition": "sample standard deviation across three training seeds",
               "runs": rows, "aggregate": aggregate(rows)}
    (output / "results.json").write_text(json.dumps(detailed, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    protocol["status"] = "complete"
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print("COMPARISON_COMPLETE " + str(output), flush=True)
    print("AGGREGATE " + json.dumps(summary["aggregate"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    run(parser.parse_args().project_root.resolve())
