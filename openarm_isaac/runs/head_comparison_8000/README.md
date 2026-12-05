# Recorded relational head comparison

Nine checkpoints: pointer/regression/flow, each with training seeds 0, 1 and 2.
All models received 8000 updates; best checkpoints were selected by validation
both_obj_ok, with the latest checkpoint winning ties. The independent rel_test
split contains 300 pairs. The same 300 pairs are reused across seeds.

These are offline decisions, not physics task success rates. Timing starts from
cached DINOv2 tokens and includes the policy and coordinate decoding, excluding
image loading, visual encoding, device transfers and robot execution.
Per-checkpoint timing uses batch 1, 20 warmups, 100 iterations, 16 fixed examples.
Reported latency is the mean of the three per-checkpoint medians. Error bars use
sample standard deviation across training seeds, not confidence intervals.

Hardware: NVIDIA A100-PCIE-40GB. PyTorch: 2.10.0+cu126.
Flow uses 10 Euler steps, a Gaussian start and evaluation seed 0. Three training
seeds do not characterize variation across multiple inference-noise seeds.

summary.json contains aggregates; runs.csv contains all nine runs; results.json
contains the per-run evaluations and timing metadata. protocol.json records the
original experiment source hashes, dataset/checkpoint hashes and conditions.
Absolute project paths were converted to relative paths; checkpoint_absolute
duplicates were removed. Unmodified raw reports remain outside Git.

Model and evaluation source is preserved from the recorded experiment. The
shared Slurm HF cache default is made project-relative for portability.
Weights and datasets are not embedded. The release setup is in ../../SETUP.md.

## Physical evaluation records

The same 50 scene pairs were used for all nine policies and the scripted control.
physics_summary.json contains the aggregate and per-run results.
physics_episodes.json contains their individual decisions and physical outcomes.
Join each episode's scene_sha256 to physics_scene_manifest.json for the complete
geometry. checkpoint_manifest.json records the nine weight files and hashes.
In physics, Flow uses a zero start and 10 Euler steps. In the offline evaluation
above, Flow uses a Gaussian start and 10 Euler steps.
