# Relational prediction-head comparison

This contribution extends the existing frozen DINOv2 and demonstration-conditioned
Transformer policy. It preserves the pointer baseline and scripted executor and
adds two coordinate-output variants:
- regression: a joint four-coordinate action token, supervised with L1 loss;
- conditional rectified flow: the same coordinate action representation, trained
  by velocity matching and sampled by Euler integration from Gaussian noise.

The continuous variants add action-token cross-attention and have different
parameter counts. This compares complete model variants, not an isolated
parameter-matched change to the final layer. Demonstration-pointer supervision
and appearance matching remain in the shared context.

## Recorded experiment

Same relational training data, token cache, augmentation and 8000-update budget.
Three training seeds per variant. Validation both_obj_ok chooses best.pt;
testing uses the independent 300-pair rel_test split. Both_obj_ok means selecting
the correct object and predicting a goal within 2 cm. Object selection resolves
the predicted pick to the nearest annotated cylinder; pick-coordinate tolerance
is reported separately.

| Variant | Both correct (%) | Parameters | Policy median latency (ms) |
|---|---|---|---|
| pointer | 98.56 +/- 0.84 | 5170440 | 7.30 +/- 0.10 |
| regression | 90.44 +/- 12.80 | 6751751 | 7.80 +/- 0.08 |
| flow | 83.22 +/- 12.74 | 6827271 | 19.34 +/- 0.19 |

Values are means +/- sample standard deviation over three training seeds.
Timing is on A100 40GB, BF16, batch 1, warmup 20, iterations 100. It excludes
DINOv2 encoding, data loading/transfers and robot execution. Flow uses 10 steps
and one fixed inference-noise seed. Goal-error summaries average per-run medians.

In this implementation and training budget, pointer is most accurate, stable and
fastest. Regression and flow show substantial training-seed variation. This does
not establish a general limitation of flow matching. Future tuning must use
validation data and be distinguished from this fixed test comparison.

## Isaac Sim physical evaluation

Nine policies each execute the same 50 relational scene pairs. The scripted
control executes those 50 scenes once using the true object and goal, for 500
executions in total. The test scenes are shared across training seeds.

| Variant | Completed (seed 0 / 1 / 2) | Completion (%) | Correct decision (%) |
|---|---|---|---|
| pointer | 46/50 / 48/50 / 45/50 | 92.67 ± 3.06 | 99.33 ± 1.15 |
| regression | 48/50 / 35/50 / 45/50 | 85.33 ± 13.61 | 90.00 ± 12.49 |
| flow | 41/50 / 32/50 / 42/50 | 76.67 ± 11.02 | 83.33 ± 9.87 |

The scripted control completed 47/50 tasks.
The table reports mean ± sample SD across the three training seeds. A decision is
correct when the model picks the target object and predicts a goal within 2 cm.
The physical judge checks the final placement, uprightness, and movement of
other objects after the shared controller executes the decision.

Flow starts at zero and uses 10 Euler steps. Seed 0 Pointer ran on an RTX PRO 4000
Blackwell. The other models and control ran on an RTX 4090. Pointer achieved
the highest mean completion and smallest seed-to-seed spread in these runs.
This experiment uses newly trained models and a separate scene sequence from
the released baseline's 84/100 physics evaluation.

Use a Linux RTX machine with the Isaac Sim environment from [SETUP.md](SETUP.md).
From the repo root, set `CHECKPOINT` to a trained policy's `best.pt` and use a
fresh output filename. Replay the frozen scene manifest for each policy:

~~~bash
bash openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy_frozen_scenes.py \
  "$CHECKPOINT" 50 100 --modes informative \
  --scene-manifest openarm_isaac/runs/head_comparison_8000/physics_scene_manifest.json \
  --out physics-relational.json
~~~

For Flow, add `--flow-noise zero --flow-steps 10`. To generate the true-decision
control, run `eval_policy.py` with a Pointer checkpoint, `50 100` and
`--modes scripted` in a separate invocation. Compare the resulting scene hashes
against the manifest before comparing results.

Results and provenance: [recorded experiment](runs/head_comparison_8000/README.md).

## CPU verification

From openarm_isaac/train, using an environment with torch, numpy and Pillow:

~~~bash
python -m unittest discover -s tests -v
~~~

Tests use synthetic data and cover coordinate decoding, gradients, checkpoint
reload, legacy pointer/sorting interfaces, flow integration and repeatability,
evaluation RNG isolation and the train/eval/benchmark CLI paths.

## GPU reproduction

Prepare relational train/val/test and tokens_pool2 using [SETUP.md](SETUP.md).
Use a Slurm allocation and a compatible environment. The recorded environment
uses Python 3.12, torch 2.10.0+cu126 and BF16. From openarm_isaac/train:

~~~bash
export STEPS=8000
export SEEDS="0 1 2"
bash run_head_comparison.sh /path/to/rel_train /path/to/rel_val /path/to/rel_test /path/to/new_runs
~~~

The output directory must be new. Each model saves best.pt, last.pt, config and
learning curves, then evaluates and benchmarks best.pt. CUDA execution defaults
to BF16; choose a device/driver that supports the recorded setup.
Accuracy evaluation fixes eval_seed=0 and restores the training RNG state.

For cluster-specific resource requests, see [Slurm examples](../slurm/README.md).
