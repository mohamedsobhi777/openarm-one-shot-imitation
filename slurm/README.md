# Reproducible Slurm helpers

Configure paths and scheduler resources for your own cluster. Account, QoS,
partition and time limits are supplied to sbatch, not embedded in these files.
Do not run GPU training, benchmarking or rendering on a login node.

From the repository root:

~~~bash
export PROJECT_ROOT=/absolute/path/to/project
export PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
export TRAIN_DIR="$PROJECT_ROOT/openarm_isaac/data/rel_train"
export VAL_DIR="$PROJECT_ROOT/openarm_isaac/data/rel_val"
export RUN_ROOT="$PROJECT_ROOT/openarm_isaac/runs/head_comparison"
export STEPS=8000 BATCH_SIZE=32 DATA_WORKERS=0
mkdir -p logs
~~~

prepare_python.sh reuses the existing root .venv or creates Python 3.12 under
the project. install_training_deps.sh installs the recorded CUDA 12.6 PyTorch
environment; verify its suitability for your driver/device before using it.
Set HF_HOME explicitly when a cluster provides a shared model cache; otherwise
common.sh uses a project-relative cache. ENV_SETUP may point to a site module
setup script.

train_heads.sbatch maps array 0-2 to pointer, 3-5 to regression, 6-8 to flow;
each group uses seeds 0, 1, 2. Submit only the subset allowed by your quota.
For example, after replacing the partition placeholder and adding site options:

~~~bash
sbatch --partition=YOUR_GPU_PARTITION --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 --array=0,3,6%3 slurm/train_heads.sbatch
~~~

evaluate_head.sbatch takes CHECKPOINT and EVAL_DIR and runs fixed-seed evaluation
plus cached-token policy timing. Run variants serially on the same device.

prepare_train_data.py and prepare_test_data.py verify official release archives
against openarm_isaac/ARTIFACTS.json before unpacking the expected layouts.

formal8000_manifest.json identifies the nine checkpoints from the recorded study.
formal_evaluation.sbatch checks all nine files against the SHA-256 values in
`openarm_isaac/runs/head_comparison_8000/checkpoint_manifest.json` before scoring.
For a fresh training and evaluation run, use run_head_comparison.sh. To use the
formal evaluator for a separate retrained study, supply that study's paths and
selected validation steps in the run manifest and its hashes in the checksum manifest.

The scripts request no account or GPU allocation until explicitly submitted.
No cluster driver diagnostics or personal support requests are included here.
