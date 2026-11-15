# Running the baseline from a fresh clone

Use Linux with an NVIDIA RTX GPU. The tested simulator machine runs Ubuntu 24.04,
Python 3.12, NVIDIA driver 580, a 16 GB RTX 4090 Laptop GPU and 31 GB RAM.
The simulator workflow is not tested on macOS or a CPU-only machine. Run training
and simulation separately to avoid exhausting RAM. Install `git`, GitHub CLI (`gh`),
`uv`, and a working NVIDIA driver first; `nvidia-smi` should succeed.

## Clone and create environments

The repository and release are private: the owner must add your GitHub account as
a collaborator, and you must accept the invitation and authenticate `gh`.

```bash
gh auth login
gh repo clone mohamedsobhi777/openarm-one-shot-imitation
cd openarm-one-shot-imitation
uv python install 3.12
uv venv --python 3.12 scene/.venv-isaac
uv pip install --python scene/.venv-isaac/bin/python \
  --extra-index-url https://pypi.nvidia.com \
  -r openarm_isaac/requirements-isaac-lock.txt
uv venv --python 3.12 openarm_isaac/train/.venv
uv pip install --python openarm_isaac/train/.venv/bin/python \
  -r openarm_isaac/train/requirements-lock.txt
```

These requirements are snapshots of the working environments. They are specific
to the tested Linux/CUDA setup, not portable cross-platform lockfiles. The training
`pyproject.toml` is also supplied, but `uv sync` alone resolves versions anew because
that directory has no committed `uv.lock`.

The simulator launcher accepts the NVIDIA EULA through environment variables.
Review NVIDIA's terms before running it. The first launch downloads extensions and
robot USD assets from NVIDIA; the visual encoder downloads DINOv2 ViT-S/14 with
registers through timm. Internet access is required for those first downloads.
Neither the Isaac Sim installation nor third-party weights/assets are bundled.

## Download a trained policy

From the repository root:

```bash
mkdir -p artifacts/baseline-v1
gh release download baseline-v1 --dir artifacts/baseline-v1 \
  --pattern checkpoints.tar.gz --pattern SHA256SUMS --pattern manifest.json
(cd artifacts/baseline-v1 && sha256sum --check --ignore-missing SHA256SUMS)
tar -xzf artifacts/baseline-v1/checkpoints.tar.gz
```

The archive installs `best.pt` and the original matching `config.json` under:

- `openarm_isaac/runs/gate_m1_ptr_s0/`: relational placement, 8,000 training steps,
  demonstration pointer and appearance match; checkpoint used for the 84/100 run.
- `openarm_isaac/runs/sort_m4_s0/`: sorting, 15,000 steps, P+G+D+R+S+N;
  checkpoint used for the 35/50 run.

The original configs contain the training machines' absolute paths for provenance.
Evaluation takes the checkpoint and dataset paths explicitly; do not recreate
those absolute directories. Use the commands below with your clone's paths.
Checkpoints are trusted project artifacts; the evaluators load them with PyTorch
`weights_only=False`.

## Simulator smoke run

No training datasets or token caches are needed for these commands. They sample
new scenes, render observations, and encode images online. From the repo root:

```bash
openarm_isaac/run_isaac.sh openarm_isaac/scripts/expert_check.py 1 3
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy.py \
  openarm_isaac/runs/gate_m1_ptr_s0/best.pt 1 100 --modes informative \
  --out /tmp/openarm-rel-smoke.json
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_sort.py \
  openarm_isaac/runs/sort_m4_s0/best.pt 1 100 --modes informative \
  --out /tmp/openarm-sort-smoke.json
```

For the reported seed-0 evaluations, use 100 relational episodes and 50 sorting
episodes with seed 100. A one-episode smoke run only checks execution; it is not an
accuracy estimate. These policies select picks/destinations; a scripted controller
executes motion, and privileged object positions resolve the selected pick.

## Offline evaluation and training data

Release assets `data-<split>.tar.gz` contain the exact saved images, masks, indexes,
and auxiliary label files. `cache-<split>.tar.gz*` contains optional frozen features:
`tokens_pool2/` for relational data and `tokens/` for sorting. The older unpooled
relational caches are omitted because these released checkpoints do not use them.

Download all datasets and available caches if you want the full baseline bundle:

```bash
gh release download baseline-v1 --dir artifacts/baseline-v1 \
  --pattern 'data-*' --pattern 'cache-*'
(cd artifacts/baseline-v1 && sha256sum --check --ignore-missing SHA256SUMS)
for archive in artifacts/baseline-v1/data-*.tar.gz artifacts/baseline-v1/cache-*.tar.gz; do
  [ -f "$archive" ] && tar -xzf "$archive"
done
for first in artifacts/baseline-v1/*.tar.gz.part-000; do
  [ -f "$first" ] || continue
  prefix="${first%.part-000}"
  cat "$prefix".part-* | tar -xz
done
```

All archives extract relative to the repository root. Split archives must have all
parts downloaded; their SHA-256 checksums cover each part. You may download only
`data-rel_test*` + `cache-rel_test*` or `data-sort_test*` + `cache-sort_test*` for the
corresponding offline evaluation. For retraining, add train and validation splits.
The supplementary `sort_test2`, `sort_test3`, and `sort_held` splits contain images
but no precomputed caches; generate them before offline evaluation:

```bash
cd openarm_isaac/train
for split in sort_test2 sort_test3 sort_held; do
  env -u PYTHONPATH .venv/bin/python -m icl.cache_sort_tokens ../data/$split
done
env -u PYTHONPATH .venv/bin/python -m icl.eval_ckpt \
  ../runs/gate_m1_ptr_s0/best.pt ../data/rel_test --name teammate_test
env -u PYTHONPATH .venv/bin/python -m icl.eval_sort_ckpt \
  ../runs/sort_m4_s0/best.pt ../data/sort_test --name teammate_test
```

To retrain the released variants with the downloaded datasets/caches, from
`openarm_isaac/train` (new output directories avoid overwriting released runs):

```bash
env -u PYTHONPATH .venv/bin/python -m icl.train ../data/rel_train ../data/rel_val \
  --out ../runs/reproduce_rel_s0 --tokens-dir tokens_pool2 --seed 0 \
  --steps 8000 --demo-pointer
env -u PYTHONPATH .venv/bin/python -m icl.train_sort ../data/sort_train ../data/sort_val \
  --out ../runs/reproduce_sort_s0 --seed 0 --steps 15000 \
  --demo-pointer --goal-given-pick --dest-pointer --rule-aug 0.5 \
  --joint-stop --app-context
```

The unfinished 3,000-pair sorting experiment is excluded from this baseline.
No saved rollout videos were available for this release. Report figures and
metrics remain in Git. See `ARTIFACTS.json` for asset sizes and checksums.

## Verification scope

Release archives are checked for integrity and the two checkpoints are validated
against their model definitions. Both models also passed CPU forward inference using
a fresh source clone and test samples extracted from the release archives. A fresh-environment Isaac Sim installation and
full GPU rollout have not been rerun as part of packaging; ongoing experiments
occupy the current machine. Report any installation failure with the command,
GPU/driver details, and log so the setup can be corrected for your machine.
