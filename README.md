# One-Shot In-Context Imitation on a Bimanual OpenArm

ISDN5240 RoboFab course project (HKUST). Team: Mohamed Sobhy Mohamed Morsi, Hongyi Chen, Qiuxiao Feng.

Can a compact policy carry out a manipulation task after seeing **one demonstration**, in a rearranged scene, without
any parameter update? This repository holds the whole pipeline on a bimanual OpenArm in Isaac Sim 6.1: scene and
scripted expert, demonstration/execution pair generators, frozen-encoder in-context decision models, offline
diagnostics and closed-loop evaluation in the simulator. The report is written on Overleaf; its LaTeX source is
mirrored in `ISDN5240_Final_Report/`.

## Layout

| Path | Contents |
|---|---|
| `openarm_isaac/layout.py`, `kinematics.py`, `isaac_scene.py` | table layout, OpenArm inverse kinematics, scene, objects and cameras |
| `openarm_isaac/expert.py` | scripted pick-and-place expert under full physics (the execution ceiling) |
| `openarm_isaac/tasks.py`, `sorting.py`, `task_env.py` | relational placement and selective sorting tasks, judges, the task environment |
| `openarm_isaac/scripts/` | dataset generators, physics checks, closed-loop evaluators, probes (run through `run_isaac.sh`) |
| `openarm_isaac/train/icl/` | frozen DINOv2 token caches, datasets, models, training, offline evaluation and diagnostics |
| `openarm_isaac/out/`, `runs/`, `runs_old/` | logs, configs and metrics of every check and training run (checkpoints, datasets and images stay local) |
| `sim/` | the earlier MuJoCo/Franka prototype, kept for reference |
| `scene/render/` | render script for the pour preview scene |
| `ISDN5240_Final_Report/` | report source |

## Environments

- **Simulator**: Isaac Sim 6.1.0.0 from pip in `scene/.venv-isaac` (Python 3.12). Exact packages:
  `openarm_isaac/requirements-isaac-lock.txt`. The OpenArm model is the `openarm_bimanual.usd` shipped with Isaac Sim 6.1
  assets (v1 kinematics), loaded from NVIDIA's asset server.
- **Training**: `cd openarm_isaac/train && uv sync` (Python 3.12, torch, timm). Exact packages:
  `openarm_isaac/train/requirements-lock.txt`.
- Tested on one RTX 4090 Laptop GPU (16 GB), driver 580, 31 GB RAM, Ubuntu 24.04. Run the simulator and a training
  job one at a time: together they exhaust the RAM.
- If ROS 2 is sourced in the shell, its `PYTHONPATH` breaks Kit and pytest: `run_isaac.sh` unsets it, and training
  commands below use `env -u PYTHONPATH`.

## Reproduce

Simulator steps run from the project root through `openarm_isaac/run_isaac.sh <script> [args]`:

```bash
R=openarm_isaac/run_isaac.sh
$R openarm_isaac/scripts/expert_check.py 20 3                     # scripted pick-and-place, 20 episodes, seed 3
$R openarm_isaac/scripts/task_check.py 8 0                        # relational tasks with the judge
$R openarm_isaac/scripts/sort_check.py 12 0                       # sorting episodes under physics
$R openarm_isaac/scripts/gen_dataset.py openarm_isaac/data/rel_train 3000 1   # val: 300 pairs seed 2, test: 300 seed 3
$R openarm_isaac/scripts/gen_sort_dataset.py openarm_isaac/data/sort_train 1500 1
```

Token caches and training run from `openarm_isaac/train`:

```bash
P="env -u PYTHONPATH .venv/bin/python"
for s in rel_train rel_val rel_test; do $P -m icl.cache_tokens ../data/$s --out tokens_pool2 --overhead-grid 16; done
$P -m icl.cache_rgb ../data/rel_train --tokens-dir tokens_pool2       # cell colours, only for --rgb
$P -m icl.train ../data/rel_train ../data/rel_val --out ../runs/main_m1_s0 --tokens-dir tokens_pool2 --seed 0 --steps 8000 --demo-pointer
$P -m icl.eval_ckpt ../runs/main_m1_s0/best.pt ../data/rel_test --name test   # per-object metrics and swap tests
$P -m icl.state_oracle ../data/rel_train ../data/rel_val --out ../runs/oracle_s0 [--match]   # exact-state diagnostic
$P -m icl.train_sort ../data/sort_train ../data/sort_val --out ../runs/sort_m0_s0 --steps 20000 --seed 0   # sorting (token cache: tokens/)
$P -m icl.eval_sort_ckpt ../runs/sort_m0_s0/best.pt ../data/sort_test --name test   # sorting: no-demo and swapped-demo controls
```

Closed-loop evaluation of a checkpoint in the simulator (modes: informative, no_demo, final_only, wrong_demo, switch,
switch_obj, scripted = the expert executes the true decision):

```bash
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy.py openarm_isaac/runs/main_s0/best.pt 100 0
```

## Status

Every number below is traceable to a log or metrics file in this repository; the report has the details.

- The scripted expert succeeds in every physics check run so far (40/40 placements, 8/8 judged relational tasks,
  7/7 sorting episodes after three revisions).
- Fixed demonstration/execution pairs are memorised. Re-pairing demonstrations across scenes and augmenting labels
  makes the relation transfer: the goal follows a swapped demonstration's relation in 98% of validation queries.
- The same model, trained for up to 7000 steps, ignores **which object** the demonstration moved: its picks are at
  chance among the cylinders that can legally reach the goal, and a demonstration of another colour does not change
  the pick (`icl/diag.py` swap tests, now computed at every evaluation).
- A state oracle (`icl/state_oracle.py`, exact positions and colours) shows this is a learning-dynamics effect, not
  missing information: the plain Transformer learns the goal first and only later, abruptly, the object rule
  (pick loss 0.5 -> 0.01 between 10k and 14k steps), while an explicit pointer-and-match pathway learns it within 2000.
- Image model, validation (seed 0): the unchanged model at 20k steps also makes the late transition (both pick and
  goal right 0.95, follows a swapped demonstration 0.90); the pointer-and-match model (`--demo-pointer`) reaches 0.99
  in 8000 steps (follows 0.99, held-out combinations 0.98). Seeds, ablations, test split and closed-loop runs follow.
