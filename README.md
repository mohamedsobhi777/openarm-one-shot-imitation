# One-Shot In-Context Imitation on a Bimanual OpenArm

ISDN5240 RoboFab course project (HKUST). Team: Mohamed Sobhy Mohamed Morsi, Hongyi Chen, Qiuxiao Feng.

Can a compact policy carry out a manipulation task after seeing **one demonstration**, in a rearranged scene, without
any parameter update? This repository holds the whole pipeline on a bimanual OpenArm in Isaac Sim 6.1: scene and
scripted expert, demonstration/execution pair generators, frozen-encoder in-context decision models, offline
diagnostics and closed-loop evaluation in the simulator. The report is written on Overleaf; its LaTeX source is
mirrored in `ISDN5240_Final_Report/`.

Start with [the fresh-clone setup and release download guide](openarm_isaac/SETUP.md).
Trained checkpoints, datasets and optional feature caches are distributed through the private
[`baseline-v1` release](https://github.com/mohamedsobhi777/openarm-one-shot-imitation/releases/tag/baseline-v1).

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

Options of the sorting model (`icl.train_sort`), with the letters used in the report: `--demo-pointer` (P, pointer
to each demonstrated object and appearance match), `--goal-given-pick` (G), `--dest-pointer` (D, pointer to where
each demonstrated object was put), `--rule-aug 0.5` (R, frames relabelled under other demonstrated rules),
`--joint-stop` (S, stopping is one more class in the softmax over the patches), `--app-context` (N, the appearance
embedding reads the neighbouring patches). The last model of the report uses all six for 15000 steps. Later
variants: `--stay-pointer` (K, a third pointer to the objects the demonstration left on the table; a patch that
matches one of them better than any moved object loses pick evidence), `--balance-stop` (B, loss weights that make
stopping and going on weigh the same for every pair of counts), `--local-pick` (L, a diagnostic), and `--max-pairs N`
for the data-size runs. `data/sort_train3k` is the training set extended to 3000 pairs (2146 with seen rules).
The training runs of the report were executed on Colab GPUs: `[TRAIN=sort_train3k] train/colab_sort_queue3.sh
<jobs file>` on the VM (the job files `train/colab_sort_jobs_*.txt` hold the exact options of every run),
`colab_sync.sh` on the laptop to copy the outputs and release the runtime when the queue has ended.

Closed-loop evaluation of a checkpoint in the simulator (modes: informative, no_demo, final_only, wrong_demo, switch,
switch_obj, scripted = the expert executes the true decision):

```bash
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy.py openarm_isaac/runs/gate_m1_ptr_s0/best.pt 100 0
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_sort.py openarm_isaac/runs/sort_m4_s0/best.pt 50 100 --modes informative
openarm_isaac/isaac_queue4.sh full openarm_isaac/runs/sort_m4_s0/best.pt   # sorting: informative, rule switch, controls
```

`eval_sort.py` has the same controls for sorting plus `switch` (the same scene executed under two demonstrated
rules) and `physics_demo` (the demonstration is executed by the scripted expert instead of rendered by teleporting;
`eval_policy.py` has the same mode for the relational task).

Tables and figures of the report are generated from the run files (system Python with numpy and matplotlib):

```bash
cd openarm_isaac/train
python3 figs/tables.py sort test                 # offline sorting table; also: main, closed, sortclosedcmp, sortswitch,
python3 figs/tables.py sortpaired sort_m2_s0 sort_m4_s0   # sortseeds, sorterrors, sortpicks (see the docstring)
python3 figs/fig_sort_errors.py /tmp/sort_errors.png test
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
  in 8000 steps (follows 0.99, held-out combinations 0.98).
- Relational task, test split: three seeds of the pointer-and-match model are right in 99% of the queries (97% on
  held-out combinations). Closed loop under physics (`scripts/eval_policy.py`): 84 of 100 tasks completed with an
  informative demonstration, the decision right in 96; the scripted executor given the true decision completes 94;
  20% without a demonstration, none with the demonstration of another task; shown one scene with two different
  cylinders moved, the robot moves the demonstrated one in 199 of 200 executions.
- Sorting (several objects, a rule to infer, a stop decision), test split of 150 pairs, episodes with every step
  right: plain model 0.30; with the pathway for the object (P + G) 0.53 in each of three seeds, but the bin is still
  chosen from the scene; with a second pointer to where each demonstrated object was put and rule relabelling
  (D + R) 0.63; with a stop decision that competes with the pick evidence and an appearance embedding that reads the
  neighbouring patches (S + N) 0.78 over three seeds. What is left is the stop decision: early stops occur only when
  one object is left to sort, and missing stops mostly where the rule leaves three objects.
- Three more sorting splits, rendered after the last model was trained (`data/sort_test2`, `sort_test3`, and
  `sort_held` with held-out rules only), keep the order of the models and the level of the last one: 0.78, 0.76 and
  0.81 on the three ordinary splits over three seeds, 0.72 with held-out rules only
  (`figs/tables.py sortsplits <seed groups>`). Held-out rules are lower (0.72 of 268 episodes against 0.81 of 332),
  mostly because they sort more types; at an equal number of types an unseen assignment costs 2 to 7 points
  (`figs/tables.py sortheld test,test2,test3,held <runs>`).
- The stop errors that remain follow two counts, the steps of the demonstration and the objects already sorted. In
  the training samples this pair of numbers alone gives the stop label of 0.85 of the samples
  (`python -m icl.sort_label_prior`), and the model's early and missing stops follow those shares cell by cell
  (`figs/tables.py sortprior`). A model whose pick and stop read single patches (`--local-pick`) makes the same
  errors, because one frozen patch token already tells how many objects are in the bins (`figs/probe_context.py`:
  0.82 against 0.35 for the majority class). The counts are not the whole account: the model goes on after the last
  object almost only where an object that must stay shares its colour or its size with a moved demonstration object
  (a half match; 0.02, 0.09 and 0.24 of the final frames with none, one, two or more; `figs/tables.py sortstopwhy`).
- The last sorting model needs its data: 0.56, 0.69, 0.80 and 0.85 of 450 test episodes with 270, 541, 1082 and 2146
  training pairs (383 and 382 episodes for two seeds on the 2146; `figs/tables.py sortsize`).
- Two remedies for the stop errors (`figs/tables.py sortnew`, `sortcompare`, `sortprior`, `sortstaycheck`).
  Balancing the counts out of the loss (`--balance-stop`) makes the errors follow the counts less but not fewer
  (503 against 504 of 600 episodes). A pointer to the objects the demonstration left (`--stay-pointer`) raises the
  episodes right on the three ordinary splits from 361 to 395 of 450 with the 1082 pairs and from 383 to 410 with the
  2146 (0.88 and 0.91; one seed each). It marks every left object and removes most wrong picks and early stops; the
  model still goes on where a half match looks to the embedding almost as much like the moved type as like its own.
- What is still picked after the last object (`figs/tables.py sorthalfpick test,test2,test3,held <runs>`, from the
  decision dumps `runs/<run>/pointers_<split>.json`): almost never an object that shares nothing with a moved one,
  0.04 to 0.06 of those of the same size and another colour (orange beside yellow: 0.20 to 0.25), 0.10 to 0.17 of
  those of the same colour and the other size, 0.19 to 0.29 of those that share the colour with one moved object and
  the size with another. The frozen tokens are not the limit (`figs/probe_appearance.py`, numpy on the cached
  tokens): a linear read of the token at an object's centre and its eight neighbours gets the colour of 0.997 and the
  size of 0.999 of the test objects, and a rule that gives every object the outcome of the moved demonstration object
  of its read type is right for every object in 147 of 150 test pairs (the best model: 135 episodes).
- Closed-loop sorting (`scripts/eval_sort.py`, 50 episodes, scripted ceiling 46): 22 completed with P + G (13 with an
  object in the wrong bin), 29 with D + R (no wrong bin), 35 with all six changes, and 38 with the pointer to the
  left objects as well (trained on the 2146 pairs; 5 episodes gained and 2 lost against the 35, which 50 episodes do
  not tell apart). Rule switch, the same scene executed under two demonstrated
  rules: both executions right in 7, 12 and 24 of 50 pairs for the three models; the last model completes nothing
  without a demonstration (0 of 30).
- A demonstration that the scripted expert really executed under physics serves at least as well as a rendered
  one: 46 against 45 of 50 relational tasks, 38 against 31 of 50 sorting episodes over two seeds
  (`figs/tables.py physdemo`, `sortphysdemo`).
