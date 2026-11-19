# OpenArm One-Shot Imitation

**Teach a robot a placement or sorting rule with one demonstration.**

This project studies whether a compact visual policy can follow a demonstration in a
rearranged scene, without additional training at test time. It includes simulation,
data generation, training, and evaluation on a bimanual OpenArm in Isaac Sim.

[Get started](openarm_isaac/SETUP.md) · [Download models and data](https://github.com/mohamedsobhi777/openarm-one-shot-imitation/releases/tag/baseline-v1) · [Experiment details](openarm_isaac/EXPERIMENTS.md) · [Report source](ISDN5240_Final_Report/)

## What can it do?

| Task | Example | What the policy must infer |
|---|---|---|
| Relational placement | Put the red cylinder to the left of the cup. | Which object to move and its position relative to the reference object. |
| Selective sorting | Put some object types in tray A, others in tray B, and leave the rest. | The demonstrated sorting rule, destinations, and when to stop. |

The demonstration and execution scenes have different object arrangements. Tests
also change the demonstration while keeping the execution scene fixed, to check
whether the policy follows the example.

![A demonstration and a rearranged execution scene, with overhead and wrist-camera views](ISDN5240_Final_Report/figures/relational_pair.png)

## How it works

1. **Show an example.** A demonstration contains before/after images for placement,
   or a sequence of keyframes for sorting.
2. **Encode the images.** A frozen DINOv2 vision encoder extracts features from the
   overhead and wrist cameras.
3. **Read the demonstration.** A compact Transformer connects the example to the
   current scene. Explicit pointers identify demonstrated objects and destinations;
   appearance matching helps find the corresponding objects in the new scene.
4. **Act and repeat.** The policy predicts a pick, a destination, or a stop decision.
   A scripted controller executes the movement under physics.

This is **in-context imitation learning**: the model is trained across many
examples, then uses a new demonstration as context without updating its weights.
The approach draws on ICRT and related work; our implementation and experiments
focus on what helps a small model use that context reliably.

## Results at a glance

Offline evaluation checks predicted decisions on saved scenes. Simulation evaluation
checks whether the robot completes the task under physics. These measure different
parts of the pipeline.

| Evaluation | Result | Scope |
|---|---|---|
| Placement: correct object and destination offline | **99%** | Three training seeds; 97% on held-out combinations. |
| Placement: completed tasks under physics | **84 / 100** | Released seed-0 model; scripted executor with correct decisions: 94 / 100. |
| Sorting: every decision correct offline | **76–81%** | Three ordinary test splits, averaged over three seeds of the baseline variant. |
| Sorting: completed tasks under physics | **35 / 50** | Released seed-0 model; scripted executor with correct decisions: 46 / 50. |
| Sorting: every decision correct offline, later model with a pointer to objects left untouched and a loss that trains the object match directly | **94%** | Three ordinary test splits, two seeds each on the original and the expanded training set (421, 421, 424 and 421 of 450); 88% and 91–92% without that loss. Under physics the model trained on the original set completes **42 / 50** episodes and sorts the same scene under two demonstrated rules in 35 / 50 pairs (24 / 50 for the baseline); a second seed completes 40 / 50 and the model trained on the expanded set 39 / 50. |
| Sorting: every decision correct offline, later model whose pick reads the difference between an object's match with the moved and with the untouched demonstration objects | **96%** | Three ordinary test splits, two seeds (433 and 434 of 450, against 421 and 421 for the same seeds without this change; 574 and 576 against 557 and 559 of 600 episodes with the held-out-rule split, p = 0.003 and 0.006). On the expanded training set: 437 and 432 of 450, against 424 and 421 without this change. Not yet run under physics. |
| Sorting: later model with a pointer to objects left untouched | **37 / 50** and **38 / 50** | Original and expanded training set, one seed each; 35 and 29 without the pointer on the same sets (75 against 64 of 100 overall). Unlike the baseline, this model still moves one object when given no demonstration. |

**Measurement caveat (found 2026-11-17).** The "under physics" numbers above were measured with each rendered
frame encoded directly, whereas the models were trained on tokens of JPEG-compressed frames. On identical renders,
the sorting decisions of the nine later models tested (those with the pointer to untouched objects) are 3 to 7
points better once the frames are compressed the same way (final model: 94% against 86% of 600 rendered episodes,
which is its offline level), and for the models with the loss on the object match two renders of the same scene then
disagree half as often. The two earliest models, whose errors are of another kind, gain nothing measurable. Repeated under physics with compressed frames, the final sorting model completes
**44 / 50** episodes (42 before), the model with the pointer to untouched objects 41 / 50 (37 before), the
baseline 31 / 50 (35 before) and the model that learned to abstain 43 / 50 (38 before); 50 episodes do not separate
any of them from its first run, but the gain from that pointer is now clear (41 against 31). The other runs are being repeated; pass `--jpeg 92` to the closed-loop scripts for new runs. Offline
numbers are not affected. The placement decisions lose about one point to the same fault (96.3% against 97.6% over
500 rendered pairs and three seeds), and fresh renders of the test split's own pairs, once compressed, reproduce the
decisions on its stored frames (98.1% against 98.7%). Training the 96% sorting model with noise on its
tokens (`--token-noise 0.24`, two seeds) halves how often token noise of the size of a render changes an
episode, but costs 2 to 6 points on the stored frames (561 and 541 of 600 against 574 and 576), so under such
noise both end level; whether it helps against real renders needs the simulator.

The main finding is that a model can learn placement patterns while initially
ignoring which object was demonstrated. Explicit object and destination matching
helps it follow the demonstration. Sorting remains harder, particularly deciding
when to stop and distinguishing objects that share only part of their appearance.

See the [detailed findings and reproduction commands](openarm_isaac/EXPERIMENTS.md)
and [report results](ISDN5240_Final_Report/sections/results.tex) for ablations,
demonstration-switch tests, data-size experiments, and limitations of each result.

## Get started

The tested setup is **Ubuntu 24.04, Python 3.12, Isaac Sim 6.1, an NVIDIA RTX GPU
with 16 GB VRAM, and 31 GB system RAM**. Run simulation and training separately.
The simulator workflow has not been tested on macOS or CPU-only machines.

1. Follow the [setup guide](openarm_isaac/SETUP.md#clone-and-create-environments)
   to clone the repository and install the two environments.
2. [Download the released checkpoints](openarm_isaac/SETUP.md#download-a-trained-policy).
   A simulator demo does not require the training datasets or feature caches.
3. Run the [one-episode smoke checks](openarm_isaac/SETUP.md#simulator-smoke-run).
4. To retrain or evaluate offline, follow the
   [dataset and training instructions](openarm_isaac/SETUP.md#offline-evaluation-and-training-data).

The repository and release are private; teammates need repository access.
`baseline-v1` includes the evaluated placement and sorting checkpoints, nine dataset
splits, optional feature caches, and checksums. Newer experimental models and the
expanded sorting training set are separate from that release.

## Where to look in the code

| Area | Files |
|---|---|
| Scene, cameras, and robot kinematics | [isaac_scene.py](openarm_isaac/isaac_scene.py), [layout.py](openarm_isaac/layout.py), [kinematics.py](openarm_isaac/kinematics.py) |
| Scripted motion controller | [expert.py](openarm_isaac/expert.py) |
| Tasks and success criteria | [tasks.py](openarm_isaac/tasks.py), [sorting.py](openarm_isaac/sorting.py), [task_env.py](openarm_isaac/task_env.py) |
| Visual encoder and policy models | [encode.py](openarm_isaac/train/icl/encode.py), [model.py](openarm_isaac/train/icl/model.py), [sort_model.py](openarm_isaac/train/icl/sort_model.py) |
| Data generation and simulator evaluation | [scripts/](openarm_isaac/scripts/) |
| Training and offline evaluation | [train/icl/](openarm_isaac/train/icl/) |
| Experiment configurations and metrics | [runs/](openarm_isaac/runs/), [out/](openarm_isaac/out/) |
| Earlier MuJoCo/Franka prototype | [sim/](sim/) |

## Current boundaries

- Demonstrations are primarily rendered keyframes. Executed robot demonstrations
  are also tested, but external human-video retargeting is not implemented.
- The learned policy selects task decisions; the scripted controller supplies the
  motion. Privileged object positions resolve the selected pick to an object.
- Scenes use primitive objects on a fixed table. There are no physical-robot trials
  or results demonstrating learned coordination between the two arms.
- Flow matching was compared offline only, as an action head of the relational model
  in place of the pointer heads: at the same training steps it picks the right object
  but places the goal less precisely (64% of test queries right against 99%; a
  regression head 91%). Trained three times as long, all three heads are at the
  same level (297-300 of 300, one seed each). The pouring extension remains future
  work; only a pouring scene preview exists.
- The image encoder stays frozen. Fine-tuning its last four blocks on the query frame
  (demonstration side cached) gives 296, 290 and 298 of 300 test queries (three seeds)
  against 295-297 frozen; without the pointer-and-match pathway it does not end the late
  switch to the object rule and loses held-out colour-relation combinations in every
  seed (62 against 111 of 147). Object tokens read at the true object positions follow
  the demonstration after 8000 steps with the pathway; without it they switch to the
  object rule later than exact states (steps 22k-26k on a 60k schedule, one of three
  seeds by 24k).

## Team

ISDN5240 RoboFab course project at **HKUST**.

Mohamed Sobhy Mohamed Morsi · Hongyi Chen · Qiuxiao Feng

The report is written in Overleaf; its LaTeX source is mirrored in
[ISDN5240_Final_Report/](ISDN5240_Final_Report/).
