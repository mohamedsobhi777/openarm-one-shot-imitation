# One-shot imitation on OpenArm

Show a robot a blue cylinder being placed to the left of a cup. Move the cup, rearrange the cylinders, and give the robot a fresh view of the table. Can it pick out blue and place it on the correct side of the cup?

We study that question with a simulated two-armed OpenArm robot in Isaac Sim. A trained visual policy reads the example and the new scene, then chooses an object and a destination. A scripted controller handles the grasp and placement. The same policy can take a different instruction through a new demonstration without retraining.

**HKUST · ISDN5240 RoboFab**

Mohamed Sobhy Mohamed Morsi, Hongyi Chen, and Qiuxiao Feng

## Watch the robot

**[Open the demo gallery](https://mohamedsobhi777.github.io/openarm-one-shot-imitation/)** to play the full recordings, pause, or scrub through a grasp. Two excerpts are shown below.

### Same table, two different picks

Both arms below start from the same arrangement. On the left, OpenArm sees an example of blue going to the left of the cup and repeats that placement. On the right, we omit the example. Watch which cylinder the gripper reaches for this time.

[![Side-by-side animation. The arm shown an example picks blue, while the arm without an example picks yellow.](docs/media/previews/paired.gif)](https://mohamedsobhi777.github.io/openarm-one-shot-imitation/media/paired-demo.mp4)

### Green in front of the cup

For this run, we mapped the start and end positions from a real-robot video into Isaac Sim by hand. The excerpt shows OpenArm carrying out the green placement. The [full recording](https://mohamedsobhi777.github.io/openarm-one-shot-imitation/media/green-run.mp4) also shows the original example and its simulated replay.

[![OpenArm lifts the green cylinder and places it in front of the cup.](docs/media/previews/green.gif)](https://mohamedsobhi777.github.io/openarm-one-shot-imitation/media/green-run.mp4)

## What did the robot learn?

- **Which cylinder to move.** We gave the robot two different demonstrations for each of 100 starting scenes, resetting the table between runs. It moved the demonstrated cylinder in 199 of 200 executions. Both placements succeeded in 82 of the 100 scenes.
- **Where to put it.** In a separate 100-episode test, the policy chose the correct cylinder and destination 96 times. The robot finished 84 placements. Even with the right decision, a cylinder could topple or land outside the target area.
- **Which objects to leave alone.** In sorting, the demonstration specifies which objects belong in each tray. The robot must also know when to stop. With camera images compressed as they were during training, it completed two different sorting rules on the same table in 43 of 50 scenes, with a reset between rules.

## Run an experiment

Start with the [setup and download guide](openarm_isaac/SETUP.md). It covers the tested Linux and NVIDIA RTX environment, installs Isaac Sim and the training dependencies, and walks through a single placement using a trained policy. The [baseline release](https://github.com/mohamedsobhi777/openarm-one-shot-imitation/releases/tag/baseline-v1) contains checkpoints, datasets, and optional cached image features.

Once the environment and placement checkpoint are installed, run this from the repository root to try one episode and save the result:

```bash
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy.py \
  openarm_isaac/runs/gate_m1_ptr_s0/best.pt 1 100 --modes informative \
  --out /tmp/openarm-placement.json
```

For a sorting run, see the [simulator examples](openarm_isaac/SETUP.md#simulator-smoke-run). To score a policy on saved images or retrain it, see [offline evaluation and training data](openarm_isaac/SETUP.md#offline-evaluation-and-training-data).

## Explore the code

| If you want to… | Start here |
| --- | --- |
| See how the arm grasps and moves objects | [Scripted controller](openarm_isaac/expert.py) and [simulated workspace](openarm_isaac/isaac_scene.py) |
| Check what counts as success | [Placement tasks](openarm_isaac/tasks.py) and [sorting rules](openarm_isaac/sorting.py) |
| Generate demonstration pairs or evaluate a policy in simulation | [Data generation and evaluation scripts](openarm_isaac/scripts/) |
| Train a visual policy or inspect how it chose an object | [Models, training, and diagnostics](openarm_isaac/train/icl/) |
| Inspect individual episodes or regenerate a result table | [Run records](openarm_isaac/runs/) and [table generation](openarm_isaac/train/figs/tables.py) |

## Prediction-head comparison

Regression and conditional flow-matching variants, CPU checks, Slurm reproduction
and a nine-run offline accuracy/latency study are documented in
[HEAD_COMPARISON.md](openarm_isaac/HEAD_COMPARISON.md).
The study includes 500 Isaac Sim executions on the same 50 relational scenes.
