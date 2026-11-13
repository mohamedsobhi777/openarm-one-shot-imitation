# robofab-sim

Physics-level prototype for the ISDN5240 design proposal: a Franka Panda in MuJoCo picks a block and places it at an
offset from a reference object (relational placement). It contains the scene, an IK + waypoint controller, a scene
sampler with a success check, and a batch evaluation of the controller.

## Setup

```bash
uv sync                      # Python 3.12 environment from uv.lock
./setup_third_party.sh       # sparse-clones the Panda model from MuJoCo Menagerie at a pinned commit
```

If ROS 2 is sourced in your shell, prefix commands with `env -u PYTHONPATH` (its pytest plugins and paths otherwise
leak into the environment).

## Run

```bash
uv run pytest -q                                                    # scene, IK and one full episode
uv run python -m robofab.eval_controller --episodes 200 --distractors 0 1 3 --workers 16 --out results/controller_eval.json
uv run python -m robofab.render --seed 3 --distractors 2 --relation left --out runs/demo   # GIF, MP4, key-frame grid
```

## Conventions

- Table frame: origin at the robot base on the table surface, +x away from the robot, +y to the robot's left.
- Relations are offsets of the moved block from the cup centre (12 to 14 cm): left = +y, right = -y,
  front = -x (towards the robot), behind = +x.
- An episode succeeds if the block ends within 2 cm of the goal, upright, and no other object moved more than 1.5 cm.
- Objects are at least 11 cm apart and all shorter than the 20 cm transit height, so the open gripper never touches a
  neighbour. This is enforced by the scene sampler, not checked by the controller.

## Controller evaluation (`results/controller_eval.json`)

200 episodes per row, seeds `100000 * n_distractors + i`, relations balanced, physics at 500 Hz, no replanning.
MuJoCo 3.16.0, Menagerie commit `cda5236f98383f6fbaa4820c6b18dba892cd087f`. The run is deterministic: re-running
reproduces the numbers.

| Scene | Episodes | Success (%) | 95% Wilson CI | Median / p95 error (cm) | Failures |
|---|---|---|---|---|---|
| 0 distractors | 200 | 99.0 | [96.4, 99.7] | 0.5 / 1.3 | placement_error 2 |
| 1 distractor | 200 | 98.5 | [95.7, 99.5] | 0.5 / 1.4 | placement_error 2, grasp_slip 1 |
| 3 distractors | 200 | 99.5 | [97.2, 99.9] | 0.5 / 1.2 | placement_error 1 |

Five of the six failures are placements 2.0 to 2.9 cm from the goal (just over the tolerance), four of them in the
`front` relation; one is a grasp slip. 600 episodes take about 16 s on 16 workers.

## Layout

| File | Role |
|---|---|
| `robofab/scene.py` | MuJoCo scene built with `MjSpec`: Panda (gravity-compensated, firmer gripper), table, cup, block slots, cameras |
| `robofab/kinematics.py` | TCP forward kinematics and damped-least-squares IK with joint limits |
| `robofab/controller.py` | Straight-line IK paths, minimum-jerk timing with servo-lag feed-forward, pick-and-place with grasp checks |
| `robofab/tasks.py` | Scene sampler (relations, spacing) and the success judge |
| `robofab/rollout.py` | `Env`: runs one episode |
| `robofab/eval_controller.py` | Parallel evaluation, Wilson intervals, failure breakdown |
| `robofab/render.py` | Headless EGL rendering: GIF, MP4, key-frame strip and grid |

## Known limits

- Only 5 cm cubes and one cup so far; no varied shapes and no bins (sorting) yet.
- Top-down grasps, one pick-and-place per episode, object poses read from the simulator (no perception).
- The controller is scripted and open-loop; it executes the oracle's own decisions, so its success rate measures
  whether decisions are executable, not how good a policy is.
