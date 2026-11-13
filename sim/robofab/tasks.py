"""Relational placement: sample a scene, define the goal, and judge the outcome.

Relations are offsets of the moved block from a reference object (the cup) in the table frame:
left = +y, right = -y, front = -x (towards the robot), behind = +x.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import WORKSPACE_X, WORKSPACE_Y, SceneInfo, object_pos, object_up

RELATIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0), "behind": (1.0, 0.0)}
OFFSET_RANGE = (0.12, 0.14)  # distance from the reference centre to the goal (m)
MIN_SEP = 0.11  # minimum centre distance between any two objects: the open gripper never touches a neighbour
MIN_MOVE = 0.10  # the block must start at least this far from its goal

POS_TOL = 0.02  # goal tolerance (m)
UPRIGHT_MIN = 0.95  # z component of the block's z axis
CLUTTER_TOL = 0.015  # max displacement of any object that should not move (m)


@dataclass
class RelationalScene:
    relation: str
    target: str  # slot of the block to move
    ref: str  # slot of the reference object
    placements: dict[str, tuple[float, float, float]]  # slot -> (x, y, yaw)
    goal_xy: np.ndarray
    distractors: list[str]


def _inside(p: np.ndarray) -> bool:
    return WORKSPACE_X[0] <= p[0] <= WORKSPACE_X[1] and WORKSPACE_Y[0] <= p[1] <= WORKSPACE_Y[1]


def _uniform_point(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform([WORKSPACE_X[0], WORKSPACE_Y[0]], [WORKSPACE_X[1], WORKSPACE_Y[1]])


def sample_relational_scene(rng: np.random.Generator, n_distractors: int, relation: str | None = None,
                            max_tries: int = 2000) -> RelationalScene:
    relation = relation or str(rng.choice(list(RELATIONS)))
    direction = np.array(RELATIONS[relation])
    for _ in range(max_tries):
        cup = _uniform_point(rng)
        goal = cup + direction * rng.uniform(*OFFSET_RANGE)
        if not _inside(goal):
            continue
        keep_out = [cup, goal]  # points that nothing else may sit on top of
        block = _uniform_point(rng)
        if (np.linalg.norm(block - cup) < MIN_SEP or np.linalg.norm(block - goal) < MIN_MOVE):
            continue
        keep_out.append(block)
        distractors: list[np.ndarray] = []
        for _ in range(n_distractors):
            for _ in range(50):
                p = _uniform_point(rng)
                if all(np.linalg.norm(p - q) >= MIN_SEP for q in keep_out):
                    distractors.append(p)
                    keep_out.append(p)
                    break
        if len(distractors) < n_distractors:
            continue
        placements = {"cup": (*cup, 0.0), "block0": (*block, float(rng.uniform(-np.pi / 4, np.pi / 4)))}
        names = [f"block{i + 1}" for i in range(n_distractors)]
        for name, p in zip(names, distractors):
            placements[name] = (*p, float(rng.uniform(-np.pi / 4, np.pi / 4)))
        return RelationalScene(relation, "block0", "cup", placements, goal, names)
    raise RuntimeError(f"could not sample a scene with {n_distractors} distractors")


def judge(data, info: SceneInfo, scene: RelationalScene, start_xy: dict[str, np.ndarray], status: str) -> dict:
    """Outcome of one episode: success flag, failure reason and the measurements behind it."""
    block = info.slots[scene.target]
    pos = object_pos(data, block)
    pos_err = float(np.linalg.norm(pos[:2] - scene.goal_xy))
    upright = object_up(data, block)
    disturbed = max([float(np.linalg.norm(object_pos(data, info.slots[n])[:2] - start_xy[n]))
                     for n in [scene.ref, *scene.distractors]] or [0.0])
    if status != "done":
        reason = status
    elif upright < UPRIGHT_MIN:
        reason = "toppled"
    elif pos_err > POS_TOL:
        reason = "placement_error"
    elif disturbed > CLUTTER_TOL:
        reason = "disturbed_scene"
    else:
        reason = "success"
    return {"success": reason == "success", "reason": reason, "pos_err": pos_err, "upright": upright,
            "disturbed": disturbed, "sim_time": float(data.time)}
