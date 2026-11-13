"""Task definitions for the Isaac OpenArm scene (ported from sim/robofab/tasks.py).

Relational placement: move the target cylinder so that it ends up at a relation offset from a reference object.
Relations are offsets in the table frame: left = +y, right = -y, front = -x (towards the robot), behind = +x.
The episode is judged on the target's final position, its uprightness and whether anything else moved.

A task instance is independent of the arm: the arm that executes it is chosen by the goal's y sign
(layout.arm_for_y), and the goal must lie in that arm's pick/place box so the scripted expert can reach it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import layout as L

RELATIONS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0), "behind": (1.0, 0.0)}
OFFSET_RANGE = (0.12, 0.14)   # distance from the reference centre to the goal (m)
MIN_SEP = 0.11                # min centre distance between any two objects (open gripper clears a neighbour)
MIN_MOVE = 0.10               # the target must start at least this far from its goal
POS_TOL = 0.02                # goal tolerance (m)
UPRIGHT_MIN = 0.95            # z component of the target's z axis
CLUTTER_TOL = 0.015           # max displacement of any object that should not move (m)

# Regions, in the robot base frame. The reference object (cup) may sit anywhere on the table (within margins),
# the target and the distractors are cylinders that must be graspable, so they live in the pick boxes.
TABLE_MARGIN = 0.06
CUP_X = (L.TABLE_X[0] + TABLE_MARGIN, L.TABLE_X[1] - TABLE_MARGIN)
CUP_Y = (L.TABLE_Y[0] + TABLE_MARGIN, L.TABLE_Y[1] - TABLE_MARGIN)
BOXES = {"right": (L.RIGHT_BOX_X, L.RIGHT_BOX_Y), "left": (L.LEFT_BOX_X, L.LEFT_BOX_Y)}


def in_box(p, side: str) -> bool:
    (x0, x1), (y0, y1) = BOXES[side]
    return x0 <= p[0] <= x1 and y0 <= p[1] <= y1


def in_any_box(p) -> bool:
    return in_box(p, "right") or in_box(p, "left")


@dataclass
class Placement:
    kind: str          # "cup" or "cylinder"
    colour: str        # key of layout.OBJECT_COLOURS (cups are white)
    xy: np.ndarray


@dataclass
class RelationalTask:
    relation: str
    target: str                          # name of the cylinder to move
    ref: str                             # name of the reference object
    objects: dict[str, Placement]        # name -> placement (start of the episode)
    goal_xy: np.ndarray
    distractors: list[str] = field(default_factory=list)

    @property
    def side(self) -> str:
        return L.arm_for_y(float(self.goal_xy[1]))

    def instruction(self) -> str:
        t, r = self.objects[self.target], self.objects[self.ref]
        phrase = {"front": "in front of", "behind": "behind", "left": "to the left of", "right": "to the right of"}[self.relation]
        return f"put the {t.colour} cylinder {phrase} the {r.kind}"


def _sample_box_point(rng: np.random.Generator, side: str | None = None) -> np.ndarray:
    side = side or ("right" if rng.random() < 0.5 else "left")
    (x0, x1), (y0, y1) = BOXES[side]
    return rng.uniform([x0, y0], [x1, y1])


def _clear(p, others, min_sep=MIN_SEP) -> bool:
    return all(np.linalg.norm(p - q) >= min_sep for q in others)


def sample_relational_task(rng: np.random.Generator, n_distractors: int = 2, relation: str | None = None,
                           side: str | None = None, colours=None, max_tries: int = 5000) -> RelationalTask:
    """Random task: cup reference, one target cylinder, n_distractors other cylinders (distinct colours)."""
    relation = relation or str(rng.choice(list(RELATIONS)))
    direction = np.array(RELATIONS[relation])
    colours = list(colours or L.OBJECT_COLOURS)
    for _ in range(max_tries):
        cup = rng.uniform([CUP_X[0], CUP_Y[0]], [CUP_X[1], CUP_Y[1]])
        goal = cup + direction * rng.uniform(*OFFSET_RANGE)
        if not in_any_box(goal) or (side is not None and not in_box(goal, side)):
            continue
        goal_side = L.arm_for_y(float(goal[1]))
        keep_out = [cup, goal]
        target = _sample_box_point(rng, goal_side)   # start in the same arm's box so one arm does the whole task
        if not _clear(target, [cup]) or np.linalg.norm(target - goal) < MIN_MOVE:
            continue
        keep_out.append(target)
        distractors = []
        for _ in range(n_distractors):
            for _ in range(50):
                p = _sample_box_point(rng)
                if _clear(p, keep_out):
                    distractors.append(p); keep_out.append(p); break
        if len(distractors) < n_distractors:
            continue
        cols = rng.permutation(colours)[: n_distractors + 1]
        objects = {"cup": Placement("cup", "white", cup), "cyl0": Placement("cylinder", str(cols[0]), target)}
        names = []
        for i, p in enumerate(distractors):
            objects[f"cyl{i + 1}"] = Placement("cylinder", str(cols[i + 1]), p); names.append(f"cyl{i + 1}")
        return RelationalTask(relation, "cyl0", "cup", objects, goal, names)
    raise RuntimeError(f"could not sample a relational task ({relation}, {n_distractors} distractors)")


def execution_variant(task: RelationalTask, rng: np.random.Generator, move_reference: bool = True,
                      max_tries: int = 5000) -> RelationalTask:
    """Same objects and relation as `task`, but the reference (and everything else) re-sampled so the goal differs:
    this is the execution half of a demo/execution pair. Colours and names are kept so the pairing is exact."""
    direction = np.array(RELATIONS[task.relation])
    for _ in range(max_tries):
        if move_reference:
            cup = rng.uniform([CUP_X[0], CUP_Y[0]], [CUP_X[1], CUP_Y[1]])
        else:
            cup = task.objects[task.ref].xy.copy()
        goal = cup + direction * rng.uniform(*OFFSET_RANGE)
        if not in_any_box(goal) or np.linalg.norm(goal - task.goal_xy) < 0.08:
            continue
        goal_side = L.arm_for_y(float(goal[1]))
        keep_out = [cup, goal]
        target = _sample_box_point(rng, goal_side)
        if not _clear(target, [cup]) or np.linalg.norm(target - goal) < MIN_MOVE:
            continue
        keep_out.append(target)
        objects = {task.ref: Placement("cup", "white", cup), task.target: Placement("cylinder", task.objects[task.target].colour, target)}
        ok = True
        for name in task.distractors:
            for _ in range(50):
                p = _sample_box_point(rng)
                if _clear(p, keep_out):
                    objects[name] = Placement("cylinder", task.objects[name].colour, p); keep_out.append(p); break
            else:
                ok = False; break
        if not ok:
            continue
        return RelationalTask(task.relation, task.target, task.ref, objects, goal, list(task.distractors))
    raise RuntimeError("could not sample an execution variant")


def judge(task: RelationalTask, final_pos: dict[str, np.ndarray], final_up: dict[str, float],
          start_xy: dict[str, np.ndarray], status: str = "done") -> dict:
    """Outcome of one episode from the final object poses (positions, z-axis z components) and start positions."""
    pos = np.asarray(final_pos[task.target])
    pos_err = float(np.linalg.norm(pos[:2] - task.goal_xy))
    upright = float(final_up[task.target])
    disturbed = max([float(np.linalg.norm(np.asarray(final_pos[n])[:2] - start_xy[n])) for n in [task.ref, *task.distractors]] or [0.0])
    if status != "done":
        reason = status
    elif upright < UPRIGHT_MIN or pos[2] < L.TABLE_Z:
        reason = "toppled"
    elif pos_err > POS_TOL:
        reason = "placement_error"
    elif disturbed > CLUTTER_TOL:
        reason = "disturbed_scene"
    else:
        reason = "success"
    return {"success": reason == "success", "reason": reason, "pos_err": pos_err, "upright": upright, "disturbed": disturbed}
