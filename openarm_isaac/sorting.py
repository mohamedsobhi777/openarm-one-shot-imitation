"""Selective sorting task for the Isaac OpenArm scene.

Objects are cylinders typed by (colour, size); size is "short" (5 cm) or "tall" (9 cm). Two bins sit on the table
centre line, one near (A) and one far (B); each bin has one slot per arm side, so every bin can be fed by either
arm and an object's side does not reveal its bin. A rule maps object types to {A, B, leave}. The demonstration
sorts one scene under the rule; the execution scene holds objects of types that all appeared in the demonstration,
so exactly one assignment is consistent with the demonstration, whatever the rule family (see `consistent_rules`).

Rule families (used for the identifiability check and recorded per episode):
  colour: bin depends on colour only;  size: on size only;  joint: on (colour, size).
A demonstration is identifiable for an execution scene if every rule of every family that reproduces the
demonstration prescribes the same outcome on the execution scene.

Steps: each sortable object is moved once, pick order randomised (recorded so an order-dependent variant can be
judged). Success: every sortable object upright inside its bin, every other object within CLUTTER_TOL of its start.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from . import layout as L
from .tasks import CLUTTER_TOL, MIN_SEP, UPRIGHT_MIN, Placement, _clear

SIZES = {"short": L.CYL_HEIGHT, "tall": L.CYL_TALL_HEIGHT}
BINS = ("A", "B")
OUTCOMES = ("A", "B", "leave")
FAMILIES = ("colour", "size", "joint")
PICK_Y = (0.18, 0.40)            # |y| band where sortable/leave objects start (clear of the bins and their slots)
PICK_X = L.RIGHT_BOX_X
MAX_PER_SIDE = 4                 # scene capacity per arm side (11 cm spacing in a 20 x 22 cm band)
MIN_SEP_TALL = 0.15              # a tall cylinder keeps this distance from every other object (the tilted hand body sweeps ~12 cm)


def bin_slot(bin_name: str, side: str) -> np.ndarray:
    """Where an object goes when `side`'s arm puts it into `bin_name`."""
    bx, by = L.SORT_BIN_XY[bin_name]
    return np.array([bx, by + (L.SORT_SLOT_DY if side == "left" else -L.SORT_SLOT_DY)])


def in_bin(xy, bin_name: str, margin: float = L.CYL_RADIUS) -> bool:
    bx, by = L.SORT_BIN_XY[bin_name]
    sx, sy, _ = L.SORT_BIN_SIZE
    return abs(xy[0] - bx) <= sx / 2 - margin and abs(xy[1] - by) <= sy / 2 - margin


def obj_type(p: Placement) -> tuple[str, str]:
    return (p.colour, p.kind)          # kind is the size name: "short" or "tall"


@dataclass
class SortingTask:
    rule: dict                            # type (colour, size) -> "A" | "B" | "leave", for the types in this scene
    family: str                           # rule family the generator drew the rule from
    objects: dict[str, Placement]         # name -> placement at the start (kind = size name)
    order: list[str]                      # names of the sortable objects in execution order
    consistent_families: list[str] = field(default_factory=list)   # families with a rule consistent with the demo

    def outcome(self, name: str) -> str:
        return self.rule[obj_type(self.objects[name])]

    @property
    def sortable(self) -> list[str]:
        return [n for n in self.objects if self.outcome(n) != "leave"]

    @property
    def leave(self) -> list[str]:
        return [n for n in self.objects if self.outcome(n) == "leave"]

    def side_of(self, name: str) -> str:
        return L.arm_for_y(float(self.objects[name].xy[1]))

    def goal_xy(self, name: str) -> np.ndarray:
        return bin_slot(self.outcome(name), self.side_of(name))

    def steps(self) -> list[tuple[str, np.ndarray]]:
        return [(n, self.goal_xy(n)) for n in self.order]

    def instruction(self) -> str:
        parts = []
        for b in BINS:
            ts = sorted({t for t, o in self.rule.items() if o == b})
            if ts:
                parts.append(f"put the {', '.join(f'{s} {c}' for c, s in ts)} cylinders into bin {b}")
        return "; ".join(parts) + "; leave the rest"


# ---------------------------------------------------------------- rule families and identifiability

def _feature(t: tuple[str, str], family: str):
    return {"colour": t[0], "size": t[1], "joint": t}[family]


def consistent_rules(family: str, demo_assignment: dict[tuple[str, str], str]):
    """All rules of `family` (feature value -> outcome) that reproduce the demo's type->outcome assignment,
    restricted to feature values that occur in the demo. Returns the forced mapping, or None if inconsistent."""
    forced = {}
    for t, o in demo_assignment.items():
        f = _feature(t, family)
        if forced.setdefault(f, o) != o:
            return None
    return forced


def predicted_outcome(family: str, forced: dict, t: tuple[str, str]):
    """Outcome a consistent rule of `family` gives type t; None when the demo does not constrain it."""
    return forced.get(_feature(t, family))


def identifiable(demo_types: dict[tuple[str, str], str], exec_types) -> tuple[bool, list[str]]:
    """True if every rule of every family that reproduces the demo prescribes one and the same outcome for every
    execution type; also returns the families with at least one consistent rule."""
    families = []
    predictions = {}
    for fam in FAMILIES:
        forced = consistent_rules(fam, demo_types)
        if forced is None:
            continue
        families.append(fam)
        for t in exec_types:
            o = predicted_outcome(fam, forced, t)
            if o is None:                      # an unconstrained type: any outcome is consistent
                return False, families
            if predictions.setdefault(t, o) != o:
                return False, families
    return True, families


# ---------------------------------------------------------------- sampling

def _sample_point(rng, side):
    y = rng.uniform(*PICK_Y) * (1 if side == "left" else -1)
    return np.array([rng.uniform(*PICK_X), y])


def _layout(rng, specs, max_tries=200):
    """Place objects: specs = list of (name, type, side). Returns dict name -> Placement or None."""
    for _ in range(max_tries):
        objects, placed, tall = {}, [], []
        ok = True
        for name, (colour, size), side in specs:
            for _ in range(50):
                p = _sample_point(rng, side)
                sep = MIN_SEP_TALL if size == "tall" else MIN_SEP
                if _clear(p, placed, sep) and _clear(p, tall, MIN_SEP_TALL):
                    objects[name] = Placement(size, colour, p); placed.append(p)
                    if size == "tall":
                        tall.append(p)
                    break
            else:
                ok = False; break
        if ok:
            return objects
    return None


def sample_rule(rng, family: str, colours, n_moved: int) -> dict:
    """A rule over all 12 types from one family; exactly `n_moved` feature values are sent to bins."""
    values = {"colour": list(colours), "size": list(SIZES), "joint": list(itertools.product(colours, SIZES))}[family]
    moved = [values[i] for i in rng.permutation(len(values))[:n_moved]]
    bins = [str(b) for b in rng.choice(BINS, size=n_moved)]
    rule = {}
    for t in itertools.product(colours, SIZES):
        f = _feature(t, family)
        rule[t] = bins[moved.index(f)] if f in moved else "leave"
    return rule


def _scene_specs(rng, rule, moved_types, leave_types, n_moved, n_leave):
    """Pick types and sides for a scene: sortable objects need a free (bin, side) slot."""
    slots = {(b, s): True for b in BINS for s in ("left", "right")}
    per_side = {"left": 0, "right": 0}
    specs = []
    for i in range(n_moved):
        t = moved_types[i % len(moved_types)] if i < len(moved_types) else moved_types[rng.integers(len(moved_types))]
        b = rule[t]
        sides = [s for s in ("left", "right") if slots[(b, s)] and per_side[s] < MAX_PER_SIDE]
        if not sides:
            return None
        s = sides[rng.integers(len(sides))]
        slots[(b, s)] = False; per_side[s] += 1
        specs.append((f"obj{len(specs)}", t, s))
    for i in range(n_leave):
        t = leave_types[i % len(leave_types)] if i < len(leave_types) else leave_types[rng.integers(len(leave_types))]
        sides = [s for s in ("left", "right") if per_side[s] < MAX_PER_SIDE]
        if not sides:
            return None
        s = sides[rng.integers(len(sides))]
        per_side[s] += 1
        specs.append((f"obj{len(specs)}", t, s))
    return specs


def sample_sorting_pair(rng: np.random.Generator, family: str | None = None, colours=None, n_moved_types=None,
                        max_tries: int = 500) -> tuple[SortingTask, SortingTask]:
    """A (demo, execution) pair under one rule. The demo shows every moved type at least once and 1-3 leave types;
    the execution scene only contains types seen in the demo (so the assignment is identifiable), with its own
    counts (1-4 sortable, 1-3 leave), positions, sides and order."""
    colours = list(colours or L.OBJECT_COLOURS)
    family = family or str(rng.choice(FAMILIES, p=[0.4, 0.2, 0.4]))
    for _ in range(max_tries):
        n_types = n_moved_types or int(rng.integers(1, 4 if family != "size" else 2))
        rule = sample_rule(rng, family, colours, n_types)
        moved_types = [t for t, o in rule.items() if o != "leave"]
        leave_pool = [t for t, o in rule.items() if o == "leave"]
        if not leave_pool:
            continue
        if family == "colour":        # one size per colour in the demo keeps the demo small; both sizes allowed
            rng.shuffle(moved_types)
        # demo: one object per moved feature value (colour rules: one random size per colour), 1-3 leave types
        if family == "joint":
            demo_moved = moved_types
        else:
            seen = {}
            for t in moved_types:
                seen.setdefault(_feature(t, family), []).append(t)
            demo_moved = [v[rng.integers(len(v))] for v in seen.values()]
        if len(demo_moved) > 4:
            continue
        n_leave = int(rng.integers(1, 4))
        demo_leave = [leave_pool[i] for i in rng.permutation(len(leave_pool))[:n_leave]]
        specs = _scene_specs(rng, rule, demo_moved, demo_leave, len(demo_moved), n_leave)
        if specs is None:
            continue
        demo_objs = _layout(rng, specs)
        if demo_objs is None:
            continue
        demo_types = {obj_type(p): rule[obj_type(p)] for p in demo_objs.values()}
        # execution: types drawn from the demo's types only
        seen_moved = [t for t in demo_types if demo_types[t] != "leave"]
        seen_leave = [t for t in demo_types if demo_types[t] == "leave"]
        n_sort = int(rng.integers(1, 5)); n_lv = int(rng.integers(1, 4))
        ex_moved = [seen_moved[i] for i in rng.permutation(len(seen_moved))[:min(n_sort, len(seen_moved))]]
        ex_leave = [seen_leave[i] for i in rng.permutation(len(seen_leave))[:min(n_lv, len(seen_leave))]]
        specs = _scene_specs(rng, rule, ex_moved, ex_leave, n_sort, n_lv)
        if specs is None:
            continue
        exec_objs = _layout(rng, specs)
        if exec_objs is None:
            continue
        ok, families = identifiable(demo_types, {obj_type(p) for p in exec_objs.values()})
        if not ok:
            continue
        scene_rule = {t: rule[t] for t in set(demo_types) | {obj_type(p) for p in exec_objs.values()}}

        def task(objs):
            t = SortingTask(scene_rule, family, objs, [], families)
            t.order = [t.sortable[i] for i in rng.permutation(len(t.sortable))]
            return t
        return task(demo_objs), task(exec_objs)
    raise RuntimeError(f"could not sample a sorting pair (family {family})")


def under_rule(task: SortingTask, other: SortingTask, rng: np.random.Generator) -> SortingTask | None:
    """The scene of `task` under the rule that the demonstration `other` shows (for the rule switch control), or None
    if that demonstration does not show every type in the scene, prescribes the same outcome for every object,
    sorts nothing, or needs one (bin, side) slot twice. Every type of the scene appears in the demonstration, so its
    outcome is forced for every rule family."""
    types = {obj_type(p) for p in task.objects.values()}
    if not types <= {obj_type(p) for p in other.objects.values()}:
        return None
    new = SortingTask({t: other.rule[t] for t in types}, other.family, task.objects, [], list(other.consistent_families))
    if all(new.outcome(n) == task.outcome(n) for n in task.objects) or not new.sortable:
        return None
    slots = [(new.outcome(n), new.side_of(n)) for n in new.sortable]
    if len(set(slots)) != len(slots):
        return None
    new.order = [new.sortable[i] for i in rng.permutation(len(new.sortable))]
    return new


# ---------------------------------------------------------------- judge

def judge(task: SortingTask, final_pos: dict[str, np.ndarray], final_up: dict[str, float], start_xy: dict[str, np.ndarray],
          status: str = "done", moved_order: list[str] | None = None, ordered: bool = False) -> dict:
    """Outcome from final poses. `moved_order` (names in the order the policy moved them) is needed for the
    order-dependent variant, which also requires the demo's type order to be followed."""
    res = {"sorted": 0, "n_sortable": len(task.sortable), "wrong_bin": 0, "missed": 0, "moved_leave": 0, "toppled": 0}
    for n in task.objects:
        p = np.asarray(final_pos[n]); up = float(final_up[n])
        o = task.outcome(n)
        if up < UPRIGHT_MIN or p[2] < L.TABLE_Z:
            res["toppled"] += 1
        if o == "leave":
            if np.linalg.norm(p[:2] - start_xy[n]) > CLUTTER_TOL:
                res["moved_leave"] += 1
        else:
            if in_bin(p[:2], o):
                res["sorted"] += 1
            elif in_bin(p[:2], "B" if o == "A" else "A"):
                res["wrong_bin"] += 1
            else:
                res["missed"] += 1
    if status != "done":
        reason = status
    elif res["toppled"]:
        reason = "toppled"
    elif res["wrong_bin"]:
        reason = "wrong_bin"
    elif res["moved_leave"]:
        reason = "moved_leave"
    elif res["missed"]:
        reason = "missed_object"
    elif ordered and moved_order is not None and [obj_type(task.objects[n]) for n in moved_order] != [obj_type(task.objects[n]) for n in task.order]:
        reason = "wrong_order"
    else:
        reason = "success"
    res.update(success=reason == "success", reason=reason)
    return res
