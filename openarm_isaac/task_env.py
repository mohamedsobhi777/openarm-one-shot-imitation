"""Task environment: a fixed pool of objects in the Isaac scene that is re-arranged per task instance.

Objects are created before physics starts: `n_copies` short and tall cylinders per colour, `n_cups` cups and,
when `bins=True`, the two static sorting trays. Objects a task does not use are parked on the floor behind the
robot. `load_task` places a task's objects (assigning a free prim of the right colour/size to each object name),
`run_expert` executes a relational task and `run_sort_expert` a sorting task with the scripted controller(s),
and `judge` / `judge_sort` score the result.
"""

from __future__ import annotations

import numpy as np

from . import layout as L, sorting as S, tasks as T
from .expert import ArmController
from .kinematics import FINGER_NAMES, JOINT_NAMES

PARK_X = -0.9
HEIGHTS = {"cylinder": L.CYL_HEIGHT, "short": L.CYL_HEIGHT, "tall": L.CYL_TALL_HEIGHT, "cup": L.CUP_HEIGHT}


class TaskEnv:
    def __init__(self, scene, colours=None, n_cups: int = 1, n_copies: int = 1, sizes=("short",), bins: bool = False):
        self.scene = scene
        self.colours = list(colours or L.OBJECT_COLOURS)
        self.pool: dict[tuple[str, str], list[str]] = {}       # (colour, size) -> prim names
        self.park: dict[str, tuple[float, float, float]] = {}  # prim name -> parking position
        i = 0
        for c in self.colours:
            for size in sizes:
                for k in range(n_copies):
                    name = f"cyl_{c}" if (size == "short" and k == 0) else f"cyl_{c}_{size}{k}"
                    xy = (PARK_X - 0.25 * (i // 8), -0.6 + 0.16 * (i % 8)); i += 1
                    scene.add_cylinder_object(name, c, xy, height=HEIGHTS[size])
                    self.pool.setdefault((c, size), []).append(name)
                    self.park[name] = (*xy, HEIGHTS[size] / 2 + 0.01)
        self.pool[("white", "cup")] = []
        for k in range(n_cups):
            name = f"cup{k}"
            xy = (PARK_X - 0.6, -0.6 + 0.2 * k)
            scene.add_cup(name, xy)
            self.pool[("white", "cup")].append(name); self.park[name] = (*xy, L.CUP_HEIGHT / 2 + 0.01)
        self.bins = bins
        if bins:
            for b, xy in L.SORT_BIN_XY.items():
                scene.add_bin(f"bin_{b}", xy, size=L.SORT_BIN_SIZE)
        self.place_dz = 0.006 if bins else 0.0   # tray floor thickness (isaac_scene.add_bin wall)
        self.bodies = None
        self.ctrl = None
        self.assign: dict[str, str] = {}

    # -- after scene.start_physics()
    def start(self):
        from isaacsim.core.experimental.prims import RigidPrim

        self.bodies = {n: RigidPrim(f"/World/Objects/{n}") for n in self.park}
        self.ctrl = {s: ArmController(self.scene, s) for s in ("left", "right")}
        self.park_all()
        self.home_all(teleport=True)

    def home_all(self, teleport: bool = False):
        art = self.scene.articulation
        if teleport:
            q = np.asarray(art.get_dof_positions().numpy()).reshape(-1).copy()   # copy: the buffer is live
            for s, c in self.ctrl.items():
                for n, v in zip(JOINT_NAMES[s], c.home):
                    q[self.scene.dof_index[n]] = v
                for n in FINGER_NAMES[s]:
                    q[self.scene.dof_index[n]] = 0.04
            art.set_dof_positions(q[None, :].copy()); art.set_dof_position_targets(q[None, :].copy())
            self.scene.step(30)
            for c in self.ctrl.values():
                c.q = c.home.copy()
        else:
            for c in self.ctrl.values():
                c.go_home()

    def _place(self, name: str, xy, z: float):
        body = self.bodies[name]
        body.set_world_poses(np.array([[xy[0], xy[1], z]]), np.array([[1.0, 0.0, 0.0, 0.0]]))
        body.set_velocities(np.zeros((1, 3)), np.zeros((1, 3)))

    def park_all(self):
        for name, (x, y, z) in self.park.items():
            self._place(name, (x, y), z)
        self.scene.step(5)

    @staticmethod
    def _key(p) -> tuple[str, str]:
        if p.kind == "cup":
            return ("white", "cup")
        return (p.colour, "short" if p.kind == "cylinder" else p.kind)

    def assignment(self, task) -> dict[str, str]:
        """Object name -> prim name: the k-th object of a (colour, size) gets the k-th prim of that pool (deterministic)."""
        used: dict[tuple[str, str], int] = {}
        assign = {}
        for obj, p in task.objects.items():
            key = self._key(p)
            k = used.get(key, 0); used[key] = k + 1
            if k >= len(self.pool.get(key, [])):
                raise RuntimeError(f"no free prim for {key} (need {k + 1}, have {len(self.pool.get(key, []))})")
            assign[obj] = self.pool[key][k]
        return assign

    def prim_for(self, task, obj: str) -> str:
        return self.assignment(task)[obj]

    def load_task(self, task, settle_steps: int = 30):
        """Place the task's objects on the table (everything else parked)."""
        self.park_all()
        self.assign = self.assignment(task)
        for obj, p in task.objects.items():
            self._place(self.assign[obj], p.xy, L.TABLE_Z + HEIGHTS[p.kind] / 2 + 0.003)
        self.scene.step(settle_steps)

    def teleport(self, task, obj: str, xy, place_dz: float = 0.0):
        p = task.objects[obj]
        self._place(self.assign[obj], xy, L.TABLE_Z + place_dz + HEIGHTS[p.kind] / 2 + 0.003)

    def object_state(self, task):
        pos, up = {}, {}
        for obj in task.objects:
            p, q = self.bodies[self.assign[obj]].get_world_poses()
            p = np.asarray(p.numpy()).reshape(-1); w, x, y, z = np.asarray(q.numpy()).reshape(-1)
            pos[obj] = p.copy(); up[obj] = float(1 - 2 * (x * x + y * y))
        return pos, up

    def object_pose(self, task, obj: str):
        p, q = self.bodies[self.assign[obj]].get_world_poses()
        return np.asarray(p.numpy()).reshape(-1).copy(), np.asarray(q.numpy()).reshape(-1).copy()

    # -- relational placement
    def run_expert(self, task: T.RelationalTask, on_phase=None) -> dict:
        """Execute the task with the scripted expert of the goal's arm; returns the controller's phase log."""
        side = task.side
        ctrl = self.ctrl[side]
        start = task.objects[task.target].xy
        obstacles = [(p.xy, HEIGHTS[p.kind]) for n, p in task.objects.items() if n != task.target]
        info = ctrl.pick_and_place(start, task.goal_xy, object_pose=lambda: self.object_pose(task, task.target),
                                   on_phase=on_phase, obstacles=obstacles)
        info["home_lag_deg"] = ctrl.go_home()
        info["side"] = side
        return info

    def judge(self, task: T.RelationalTask, status: str = "done") -> dict:
        pos, up = self.object_state(task)
        start_xy = {n: p.xy for n, p in task.objects.items()}
        return T.judge(task, pos, up, start_xy, status)

    # -- sorting
    def move_object(self, task, obj: str, goal_xy, on_phase=None) -> dict:
        """One pick-and-place step of a sorting task: the arm is chosen by the object's current side."""
        all_pos, _ = self.object_state(task)
        pos = all_pos[obj]
        side = L.arm_for_y(float(pos[1]))
        ctrl = self.ctrl[side]
        h = HEIGHTS[task.objects[obj].kind]
        obstacles = [(all_pos[n][:2], HEIGHTS[task.objects[n].kind]) for n in task.objects if n != obj]
        info = ctrl.pick_and_place(pos[:2], np.asarray(goal_xy), obj_height=h, object_pose=lambda: self.object_pose(task, obj),
                                   on_phase=on_phase, place_dz=self.place_dz if self.bins else 0.0, obstacles=obstacles)
        info["home_lag_deg"] = ctrl.go_home()
        info["side"] = side; info["obj"] = obj
        return info

    def run_sort_expert(self, task: S.SortingTask, on_step=None) -> list[dict]:
        """Execute every step of the sorting task in its recorded order. on_step(i, obj) is called after each step."""
        infos = []
        for i, (obj, goal) in enumerate(task.steps()):
            infos.append(self.move_object(task, obj, goal))
            if on_step:
                on_step(i, obj)
        return infos

    def judge_sort(self, task: S.SortingTask, status: str = "done", moved_order=None, ordered: bool = False) -> dict:
        pos, up = self.object_state(task)
        start_xy = {n: p.xy for n, p in task.objects.items()}
        return S.judge(task, pos, up, start_xy, status, moved_order, ordered)
