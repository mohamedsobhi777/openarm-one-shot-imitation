"""Run one relational-placement episode in the physics simulator."""
from __future__ import annotations

import mujoco
import numpy as np

from .controller import ControllerConfig, PickPlaceController
from .kinematics import ArmIK
from .scene import HOME_Q, build_scene, object_pos, reset_scene
from .tasks import RelationalScene, judge


ORANGE = np.array([0.85, 0.47, 0.24, 1.0])
GRAY = np.array([0.55, 0.55, 0.58, 1.0])


class Env:
    """Model, data, IK and controller bundled for one process; reused across episodes."""

    def __init__(self, cfg: ControllerConfig | None = None):
        self.model, self.info = build_scene()
        self.data = mujoco.MjData(self.model)
        self.ik = ArmIK(self.model, self.info)
        self.cfg = cfg or ControllerConfig()

    def run(self, scene: RelationalScene, on_tick=None, on_phase=None) -> dict:
        reset_scene(self.model, self.data, self.info, scene.placements)
        self.model.geom_pos[self.info.goal_marker][:2] = scene.goal_xy  # drawn in renders only; no collisions
        self.model.geom_rgba[self.info.slots[scene.target].geom_id] = ORANGE  # colours are cosmetic
        for name in scene.distractors:
            self.model.geom_rgba[self.info.slots[name].geom_id] = GRAY
        ctrl = PickPlaceController(self.model, self.data, self.info, self.ik, self.cfg, on_tick, on_phase)
        ctrl.q_target = HOME_Q.copy()
        ctrl.hold(0.2)  # let the objects come to rest
        start_xy = {n: object_pos(self.data, self.info.slots[n])[:2].copy()
                    for n in [scene.ref, scene.target, *scene.distractors]}
        status = ctrl.pick_and_place(self.info.slots[scene.target], start_xy[scene.target],
                                     scene.placements[scene.target][2], scene.goal_xy)
        result = judge(self.data, self.info, scene, start_xy, status)
        result["relation"] = scene.relation
        result["n_distractors"] = len(scene.distractors)
        if status == "ik_fail":
            result["detail"] = ctrl.last_ik_failure
        return result
