"""Fast checks of the physics scene, IK and one full pick-and-place episode."""
import numpy as np

from robofab.kinematics import ArmIK, tcp_rotation
from robofab.rollout import Env
from robofab.scene import HOME_Q, WORKSPACE_X, WORKSPACE_Y, build_scene
from robofab.tasks import MIN_SEP, RELATIONS, sample_relational_scene


def test_ik_reaches_random_top_down_poses():
    model, info = build_scene()
    ik = ArmIK(model, info)
    rng = np.random.default_rng(0)
    for _ in range(30):
        pos = np.array([rng.uniform(*WORKSPACE_X), rng.uniform(*WORKSPACE_Y), rng.uniform(0.025, 0.20)])
        phi = rng.uniform(-np.pi / 4, np.pi / 4)
        res = ik.solve(pos, tcp_rotation(phi), HOME_Q)
        assert res.ok
        fk_pos, fk_rot = ik.fk(res.q)
        assert np.linalg.norm(fk_pos - pos) < 1e-3
        assert np.allclose(fk_rot[:, 2], [0, 0, -1], atol=1e-2)  # still pointing down


def test_scene_sampler_spacing_and_goal():
    rng = np.random.default_rng(1)
    for relation in RELATIONS:
        for n in (0, 1, 3):
            scene = sample_relational_scene(rng, n, relation)
            xy = {k: np.array(v[:2]) for k, v in scene.placements.items()}
            names = list(xy)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    assert np.linalg.norm(xy[a] - xy[b]) >= MIN_SEP - 1e-9
            assert WORKSPACE_X[0] <= scene.goal_xy[0] <= WORKSPACE_X[1]
            assert WORKSPACE_Y[0] <= scene.goal_xy[1] <= WORKSPACE_Y[1]
            direction = np.array(RELATIONS[relation])
            assert np.allclose((scene.goal_xy - xy["cup"]) / np.linalg.norm(scene.goal_xy - xy["cup"]), direction)


def test_pick_and_place_episode_succeeds():
    env = Env()
    scene = sample_relational_scene(np.random.default_rng(0), 2, "left")
    result = env.run(scene)
    assert result["success"], result
    assert result["pos_err"] < 0.02


def test_ik_reaches_whole_workspace_grid():
    """63 positions x 3 heights x 3 yaws: every top-down pose used by the controller is reachable."""
    model, info = build_scene()
    ik = ArmIK(model, info)
    for z in (0.025, 0.14, 0.20):
        for phi in (0.0, np.pi / 4, -np.pi / 4):
            for x in np.linspace(*WORKSPACE_X, 7):
                for y in np.linspace(*WORKSPACE_Y, 9):
                    assert ik.solve(np.array([x, y, z]), tcp_rotation(phi), HOME_Q).ok, (x, y, z, phi)
