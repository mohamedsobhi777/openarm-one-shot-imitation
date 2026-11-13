"""Render a task scene from several candidate external cameras to pick the dataset view."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import layout as L, tasks as T
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
OUT = ROOT / "openarm_isaac" / "out"
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera()
scene.add_wrist_camera("right"); scene.add_wrist_camera("left")
cands = {
    "oblique_far": (np.array([0.95, 0.0, 1.25]), np.array([0.33, 0.0, L.TABLE_Z])),
    "oblique_high": (np.array([0.70, 0.0, 1.45]), np.array([0.34, 0.0, L.TABLE_Z])),
    "front_low": (np.array([1.25, 0.0, 0.85]), np.array([0.30, 0.0, L.TABLE_Z + 0.05])),
    "overhead_fwd": (np.array([0.42, 0.0, 1.45]), np.array([0.40, 0.0, L.TABLE_Z])),
}
for name, (eye, target) in cands.items():
    d = np.linalg.norm(eye - target)
    scene.add_camera(name, f"/World/Cameras/{name}", 448, 448 * d / 1.05, eye=eye, target=target)
scene.render(rt_subframes=4)
scene.start_physics(); env.start()
task = T.sample_relational_task(np.random.default_rng(2), n_distractors=2)
env.load_task(task)
scene.step(20)
out = scene.render(rt_subframes=4)
for n, img in out.items():
    if img.ndim == 3:
        Image.fromarray(img).save(OUT / f"cam_{n}.png")
        print(n, "mean", round(float(img.mean()), 1), flush=True)
app.close()
