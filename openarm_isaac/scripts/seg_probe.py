"""Check the instance-id segmentation annotator: ids per object prim on the overhead camera."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
sys.argv += ["--portable-root", str(ROOT / "scene" / "extracted" / ".isaac_home" / "kit_portable")]
from openarm_isaac import tasks as T
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from PIL import Image
from openarm_isaac.isaac_scene import TableScene
from openarm_isaac.task_env import TaskEnv
scene = TableScene(app); scene.build_world(); scene.load_robot()
env = TaskEnv(scene)
scene.add_overhead_camera(instance_masks=True)
scene.render(rt_subframes=4)
scene.start_physics(); env.start()
task = T.sample_relational_task(np.random.default_rng(1), n_distractors=2)
env.load_task(task)
out = scene.render(rt_subframes=4)
seg = out["overhead_seg"]; info = out["overhead_seg_info"]
print("seg dtype/shape", seg.dtype, seg.shape, "unique ids", np.unique(seg)[:20].tolist(), flush=True)
print("info keys", list(info.keys()) if isinstance(info, dict) else type(info), flush=True)
m = info.get("idToLabels", {}) if isinstance(info, dict) else {}
print("idToLabels sample", json.dumps({str(k): str(v) for k, v in list(m.items())[:40]}, indent=0)[:3000], flush=True)
for obj in task.objects:
    prim = env.prim_for(task, obj)
    hits = [k for k, v in m.items() if prim in str(v)]
    px = int(sum((seg == int(k)).sum() for k in hits)) if hits else 0
    print(f"{obj} -> prim {prim}: ids {hits} pixels {px}", flush=True)
Image.fromarray(out["overhead"]).save(ROOT / "openarm_isaac" / "out" / "seg_probe_rgb.png")
vis = (seg.astype(np.int64) * 37 % 255).astype(np.uint8)
Image.fromarray(vis).save(ROOT / "openarm_isaac" / "out" / "seg_probe_ids.png")
app.close()
