"""Pick execution seeds whose sampled execution goal and target start lie inside the arm's box with a margin (the
box corners, e.g. goal x 0.167 / y 0.389, fail IK; see GAP_LIST.md section 5). No simulator needed.
  python3 -B retarget_poc/pick_exec_seed.py <record.json> [--margin 0.03] [--n 1] [--write]   (--write stores execution_seed)"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openarm_isaac import tasks as T  # noqa: E402

rec_path = Path(sys.argv[1]); rec = json.loads(rec_path.read_text())
margin = float(sys.argv[sys.argv.index("--margin") + 1]) if "--margin" in sys.argv else 0.03
n_want = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 1
d = rec["demo"]
objs = {n: T.Placement(o["kind"], o["colour"], np.asarray(o["xy"], float)) for n, o in d["objects"].items()}
demo = T.RelationalTask(d["relation"], d["target"], d["ref"], objs, np.asarray(d["goal_xy"], float),
                        [n for n in objs if n not in (d["target"], d["ref"])])


def box_margin(p, side):
    (x0, x1), (y0, y1) = T.BOXES[side]
    return min(p[0] - x0, x1 - p[0], p[1] - y0, y1 - p[1])


found = []
for seed in range(200):
    ex = T.execution_variant(demo, np.random.default_rng(seed))
    m = min(box_margin(ex.goal_xy, ex.side), box_margin(ex.objects[ex.target].xy, ex.side))
    if m >= margin:
        found.append((seed, round(float(m), 3), np.round(ex.goal_xy, 3).tolist()))
        if len(found) >= n_want:
            break
print(rec_path.name, "seeds (seed, margin m, goal):", found)
if "--write" in sys.argv and found:
    rec["execution_seed"] = found[0][0]; rec_path.write_text(json.dumps(rec, indent=1)); print("execution_seed ->", found[0][0])
