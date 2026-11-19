"""Gap B/C/E for an uncalibrated phone video: table-plane positions from a homography to an A4 sheet lying on the
table, then a scene record for replay_record.py.

Annotation JSON (pixels of the start and end frames; the sheet must not move between them):
 {"a4_corners_px": [[u,v] x4],   # order: near-left, near-right, far-right, far-left, as seen from the ROBOT side
  "a4_size_m": [0.297, 0.210],   # [extent from near edge to far edge, extent from left to right] (landscape A4)
  "objects": {"cup":  {"kind": "cup", "colour": "white", "start_px": [u,v]},
              "cyl0": {"kind": "cylinder", "colour": "red", "start_px": [u,v], "end_px": [u,v]},
              "cyl1": {"kind": "cylinder", "colour": "blue", "start_px": [u,v]}},
  "target": "cyl0", "ref": "cup",
  "place_ref_at": [0.30, 0.17]}   # where the reference object goes in our robot base frame (m)
Pixels are the point where each object touches the table (for low objects filmed from above, the top centre).

Table frame from the sheet: origin at the sheet centre, +x away from the robot ("behind"), +y to the robot's left.
Our robot frame differs only by a translation (place_ref_at), so left/right/front/behind keep their meaning. The
relation is the nearest of the four axes to (target_end - ref); the record's goal keeps the measured offset, so
replay_record.py reports it if it leaves the 12-14 cm training range.

Usage: python3 phone_transcribe.py <annot.json> [--out records/<name>.json] [--execution-seed 0]
"""
import json, sys
from pathlib import Path

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
A = json.loads(Path(args[0]).read_text())
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(args[0]).with_name(Path(args[0]).stem.replace("_annot", "") + ".json")
EXEC_SEED = int(sys.argv[sys.argv.index("--execution-seed") + 1]) if "--execution-seed" in sys.argv else 0

lx, ly = A.get("a4_size_m", [0.297, 0.210])
table = np.array([[-lx / 2, ly / 2], [-lx / 2, -ly / 2], [lx / 2, -ly / 2], [lx / 2, ly / 2]])   # NL, NR, FR, FL
px = np.asarray(A["a4_corners_px"], float)
M = []
for (u, v), (x, y) in zip(px, table):
    M += [[u, v, 1, 0, 0, 0, -x * u, -x * v, -x], [0, 0, 0, u, v, 1, -y * u, -y * v, -y]]
Hm = np.linalg.svd(np.asarray(M))[2][-1].reshape(3, 3)


def to_table(uv):
    p = Hm @ np.array([uv[0], uv[1], 1.0])
    return p[:2] / p[2]


check = max(np.linalg.norm(to_table(c) - t) for c, t in zip(px, table))
assert check < 1e-6, check
objs = A["objects"]
ref_t = to_table(objs[A["ref"]]["start_px"])
shift = np.asarray(A.get("place_ref_at", [0.30, 0.17]), float) - ref_t
start = {n: to_table(o["start_px"]) + shift for n, o in objs.items()}
goal = to_table(objs[A["target"]]["end_px"]) + shift
off = goal - start[A["ref"]]
axes = {"left": (0, 1), "right": (0, -1), "front": (-1, 0), "behind": (1, 0)}
relation = max(axes, key=lambda r: float(np.dot(off, axes[r])))
angle = float(np.degrees(np.arccos(np.clip(np.dot(off / np.linalg.norm(off), axes[relation]), -1, 1))))
rec = {"name": OUT.stem,
       "source": {"dataset": A.get("source", "phone video"), "how": "A4-sheet homography on the table plane; reference translated to place_ref_at",
                  "measured_offset_m": off.round(4).tolist(), "offset_angle_deg": round(angle, 1), "translate_xy": shift.round(4).tolist()},
       "demo": {"relation": relation, "target": A["target"], "ref": A["ref"], "goal_xy": goal.round(4).tolist(),
                "objects": {n: {"kind": o["kind"], "colour": o["colour"], "xy": start[n].round(4).tolist()} for n, o in objs.items()}},
       "execution_seed": EXEC_SEED}
OUT.write_text(json.dumps(rec, indent=1))
print(f"relation {relation} ({angle:.0f} deg off axis), offset {100 * np.linalg.norm(off):.1f} cm; wrote {OUT}")
