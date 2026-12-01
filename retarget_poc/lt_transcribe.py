"""Language-Table episode -> scene record for replay_record.py (gaps A, B, C, E of GAP_LIST.md).

  python3 -I lt_transcribe.py blobs  <episode_dir> <frame>          # colour blobs on the board, labelled image blobs_fNNN.jpg
  python3 -I lt_transcribe.py record <episode_dir> <annot.json> [--out records/<name>.json] [--execution-seed 0] [--no-snap] [--no-relocate] [--max-distractors 3]

annot.json (blob ids from `blobs`, or explicit pixels of a block's visual centre):
 {"start_frame": 0, "end_frame": 16,
  "target": "blue triangle", "ref": "green circle",
  "objects": {"blue triangle": {"start": 3, "end": 5},  "green circle": {"start": [u, v]}, "red star": {"start": 1}, ...}}

Positions: blob centroid (visible top + front faces, ~2.5 cm above the board) -> board plane with the episode's
homography (calib.json from lt_calib.py), corrected for the height along the camera ray (official camera pose).
Mapping into our task (each step is reported in the record's "source" field):
 - frames: the Language-Table robot frame has the same axes as ours (x away from the robot, y to the robot's left), so the
   relation is the nearest of our four axes to (target end - ref) in the robot frame. Annotators named directions as seen in
   the image (camera faces the robot): image "right" = robot's left, image "above" = towards the robot (our "front").
 - identity: ref -> white cup; target and distractors -> cylinders of their colour; duplicate colours (two blocks per colour
   in Language-Table) are replaced by unused colours of our palette; at most 4 distractors (nearest to target/ref first).
 - scale: the goal offset is set to 13 cm (our 12-14 cm range), by default snapped to the relation axis; the start layout is
   scaled about the ref by the factor closest to 1 that fits (layout_scale), then
   translated so that ref/goal/target sit inside one arm's box; distractors (<= 3, nearest first) that violate the 11 cm
   spacing or the boxes are moved to the nearest admissible spot (distance reported; --no-relocate drops them instead).
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np

CAM_XY, CAM_Z, BLOB_H = np.array([0.75, 0.0]), 0.5, 0.025
COLOUR_HSV = {   # (hue ranges, min S, min V) on OpenCV's 0-180 hue scale
    "red": ([(0, 8), (165, 180)], 110, 90),
    "yellow": ([(15, 35)], 110, 120),
    "green": ([(40, 85)], 90, 60),
    "blue": ([(95, 125)], 150, 110),
}
OUR_COLOURS = ["red", "green", "blue", "yellow", "purple", "orange"]
REL_AXES = {"left": (0.0, 1.0), "right": (0.0, -1.0), "front": (-1.0, 0.0), "behind": (1.0, 0.0)}
# our workspace (openarm_isaac/tasks.py, layout.py): boxes x 0.16-0.36, |y| 0.04-0.40; spacing 11 cm; offset 12-14 cm
BOX_X, BOX_Y, MIN_SEP, OFFSET = (0.16, 0.36), (0.04, 0.40), 0.11, 0.13


def load_calib(ep):
    c = json.loads((ep / "calib.json").read_text())
    H = np.array(c["H_px_to_m"]); return c, H


def px_to_board(H, uv, h=BLOB_H):
    p = H @ np.array([uv[0], uv[1], 1.0]); q = p[:2] / p[2]          # ray hits the board here
    return CAM_XY + (q - CAM_XY) * (CAM_Z - h) / CAM_Z                # point at height h on that ray, dropped to the board


def blobs(img, poly):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    inside = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(inside, [poly.astype(np.int32)], 1)
    out = []
    for col, (hr, smin, vmin) in COLOUR_HSV.items():
        m = np.zeros(img.shape[:2], bool)
        for a, b in hr:
            m |= (hsv[..., 0] >= a) & (hsv[..., 0] <= b)
        m &= (hsv[..., 1] >= smin) & (hsv[..., 2] >= vmin) & (inside > 0)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= 80:
                out.append({"colour": col, "px": cen[j].round(1).tolist(), "area": int(st[j, cv2.CC_STAT_AREA]),
                            "bbox": st[j, :4].tolist()})
    return out


def main():
    cmd, ep = sys.argv[1], Path(sys.argv[2])
    c, H = load_calib(ep)
    poly = np.array(c["corners_px"])
    if cmd == "blobs":
        fr = int(sys.argv[3]); img = cv2.imread(str(ep / f"f{fr:03d}.jpg"))
        bl = blobs(img, poly)
        vis = img.copy()
        for i, b in enumerate(bl):
            x, y, w, h = b["bbox"]; cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 255), 1)
            cv2.putText(vis, str(i), (x, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
            b["board_xy"] = px_to_board(H, b["px"]).round(4).tolist()
            print(i, b)
        cv2.imwrite(str(ep / f"blobs_f{fr:03d}.jpg"), vis)
        (ep / f"blobs_f{fr:03d}.json").write_text(json.dumps(bl, indent=1))
        return
    A = json.loads(Path(sys.argv[3]).read_text())
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("records") / f"lt_{ep.name}.json"
    seed = int(sys.argv[sys.argv.index("--execution-seed") + 1]) if "--execution-seed" in sys.argv else 0
    snap = "--no-snap" not in sys.argv
    relocate = "--no-relocate" not in sys.argv
    bl = {fr: json.loads((ep / f"blobs_f{fr:03d}.json").read_text()) for fr in {A["start_frame"], A["end_frame"]}}

    def pos(spec, fr):
        uv = bl[fr][spec]["px"] if isinstance(spec, int) else spec
        return px_to_board(H, uv)

    lt = {n: {"start": pos(o["start"], A["start_frame"])} for n, o in A["objects"].items()}
    tgt, ref = A["target"], A["ref"]
    lt[tgt]["end"] = pos(A["objects"][tgt]["end"], A["end_frame"])
    off = lt[tgt]["end"] - lt[ref]["start"]
    relation = max(REL_AXES, key=lambda r: float(np.dot(off, REL_AXES[r])))
    axis = np.array(REL_AXES[relation])
    ang = float(np.degrees(np.arccos(np.clip(np.dot(off / np.linalg.norm(off), axis), -1, 1))))
    s_goal = OFFSET / np.linalg.norm(off)                # goal offset -> 13 cm (our 12-14 cm range)
    goal_off = axis * OFFSET if snap else off * s_goal

    # start layout: scaled about the ref by s_layout (closest to 1 that fits), then translated into one arm's box
    colour_of = lambda n: n.split()[0]
    lt_rel = {n: lt[n]["start"] - lt[ref]["start"] for n in lt}
    ok = lambda p, sy: BOX_X[0] <= p[0] <= BOX_X[1] and BOX_Y[0] <= sy * p[1] <= BOX_Y[1]
    best = None
    for s_layout in sorted(np.round(np.exp(np.linspace(np.log(0.4), np.log(3.0), 41)), 3), key=lambda v: abs(np.log(v))):
        t_rel = lt_rel[tgt] * s_layout
        for side, sy in (("left", 1), ("right", -1)):
            for rx in np.linspace(0.12, 0.40, 29):
                for ry in np.linspace(-0.45, 0.45, 91):
                    refp = np.array([rx, ry]); goal = refp + goal_off; t0 = refp + t_rel
                    if not (ok(goal, sy) and ok(t0, sy)) or np.linalg.norm(t0 - refp) < MIN_SEP or np.linalg.norm(t0 - goal) < 0.10:
                        continue
                    margin = min(goal[0] - BOX_X[0], BOX_X[1] - goal[0], sy * goal[1] - BOX_Y[0], BOX_Y[1] - sy * goal[1],
                                 t0[0] - BOX_X[0], BOX_X[1] - t0[0], sy * t0[1] - BOX_Y[0], BOX_Y[1] - sy * t0[1])
                    if best is None or margin > best[0]:
                        best = (margin, side, refp)
        if best is not None:
            break
    if best is None:
        raise SystemExit("no scale/placement keeps target start and goal in one arm's box")
    _, side, refp = best
    rel = {n: v * s_layout for n, v in lt_rel.items()}
    # distractors: nearest to target/ref first, <= 4, inside a box, 11 cm clear, unique colours (duplicates recoloured)
    others = sorted([n for n in lt if n not in (tgt, ref)], key=lambda n: min(np.linalg.norm(rel[n] - rel[tgt]), np.linalg.norm(rel[n])))
    placed, names, colours = {ref: refp, tgt: refp + rel[tgt]}, {ref: "cup", tgt: "cyl0"}, {tgt: colour_of(tgt)}
    dropped, recoloured, moved = [], {}, {}
    max_d = int(sys.argv[sys.argv.index("--max-distractors") + 1]) if "--max-distractors" in sys.argv else 3
    grid = [np.array([x, y]) for x in np.arange(BOX_X[0], BOX_X[1] + 1e-9, 0.01)
            for y in np.r_[np.arange(BOX_Y[0], BOX_Y[1] + 1e-9, 0.01), -np.arange(BOX_Y[0], BOX_Y[1] + 1e-9, 0.01)]]
    for n in others:
        p = refp + rel[n]
        col = colour_of(n)
        if col in colours.values():
            free = [c_ for c_ in OUR_COLOURS if c_ not in colours.values()]
            col = free[0] if free else None
        if col is None or len(placed) >= 2 + max_d:
            dropped.append(n); continue
        keep_out = list(placed.values()) + [refp + goal_off]
        fits = lambda q: (BOX_X[0] <= q[0] <= BOX_X[1] and BOX_Y[0] <= abs(q[1]) <= BOX_Y[1]
                          and all(np.linalg.norm(q - k_) >= MIN_SEP for k_ in keep_out))
        if not fits(p):   # move it to the nearest admissible spot (reported)
            cand = [q for q in grid if fits(q)]
            if not cand or not relocate:
                dropped.append(n); continue
            q = min(cand, key=lambda q: np.linalg.norm(q - p)); moved[n] = round(float(np.linalg.norm(q - p)), 3); p = q
        placed[n] = p; colours[n] = col
        if col != colour_of(n):
            recoloured[n] = col
    cyl = iter(f"cyl{i}" for i in range(1, 10))
    for n in placed:
        if n not in names:
            names[n] = next(cyl)
    objs = {names[n]: {"kind": "cup" if n == ref else "cylinder", "colour": "white" if n == ref else colours[n],
                       "xy": np.round(p, 4).tolist()} for n, p in placed.items()}
    rec = {"name": out.stem,
           "source": {"dataset": "Language-Table (real, google-research/language-table 0.1.0)",
                      "episode": c["episode"], "instruction": c["text"],
                      "how": "board homography (lt_calib.py) + blob centroids; ref->cup; goal offset set to 13 cm; start layout scaled about the ref (layout_scale); "
                             + ("snapped to the relation axis; " if snap else "") + "translated into one arm's box",
                      "lt_positions_m": {n: {k: np.round(v, 4).tolist() for k, v in d.items()} for n, d in lt.items()},
                      "measured_offset_m": np.round(off, 4).tolist(), "offset_angle_deg": round(ang, 1),
                      "goal_offset_scale": round(float(s_goal), 3), "layout_scale": float(s_layout),
                      "names": names, "recoloured": recoloured, "dropped_distractors": dropped, "relocated_distractors_m": moved, "side": side},
           "demo": {"relation": relation, "target": "cyl0", "ref": "cup", "goal_xy": np.round(refp + goal_off, 4).tolist(), "objects": objs},
           "execution_seed": seed}
    out.write_text(json.dumps(rec, indent=1))
    print(f"{c['text']!r}: relation {relation} ({ang:.0f} deg off axis), offset {100 * np.linalg.norm(off):.1f} cm (goal x{s_goal:.2f}, layout x{s_layout:.2f}), "
          f"side {side}, kept {len(placed) - 2} distractors (moved {moved}), dropped {dropped}, recoloured {recoloured} -> {out}")


if __name__ == "__main__":
    main()
