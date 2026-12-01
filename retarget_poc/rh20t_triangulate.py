"""Gap B/C for an RH20T human demonstration: 3D positions in the robot base frame from pixel annotations in several
calibrated cameras (no depth needed), with reprojection errors as a check of the calibration.

Camera model (rh20t_api scene.py / transforms.py): calib/<ts>/extrinsics.npy gives cam_from_marker per serial,
intrinsics.npy a 3x4 K at 1280x720. cam_from_base = cam_from_marker @ inv(cam_from_marker[in_hand]) @ tc_mat
@ inv(T(tcp.npy)) @ align_mat_base, with tc_mat / align_mat_base / in_hand from configs.json (cfg 3). Quaternions
are w-first. K is scaled to the annotated image size.

Usage: python3 rh20t_triangulate.py <annot.json> [--calib-root sources/rh20t/calib/RH20T_cfg3/calib] [--out out.json]
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
ANNOT = json.loads(Path(args[0]).read_text())
CALIB_ROOT = Path(sys.argv[sys.argv.index("--calib-root") + 1]) if "--calib-root" in sys.argv else HERE / "sources/rh20t/calib/RH20T_cfg3/calib"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(args[0]).with_name(Path(args[0]).stem + "_3d.json")
CONF = next(c for c in json.loads((HERE / "sources/rh20t_api/configs/configs.json").read_text()) if c["conf_num"] == 3)


def quat2mat(q):   # w, x, y, z
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(name):
    x = np.load(CALIB_ROOT / ANNOT["calib"] / f"{name}.npy", allow_pickle=True)
    return x.item() if x.dtype == object and x.shape == () else x


intr, extr, tcp = load("intrinsics"), load("extrinsics"), load("tcp")
extr = {k: np.asarray(v)[0] for k, v in extr.items()}
T_tcp = np.eye(4); T_tcp[:3, :3] = quat2mat(tcp[3:7]); T_tcp[:3, 3] = tcp[:3]
base_world = np.linalg.inv(extr[CONF["in_hand"][0]]) @ np.array(CONF["tc_mat"]) @ np.linalg.inv(T_tcp)
align = np.array(CONF["align_mat_base"], float)
W, H = ANNOT["image_size"]
P = {}
for serial, K in intr.items():
    K = np.asarray(K, float)[:, :3].copy()
    K[0] *= W / 1280.0; K[1] *= H / 720.0
    cam_from_base = extr[serial] @ base_world @ align
    P[f"cam_{serial}"] = K @ cam_from_base[:3]


def triangulate(obs):
    rows = []
    for cam, (u, v) in obs.items():
        Pc = P[cam]; rows += [u * Pc[2] - Pc[0], v * Pc[2] - Pc[1]]
    X = np.linalg.svd(np.asarray(rows))[2][-1]
    return X[:3] / X[3]


def reproj(X, cam):
    x = P[cam] @ np.append(X, 1.0)
    return x[:2] / x[2]


result = {"calib": ANNOT["calib"], "points": {}}
for name, obs in ANNOT["points"].items():
    obs = {c: o for c, o in obs.items() if c in P}
    X = triangulate(obs)
    err = {c: float(np.linalg.norm(reproj(X, c) - np.asarray(o))) for c, o in obs.items()}
    loo = {}
    for c in obs:   # leave-one-out: triangulate without c, measure the error in c
        rest = {k: v for k, v in obs.items() if k != c}
        if len(rest) >= 2:
            loo[c] = float(np.linalg.norm(reproj(triangulate(rest), c) - np.asarray(obs[c])))
    result["points"][name] = {"xyz_base_m": X.round(4).tolist(), "reproj_px": err, "leave_one_out_px": loo}
    print(f"{name:12s} base xyz {np.round(X, 3)}  reproj px {np.round(list(err.values()), 1)}  leave-one-out px {np.round(list(loo.values()), 1)}")
p = result["points"]
if {"block_start", "block_end", "dot"} <= set(p):
    bs, be, dot = (np.array(p[k]["xyz_base_m"]) for k in ("block_start", "block_end", "dot"))
    result["block_move_m"] = float(np.linalg.norm((be - bs)[:2]))
    result["block_end_to_dot_xy_m"] = float(np.linalg.norm((be - dot)[:2]))
    result["block_height_above_dot_m"] = float(be[2] - dot[2])
    print(f"block moved {100 * result['block_move_m']:.1f} cm; end vs dot (xy) {100 * result['block_end_to_dot_xy_m']:.1f} cm; "
          f"block top {100 * result['block_height_above_dot_m']:.1f} cm above the dot")
OUT.write_text(json.dumps(result, indent=1))
print(f"wrote {OUT}")
