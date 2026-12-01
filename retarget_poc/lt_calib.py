"""Gap B for Language-Table: table-plane homography of one episode from the board corners, checked against the robot's
own effector positions (proprioception, metres in the Language-Table robot frame).

Board = the workspace rectangle of the official constants (language_table/environments/constants.py):
x in [0.15, 0.60] (far edge near the robot = 0.15), y in [-0.3048, 0.3048]; the camera faces the robot, so image right is
+y (the robot's left) and image up is -x. This is a hypothesis: the effector check below accepts or rejects it.

  python3 -I lt_calib.py <episode_dir> [--corners "u,v;u,v;u,v;u,v"] [--frame 0]   (no --corners: rough corners from the board mask)
corners = rough pixels of far-left, far-right, near-right, near-left (as seen in the image; a corner outside the image
may be extrapolated). Each board edge is refitted to the wood/blue boundary, corners = line intersections.
Writes <episode_dir>/calib.json (H pixel->metres, refined corners, effector residuals) and calib_overlay.jpg.
"""
import json, sys
from pathlib import Path

import cv2
import numpy as np

X_MIN, X_MAX, Y_MIN, Y_MAX = 0.15, 0.60, -0.3048, 0.3048
BOARD_M = np.array([[X_MIN, Y_MIN], [X_MIN, Y_MAX], [X_MAX, Y_MAX], [X_MAX, Y_MIN]], float)   # FL, FR, NR, NL


def board_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 130) & (hsv[..., 1] < 50)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    return (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def auto_rough(img):
    """Rough corners from the board mask: convex hull, then the extreme hull points along the four diagonals."""
    m = board_mask(img)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cs, key=cv2.contourArea)).reshape(-1, 2).astype(float)
    u, v = hull[:, 0], hull[:, 1]
    return np.array([hull[np.argmin(u + 2 * v)], hull[np.argmin(-u + 2 * v)], hull[np.argmax(u + 0.5 * v)], hull[np.argmax(-u + 0.5 * v)]])


def refine_corners(img, rough, band=10):
    h, w = img.shape[:2]
    m = board_mask(img)
    edge = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    vs, us = np.nonzero(edge)
    keep = (us > 2) & (us < w - 3) & (vs > 2) & (vs < h - 3)
    pts = np.stack([us[keep], vs[keep]], 1).astype(float)
    lines = []
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        p, q = rough[a], rough[b]
        d = (q - p) / np.linalg.norm(q - p); nrm = np.array([-d[1], d[0]])
        t = (pts - p) @ d; s = (pts - p) @ nrm
        sel = pts[(np.abs(s) < band) & (t > 0.1 * np.linalg.norm(q - p)) & (t < 0.9 * np.linalg.norm(q - p))]
        if len(sel) < 20:
            raise SystemExit(f"edge {a}-{b}: only {len(sel)} boundary pixels near the rough line")
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy]), len(sel)))
    corners = []
    for i in range(4):   # corner i = intersection of edge (i-1) and edge i
        (p1, d1, _), (p2, d2, _) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        t = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + t[0] * d1)
    return np.array(corners), [l[2] for l in lines]


def effector_tip(img, poly):
    """Lowest point of the dark effector cylinder inside the (slightly enlarged) board polygon, or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = ((hsv[..., 2] < 105) & (hsv[..., 1] > 50) & (hsv[..., 0] >= 85) & (hsv[..., 0] <= 115)).astype(np.uint8)
    inside = np.zeros_like(dark); cv2.fillPoly(inside, [poly.astype(np.int32)], 1)
    dark &= inside
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark)
    cand = [j for j in range(1, n) if stats[j, cv2.CC_STAT_AREA] >= 40 and stats[j, cv2.CC_STAT_HEIGHT] >= 15]
    if not cand:
        return None
    j = max(cand, key=lambda j: stats[j, cv2.CC_STAT_HEIGHT])   # the upright cylinder is the tallest dark blob
    vs, us = np.nonzero(lab == j)
    vb = vs.max()
    low = vs >= vb - 3
    return np.array([us[low].mean(), vb - 2.0])   # ~ bottom-disc centre (front rim minus ~2 px)


CAM_XY, CAM_Z = np.array([0.75, 0.0]), 0.5     # official camera pose (sim); used only for the tip-height check


def tip_height_fit(rows):
    """A tip at height h above the board projects onto the board along the camera ray: P' = C + (eff - C) * Z / (Z - h).
    Fit h (one number per episode); return h and the residuals after the fit."""
    if not rows:
        return None, np.zeros(0)
    tm = np.array([r[2] for r in rows]); ef = np.array([r[3] for r in rows])
    hs = np.linspace(-0.05, 0.20, 501)
    err = [np.linalg.norm(tm - (CAM_XY + (ef - CAM_XY) * CAM_Z / (CAM_Z - h)), axis=1).mean() for h in hs]
    h = float(hs[int(np.argmin(err))])
    return h, np.linalg.norm(tm - (CAM_XY + (ef - CAM_XY) * CAM_Z / (CAM_Z - h)), axis=1)


def main():
    ep = Path(sys.argv[1])
    k0 = int(sys.argv[sys.argv.index("--frame") + 1]) if "--frame" in sys.argv else 0
    meta = json.loads((ep / "meta.json").read_text())
    frames = sorted(ep.glob("f*.jpg"))
    img0 = cv2.imread(str(frames[k0]))
    rough = (np.array([[float(x) for x in c.split(",")] for c in sys.argv[sys.argv.index("--corners") + 1].split(";")])
             if "--corners" in sys.argv else auto_rough(img0))
    corners, npts = refine_corners(img0, rough)
    H, _ = cv2.findHomography(corners, BOARD_M)          # pixel -> metres
    Hinv = np.linalg.inv(H)

    def to_m(uv):
        p = H @ np.array([uv[0], uv[1], 1.0]); return p[:2] / p[2]

    def to_px(xy):
        p = Hinv @ np.array([xy[0], xy[1], 1.0]); return p[:2] / p[2]

    eff = np.asarray(meta["effector_translation"])
    rows = []
    for i, f in enumerate(frames):
        tip = effector_tip(cv2.imread(str(f)), corners)
        if tip is not None:
            rows.append((i, tip, to_m(tip), eff[i]))
    res = np.array([np.linalg.norm(r[2] - r[3]) for r in rows]) if rows else np.zeros(0)
    bias = np.mean([r[2] - r[3] for r in rows], 0) if rows else np.zeros(2)
    h_tip, res_h = tip_height_fit(rows)
    out = {"episode": meta["k"], "text": meta["text"], "frame": k0, "corners_px": corners.round(1).tolist(), "edge_pixels": npts,
           "board_m": BOARD_M.tolist(), "H_px_to_m": H.tolist(),
           "effector_check": {"frames": len(rows), "mean_err_m": float(res.mean()) if len(res) else None,
                              "max_err_m": float(res.max()) if len(res) else None, "mean_bias_m": np.round(bias, 4).tolist(),
                              "eff_span_m": float(np.ptp(eff, 0).max()),
                              "tip_height_fit_m": h_tip, "mean_err_after_height_fit_m": float(res_h.mean()) if len(res_h) else None,
                              "max_err_after_height_fit_m": float(res_h.max()) if len(res_h) else None}}
    (ep / "calib.json").write_text(json.dumps(out, indent=1))
    vis = img0.copy()
    cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 255), 1)
    for x in np.arange(0.2, 0.6, 0.1):
        cv2.line(vis, tuple(to_px((x, Y_MIN)).astype(int)), tuple(to_px((x, Y_MAX)).astype(int)), (255, 255, 0), 1)
    for y in np.arange(-0.3, 0.31, 0.1):
        cv2.line(vis, tuple(to_px((X_MIN, y)).astype(int)), tuple(to_px((X_MAX, y)).astype(int)), (255, 255, 0), 1)
    for i, tip, _, e in rows:
        cv2.circle(vis, tuple(tip.astype(int)), 3, (0, 0, 255), -1)            # detected tip (red)
        cv2.drawMarker(vis, tuple(to_px(e).astype(int)), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)   # proprioception (green)
    cv2.imwrite(str(ep / "calib_overlay.jpg"), vis)
    c = out["effector_check"]
    print(f"k{meta['k']}: corners {corners.round(0).tolist()}; tips {c['frames']}/{len(frames)}, "
          f"err mean {100 * (c['mean_err_m'] or 0):.1f} cm max {100 * (c['max_err_m'] or 0):.1f} cm, bias {np.round(100 * bias, 1)} cm, "
          f"effector span {100 * c['eff_span_m']:.1f} cm; tip height fit {100 * (h_tip or 0):.1f} cm -> err mean "
          f"{100 * (c['mean_err_after_height_fit_m'] or 0):.1f} max {100 * (c['max_err_after_height_fit_m'] or 0):.1f} cm")


if __name__ == "__main__":
    main()
