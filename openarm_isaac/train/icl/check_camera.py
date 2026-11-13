"""Validate the pinhole model against the instance masks of a generated dataset: projected object centres vs mask centroids."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from icl.camera import CAM, TABLE_Z, CYL_HEIGHT, CUP_HEIGHT
root = Path(sys.argv[1])
errs = []
for line in list(open(root / "index.jsonl"))[:30]:
    pair = json.loads(line)
    for half in ("demo", "execution"):
        rec = pair[half]; fr = rec["frames"]["start"]
        mask = np.asarray(Image.open(root / fr["overhead_mask"]))
        labels = {int(k): v for k, v in fr["mask_labels"].items()}
        for name, o in rec["objects"].items():
            ids = [k for k, v in labels.items() if f"/World/Objects/{o['prim']}/" in v or v.endswith(f"/World/Objects/{o['prim']}")]
            m = np.isin(mask, ids)
            if m.sum() < 20:
                continue
            vv, uu = np.nonzero(m)
            h = CUP_HEIGHT if o["kind"] == "cup" else CYL_HEIGHT
            # centroid of the visible silhouette is biased towards the top face; compare with the top-face centre
            top = CAM.project([o["xy"][0], o["xy"][1], TABLE_Z + h])
            mid = CAM.project([o["xy"][0], o["xy"][1], TABLE_Z + h / 2])
            errs.append((o["kind"], np.hypot(uu.mean() - mid[0], vv.mean() - mid[1]), np.hypot(uu.mean() - top[0], vv.mean() - top[1])))
            # round trip: unproject the mask centroid at mid height
            back = CAM.unproject([uu.mean(), vv.mean()], TABLE_Z + h / 2)
            errs[-1] = errs[-1] + (np.hypot(back[0] - o["xy"][0], back[1] - o["xy"][1]),)
for kind in ("cylinder", "cup"):
    e = np.array([x[1:] for x in errs if x[0] == kind])
    print(f"{kind}: n={len(e)} centroid-vs-mid px mean {e[:,0].mean():.1f} max {e[:,0].max():.1f} | centroid-vs-top px mean {e[:,1].mean():.1f} | unproject@mid err cm mean {100*e[:,2].mean():.2f} max {100*e[:,2].max():.2f}")
