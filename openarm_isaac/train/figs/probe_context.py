"""Does one frozen patch token know what is elsewhere in the image? A linear probe on the cached DINOv2 tokens.

The `local_pick` sorting model scores a patch by a linear read of its frozen token, a bias per patch position and
its match with the demonstrated objects, and still stops by the number of demonstration steps (tables.py sortsteps).
That is possible only if the token of a patch carries information about the rest of the scene. Here: the token at
the patch of an object that never moves (an object the rule leaves) in every key frame of its scene, where the only
thing that changes between the frames is that more objects have been put into the bins. A ridge classifier reads the
number of objects in the bins from that single token; trained on the training split, tested on other splits, against
the majority class and against the same classifier with the frame labels permuted within each scene.

System python3 (numpy only):  python3 figs/probe_context.py [train split] [test split ...]
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icl.camera import ExternalCamera, TABLE_Z

DATA = Path(__file__).resolve().parents[2] / "data"
HEIGHTS = {"short": 0.05, "tall": 0.07}   # = icl.sort_data.HEIGHTS
CAM = ExternalCamera()


def samples(split, which="leave", rng=None):
    """(token, objects in the bins, scene id) for every never-moved object ("leave") or every object still on the
    table that the rule sorts ("sortable") in every key frame of every demonstration and execution scene."""
    d = DATA / f"sort_{split}"
    meta = json.load(open(d / "tokens" / "meta.json")); tok = np.load(d / "tokens" / "overhead_patch.npy", mmap_mode="r")
    g = int(round(tok.shape[1] ** 0.5)); ppx = CAM.res / g
    X, y, sc = [], [], []
    for i, l in enumerate(open(d / "index.jsonl")):
        p = json.loads(l)
        for part in ("demo", "execution"):
            ob, order, rows = p[part]["objects"], p[part]["order"], meta["rows"][str(i)][part]
            assert len(rows) == len(order) + 1
            for f, r in enumerate(rows):
                names = [n for n, o in ob.items() if o["outcome"] == "leave"] if which == "leave" else order[f:]
                for n in names:
                    o = ob[n]; u, v = CAM.project(np.array([o["xy"][0], o["xy"][1], TABLE_Z + HEIGHTS[o["kind"]] / 2]))
                    if not (0 <= u < CAM.res and 0 <= v < CAM.res): continue
                    X.append(np.asarray(tok[r, int(v // ppx) * g + int(u // ppx)], np.float32)); y.append(f); sc.append((i, part))
    X = np.stack(X); y = np.array(y)
    if rng is not None:   # control: permute the frame labels within each scene (keeps every scene's label set)
        scenes = {}
        for k, s in enumerate(sc): scenes.setdefault(s, []).append(k)
        for ks in scenes.values():
            ks = np.array(ks); y[ks] = y[rng.permutation(ks)]
    return X, y, sc


def ridge_fit(X, y, lam, n_cls):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]; Y = np.eye(n_cls)[y]
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Y)
    return lambda A: np.c_[(A - mu) / sd, np.ones(len(A))] @ W


def main():
    train = sys.argv[1] if len(sys.argv) > 1 else "train"; tests = sys.argv[2:] or ["test"]
    rng = np.random.default_rng(0)
    for which in ("leave", "sortable"):
        Xa, ya, sa = samples(train, which); n_cls = 4; ya = np.minimum(ya, n_cls - 1)   # classes 0, 1, 2, 3 or more
        pairs = np.array([s[0] for s in sa]); hold = pairs % 5 == 0                     # pick the ridge strength on a fifth of the training pairs
        best = max((float((ridge_fit(Xa[~hold], ya[~hold], lam, n_cls)(Xa[hold]).argmax(1) == ya[hold]).mean()), lam) for lam in (1.0, 10.0, 100.0, 1000.0))
        fit = ridge_fit(Xa, ya, best[1], n_cls)
        Xp, yp, _ = samples(train, which, rng); yp = np.minimum(yp, n_cls - 1); fit_p = ridge_fit(Xp, yp, best[1], n_cls)
        print(f"% token at an object on the table ({which}): {len(ya)} training tokens from sort_{train}, ridge {best[1]:g} (held-out training pairs {best[0]:.3f})")
        for t in tests:
            Xt, yt, _ = samples(t, which); yt = np.minimum(yt, n_cls - 1)
            s = fit(Xt); pred = s.argmax(1); maj = np.bincount(ya, minlength=n_cls).argmax()
            exp = s @ np.arange(n_cls)
            per = ", ".join(f"{c}{'+' if c == n_cls - 1 else ''}: {float((pred[yt == c] == c).mean()):.2f} of {int((yt == c).sum())}" for c in range(n_cls))
            print(f"%   sort_{t}: objects in the bins read with accuracy {float((pred == yt).mean()):.3f} from {len(yt)} tokens (majority class {float((yt == maj).mean()):.3f}; labels permuted within the scene {float((fit_p(Xt).argmax(1) == yt).mean()):.3f}); "
                  f"none against some: {float(((pred > 0) == (yt > 0)).mean()):.3f}; correlation of the read count with the true one {float(np.corrcoef(exp, yt)[0, 1]):.2f}; per class {per}")


if __name__ == "__main__":
    main()
