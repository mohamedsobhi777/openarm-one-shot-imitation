"""Can the frozen tokens tell the objects apart that the sorting models confuse? Linear probes on the cached DINOv2 tokens.

The sorting models with the pointer pathway still go on after the last object where an object that must stay shares
its colour with a moved demonstration object (and differs in size), or its size (and differs in colour, most often
orange against yellow) (tables.py sorthalfpick). Here: the token at the patch of an object's centre, in the first
frame of every demonstration and execution scene (all objects on the table). A ridge classifier reads the colour
(six classes), the size (short or tall) and the type (colour and size) from that single token, and from the token
together with its eight neighbours (what the appearance embedding of the last models sees). Trained on the training
split, tested on other splits. It reports the accuracy, the size accuracy per colour, and the confusions between
colours. A second part asks what the match needs: for two objects in different scenes, is the cosine similarity of
their tokens (after removing the mean token) higher when they have the same type than when they share only the colour
or only the size? Area under the ROC curve, same type against each kind of half match. A third part sorts with the
read: every object of the execution scene gets the outcome (bin A, bin B or leave) of the moved demonstration object
whose read colour and size it has, and is left where there is none. Which demonstration objects moved, and into which
bin, is taken from the records (the two demonstration pointers of the models find both almost always). The count of
pairs in which every object gets its true outcome says what a match on linearly read types would reach.

System python3 (numpy only):  python3 figs/probe_appearance.py [train split] [test split ...]
PROBE_CACHE=<dir> keeps the extracted tokens of every split there, so that a second run does not read the caches again.
"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icl.camera import ExternalCamera, TABLE_Z

DATA = Path(__file__).resolve().parents[2] / "data"
HEIGHTS = {"short": 0.05, "tall": 0.07}   # = icl.sort_data.HEIGHTS
CAM = ExternalCamera()


def samples(split):
    """Centre token, centre token with its eight neighbours, colour, size and (pair, half, name) of every object in
    the first frame of every scene."""
    cache = Path(os.environ["PROBE_CACHE"]) / f"probe_appearance_{split}.npz" if os.environ.get("PROBE_CACHE") else None
    if cache is not None and cache.exists():
        z = np.load(cache)
        return z["X1"], z["X9"], z["col"], z["kind"], [(int(i), str(h), str(n)) for i, h, n in z["sc"]]
    d = DATA / f"sort_{split}"
    meta = json.load(open(d / "tokens" / "meta.json")); tok = np.load(d / "tokens" / "overhead_patch.npy", mmap_mode="r")
    g = int(round(tok.shape[1] ** 0.5)); ppx = CAM.res / g
    X1, X9, col, kind, sc = [], [], [], [], []
    for i, l in enumerate(open(d / "index.jsonl")):
        p = json.loads(l)
        for part in ("demo", "execution"):
            r = meta["rows"][str(i)][part][0]; frame = np.asarray(tok[r], np.float32).reshape(g, g, -1)
            for n, o in p[part]["objects"].items():
                u, v = CAM.project(np.array([o["xy"][0], o["xy"][1], TABLE_Z + HEIGHTS[o["kind"]] / 2]))
                if not (0 <= u < CAM.res and 0 <= v < CAM.res): continue
                a, b = int(v // ppx), int(u // ppx)
                X1.append(frame[a, b])
                X9.append(np.concatenate([frame[min(max(a + da, 0), g - 1), min(max(b + db, 0), g - 1)] for da in (-1, 0, 1) for db in (-1, 0, 1)]))
                col.append(o["colour"]); kind.append(o["kind"]); sc.append((i, part, n))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X1=np.stack(X1), X9=np.stack(X9), col=np.array(col), kind=np.array(kind), sc=np.array([(str(i), h, n) for i, h, n in sc]))
    return np.stack(X1), np.stack(X9), np.array(col), np.array(kind), sc


def sort_with_read(split, sc, pc, pk, colours, kinds):
    """Sort with the read types: every object of the execution scene gets the outcome of the moved demonstration
    object of its read colour and size, 'leave' if there is none. -> pairs, pairs right with the true types (a check
    of the rule), pairs right with the read types, objects, objects with a wrong outcome, objects without a token."""
    read = {key: (colours[c], kinds[k]) for key, c, k in zip(sc, pc, pk)}
    n = ok_true = ok = n_obj = wrong = unread = 0
    for i, l in enumerate(open(DATA / f"sort_{split}" / "index.jsonl")):
        p = json.loads(l); dm, ex = p["demo"]["objects"], p["execution"]["objects"]
        def outcomes(rd, re):
            table = {rd(m): dm[m]["outcome"] for m in p["demo"]["order"]}
            return {e: table.get(re(e), "leave") for e in ex}
        want = {e: o["outcome"] for e, o in ex.items()}
        true = outcomes(lambda m: (dm[m]["colour"], dm[m]["kind"]), lambda e: (ex[e]["colour"], ex[e]["kind"]))
        got = outcomes(lambda m: read.get((i, "demo", m), ("?", m)), lambda e: read.get((i, "execution", e), ("?", "?")))
        unread += sum((i, "demo", m) not in read for m in p["demo"]["order"]) + sum((i, "execution", e) not in read for e in ex)
        n += 1; ok_true += true == want; ok += got == want; n_obj += len(ex); wrong += sum(got[e] != want[e] for e in ex)
    return n, ok_true, ok, n_obj, wrong, unread


def fit_all(X, targets, pairs, lams=(1.0, 10.0, 100.0, 1000.0, 10000.0)):
    """Ridge classifiers for several targets on the same features: {name: (labels, classes)} -> {name: (predict,
    ridge strength, accuracy on the held-out fifth of the training pairs that picked the strength)}. The Gram matrix
    is computed once for the held-out fifth and once for the rest and shared by all targets and strengths."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[(X - mu) / sd, np.ones(len(X))].astype(np.float32)
    names = list(targets); cols = np.cumsum([0] + [targets[n][1] for n in names])
    Y = np.concatenate([np.eye(targets[n][1], dtype=np.float32)[targets[n][0]] for n in names], 1)
    hold = pairs % 5 == 0
    Ga = (Z[~hold].T @ Z[~hold]).astype(np.float64); Gb = (Z[hold].T @ Z[hold]).astype(np.float64)
    Ba = (Z[~hold].T @ Y[~hold]).astype(np.float64); Bb = (Z[hold].T @ Y[hold]).astype(np.float64); I = np.eye(Z.shape[1])
    acc = {n: [] for n in names}
    for lam in lams:
        P = Z[hold] @ np.linalg.solve(Ga + lam * I, Ba).astype(np.float32)
        for k, n in enumerate(names):
            acc[n].append(float((P[:, cols[k]:cols[k + 1]].argmax(1) == targets[n][0][hold]).mean()))
    out = {}; W = {}
    for k, n in enumerate(names):
        j = int(np.argmax(acc[n])); lam = lams[j]
        if lam not in W: W[lam] = np.linalg.solve(Ga + Gb + lam * I, Ba + Bb).astype(np.float32)
        out[n] = ((lambda A, w=W[lam][:, cols[k]:cols[k + 1]]: np.c_[(A - mu) / sd, np.ones(len(A))].astype(np.float32) @ w), lam, acc[n][j])
    return out


def auc(pos, neg):
    """Probability that a positive scores above a negative (ties count half)."""
    v = np.r_[pos, neg]; _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]   # average rank of every value, from 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    train = sys.argv[1] if len(sys.argv) > 1 else "train"; tests = sys.argv[2:] or ["test"]
    A1, A9, acol, akind, asc = samples(train); pairs = np.array([s[0] for s in asc])
    colours = sorted(set(acol)); kinds = sorted(set(akind)); ci = {c: k for k, c in enumerate(colours)}; ki = {c: k for k, c in enumerate(kinds)}
    yc = np.array([ci[c] for c in acol]); yk = np.array([ki[k] for k in akind]); yt = yc * len(kinds) + yk
    print(f"% {len(yc)} objects in the first frames of sort_{train}; colours {colours}, sizes {kinds}")
    fits = {}
    for name, X in (("centre token", A1), ("centre token and its eight neighbours", A9)):
        for what, fit in fit_all(X, {"colour": (yc, len(colours)), "size": (yk, len(kinds)), "type": (yt, len(colours) * len(kinds))}, pairs).items():
            fits[name, what] = fit
        print(f"%   fitted on the {name}: held-out fifth of the training pairs " + ", ".join(f"{w} {fits[name, w][2]:.3f}" for w in ("colour", "size", "type")), flush=True)
    for t in tests:
        T1, T9, tcol, tkind, tsc = samples(t)
        zc = np.array([ci[c] for c in tcol]); zk = np.array([ki[k] for k in tkind]); zt = zc * len(kinds) + zk
        print(f"% sort_{t}: {len(zc)} objects")
        for name, X in (("centre token", T1), ("centre token and its eight neighbours", T9)):
            pc = fits[name, "colour"][0](X).argmax(1); pk = fits[name, "size"][0](X).argmax(1); pt = fits[name, "type"][0](X).argmax(1)
            print(f"%   {name}: colour {float((pc == zc).mean()):.3f}, size {float((pk == zk).mean()):.3f}, type {float((pt == zt).mean()):.3f} "
                  f"(ridge {fits[name, 'colour'][1]:g} / {fits[name, 'size'][1]:g} / {fits[name, 'type'][1]:g}; majority class {float(np.bincount(zc).max() / len(zc)):.3f} / {float(np.bincount(zk).max() / len(zk)):.3f})")
            print("%     size right per colour: " + ", ".join(f"{c} {float((pk[zc == ci[c]] == zk[zc == ci[c]]).mean()):.3f}" for c in colours)
                  + "; per size: " + ", ".join(f"{k} {float((pk[zk == ki[k]] == zk[zk == ki[k]]).mean()):.3f}" for k in kinds))
            conf = np.zeros((len(colours), len(colours)), int)
            for a, b in zip(zc, pc): conf[a, b] += 1
            wrong = [(conf[a, b] + conf[b, a], colours[a], colours[b], conf[a].sum() + conf[b].sum()) for a in range(len(colours)) for b in range(a + 1, len(colours))]
            print("%     colour confusions (either way, of the objects of the two colours): " + ", ".join(f"{a} / {b} {n}/{m}" for n, a, b, m in sorted(wrong, reverse=True)[:5]))
            n, ok_true, ok, n_obj, bad, unread = sort_with_read(t, tsc, pc, pk, colours, kinds)
            print(f"%     sorting with the read colour and size: every object gets its true outcome in {ok} of {n} pairs ({ok / n:.3f}; with the true types {ok_true}); "
                  f"{bad} of {n_obj} objects get a wrong outcome; {unread} objects without a token", flush=True)
        # what the match needs: similarity of two objects in different scenes, same type against half matches
        rng = np.random.default_rng(0)
        for name, X in (("centre token", T1), ("centre token and its eight neighbours", T9)):
            Z = X - X.mean(0); Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
            idx = rng.choice(len(Z), size=min(len(Z), 1500), replace=False); S = Z[idx] @ Z[idx].T
            c, k = zc[idx], zk[idx]; scene = np.array([hash(tsc[j][:2]) for j in idx]); iu = np.triu_indices(len(idx), 1)
            other = scene[iu[0]] != scene[iu[1]]; sc_ = c[iu[0]] == c[iu[1]]; sk_ = k[iu[0]] == k[iu[1]]; s = S[iu]
            same = s[other & sc_ & sk_]; hc = s[other & sc_ & ~sk_]; hk = s[other & ~sc_ & sk_]; none = s[other & ~sc_ & ~sk_]
            oy = {ci.get("orange"), ci.get("yellow")}
            hoy = s[other & sk_ & np.array([{a, b} == oy for a, b in zip(c[iu[0]], c[iu[1]])])]
            print(f"%   cosine similarity of two objects in different scenes, {name}: same type {np.median(same):+.2f}, same colour other size {np.median(hc):+.2f}, "
                  f"same size other colour {np.median(hk):+.2f}, orange against yellow at the same size {np.median(hoy):+.2f}, nothing shared {np.median(none):+.2f} (medians); "
                  f"area under the curve, same type against: same colour other size {auc(same, hc):.3f}, same size other colour {auc(same, hk):.3f}, "
                  f"orange against yellow at the same size {auc(same, hoy):.3f}, nothing shared {auc(same, none):.3f} ({len(same)}, {len(hc)}, {len(hk)}, {len(hoy)}, {len(none)} pairs)")


if __name__ == "__main__":
    main()
