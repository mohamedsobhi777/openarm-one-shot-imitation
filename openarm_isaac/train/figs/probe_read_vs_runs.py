"""Do the episodes that every one of several sorting runs fails coincide with the pairs that the linear read of colour
and size gets wrong (figs/probe_appearance.py: ridge classifiers on the token at an object's centre and its eight
neighbours, fitted on the training split)? For every pair of the evaluation splits the read sorts as in
probe_appearance.sort_with_read; the pairs are then tabulated by the number of the runs that fail them (rows of
icl.eval_sort_ckpt) and by whether the read gives an object a wrong outcome.

System python3 (numpy only), from openarm_isaac/train:
  python3 figs/probe_read_vs_runs.py <run> [<run> ...]      (PROBE_CACHE=<dir> as in probe_appearance.py)
"""
import sys, json, collections
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_appearance as P
from tables import _sort_eps
splits = ["test", "test2", "test3", "held"]; runs = sys.argv[1:]
A1, A9, acol, akind, asc = P.samples("train"); pairs = np.array([s[0] for s in asc])
colours = sorted(set(acol)); kinds = sorted(set(akind)); ci = {c: k for k, c in enumerate(colours)}; ki = {c: k for k, c in enumerate(kinds)}
yc = np.array([ci[c] for c in acol]); yk = np.array([ki[k] for k in akind])
fits = P.fit_all(A9, {"colour": (yc, len(colours)), "size": (yk, len(kinds))}, pairs)
E = {r: {(sp, i): bool(v[0]) for sp in splits for i, v in _sort_eps(r, sp).items()} for r in runs}
keys = list(E[runs[0]]); nf = {k: sum(not E[r][k] for r in runs) for k in keys}
read_wrong = {}; nobj = nbad = 0; detail = {}
for sp in splits:
    T1, T9, tcol, tkind, tsc = P.samples(sp)
    pc = fits["colour"][0](T9).argmax(1); pk = fits["size"][0](T9).argmax(1)
    read = {key: (colours[c], kinds[k]) for key, c, k in zip(tsc, pc, pk)}
    for i, l in enumerate(open(P.DATA / f"sort_{sp}" / "index.jsonl")):
        p = json.loads(l); dm, ex = p["demo"]["objects"], p["execution"]["objects"]
        table = {read.get((i, "demo", m), ("?", m)): dm[m]["outcome"] for m in p["demo"]["order"]}
        got = {e: table.get(read.get((i, "execution", e), ("?", "?")), "leave") for e in ex}
        bad = [e for e in ex if got[e] != ex[e]["outcome"]]
        read_wrong[(sp, i)] = bool(bad); nobj += len(ex); nbad += len(bad)
        if bad:
            mis = [(n, h) for (j, h, n) in tsc if j == i and h in ("demo", "execution") and read[(j, h, n)] != (p[h]["objects"][n]["colour"], p[h]["objects"][n]["kind"])]
            detail[(sp, i)] = [f"{h} {p[h]['objects'][n]['colour']} {p[h]['objects'][n]['kind']} read as {' '.join(read[(i, h, n)])}" for n, h in mis]
print(f"linear read (3x3 tokens): every object gets its true outcome in {sum(not v for v in read_wrong.values())} of {len(read_wrong)} pairs; per split " +
      ", ".join(f"{sp} {sum(not read_wrong[k] for k in read_wrong if k[0] == sp)}/{sum(k[0] == sp for k in read_wrong)}" for sp in splits) + f"; {nbad} of {nobj} objects wrong")
tab = collections.Counter((nf[k], read_wrong[k]) for k in keys)
print(f"episodes by (number of the {len(runs)} runs {', '.join(runs)} that fail them, linear read wrong):", dict(sorted(tab.items())))
for k in keys:
    if read_wrong[k]:
        print("  read wrong:", k, "| runs failing:", nf[k], "|", "; ".join(detail[k]))
