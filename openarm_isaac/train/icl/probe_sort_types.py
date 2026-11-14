"""Is an object's type readable from the frozen tokens at its patch? Linear probes for size (short 5 cm / tall 7 cm),
colour and the joint type on the first frames of the sorting scenes: train on sort_train, test on sort_val.
Usage (from train/): python -m icl.probe_sort_types > ../out/probe_sort_types.txt"""
import numpy as np, torch
from icl.sort_data import SortStepDataset
torch.manual_seed(0)

def collect(root):
    ds = SortStepDataset(root, split="all", rule_aug=0.5)       # rule_aug > 0 only to build the object pixel cache
    g = ds.grid; X1, X3, Xc, ysz, ycol = [], [], [], [], []
    cols = sorted({o["colour"] for p in ds.pairs for o in p["execution"]["objects"].values()})
    for i, p in enumerate(ds.pairs):
        for h in ("execution", "demo"):
            tok = np.asarray(ds.patch["overhead"][ds.rows[i][h][0]], dtype=np.float32).reshape(g, g, -1)
            for n, o in p[h]["objects"].items():
                idx, _ = ds.px_to_label(np.asarray(ds.obj_px[(str(i), h)][n])); v, u = divmod(idx, g)
                nb = [tok[min(max(v + dv, 0), g - 1), min(max(u + du, 0), g - 1)] for dv in (-1, 0, 1) for du in (-1, 0, 1)]
                X1.append(tok[v, u]); X3.append(np.mean(nb, 0)); Xc.append(np.concatenate([tok[max(v - 1, 0), u], tok[v, u], tok[min(v + 1, g - 1), u]]))
                ysz.append(o["kind"] == "tall"); ycol.append(cols.index(o["colour"]))
    return [np.stack(a) for a in (X1, X3, Xc)], np.array(ysz, dtype=np.int64), np.array(ycol, dtype=np.int64), cols

def probe(Xtr, ytr, Xte, yte, n_cls, steps=600):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = torch.tensor((Xtr - mu) / sd), torch.tensor((Xte - mu) / sd); ytr_t = torch.tensor(ytr)
    lin = torch.nn.Linear(Xtr.shape[1], n_cls); opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(Xtr), ytr_t).backward(); opt.step()
    with torch.no_grad():
        return float((lin(Xtr).argmax(-1).numpy() == ytr).mean()), float((lin(Xte).argmax(-1).numpy() == yte).mean())

(tr, ysz, ycol, cols), (te, ysz_t, ycol_t, _) = collect("../data/sort_train"), collect("../data/sort_val")
print("objects: train", len(ysz), "val", len(ysz_t), "| tall share", round(float(ysz.mean()), 2), "| colours", cols)
for name, a, b in (("centre patch token", tr[0], te[0]), ("mean of the 3x3 patches around it", tr[1], te[1]), ("patch above + centre + below, concatenated", tr[2], te[2])):
    s = probe(a, ysz, b, ysz_t, 2); c = probe(a, ycol, b, ycol_t, len(cols)); t = probe(a, ycol * 2 + ysz, b, ycol_t * 2 + ysz_t, 2 * len(cols))
    print(f"{name}: size train {s[0]:.3f} val {s[1]:.3f} | colour val {c[1]:.3f} | type (colour, size) val {t[1]:.3f}")
