"""How much do two counts say about the stop decision in the training samples? Labels only: no tokens, no model.

For every training sample as train_sort draws it (seen rules, demonstration re-paired, demonstration scenes as
queries, relabelling under another rule with probability --rule-aug) the cell is (steps of the demonstration shown,
objects already sorted in the frame) and the label is stop or pick. A model that reads both counts can predict the
label from the cell alone as well as the shares printed here allow; `tables.py sortprior` sets the model's stop
errors on the test splits beside them, and `train_sort --balance-stop` weights the loss so that the cell says nothing.

python -m icl.sort_label_prior <train_dir> <out.json> [draws per sample, default 20] [rule_aug, default 0.5]
"""
import json, sys
import numpy as np
import torch
from .sort_data import SortStepDataset


def main():
    root, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20; aug = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    torch.manual_seed(0)
    res = {"data": root.rstrip("/").split("/")[-1], "draws_per_sample": reps, "rule_aug": aug}
    for name, kw in (("training", dict(repair=True, demo_scenes=True, rule_aug=aug)), ("execution_scenes_only", dict(repair=True, demo_scenes=False, rule_aug=aug)),
                     ("generated_pairs", dict(repair=False, demo_scenes=False, rule_aug=0.0))):
        ds = SortStepDataset(root, split="seen", **kw)
        ds.frames_for = lambda *a, **k: ({}, torch.zeros(1), torch.zeros(1))   # labels only
        cnt = np.zeros((8, 8, 2), int)
        for _ in range(reps if (kw["repair"] or kw["rule_aug"]) else 1):
            for n in range(len(ds)):
                it = ds[n]; cnt[min(it["n_demo"], 7), min(it["j"], 7), int(it["stop"])] += 1
        res[name] = {"samples": len(ds), "cells": {f"{D},{j}": [int(cnt[D, j].sum()), float(cnt[D, j, 1] / cnt[D, j].sum())]
                                                    for D in range(8) for j in range(8) if cnt[D, j].sum()}}
        # how well the cell alone predicts the label: accuracy of the majority label per cell
        res[name]["cell_only_accuracy"] = float(sum(cnt[D, j].max() for D in range(8) for j in range(8)) / cnt.sum())
        res[name]["stop_share"] = float(cnt[..., 1].sum() / cnt.sum())
    json.dump(res, open(out, "w"), indent=1)
    for name in ("training", "execution_scenes_only", "generated_pairs"):
        r = res[name]
        print(f"{name}: {r['samples']} samples, stop is the label in {r['stop_share']:.3f}, the cell alone gives the label in {r['cell_only_accuracy']:.3f}: "
              + ", ".join(f"({k}) {v[1]:.2f}" for k, v in r["cells"].items()))


if __name__ == "__main__":
    main()
