"""How well the match of a sorting checkpoint tells object types apart, on a dataset split.

For every pair, every object of the execution scene (first frame) is scored against every object of its
demonstration's first frame with the model's own match (the bilinear form between the appearance embeddings that
the pick and the stay gate use; SortICLModel.forward, out["type_match"]). Works for checkpoints trained with and
without --type-match: the scores exist either way, the option only adds a loss on them.

Reported: the share of execution objects whose best-scoring demonstration object has their colour and size (all
objects, and those with at least one demonstration object that shares only the colour or only the size), and the
probability that a same-type pair scores above a pair of another kind (AUC) for each kind: same colour and other
size, same size and other colour, nothing shared, and orange beside yellow at equal size.

python -m icl.eval_type_match <run>/best.pt <data_dir> [--name test] [--cpu] -> <run>/typematch_<name>.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .sort_data import SortStepDataset
from .sort_model import SortICLModel


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate([pos, neg]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]                      # mid-ranks, 1-based
    return float((rank[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def kind_of(o, p):
    if o["colour"] == p["colour"] and o["kind"] == p["kind"]:
        return "same"
    if o["colour"] == p["colour"]:
        return "colour_only"
    if o["kind"] == p["kind"]:
        return "orange_yellow" if {o["colour"], p["colour"]} == {"orange", "yellow"} else "size_only"
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("data_dir"); ap.add_argument("--name", default="test"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    if dev == "cpu":
        torch.set_num_threads(4)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    assert cfg.get("demo_pointer"), "the match exists only with --demo-pointer"
    ds = SortStepDataset(a.data_dir, split="all", cams=cams, type_labels=True)
    model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                         demo_pointer=True, goal_given_pick=cfg.get("goal_given_pick", False), dest_pointer=cfg.get("dest_pointer", False),
                         joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                         local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False), type_match=True, stay_gain=cfg.get("stay_gain", 1.0)).to(dev)
    missing = model.load_state_dict(ck["model"], strict=False)
    assert set(missing.missing_keys) <= {"tm_scale", "tm_bias"} and not missing.unexpected_keys, missing
    model.eval()
    scores = {k: [] for k in ("same", "colour_only", "size_only", "orange_yellow", "none")}
    top = {"all": [], "with_half_match": [], "without_half_match": []}
    first = [n for n, (i, h, j) in enumerate(ds.samples) if j == 0]          # first frame of every execution scene
    with torch.no_grad():
        for n in first:
            it = ds[n]; i = it["pair"]; ex = ds.pairs[i]["execution"]; dob = ds.pairs[it["demo_pair"]]["demo"]["objects"]
            tok = {c: t[None].to(dev) for c, t in it["tokens"].items()}
            s = model(tok, it["frame_ids"][None].to(dev), it["valid"][None].to(dev))["type_match"][0].float().cpu().numpy()
            qn, dn = list(ex["objects"]), list(dob)
            for qa, nm in enumerate(qn):
                o = ex["objects"][nm]; row = s[int(it["tm_q"][qa]), it["tm_d"][: len(dn)].numpy()]
                kinds = [kind_of(o, dob[d]) for d in dn]
                for sc, k in zip(row, kinds):
                    scores[k].append(float(sc))
                ok = kinds[int(np.argmax(row))] == "same"
                top["all"].append(ok)
                top["with_half_match" if any(k in ("colour_only", "size_only", "orange_yellow") for k in kinds) else "without_half_match"].append(ok)
    res = {"ckpt": str(a.ckpt), "step": ck["step"], "data": a.data_dir, "trained_with_type_match": bool(cfg.get("type_match", False)),
           "n_pairs": len(first), "n_scores": {k: len(v) for k, v in scores.items()},
           "top1": {k: {"right": int(np.sum(v)), "n": len(v)} for k, v in top.items()},
           "auc_same_against": {k: auc(scores["same"], scores[k]) for k in scores if k != "same"},
           "mean_score": {k: (float(np.mean(v)) if v else None) for k, v in scores.items()},
           "scores": {k: [round(x, 3) for x in v] for k, v in scores.items()}}   # raw scores, to pool splits exactly
    out = Path(a.ckpt).parent / f"typematch_{a.name}.json"
    out.write_text(json.dumps(res, indent=1))
    t = res["top1"]
    print(f"{Path(a.ckpt).parent.name} {a.name}: best-scoring demo object has the type of the object: {t['all']['right']}/{t['all']['n']}"
          f" (with a half match in the demo {t['with_half_match']['right']}/{t['with_half_match']['n']}, without {t['without_half_match']['right']}/{t['without_half_match']['n']});"
          f" AUC same against " + ", ".join(f"{k} {v:.3f}" if v is not None else f"{k} -" for k, v in res["auc_same_against"].items()))


if __name__ == "__main__":
    main()
