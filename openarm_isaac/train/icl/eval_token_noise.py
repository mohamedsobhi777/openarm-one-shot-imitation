"""How do the sorting decisions respond to isotropic noise on the frozen tokens?

Two renders of one frame give tokens with a cosine of about 0.973, and that difference changes the outcome of an
episode in about one pair of ten (scripts/render_noise_probe.py). Is the size of the difference what matters, or
its direction? Here every token of every frame, demonstration and query, gets Gaussian noise of a random direction
whose norm is `noise` times the norm of the token. For every split the evaluation of icl.train_sort.evaluate is
repeated with `draws` independent draws of the noise. Counted over the splits: episodes right without noise and per
draw, the share of the episodes whose outcome (every step right or not) differs from the outcome without noise, and
the share whose outcome differs between two draws.

Which level matches two renders depends on the comparison. A token and its noisy version have a cosine of
1 / sqrt(1 + noise^2) ("cosine" in the output: 0.973 at 0.24); two noisy versions of one token have
1 / (1 + noise^2) ("cosine_two_draws": 0.973 at 0.167). The counterpart of the probe's "two renders give another
outcome" is therefore "two_draws_differ" at about 0.167, where both versions deviate from the token as two renders
deviate from their mean, or "differs_from_clean" at about 0.24, where the token itself is taken as the one render.

python -m icl.eval_token_noise <run>/best.pt [--noise 0.23,0.5] [--draws 3] [--splits test,test2,test3,held] [--data ../data]
    -> <run>/tokennoise.json
"""
import argparse, json
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from .sort_data import SortStepDataset
from .sort_model import SortICLModel
from .train_sort import evaluate


class NoisyTokens(SortStepDataset):
    """Tokens with isotropic noise of relative norm `noise`; the noise of a sample depends only on (draw, sample)."""
    noise, draw = 0.0, 0

    def frames_for(self, i, j, demo_rows=None, half="execution", demo_pair=None):
        tokens, ids, valid = super().frames_for(i, j, demo_rows=demo_rows, half=half, demo_pair=demo_pair)
        if self.noise > 0:
            g = torch.Generator().manual_seed((1_000_003 * self.draw + 9176 * int(i) + 31 * int(j) + (half == "execution")) % (2 ** 31 - 1))
            for c, t in tokens.items():
                e = torch.randn(t.shape, generator=g)
                tokens[c] = t + e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6) * t.norm(dim=-1, keepdim=True) * self.noise
        return tokens, ids, valid


def episodes(rows):
    by = {}
    for r in rows:
        by.setdefault(r["pair"], []).append(r["step_ok_set"])
    return {p: all(v) for p, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--noise", default="0.23,0.5"); ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--splits", default="test,test2,test3,held"); ap.add_argument("--data", default="../data")
    a = ap.parse_args()
    dev = "cuda"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False); cfg = ck["config"]; cams = cfg["cams"].split(",")
    levels = [float(x) for x in a.noise.split(",")]
    res = {"ckpt": str(a.ckpt), "step": ck["step"], "splits": a.splits.split(","), "draws": a.draws, "levels": {}}
    model = None; clean = {}; noisy = {s: [dict() for _ in range(a.draws)] for s in levels}
    for sp in res["splits"]:
        ds = NoisyTokens(Path(a.data) / f"sort_{sp}", split="all", cams=cams)
        if model is None:
            model = SortICLModel(diff_match=cfg.get("diff_match", False), in_dim=ds.meta["dim"], d=cfg["d"], grids={c: ck["grids"][c] for c in cams}, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"],
                                 demo_pointer=cfg.get("demo_pointer", False), goal_given_pick=cfg.get("goal_given_pick", False),
                                 dest_pointer=cfg.get("dest_pointer", False), joint_stop=cfg.get("joint_stop", False), app_context=cfg.get("app_context", False),
                                 local_pick=cfg.get("local_pick", False), stay_pointer=cfg.get("stay_pointer", False), type_match=cfg.get("type_match", False),
                                 stay_gain=cfg.get("stay_gain", 1.0)).to(dev)
            model.load_state_dict(ck["model"])
        ds.noise = 0.0
        clean.update({(sp, p): ok for p, ok in episodes(evaluate(model, ds, dev)[1]).items()})
        for s in levels:
            for k in range(a.draws):
                ds.noise, ds.draw = s, k
                noisy[s][k].update({(sp, p): ok for p, ok in episodes(evaluate(model, ds, dev)[1]).items()})
    keys = sorted(clean); n = len(keys)
    res["episodes"] = n; res["right_clean"] = int(sum(clean[k] for k in keys))
    for s in levels:
        m = np.array([[noisy[s][k][key] for k in range(a.draws)] for key in keys], bool)
        c = np.array([clean[key] for key in keys], bool)
        res["levels"][str(s)] = {"cosine": float(1 / np.sqrt(1 + s * s)), "cosine_two_draws": float(1 / (1 + s * s)), "right_per_draw": m.sum(0).tolist(),
                                 "differs_from_clean": float(np.mean(m != c[:, None])),
                                 "two_draws_differ": float(np.mean([m[:, x] != m[:, y] for x, y in combinations(range(a.draws), 2)])) if a.draws > 1 else None,
                                 "right_only_clean": int((c[:, None] & ~m).sum()), "right_only_noisy": int((~c[:, None] & m).sum())}
    (Path(a.ckpt).parent / "tokennoise.json").write_text(json.dumps(res))
    print(f"{Path(a.ckpt).parent.name}: {res['right_clean']}/{n} episodes right without noise; " + "; ".join(
        f"noise {s} (cosine with the token {v['cosine']:.3f}, of two draws {v['cosine_two_draws']:.3f}): right per draw {v['right_per_draw']}, another outcome than without noise in {v['differs_from_clean']:.3f}, two draws differ in {v['two_draws_differ']:.3f}"
        for s, v in res["levels"].items()))


if __name__ == "__main__":
    main()
