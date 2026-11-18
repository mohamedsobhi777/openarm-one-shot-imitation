"""How far do the query tokens of a query-side fine-tuned encoder (icl.train_qft) move from the cached ones?

For best.pt of a run: the overhead tokens of the execution start frame of every pair of a split, encoded live, against
the frozen cache (tokens_pool2): their mean cosine; the share of the squared change carried by one shift common to all
tokens and frames, and the cosine once that shift is removed; the norm of the shift over the mean token norm; and the
cosine of the patterns within a frame (each frame's mean token removed from live and cached tokens).

python -m icl.eval_qft_shift <run> [<run> ...] [--data ../data/rel_test]  -> ../runs/<run>/token_shift_<split>.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch

from .data import PairDataset
from .train_qft import QueryEncoder, query_tokens


def cos(a, b):
    return float(np.mean(np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--data", default="../data/rel_test"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ds = PairDataset(a.data, split="all", cams=["overhead"], tokens_dir="tokens_pool2")
    qi = ds.frame_of["execution"]
    for run in a.runs:
        ck = torch.load(Path("../runs") / run / "best.pt", map_location="cpu", weights_only=False)
        enc = QueryEncoder(ft_blocks=ck["config"]["ft_blocks"]).to(a.device)
        enc.m.load_state_dict(ck["enc"], strict=False)
        live = query_tokens(enc, ds, a.device)
        ks = sorted(live)
        L = np.stack([live[k] for k in ks]).astype(np.float32)                                   # (pairs, T, D)
        C = np.stack([np.asarray(ds.patch["overhead"][k, qi], np.float32) for k in ks])
        D = L - C; mu = D.reshape(-1, D.shape[-1]).mean(0)
        res = {"run": run, "step": ck["step"], "data": a.data, "n_frames": len(ks), "cosine": cos(L, C),
               "share_of_change_in_common_shift": float((mu ** 2).sum() * D.shape[0] * D.shape[1] / (D ** 2).sum()),
               "cosine_after_removing_common_shift": cos(L - mu, C),
               "shift_norm_over_mean_token_norm": float(np.linalg.norm(mu) / np.linalg.norm(C, axis=-1).mean()),
               "cosine_within_frame": cos((L - L.mean(1, keepdims=True)).reshape(-1, L.shape[-1]), (C - C.mean(1, keepdims=True)).reshape(-1, C.shape[-1]))}
        (Path("../runs") / run / f"token_shift_{Path(a.data).name.replace('rel_', '')}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
