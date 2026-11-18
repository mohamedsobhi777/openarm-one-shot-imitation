"""Object-token arm: the decision model of the state oracle (icl.state_oracle) on object tokens taken from the frozen
image features instead of exact colours. This is the review's object-token arm, with its privilege, object positions
from the simulator, reported openly.

Every object of a frame (cylinders cyl0..cyl4, then the cup) is one token [x, y, cup flag, moved flag, f], where f is
the frozen DINOv2 token of the overhead camera (the 16x16 cache, tokens_pool2) interpolated bilinearly at the
object's projected centre: its table position from the simulator at half its height, which lies within about 1 px of
the centroid of the simulator's object mask (a token covers 28 px). The oracle's colour one-hot is dropped, so what an
object looks like has to be read from f. In the demonstration's end frame the moved object is at the demonstrated
goal, as in the oracle. Layers, losses, optimiser, schedule, validation and swap tests are the oracle's; the image
feature passes a LayerNorm before the input MLP, and the appearance compared by --match is the token without its
position and moved flag. --match is the pointer-and-match pathway; without it the plain Transformer. best.pt is
chosen by the validation queries with the right object and the goal within 2 cm and evaluated on --test-dir:
<out>/eval_test.json and <out>/eval_test_rows.json (one row per query, as icl.train_heads writes them).

python -m icl.object_tokens <train_dir> <val_dir> --out runs/<name> [--steps 8000] [--seed 0] [--match]
    [--tokens-dir tokens_pool2] [--test-dir ../data/rel_test]
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera import CAM, CUP_HEIGHT, CYL_HEIGHT, TABLE_Z
from .data import MAX_CYL, feasible_cyls
from .state_oracle import N_OBJ, StateDataset, collate, swap_tests

IMG = 384
FEAT = 4 + IMG          # x, y, cup flag, moved flag (zero unless --moved-flag), image feature


def sample_token(grid_tokens: np.ndarray, px, ppx: float) -> np.ndarray:
    """Bilinear interpolation of a (g*g, D) row-major token grid at pixel px = (u, v); token centres at (i + 0.5) ppx."""
    g = int(round(np.sqrt(len(grid_tokens))))
    u = float(np.clip(px[0] / ppx - 0.5, 0, g - 1)); v = float(np.clip(px[1] / ppx - 0.5, 0, g - 1))
    u0, v0 = int(np.floor(u)), int(np.floor(v)); u1, v1 = min(u0 + 1, g - 1), min(v0 + 1, g - 1)
    a, b = u - u0, v - v0
    t = lambda vv, uu: grid_tokens[vv * g + uu].astype(np.float32)
    return (1 - a) * (1 - b) * t(v0, u0) + a * (1 - b) * t(v0, u1) + (1 - a) * b * t(v1, u0) + a * b * t(v1, u1)


class ObjectTokenDataset(StateDataset):
    def frame_tokens(self, rec: dict, pair: int, frame: int, moved: str | None = None, moved_xy=None):
        x = np.zeros((N_OBJ, FEAT), np.float32); valid = np.zeros(N_OBJ, bool)
        grid_tokens = self.patch["overhead"][pair][frame]
        for i in range(N_OBJ):
            name = f"cyl{i}" if i < MAX_CYL else rec["ref"]
            o = rec["objects"].get(name)
            if o is None:
                continue
            xy = moved_xy if name == moved else o["xy"]
            px = CAM.project([xy[0], xy[1], TABLE_Z + (CYL_HEIGHT if i < MAX_CYL else CUP_HEIGHT) / 2])
            x[i, :2] = xy; x[i, 2] = float(i == MAX_CYL)
            x[i, 4:] = sample_token(grid_tokens, np.asarray(px), self.ppx)
            valid[i] = True
        return x, valid

    def context(self, k: int, half: str, d: int):
        demo = self.pairs[d]["demo"]
        s0 = self.frame_tokens(demo, d, 0)
        s1 = self.frame_tokens(demo, d, self.demo_end, demo["target"], demo["goal_xy"])
        q = self.frame_tokens(self.pairs[k][half], k, self.frame_of[half])
        x = np.stack([s0[0], s1[0], q[0]]); v = np.stack([s0[1], s1[1], q[1]])
        if self.moved_flag:
            x[:2, int(demo["target"][3:]), 3] = 1
        return torch.from_numpy(x), torch.from_numpy(v)


class ObjectTokenICL(nn.Module):
    """icl.state_oracle.StateICL on these object tokens (same layers and heads)."""
    def __init__(self, d=128, heads=4, layers=4, drop=0.1, match=False):
        super().__init__()
        self.match = match
        self.img_norm = nn.LayerNorm(IMG)
        if match:
            self.app = nn.Linear(FEAT, d); self.mq = nn.Linear(d, d); self.mk = nn.Linear(d, d)
        self.inp = nn.Sequential(nn.Linear(FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.frame_emb = nn.Embedding(3, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True), layers)
        self.norm = nn.LayerNorm(d)
        self.pick = nn.Linear(d, 1)
        self.goal = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.moved = nn.Linear(d, 1)

    def forward(self, x, valid):
        B = x.shape[0]
        x = torch.cat([x[..., :4], self.img_norm(x[..., 4:])], -1)
        h = self.inp(x) + self.frame_emb.weight[:, None]
        h = h.reshape(B, 3 * N_OBJ, -1)
        h = self.norm(self.enc(h, src_key_padding_mask=~valid.reshape(B, -1)))
        q = h[:, 2 * N_OBJ:]
        logits = self.pick(q).squeeze(-1).masked_fill(~valid[:, 2], -1e4)
        qm = (q * valid[:, 2, :, None]).sum(1) / valid[:, 2].sum(1, keepdim=True)
        self.moved_logits = torch.stack([self.moved(h[:, :N_OBJ]).squeeze(-1).masked_fill(~valid[:, 0], -1e4),
                                         self.moved(h[:, N_OBJ:2 * N_OBJ]).squeeze(-1).masked_fill(~valid[:, 1], -1e4)], 1)
        if self.match:
            xa = x.clone(); xa[..., :2] = 0; xa[..., 3] = 0          # appearance only: no position, no hint flag
            app = self.app(xa)
            w = self.moved_logits.softmax(-1)
            desc = 0.5 * (torch.einsum("bn,bnd->bd", w[:, 0], app[:, 0]) + torch.einsum("bn,bnd->bd", w[:, 1], app[:, 1]))
            m = (self.mq(app[:, 2]) * self.mk(desc)[:, None]).sum(-1) * app.shape[-1] ** -0.5
            logits = logits + m.masked_fill(~valid[:, 2], 0)
        return logits, self.goal(qm)


@torch.no_grad()
def evaluate(model, ds, dev, swaps=True):
    """icl.state_oracle.evaluate, also returning one row per query (pair, pick right, goal error)."""
    model.eval()
    rows = []
    for b in torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate, num_workers=2):
        logits, goal = model(b["x"].to(dev), b["valid"].to(dev))
        err = (goal.cpu() - b["goal_xy"]).norm(dim=-1)
        for i in range(len(err)):
            k = int(b["pair"][i]); rec = ds.pairs[k]["execution" if int(b["half_i"][i]) else "demo"]
            nf = len(set(feasible_cyls(rec, b["goal_xy"][i].numpy())) | {int(b["pick"][i])})
            rows.append({"pair": k, "held_out": bool(b["held_out"][i]), "pick_obj_ok": int(logits[i].argmax()) == int(b["pick"][i]),
                         "goal_err_m": float(err[i]), "n_feasible": nf})

    def summ(rs):
        if not rs: return {}
        multi = [r for r in rs if r["n_feasible"] >= 2]
        return {"n": len(rs), "pick_obj_acc": float(np.mean([r["pick_obj_ok"] for r in rs])),
                "pick_obj_acc_multi": float(np.mean([r["pick_obj_ok"] for r in multi])) if multi else None,
                "goal_err_cm_median": float(100 * np.median([r["goal_err_m"] for r in rs])),
                "goal_within_2cm": float(np.mean([r["goal_err_m"] < 0.02 for r in rs])),
                "both_obj_ok": float(np.mean([r["pick_obj_ok"] and r["goal_err_m"] < 0.02 for r in rs]))}
    res = {"all": summ(rows), "held_out": summ([r for r in rows if r["held_out"]])}
    if swaps:
        res["swap"] = swap_tests(model, ds, dev)
    model.train()
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--tokens-dir", default="tokens_pool2")
    ap.add_argument("--moved-flag", action="store_true", help="privileged: mark the moved object in the demo frames")
    ap.add_argument("--match", action="store_true", help="pointer-weighted appearance match head (with the auxiliary moved-object loss)")
    ap.add_argument("--goal-weight", type=float, default=1.0, help="weight of the goal L1 loss (in cm)")
    ap.add_argument("--test-dir", default=None, help="evaluate best.pt on this split after training")
    ap.add_argument("--device", default="cuda", help="cpu for smoke tests only")
    ap.add_argument("--max-pairs", type=int, default=None, help="for smoke tests only")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = a.device
    ObjectTokenDataset.moved_flag = a.moved_flag
    tr = ObjectTokenDataset(a.train_dir, split="seen", cams=("overhead",), max_pairs=a.max_pairs, repair=True, demo_scenes=True, augment=True, tokens_dir=a.tokens_dir)
    va = ObjectTokenDataset(a.val_dir, split="all", cams=("overhead",), max_pairs=a.max_pairs, tokens_dir=a.tokens_dir)
    model = ObjectTokenICL(match=a.match).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_par = sum(p.numel() for p in model.parameters())
    (out / "config.json").write_text(json.dumps({**vars(a), "model": "object_tokens", "n_train": len(tr), "params": n_par}, indent=1))
    print(f"object tokens: train scenes {len(tr)}, val pairs {len(va)}, params {n_par / 1e6:.2f} M", flush=True)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True, persistent_workers=True)
    step, t0, log, best = 0, time.perf_counter(), [], -1.0
    while step < a.steps:
        for b in dl:
            logits, goal = model(b["x"].to(dev), b["valid"].to(dev))
            l_pick = F.cross_entropy(logits, b["pick"].to(dev)); l_goal = F.l1_loss(goal, b["goal_xy"].to(dev)) * 100   # cm
            loss = l_pick + a.goal_weight * l_goal
            if a.match:
                mv = b["demo_moved"].to(dev)
                loss = loss + 0.5 * (F.cross_entropy(model.moved_logits[:, 0], mv) + F.cross_entropy(model.moved_logits[:, 1], mv))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 500 == 0:
                print(f"step {step} pick {l_pick.item():.3f} goal_cm {l_goal.item():.2f} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                m, _ = evaluate(model, va, dev); log.append({"step": step, **m})
                (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']} | swap {m['swap']}", flush=True)
                ck = {"model": model.state_dict(), "config": vars(a), "step": step}
                if m["all"]["both_obj_ok"] >= best:
                    best = m["all"]["both_obj_ok"]; torch.save(ck, out / "best.pt")
                torch.save(ck, out / "last.pt")
            if step >= a.steps:
                break
    if a.test_dir:
        ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        te = ObjectTokenDataset(a.test_dir, split="all", cams=("overhead",), tokens_dir=a.tokens_dir)
        m, rows = evaluate(model, te, dev)
        (out / "eval_test.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir), **m}, indent=1))
        (out / "eval_test_rows.json").write_text(json.dumps({"checkpoint": str(out / "best.pt"), "step": ck["step"], "data": str(a.test_dir),
                                                             "tokens_dir": a.tokens_dir, "all": m["all"], "rows": rows}))
        print(json.dumps({"test": True, "step": ck["step"], "all": m["all"], "held_out": m["held_out"], "swap": m.get("swap")}), flush=True)


if __name__ == "__main__":
    main()
