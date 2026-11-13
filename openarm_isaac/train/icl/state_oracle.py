"""State oracle: the same in-context decision task from exact object states instead of images.

Each frame (demo start, demo end, query) is a set of object tokens [x, y, colour one-hot (6 cylinder colours + the
white cup)]; a Transformer encoder reads all of them with frame embeddings; the pick is a pointer over the query's
objects and the goal is regressed in table coordinates. It uses the same pairs, re-pairing, label augmentation and
held-out combinations as the image model (icl.data.PairDataset), so it measures the decision ceiling without vision.

Usage: python -m icl.state_oracle <train_dir> <val_dir> --out runs/<name> [--steps 8000] [--seed 0]
"""
from __future__ import annotations

import argparse, collections, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import COLOURS, MAX_CYL, MIN_MOVE, OFFSET_MID, REL_DIR, PairDataset, feasible_cyls, in_box, side_of

N_OBJ = MAX_CYL + 1                      # cylinders cyl0..cyl4, then the cup
FEAT = 2 + len(COLOURS) + 1 + 1          # xy, colour one-hot, cup flag, moved flag (zero unless --moved-flag)


def frame_state(rec: dict, moved: str | None = None, moved_xy=None):
    """(N_OBJ, FEAT) features and (N_OBJ,) validity of one scene; `moved` is placed at moved_xy (demo end frame)."""
    x = np.zeros((N_OBJ, FEAT), np.float32); valid = np.zeros(N_OBJ, bool)
    for i in range(N_OBJ):
        name = f"cyl{i}" if i < MAX_CYL else rec["ref"]
        o = rec["objects"].get(name)
        if o is None:
            continue
        xy = moved_xy if name == moved else o["xy"]
        x[i, :2] = xy
        if i < MAX_CYL:
            x[i, 2 + COLOURS.index(o["colour"])] = 1
        else:
            x[i, 2 + len(COLOURS)] = 1       # cup flag (the last feature is the optional moved flag)
        valid[i] = True
    return x, valid


class StateDataset(PairDataset):
    moved_flag = False   # privileged hint: mark the demonstrated object in both demo frames

    def context(self, k: int, half: str, d: int):
        demo = self.pairs[d]["demo"]
        s0 = frame_state(demo); s1 = frame_state(demo, demo["target"], demo["goal_xy"]); q = frame_state(self.pairs[k][half])
        x = np.stack([s0[0], s1[0], q[0]]); v = np.stack([s0[1], s1[1], q[1]])
        if self.moved_flag:
            x[:2, int(demo["target"][3:]), -1] = 1
        return torch.from_numpy(x), torch.from_numpy(v)

    def __getitem__(self, i):
        k, half, c, rel, goal_xy = self.scenes[i]
        colour = self.pairs[k][half]["objects"][f"cyl{c}"]["colour"]
        pool = self.demo_pool[(colour, rel)]
        d = pool[int(torch.randint(len(pool), (1,)))] if self.repair else k
        x, v = self.context(k, half, d)
        return {"x": x, "valid": v, "pick": c, "demo_moved": int(self.pairs[d]["demo"]["target"][3:]), "goal_xy": torch.from_numpy(np.asarray(goal_xy, np.float32)), "pair": k,
                "half_i": 0 if half == "demo" else 1, "held_out": bool((colour, rel) in {("red", "front"), ("blue", "left"), ("green", "right"), ("yellow", "behind")})}


class StateICL(nn.Module):
    """match=True mirrors the image model's demo pointer: the moved-object pointer over the demo frames weights a
    position-free appearance embedding of the raw object features, matched bilinearly against every query object."""
    def __init__(self, d=128, heads=4, layers=4, drop=0.1, match=False):
        super().__init__()
        self.match = match
        if match:
            self.app = nn.Linear(FEAT, d); self.mq = nn.Linear(d, d); self.mk = nn.Linear(d, d)
        self.inp = nn.Sequential(nn.Linear(FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.frame_emb = nn.Embedding(3, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True), layers)
        self.norm = nn.LayerNorm(d)
        self.pick = nn.Linear(d, 1)
        self.goal = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.moved = nn.Linear(d, 1)    # auxiliary: which demo object moved (pointer over demo-start and demo-end objects)

    def forward(self, x, valid):
        B = x.shape[0]
        h = self.inp(x) + self.frame_emb.weight[:, None]                   # (B, 3, N_OBJ, d)
        h = h.reshape(B, 3 * N_OBJ, -1)
        h = self.norm(self.enc(h, src_key_padding_mask=~valid.reshape(B, -1)))
        q = h[:, 2 * N_OBJ:]
        logits = self.pick(q).squeeze(-1).masked_fill(~valid[:, 2], -1e4)
        qm = (q * valid[:, 2, :, None]).sum(1) / valid[:, 2].sum(1, keepdim=True)
        self.moved_logits = torch.stack([self.moved(h[:, :N_OBJ]).squeeze(-1).masked_fill(~valid[:, 0], -1e4),
                                         self.moved(h[:, N_OBJ:2 * N_OBJ]).squeeze(-1).masked_fill(~valid[:, 1], -1e4)], 1)
        if self.match:
            xa = x.clone(); xa[..., :2] = 0; xa[..., -1] = 0          # appearance only: no position, no hint flag
            app = self.app(xa)                                        # (B, 3, N_OBJ, d)
            w = self.moved_logits.softmax(-1)                         # (B, 2, N_OBJ)
            desc = 0.5 * (torch.einsum("bn,bnd->bd", w[:, 0], app[:, 0]) + torch.einsum("bn,bnd->bd", w[:, 1], app[:, 1]))
            m = (self.mq(app[:, 2]) * self.mk(desc)[:, None]).sum(-1) * app.shape[-1] ** -0.5
            logits = logits + m.masked_fill(~valid[:, 2], 0)
        return logits, self.goal(qm)


def collate(items):
    return {k: (torch.stack([it[k] for it in items]) if isinstance(items[0][k], torch.Tensor) else torch.tensor([it[k] for it in items])) for k in items[0]}


@torch.no_grad()
def evaluate(model, ds, dev):
    model.eval()
    rows = []
    for b in torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate):
        logits, goal = model(b["x"].to(dev), b["valid"].to(dev))
        err = (goal.cpu() - b["goal_xy"]).norm(dim=-1)
        for i in range(len(err)):
            k = int(b["pair"][i]); rec = ds.pairs[k]["execution" if int(b["half_i"][i]) else "demo"]
            nf = len(set(feasible_cyls(rec, b["goal_xy"][i].numpy())) | {int(b["pick"][i])})
            rows.append({"held_out": bool(b["held_out"][i]), "pick_ok": int(logits[i].argmax()) == int(b["pick"][i]),
                         "goal_err_m": float(err[i]), "n_feasible": nf})

    def summ(rs):
        if not rs: return {}
        multi = [r for r in rs if r["n_feasible"] >= 2]
        return {"n": len(rs), "pick_obj_acc": float(np.mean([r["pick_ok"] for r in rs])),
                "pick_obj_acc_multi": float(np.mean([r["pick_ok"] for r in multi])) if multi else None,
                "goal_err_cm_median": float(100 * np.median([r["goal_err_m"] for r in rs])),
                "goal_within_2cm": float(np.mean([r["goal_err_m"] < 0.02 for r in rs])),
                "both_obj_ok": float(np.mean([r["pick_ok"] and r["goal_err_m"] < 0.02 for r in rs]))}
    res = {"all": summ(rows), "held_out": summ([r for r in rows if r["held_out"]]), "swap": swap_tests(model, ds, dev)}
    model.train()
    return res


@torch.no_grad()
def swap_tests(model, ds, dev):
    """Same swaps as icl.diag.swap_tests, on states."""
    ks = list(ds.idx); pool = collections.defaultdict(list)
    for d in ks:
        pool[ds.combo[d]].append(d)

    def run(queries):
        xs, vs = zip(*[ds.context(k, "execution", d) for k, d in queries])
        return model(torch.stack(xs).to(dev), torch.stack(vs).to(dev))
    out = {}
    q, meta = [], []
    for k in ks:
        rec = ds.pairs[k]["execution"]; t = int(rec["target"][3:]); rel = ds.pairs[k]["demo"]["relation"]
        for c in feasible_cyls(rec, rec["goal_xy"]):
            cands = [d for d in pool[(rec["objects"][f"cyl{c}"]["colour"], rel)] if d != k] if c != t else []
            if cands:
                q.append((k, cands[0])); meta.append((t, c))
    if q:
        pick = run(q)[0].argmax(-1).cpu().numpy()
        out.update(pick_swaps=len(q), pick_follow=float(np.mean([p == c for p, (t, c) in zip(pick, meta)])),
                   pick_stay=float(np.mean([p == t for p, (t, c) in zip(pick, meta)])))
    q, meta = [], []
    for k in ks:
        rec = ds.pairs[k]["execution"]; t = int(rec["target"][3:]); o = rec["objects"][f"cyl{t}"]
        rel = ds.pairs[k]["demo"]["relation"]; cup = np.array(rec["objects"][rec["ref"]]["xy"])
        for r2, dv in REL_DIR.items():
            g2 = cup + OFFSET_MID * np.array(dv)
            if r2 == rel or not (in_box(g2) and side_of(g2[1]) == side_of(o["xy"][1]) and np.linalg.norm(np.array(o["xy"]) - g2) >= MIN_MOVE):
                continue
            cands = [d for d in pool[(o["colour"], r2)] if d != k]
            if cands:
                q.append((k, cands[0])); meta.append((np.array(rec["goal_xy"]), g2))
    if q:
        g = run(q)[1].cpu().numpy()
        out.update(rel_swaps=len(q), rel_follow=float(np.mean([np.linalg.norm(a - g2) < 0.03 for a, (_, g2) in zip(g, meta)])),
                   rel_stay=float(np.mean([np.linalg.norm(a - g1) < 0.03 for a, (g1, _) in zip(g, meta)])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_dir"); ap.add_argument("val_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--tokens-dir", default="tokens_pool2")
    ap.add_argument("--aux-moved", action="store_true", help="auxiliary loss: point at the moved object in both demo frames")
    ap.add_argument("--moved-flag", action="store_true", help="privileged: mark the moved object in the demo frames")
    ap.add_argument("--match", action="store_true", help="pointer-weighted appearance match head (implies --aux-moved)")
    ap.add_argument("--goal-weight", type=float, default=1.0, help="weight of the goal L1 loss (in cm); 0 = pick only")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"
    StateDataset.moved_flag = a.moved_flag
    tr = StateDataset(a.train_dir, split="seen", cams=("overhead",), repair=True, demo_scenes=True, augment=True, tokens_dir=a.tokens_dir)
    va = StateDataset(a.val_dir, split="all", cams=("overhead",), tokens_dir=a.tokens_dir)
    a.aux_moved = a.aux_moved or a.match
    model = StateICL(match=a.match).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_par = sum(p.numel() for p in model.parameters())
    (out / "config.json").write_text(json.dumps({**vars(a), "model": "state_oracle", "n_train": len(tr), "params": n_par}, indent=1))
    print(f"state oracle: train scenes {len(tr)}, val pairs {len(va)}, params {n_par / 1e6:.2f} M", flush=True)
    dl = torch.utils.data.DataLoader(tr, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True, persistent_workers=True)
    step, t0, log = 0, time.perf_counter(), []
    while step < a.steps:
        for b in dl:
            logits, goal = model(b["x"].to(dev), b["valid"].to(dev))
            l_pick = F.cross_entropy(logits, b["pick"].to(dev)); l_goal = F.l1_loss(goal, b["goal_xy"].to(dev)) * 100   # cm
            loss = l_pick + a.goal_weight * l_goal
            if a.aux_moved:
                mv = b["demo_moved"].to(dev)
                loss = loss + 0.5 * (F.cross_entropy(model.moved_logits[:, 0], mv) + F.cross_entropy(model.moved_logits[:, 1], mv))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 500 == 0:
                print(f"step {step} pick {l_pick.item():.3f} goal_cm {l_goal.item():.2f} {time.perf_counter() - t0:.0f}s", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                m = evaluate(model, va, dev); log.append({"step": step, **m})
                (out / "log.json").write_text(json.dumps(log, indent=1))
                print(f"  eval@{step}: all {m['all']} | held_out {m['held_out']} | swap {m['swap']}", flush=True)
                torch.save({"model": model.state_dict(), "config": vars(a), "step": step}, out / "last.pt")
            if step >= a.steps:
                break


if __name__ == "__main__":
    main()
