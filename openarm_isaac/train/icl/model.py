"""In-context decision model: demo frames (start, end) + execution frame -> pick patch and goal patch.

Tokens: frozen encoder patch tokens of the external camera (16x16) and the two wrist cameras (8x8 each) for every
frame. Each token gets a learned camera embedding, a learned 2-D position embedding on its grid, and a learned
frame embedding (demo-start, demo-end, query). Spatio-temporal attention is factorised: `spatial` blocks attend
within a frame; `cross` blocks let query-frame tokens attend to all demo tokens (and demo tokens to each other).
Heads read the query frame's external-camera tokens: a pointer (softmax over the 256 patches) for the pick, a
second pointer for the goal, each with a 2-D in-patch offset regressed from the chosen token. Loss is only on the
query frame.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, mlp=4, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x, kv=None, mask=None):
        h = self.n1(x)
        k = h if kv is None else self.n1(kv)
        x = x + self.attn(h, k, k, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ICLModel(nn.Module):
    def __init__(self, in_dim=384, d=256, heads=8, n_spatial=2, n_cross=4, grids=None, n_frames=3, drop=0.1, diff_tokens=False,
                 pick_head="linear"):
        super().__init__()
        self.pick_head = pick_head          # "linear": logit per query token; "bilinear": query token . demo descriptor
        self.diff_tokens = diff_tokens      # add a demo "change" frame: tokens of demo end minus demo start
        n_frames = n_frames + (1 if diff_tokens else 0)
        grids = grids or {"overhead": 16, "wrist_left": 8, "wrist_right": 8}
        self.cams = list(grids)
        self.grids = grids
        self.proj = nn.Linear(in_dim, d)
        self.cam_emb = nn.Embedding(len(self.cams), d)
        self.frame_emb = nn.Embedding(n_frames, d)
        self.pos = nn.ParameterDict({c: nn.Parameter(torch.zeros(g * g, d)) for c, g in grids.items()})
        for p in self.pos.values():
            nn.init.trunc_normal_(p, std=0.02)
        self.spatial = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(n_spatial)])
        self.cross = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(n_cross)])
        self.norm = nn.LayerNorm(d)
        self.pick_logit = nn.Linear(d, 1)
        self.goal_logit = nn.Linear(d, 1)
        self.pick_off = nn.Linear(d, 2)
        self.goal_off = nn.Linear(d, 2)
        self.drop = nn.Dropout(drop)
        if pick_head == "bilinear":   # a learned query pools the demo tokens into a target descriptor; pick = similarity to it
            self.demo_query = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.demo_query, std=0.02)
            self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
            self.pick_q = nn.Linear(d, d); self.pick_k = nn.Linear(d, d)
            self.scale = d ** -0.5

    def embed(self, tokens: dict, frame: int, frame_id: int | None = None, diff_from: int | None = None):
        parts = []
        fid = frame if frame_id is None else frame_id
        for ci, c in enumerate(self.cams):
            t = tokens[c][:, frame] if diff_from is None else tokens[c][:, frame] - tokens[c][:, diff_from]
            x = self.proj(t) + self.pos[c][None] + self.cam_emb.weight[ci][None, None] + self.frame_emb.weight[fid][None, None]
            parts.append(x)
        return self.drop(torch.cat(parts, dim=1))

    def forward(self, tokens: dict, n_demo_frames: int = 2):
        if self.diff_tokens:   # demo start, demo end, change (end - start), query
            frames = [self.embed(tokens, 0), self.embed(tokens, 1), self.embed(tokens, 1, frame_id=2, diff_from=0), self.embed(tokens, 2, frame_id=3)]
            n_demo_frames = 3
        else:
            frames = [self.embed(tokens, f) for f in range(n_demo_frames + 1)]       # demo frames..., query
        for blk in self.spatial:
            frames = [blk(x) for x in frames]
        demo = torch.cat(frames[:n_demo_frames], dim=1)
        q = frames[-1]
        for blk in self.cross:
            demo = blk(demo)
            q = blk(q, kv=torch.cat([demo, q], dim=1))
        q = self.norm(q)
        n_ext = self.grids["overhead"] ** 2
        ext = q[:, :n_ext]
        if self.pick_head == "bilinear":
            demo_n = self.norm(demo)
            desc = self.pool(self.demo_query.expand(demo_n.shape[0], -1, -1), demo_n, demo_n, need_weights=False)[0]   # (B, 1, d)
            pick_logits = (self.pick_q(ext) * self.pick_k(desc)).sum(-1) * self.scale
        else:
            pick_logits = self.pick_logit(ext).squeeze(-1)
        return {"pick_logits": pick_logits, "goal_logits": self.goal_logit(ext).squeeze(-1),
                "pick_off": torch.sigmoid(self.pick_off(ext)), "goal_off": torch.sigmoid(self.goal_off(ext))}


def decode(out, grid: int, ppx: float):
    """Argmax patch + its offset -> pixel coordinates (B, 2) for pick and goal."""
    res = {}
    for name in ("pick", "goal"):
        idx = out[f"{name}_logits"].argmax(-1)
        off = out[f"{name}_off"][torch.arange(idx.shape[0]), idx]
        u = (idx % grid).float() + off[:, 0]
        v = (idx // grid).float() + off[:, 1]
        res[name] = torch.stack([u, v], -1) * ppx
    return res


def loss_fn(out, batch):
    b = torch.arange(batch["pick_idx"].shape[0], device=out["pick_logits"].device)
    l_pick = F.cross_entropy(out["pick_logits"], batch["pick_idx"])
    l_goal = F.cross_entropy(out["goal_logits"], batch["goal_idx"])
    l_off = F.l1_loss(out["pick_off"][b, batch["pick_idx"]], batch["pick_off"]) + F.l1_loss(out["goal_off"][b, batch["goal_idx"]], batch["goal_off"])
    return l_pick + l_goal + l_off, {"pick": l_pick.item(), "goal": l_goal.item(), "off": l_off.item()}
