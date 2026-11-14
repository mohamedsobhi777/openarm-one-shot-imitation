"""In-context decision model for multi-step tasks: variable number of demo key frames + one query frame ->
stop, or pick patch and goal patch (same heads as model.ICLModel) with padding masks over demo frames.

Frame-type embedding: demo frame k (after k steps) gets id k, the query gets QUERY_ID. Padded demo frames are
masked out of every attention. The stop head reads the mean of the query frame's tokens.

Options (added after the plain model stalled at picking any unsorted object, as the relational model had):
- demo_pointer: in every demo frame that precedes a step, a pointer finds the object moved next (supervised with the
  dataset's demo pick labels); the position-free appearance of the pointed-at cells forms one descriptor per demo
  step, and the pick adds the best (log-sum-exp) match between each query patch's appearance and those descriptors.
- goal_given_pick: the goal logits add a bilinear term with the query token at the picked patch (the label during
  training, the argmax at test), so the goal is the slot of the object that is picked. The sorting order is random,
  so with independent heads the pick and the goal can belong to two different valid objects.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import decode  # noqa: F401  (same decoding of pointer + offset)


class MaskedBlock(nn.Module):
    def __init__(self, d, heads, mlp=4, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x, kv=None, key_padding_mask=None):
        h = self.n1(x)
        k = h if kv is None else self.n1(kv)
        x = x + self.attn(h, k, k, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class SortICLModel(nn.Module):
    def __init__(self, in_dim=384, d=256, heads=8, n_spatial=2, n_cross=4, grids=None, n_frame_types=6, drop=0.1,
                 demo_pointer=False, goal_given_pick=False):
        super().__init__()
        self.demo_pointer, self.goal_given_pick, self.scale = demo_pointer, goal_given_pick, d ** -0.5
        grids = grids or {"overhead": 16, "wrist_left": 8, "wrist_right": 8}
        self.cams = list(grids); self.grids = grids
        self.proj = nn.Linear(in_dim, d)
        self.cam_emb = nn.Embedding(len(self.cams), d)
        self.frame_emb = nn.Embedding(n_frame_types, d)
        self.pos = nn.ParameterDict({c: nn.Parameter(torch.zeros(g * g, d)) for c, g in grids.items()})
        for p in self.pos.values():
            nn.init.trunc_normal_(p, std=0.02)
        self.spatial = nn.ModuleList([MaskedBlock(d, heads, drop=drop) for _ in range(n_spatial)])
        self.cross = nn.ModuleList([MaskedBlock(d, heads, drop=drop) for _ in range(n_cross)])
        self.norm = nn.LayerNorm(d)
        self.pick_logit = nn.Linear(d, 1); self.goal_logit = nn.Linear(d, 1)
        self.pick_off = nn.Linear(d, 2); self.goal_off = nn.Linear(d, 2)
        self.stop_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.drop = nn.Dropout(drop)
        if demo_pointer:
            self.dptr = nn.Linear(d, 1)
            self.app = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
            self.match_q = nn.Linear(d, d); self.match_k = nn.Linear(d, d)
        if goal_given_pick:
            self.goal_q = nn.Linear(d, d); self.goal_k = nn.Linear(d, d)

    def embed(self, tokens: dict, f: int, frame_ids):
        parts = []
        for ci, c in enumerate(self.cams):
            x = self.proj(tokens[c][:, f]) + self.pos[c][None] + self.cam_emb.weight[ci][None, None] + self.frame_emb(frame_ids[:, f])[:, None]
            parts.append(x)
        return self.drop(torch.cat(parts, dim=1))

    def forward(self, tokens: dict, frame_ids, valid, pick_idx=None):
        """tokens: cam -> (B, F, T_cam, D); frame_ids (B, F) long; valid (B, F) bool. Frame F-1 is the query.
        pick_idx (B,): the patch the goal is conditioned on with goal_given_pick (default: the argmax pick)."""
        B, Fn = frame_ids.shape
        frames = [self.embed(tokens, f, frame_ids) for f in range(Fn)]
        T = frames[0].shape[1]
        for blk in self.spatial:
            frames = [blk(x) for x in frames]
        demo = torch.cat(frames[:-1], dim=1)                                  # (B, (F-1)*T, d)
        demo_pad = (~valid[:, :-1]).repeat_interleave(T, dim=1)               # True = ignore
        q = frames[-1]
        q_pad = torch.zeros(B, T, dtype=torch.bool, device=q.device)
        for blk in self.cross:
            demo = blk(demo, key_padding_mask=demo_pad)
            q = blk(q, kv=torch.cat([demo, q], dim=1), key_padding_mask=torch.cat([demo_pad, q_pad], dim=1))
        q = self.norm(q)
        n_ext = self.grids["overhead"] ** 2
        ext = q[:, :n_ext]
        out = {}
        pick_logits = self.pick_logit(ext).squeeze(-1)
        if self.demo_pointer:
            Fd = Fn - 1
            demo_n = self.norm(demo).view(B, Fd, T, -1)[:, :, :n_ext]             # external patches of each demo frame
            ptr = self.dptr(demo_n).squeeze(-1)                                    # (B, Fd, n_ext)
            raw = tokens["overhead"]                                               # (B, Fn, n_ext, D)
            app_demo = self.app(raw[:, :Fd])
            desc = torch.einsum("bft,bftd->bfd", ptr.float().softmax(-1).to(app_demo.dtype), app_demo)
            m = torch.einsum("btd,bfd->btf", self.match_q(self.app(raw[:, -1])), self.match_k(desc)).float() * self.scale
            has_step = torch.cat([valid[:, 1:Fd], torch.zeros_like(valid[:, :1])], 1)   # frame f precedes a step iff frame f+1 is a demo frame
            m = m.masked_fill(~has_step[:, None, :], -1e4)
            match = torch.where(has_step.any(-1, keepdim=True), torch.logsumexp(m, -1), torch.zeros_like(m[..., 0]))
            pick_logits = pick_logits + match.to(pick_logits.dtype)
            out["dptr_logits"] = ptr
        goal_logits = self.goal_logit(ext).squeeze(-1)
        if self.goal_given_pick:
            idx = pick_logits.argmax(-1) if pick_idx is None else pick_idx
            qp = ext[torch.arange(B, device=ext.device), idx]                      # query token at the picked patch
            goal_logits = goal_logits + (self.goal_q(ext) * self.goal_k(qp)[:, None]).sum(-1) * self.scale
        out.update(pick_logits=pick_logits, goal_logits=goal_logits,
                   pick_off=torch.sigmoid(self.pick_off(ext)), goal_off=torch.sigmoid(self.goal_off(ext)),
                   stop_logit=self.stop_head(q.mean(1)).squeeze(-1))
        return out


def loss_fn(out, batch, ptr_weight: float = 1.0):
    stop = batch["stop"]
    l_stop = F.binary_cross_entropy_with_logits(out["stop_logit"], stop)
    act = stop < 0.5
    parts = {"stop": l_stop.item()}
    loss = l_stop
    if act.any():
        b = torch.arange(stop.shape[0], device=stop.device)[act]
        pi, gi = batch["pick_idx"][act], batch["goal_idx"][act]
        l_pick = F.cross_entropy(out["pick_logits"][act], pi)
        l_goal = F.cross_entropy(out["goal_logits"][act], gi)
        l_off = F.l1_loss(out["pick_off"][b, pi], batch["pick_off"][act]) + F.l1_loss(out["goal_off"][b, gi], batch["goal_off"][act])
        loss = loss + l_pick + l_goal + l_off
        parts.update(pick=l_pick.item(), goal=l_goal.item(), off=l_off.item())
    if "dptr_logits" in out and "dptr_idx" in batch and (batch["dptr_idx"] >= 0).any():   # auxiliary: the object moved at each demo step
        l_ptr = F.cross_entropy(out["dptr_logits"].flatten(0, 1), batch["dptr_idx"].flatten(), ignore_index=-100)
        loss = loss + ptr_weight * l_ptr; parts["demo_ptr"] = l_ptr.item()
    return loss, parts
