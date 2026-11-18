"""Action heads for the relational model: flow matching and regression in place of the pointer heads.

The pointer model (icl.model.ICLModel) decides with a softmax over the 256 external patches for the pick and another
for the goal, plus an in-patch offset regressed from the chosen token. Here the same trunk (embedding, spatial and
cross blocks, demonstration pointer and appearance match) feeds one action token instead. It reads the external query
tokens through `n_dec` cross-attention blocks and outputs the four normalised image coordinates of the pick and the
goal, x = pixel / resolution * 2 - 1 (the pixels the pointer labels are made from):
- head="regress": a learned action token; its output is the action, trained with an L1 loss.
- head="flow": conditional flow matching on a straight path (rectified flow). The action token embeds a noisy action
  x_t = (1 - t) x_0 + t x_1, x_0 ~ N(0, I), and the time t ~ U(0, 1); its output is a velocity, trained with a squared
  error against x_1 - x_0. At evaluation the action is integrated from x_0 ~ N(0, I) in `flow_steps` Euler steps. The
  noise generator restarts from `eval_seed` whenever the model is switched to evaluation, so an evaluation is
  deterministic.
Before the head reads them, the external tokens get fixed features of their patch centre (the pointer heads know the
position of a patch by its index), and with the demonstration pointer the appearance match of every query patch with
the demonstrated object, the score that the pointer model adds to its pick logits, through a learned embedding. The
auxiliary pointer loss is unchanged (icl.train_heads).

In evaluation mode the forward pass also returns the action in the pointer model's format: a pick and a goal "logit"
that is 0 at the patch holding the predicted point and -1e4 elsewhere, and the in-patch offset, so that
icl.model.decode, icl.train.evaluate and icl.diag.swap_tests score it as they score the pointer model.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, ICLModel
from .sort_model import position_features


def time_features(t: torch.Tensor, n: int = 32) -> torch.Tensor:
    """(B,) times in [0, 1] -> (B, 2n) sin/cos features at log-spaced frequencies from 1 to 1000."""
    freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), n, device=t.device))
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ActionHeadModel(ICLModel):
    def __init__(self, head: str = "flow", n_dec: int = 2, flow_steps: int = 10, eval_seed: int = 0, heads: int = 8, **kw):
        super().__init__(heads=heads, **kw)
        assert head in ("regress", "flow"), head
        assert not self.diff_tokens and self.pick_head == "linear" and not self.rgb_dim, "the action heads use the main configuration"
        d = self.proj.out_features
        self.head, self.flow_steps, self.eval_seed = head, flow_steps, eval_seed
        del self.pick_logit, self.goal_logit, self.pick_off, self.goal_off       # the pointer heads are not used
        self.dec = nn.ModuleList([Block(d, heads) for _ in range(n_dec)])
        self.dec_norm = nn.LayerNorm(d)
        self.act_out = nn.Linear(d, 4)
        feat = position_features(self.grids["overhead"])
        self.register_buffer("pos_feat", feat, persistent=False)
        self.pos_in = nn.Linear(feat.shape[1], d)
        if self.demo_pointer:
            self.match_emb = nn.Linear(1, d)
        if head == "regress":
            self.act_query = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.act_query, std=0.02)
        else:
            self.x_in = nn.Linear(4, d)
            self.t_in = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self._gen = None

    def train(self, mode: bool = True):
        if not mode:
            self._gen = None   # the next evaluation draws its noise from eval_seed again
        return super().train(mode)

    def context(self, tokens: dict):
        """The external query tokens after the trunk, with position and match features; auxiliary pointer outputs."""
        frames = [self.embed(tokens, f) for f in range(3)]                    # demo start, demo end, query
        for blk in self.spatial:
            frames = [blk(x) for x in frames]
        demo = torch.cat(frames[:2], dim=1)
        q = frames[-1]
        for blk in self.cross:
            demo = blk(demo)
            q = blk(q, kv=torch.cat([demo, q], dim=1))
        q = self.norm(q)
        n_ext = self.grids["overhead"] ** 2
        ctx = q[:, :n_ext] + self.pos_in(self.pos_feat)[None]
        out = {}
        if self.demo_pointer:                                                  # as in ICLModel.forward
            T = frames[0].shape[1]
            demo_n = self.norm(demo)
            s_logits = self.dptr_start(demo_n[:, :n_ext]).squeeze(-1)
            e_logits = self.dptr_end(demo_n[:, T:T + n_ext]).squeeze(-1)
            raw = tokens["overhead"]
            desc = 0.5 * (torch.einsum("bt,btd->bd", s_logits.float().softmax(-1).to(raw.dtype), self.appearance(raw[:, 0]))
                          + torch.einsum("bt,btd->bd", e_logits.float().softmax(-1).to(raw.dtype), self.appearance(raw[:, 1])))
            match = (self.match_q(self.appearance(raw[:, 2])) * self.match_k(desc)[:, None]).sum(-1) * self.match_scale
            ctx = ctx + self.match_emb(match[..., None].to(ctx.dtype))
            out.update(dptr_start_logits=s_logits, dptr_end_logits=e_logits, match=match)
        return ctx, out

    def act(self, ctx, a):
        for blk in self.dec:
            a = blk(a, kv=ctx)
        return self.act_out(self.dec_norm(a)).squeeze(1).float()              # (B, 4)

    def velocity(self, ctx, x, t):
        a = self.x_in(x.to(ctx.dtype)) + self.t_in(time_features(t).to(ctx.dtype))
        return self.act(ctx, a[:, None])

    @torch.no_grad()
    def sample(self, ctx):
        B = ctx.shape[0]
        if self._gen is None or self._gen.device.type != ctx.device.type:
            self._gen = torch.Generator(device=ctx.device).manual_seed(self.eval_seed)
        x = torch.randn(B, 4, generator=self._gen, device=ctx.device)
        for k in range(self.flow_steps):
            t = torch.full((B,), k / self.flow_steps, device=ctx.device)
            x = x + self.velocity(ctx, x, t) / self.flow_steps
        return x

    def as_pointer(self, x):
        """Normalised (B, 4) action -> pick/goal logits (0 at the patch of the point, -1e4 elsewhere) and offsets."""
        g = self.grids["overhead"]
        B = x.shape[0]
        rows = torch.arange(B, device=x.device)
        res = {}
        for name, xy in (("pick", x[:, :2]), ("goal", x[:, 2:])):
            u = ((xy.float() + 1) / 2 * g).clamp(0, g - 1e-3)                 # patch units, (u, v)
            cell = u.floor()
            idx = (cell[:, 1] * g + cell[:, 0]).long()
            logits = torch.full((B, g * g), -1e4, device=x.device)
            logits[rows, idx] = 0.0
            res[f"{name}_logits"] = logits
            res[f"{name}_off"] = (u - cell)[:, None, :].expand(B, g * g, 2).contiguous()
        return res

    def forward(self, tokens: dict, target=None):
        """target: (B, 4) normalised pick and goal pixels; given in training, it adds out["act_loss"]."""
        ctx, out = self.context(tokens)
        B = ctx.shape[0]
        x = None
        if self.head == "regress":
            x = self.act(ctx, self.act_query.expand(B, -1, -1).to(ctx.dtype))
            if target is not None:
                out["act_loss"] = F.l1_loss(x, target.float())
        elif target is not None:
            x0 = torch.randn_like(target, dtype=torch.float32)
            t = torch.rand(B, device=target.device)
            xt = (1 - t[:, None]) * x0 + t[:, None] * target.float()
            out["act_loss"] = F.mse_loss(self.velocity(ctx, xt, t), target.float() - x0)
        if target is None or not self.training:
            if x is None:
                x = self.sample(ctx)
            out.update(self.as_pointer(x))
            out["act"] = x
        return out


def build_action_model(cfg: dict, grids: dict, in_dim: int = 384) -> ActionHeadModel:
    """The model an icl.train_heads config describes."""
    return ActionHeadModel(head=cfg["head"], n_dec=cfg.get("n_dec", 2), flow_steps=cfg.get("flow_steps", 10), in_dim=in_dim, d=cfg["d"],
                           grids=grids, n_cross=cfg["n_cross"], n_spatial=cfg["n_spatial"], demo_pointer=cfg.get("demo_pointer", False))
