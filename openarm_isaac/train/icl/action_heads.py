"""Continuous pick/goal heads sharing the existing relational context encoder.

Actions are (pick_u, pick_v, goal_u, goal_v), normalized to [-1, 1].
Training uses the same demonstration pointer supervision as the pointer baseline.
Flow inference integrates a conditional rectified-flow velocity with Euler steps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, ICLModel


def action_targets(batch: dict, grid: int) -> torch.Tensor:
    """Convert the existing patch/offset labels to normalized image coordinates."""
    coordinates = []
    for name in ("pick", "goal"):
        idx = batch[f"{name}_idx"]
        cell = torch.stack((idx % grid, idx // grid), dim=-1).float()
        coordinates.append((cell + batch[f"{name}_off"].float()) * (2.0 / grid) - 1.0)
    return torch.cat(coordinates, dim=-1)


class ActionICLModel(ICLModel):
    def __init__(self, action_head: str, flow_steps: int = 10,
                 flow_noise: str = "random", **kwargs):
        if action_head not in ("regression", "flow"):
            raise ValueError("action_head must be regression or flow")
        if flow_steps < 1:
            raise ValueError("flow_steps must be positive")
        if flow_noise not in ("zero", "random"):
            raise ValueError("flow_noise must be zero or random")
        super().__init__(**kwargs)
        self.action_head = action_head
        self.flow_steps = flow_steps
        self.flow_noise = flow_noise
        d = self.proj.out_features
        heads = self.cross[0].attn.num_heads if self.cross else 8
        if d % heads:
            raise ValueError("hidden dimension must be divisible by attention heads")
        # Replace the output heads; keep pick evidence and the demo match available
        # to both continuous heads under the same conditioning.
        del self.goal_logit, self.pick_off, self.goal_off
        self.coordinate_embedding = nn.Linear(2, d)
        self.evidence_embedding = nn.Linear(1, d)
        self.action_token = nn.Parameter(torch.empty(1, 1, d))
        nn.init.trunc_normal_(self.action_token, std=0.02)
        self.action_blocks = nn.ModuleList([Block(d, heads) for _ in range(2)])
        self.action_norm = nn.LayerNorm(d)
        self.action_output = nn.Linear(d, 4)
        grid = self.grids["overhead"]
        centers = (torch.arange(grid).float() + 0.5) * (2.0 / grid) - 1.0
        v, u = torch.meshgrid(centers, centers, indexing="ij")
        self.register_buffer("patch_coordinates", torch.stack((u, v), -1).reshape(-1, 2),
                             persistent=False)
        if action_head == "flow":
            self.noisy_action_embedding = nn.Linear(4, d)
            self.time_embedding = nn.Sequential(nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d))
            self.register_buffer("time_frequencies", 2.0 ** torch.arange(16).float(),
                                 persistent=False)

    def action_context(self, tokens: dict):
        features, pick_evidence, auxiliary = self.encode_context(tokens)
        context = (features + self.coordinate_embedding(self.patch_coordinates)[None]
                   + self.evidence_embedding(pick_evidence.unsqueeze(-1)))
        return context, auxiliary

    def read_action(self, context: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        for block in self.action_blocks:
            token = block(token, kv=context)
        return self.action_output(self.action_norm(token[:, 0]))

    def velocity(self, context: torch.Tensor, action: torch.Tensor,
                 time: torch.Tensor) -> torch.Tensor:
        phase = time[:, None].float() * self.time_frequencies[None] * math.pi
        time_features = torch.cat((phase.sin(), phase.cos()), dim=-1)
        token = (self.action_token.expand(context.shape[0], -1, -1)
                 + self.noisy_action_embedding(action.float())[:, None]
                 + self.time_embedding(time_features)[:, None])
        return self.read_action(context, token)

    def sample(self, context: torch.Tensor) -> torch.Tensor:
        action = torch.zeros(context.shape[0], 4, device=context.device, dtype=torch.float32)
        if self.flow_noise == "random":
            action = torch.randn_like(action)
        step_size = 1.0 / self.flow_steps
        for step in range(self.flow_steps):
            time = torch.full((context.shape[0],), step * step_size, device=context.device)
            action = action + step_size * self.velocity(context, action, time).float()
        return action

    def forward(self, tokens: dict, action_target: torch.Tensor | None = None):
        context, out = self.action_context(tokens)
        if self.action_head == "regression":
            prediction = self.read_action(context, self.action_token.expand(context.shape[0], -1, -1))
            out["action"] = prediction
            if action_target is not None:
                out["action_loss"] = F.l1_loss(prediction.float(), action_target.float())
            return out
        if action_target is not None:
            target = action_target.float()
            noise = torch.randn_like(target)
            time = torch.rand(target.shape[0], device=target.device)
            interpolated = (1 - time[:, None]) * noise + time[:, None] * target
            velocity = self.velocity(context, interpolated, time)
            out["action_loss"] = F.mse_loss(velocity.float(), target - noise)
            return out
        out["action"] = self.sample(context)
        return out
