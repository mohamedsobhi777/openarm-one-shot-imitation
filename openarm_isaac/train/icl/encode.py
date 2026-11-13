"""Frozen encoder shared by the token cache and the online evaluator, so both produce identical tokens."""
from __future__ import annotations

import numpy as np
import timm
import torch

ENCODER = "vit_small_patch14_reg4_dinov2.lvd142m"
# (name, input px, pool factor): 448 px -> 32x32 patches pooled to 16x16 for the external camera, 224 px -> 16x16
# pooled to 8x8 for the wrists. The 32x32 external variant (pool 1) is selected with grids={"overhead": 32}.
CAMS = [("overhead", 448, 2), ("wrist_left", 224, 2), ("wrist_right", 224, 2)]


class FrozenEncoder:
    def __init__(self, encoder: str = ENCODER, device: str = "cuda", grids: dict | None = None):
        """grids: optional cam -> output grid (e.g. a checkpoint's grids), overriding the default pool factors so the
        online evaluator produces exactly the tokens the model was trained on."""
        self.dev = device
        self.models = {}
        self.pool = {cam: pool for cam, _, pool in CAMS}
        for cam, px, _ in CAMS:
            if grids and cam in grids:
                assert (px // 14) % grids[cam] == 0, f"grid {grids[cam]} does not divide {px // 14}"
                self.pool[cam] = (px // 14) // grids[cam]
        for cam, px, _ in CAMS:
            if px not in self.models:
                self.models[px] = timm.create_model(encoder, pretrained=True, num_classes=0, img_size=px).to(device).eval().half()
        cfg = timm.data.resolve_data_config({}, model=self.models[448])
        self.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1).half()
        self.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1).half()
        self.dim = int(self.models[448].num_features)
        self.grids = {cam: (px // 14) // self.pool[cam] for cam, px, _ in CAMS}

    @torch.no_grad()
    def __call__(self, cam: str, images: np.ndarray):
        """images: (B, H, W, 3) uint8 -> (patch (B, g*g, D), cls (B, D)) float16 tensors on the device."""
        px = {c: p for c, p, _ in CAMS}[cam]; pool = self.pool[cam]
        m = self.models[px]
        grid = px // 14; g = grid // pool
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.dev).permute(0, 3, 1, 2).half().div_(255).sub_(self.mean).div_(self.std)
        f = m.forward_features(x)
        cls = f[:, 0]
        p = f[:, m.num_prefix_tokens:].reshape(len(images), grid, grid, -1).permute(0, 3, 1, 2)
        p = torch.nn.functional.avg_pool2d(p, pool).permute(0, 2, 3, 1).reshape(len(images), g * g, -1)
        return p, cls
