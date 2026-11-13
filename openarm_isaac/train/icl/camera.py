"""Pinhole model of the external ("overhead") camera, mirroring openarm_isaac.isaac_scene.add_camera.

USD cameras look down -Z with +Y up; image u grows with camera +X, v grows with camera -Y.
"""
from __future__ import annotations

import numpy as np

TABLE_Z = 0.45
CYL_HEIGHT = 0.05
CUP_HEIGHT = 0.105
RES = 448
EYE = np.array([0.70, 0.0, TABLE_Z + 1.00])
TARGET = np.array([0.34, 0.0, TABLE_Z])
FIELD_M = 1.05


def look_at(eye, target) -> np.ndarray:
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, world_up); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.column_stack([right, up, -forward])


class ExternalCamera:
    def __init__(self, eye=EYE, target=TARGET, res: int = RES, field_m: float = FIELD_M):
        self.R = look_at(eye, target)          # world <- camera
        self.t = np.asarray(eye, float)
        self.res = res
        self.f = res * float(np.linalg.norm(np.asarray(eye) - np.asarray(target))) / field_m
        self.c = res / 2.0

    def project(self, p_world) -> np.ndarray:
        """World point(s) (..., 3) -> pixel (u, v) with (0, 0) at the top-left corner."""
        p = np.asarray(p_world, float)
        pc = (p - self.t) @ self.R          # camera coords: columns of R are the camera axes
        z = -pc[..., 2]
        u = self.c + self.f * pc[..., 0] / z
        v = self.c - self.f * pc[..., 1] / z
        return np.stack([u, v], axis=-1)

    def unproject(self, uv, z_world: float) -> np.ndarray:
        """Pixel(s) (..., 2) -> world point on the horizontal plane z = z_world."""
        uv = np.asarray(uv, float)
        d_cam = np.stack([(uv[..., 0] - self.c) / self.f, -(uv[..., 1] - self.c) / self.f, -np.ones(uv.shape[:-1])], axis=-1)
        d = d_cam @ self.R.T
        s = (z_world - self.t[2]) / d[..., 2]
        return self.t + s[..., None] * d


CAM = ExternalCamera()
