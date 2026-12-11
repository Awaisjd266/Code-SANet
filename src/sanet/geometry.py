"""Pinhole camera and bounded BEV geometry.

Camera: right/down/forward; ego: forward/left/up. Depth means camera Z, not range.
T_ego_camera maps homogeneous standard-camera points into ego metres.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BEVGrid:
    x_min: float = 0.0
    x_max: float = 80.0
    y_min: float = -12.0
    y_max: float = 12.0
    resolution: float = 0.5

    def __post_init__(self):
        if self.resolution <= 0 or self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("Invalid BEV bounds")
        for length in [self.x_max - self.x_min, self.y_max - self.y_min]:
            if abs(length / self.resolution - round(length / self.resolution)) > 1e-5:
                raise ValueError("Grid extents must be divisible by resolution")
        if self.height * self.width > 100_000:
            raise ValueError("Dense BEV budget exceeded (100000 cells)")

    @property
    def height(self):
        return round((self.x_max - self.x_min) / self.resolution)

    @property
    def width(self):
        return round((self.y_max - self.y_min) / self.resolution)

    def cells(self, xyz):
        row = torch.floor((xyz[..., 0] - self.x_min) / self.resolution).long()
        col = torch.floor((xyz[..., 1] - self.y_min) / self.resolution).long()
        valid = torch.isfinite(xyz).all(-1)
        valid &= (row >= 0) & (row < self.height) & (col >= 0) & (col < self.width)
        return row, col, valid

    def centres(self, row, col):
        return (
            (row + 0.5) * self.resolution + self.x_min,
            (col + 0.5) * self.resolution + self.y_min,
        )


def check_calibration(k, transform):
    if k.shape != (3, 3) or transform.shape != (4, 4):
        raise ValueError("Calibration requires K[3,3] and T_ego_camera[4,4]")
    if not torch.isfinite(k).all() or not torch.isfinite(transform).all():
        raise ValueError("Calibration must be finite")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or abs(torch.linalg.det(k).item()) < 1e-8:
        raise ValueError("Invalid camera intrinsics")
    if not torch.allclose(k[2], k.new_tensor([0, 0, 1]), atol=1e-4):
        raise ValueError("Only pinhole intrinsics with last row [0,0,1] are supported")
    r = transform[:3, :3]
    if not torch.allclose(r.T @ r, torch.eye(3, device=r.device), atol=1e-3):
        raise ValueError("Extrinsic rotation must be orthonormal")
    if not torch.isclose(torch.linalg.det(r), r.new_tensor(1.0), atol=1e-3):
        raise ValueError("Extrinsic rotation must have determinant +1")
    if not torch.allclose(transform[3], transform.new_tensor([0, 0, 0, 1]), atol=1e-5):
        raise ValueError("Invalid homogeneous transform")


def lift(uv, depth, k, transform):
    ray = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ torch.linalg.inv(k).T
    camera = ray * depth[..., None]
    return camera @ transform[:3, :3].T + transform[:3, 3]


def project(xyz, k, transform):
    camera = (xyz - transform[:3, 3]) @ transform[:3, :3]
    pixels = camera @ k.T
    uv = pixels[..., :2] / pixels[..., 2:].clamp_min(1e-6)
    return uv, camera[..., 2]


def resize_intrinsics(k, original_hw, target_hw):
    """Pixel-centre mapping, matching align_corners=False image resize."""
    sy, sx = target_hw[0] / original_hw[0], target_hw[1] / original_hw[1]
    affine = k.new_tensor([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return affine @ k


def scatter_mean(features, indices, weights, count):
    """Normalized weighted scatter, retaining gradients to features and weights."""
    # Autocast point-MLP features may be half precision while geometric weights
    # remain float32. Accumulate both in float32 for compatible/stable index_add.
    dtype = torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype
    features, weights = features.to(dtype), weights.to(dtype)
    out = features.new_zeros(count, features.shape[-1])
    mass = weights.new_zeros(count)
    out.index_add_(0, indices, features * weights[:, None])
    mass.index_add_(0, indices, weights)
    return out / mass[:, None].clamp_min(1e-6), mass


def lidar_depth(points, k, transform, hw):
    """Nearest camera-Z per pixel (z-buffer); zero denotes no measurement."""
    h, w = hw
    uv, depth = project(points[:, :3], k, transform)
    ij = uv.round().long()
    good = torch.isfinite(points[:, :3]).all(-1) & torch.isfinite(uv).all(-1)
    good &= (depth > 0) & (ij[:, 0] >= 0) & (ij[:, 0] < w)
    good &= (ij[:, 1] >= 0) & (ij[:, 1] < h)
    out = depth.new_full((h * w,), float("inf"))
    out.scatter_reduce_(0, ij[good, 1] * w + ij[good, 0], depth[good], reduce="amin")
    return torch.where(torch.isfinite(out), out, 0).reshape(h, w)
