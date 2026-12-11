"""Portable SA-Net reconstruction and separately configurable SA-Net++.

Dense bounded refinement replaces unavailable original SparseConv code; this is
an equation-guided reconstruction, not a bitwise reproduction of the paper.
"""

import hashlib
import math
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch import nn
from torch.nn import functional as F

from sanet.geometry import BEVGrid, check_calibration, lift, scatter_mean


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(4, cout), nn.SiLU()
    )


class CameraEncoder(nn.Module):
    def __init__(self, width, backbone, output_stride=8):
        super().__init__()
        self.tiny = backbone == "tiny"
        self.output_stride = output_stride
        if output_stride not in [4, 8]:
            raise ValueError("FPN output_stride must be 4 or 8")
        if self.tiny:
            self.net = nn.Sequential(conv(3, width, 2), conv(width, width, 2))
        elif backbone == "resnet34":
            from torchvision.models import resnet34

            net = resnet34(weights=None)  # No silent weight downloads.
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            self.stages = nn.ModuleList([net.layer2, net.layer3, net.layer4])
            levels = [64, 128, 256, 512] if output_stride == 4 else [128, 256, 512]
            self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in levels])
            self.smooth = conv(width, width)
        else:
            raise ValueError("backbone must be tiny or resnet34")

    def forward(self, image):
        if self.tiny:
            return self.net(image)
        x, levels = self.stem(image), []
        offset = int(self.output_stride == 4)
        if offset:
            levels.append(self.lateral[0](x))
        for stage, lat in zip(self.stages, self.lateral[offset:]):
            x = stage(x)
            levels.append(lat(x))
        p = levels[-1]
        for level in reversed(levels[:-1]):
            p = level + F.interpolate(p, level.shape[-2:], mode="nearest")
        return self.smooth(p)


def initialize_backbone(encoder, mode="random"):
    """Explicit training-only initialization. Checkpoint loading never calls this."""
    if mode == "random":
        return {"mode": "random"}
    if mode != "imagenet1k_v1" or encoder.tiny:
        raise ValueError("imagenet1k_v1 initialization requires the ResNet34 backbone")
    from torchvision.models import ResNet34_Weights, resnet34

    weights = ResNet34_Weights.IMAGENET1K_V1
    with torch.random.fork_rng(devices=[]):
        pretrained = resnet34(weights=weights, progress=True)
    stem = nn.Sequential(
        pretrained.conv1, pretrained.bn1, pretrained.relu, pretrained.maxpool, pretrained.layer1
    )
    encoder.stem.load_state_dict(stem.state_dict())
    for destination, source in zip(
        encoder.stages, [pretrained.layer2, pretrained.layer3, pretrained.layer4]
    ):
        destination.load_state_dict(source.state_dict())
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlsplit(weights.url).path).name
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(
        mode=mode,
        weights="ResNet34_Weights.IMAGENET1K_V1",
        source_url=weights.url,
        sha256=digest.hexdigest(),
        bytes=path.stat().st_size,
    )


class AMPM(nn.Module):
    def __init__(self, channels, kernels=2):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(()))
        self.route = nn.Linear(channels, 3)
        self.kernel_route = nn.Linear(channels, 3 * kernels)
        self.bases = nn.Parameter(torch.empty(3, kernels, channels, channels, 3, 3))
        nn.init.normal_(self.bases, std=math.sqrt(2 / (channels * 9)))
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 1), nn.SiLU(), nn.Conv2d(channels * 2, channels, 1)
        )

    def forward(self, x, mask=None):
        mask = torch.ones_like(x[:, :1]) if mask is None else mask.to(x.dtype)
        gap = (x * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)
        gmp = x.masked_fill(~mask.bool(), -torch.inf).amax((2, 3))
        gmp = torch.where(torch.isfinite(gmp), gmp, 0)
        beta = self.beta.sigmoid()
        z = beta * gap + (1 - beta) * gmp
        alpha = self.route(z).softmax(-1)
        gamma = self.kernel_route(z).reshape(x.shape[0], 3, -1).softmax(-1)
        outputs = []
        # Per-sample generated kernels; all branches run. This is soft routing.
        for b in range(x.shape[0]):
            branches = []
            for i, dilation in enumerate([1, 2, 3]):
                kernel = torch.einsum("m,mocij->ocij", gamma[b, i], self.bases[i])
                branches.append(
                    F.conv2d(
                        x[b : b + 1] * mask[b : b + 1], kernel, padding=dilation, dilation=dilation
                    )
                )
            outputs.append(sum(alpha[b, i] * branch for i, branch in enumerate(branches)))
        return (x + self.ffn(torch.cat(outputs))) * mask, alpha


class ERA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.h = nn.Conv2d(channels, channels, 1)
        self.w = nn.Conv2d(channels, channels, 1)
        self.channel = nn.Sequential(
            nn.Conv2d(channels, max(4, channels // 4), 1),
            nn.ReLU(),
            nn.Conv2d(max(4, channels // 4), channels, 1),
            nn.Sigmoid(),
        )
        self.project = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x, mask=None):
        mask = torch.ones_like(x[:, :1]) if mask is None else mask.to(x.dtype)
        h = (x * mask).sum(3, keepdim=True) / mask.sum(3, keepdim=True).clamp_min(1)
        w = (x * mask).sum(2, keepdim=True) / mask.sum(2, keepdim=True).clamp_min(1)
        c = (x * mask).sum((2, 3), keepdim=True) / mask.sum((2, 3), keepdim=True).clamp_min(1)
        spatial = x * self.h(h).sigmoid() * self.w(w).sigmoid()
        channel = x * self.channel(c)
        return (x + self.project(torch.cat([spatial, channel], 1))) * mask


class SparseLift(nn.Module):
    def __init__(self, channels, cfg, grid):
        super().__init__()
        self.grid = grid
        self.depth = nn.Conv2d(channels, cfg.get("depth_bins", 24), 1)
        self.register_buffer(
            "bins",
            torch.linspace(
                cfg.get("depth_min", 1.0), cfg.get("depth_max", 80.0), cfg.get("depth_bins", 24)
            ),
        )
        self.topk = cfg.get("depth_topk", 2)
        self.budget = cfg.get("candidate_budget", 2048)
        self.min_keep = cfg.get("min_candidates", 64)
        self.threshold = cfg.get("lane_threshold", 0.3)
        self.reference = cfg.get("variant", "plusplus") == "reference"
        if self.topk < 1 or self.budget < 1 or self.min_keep < 1:
            raise ValueError("Candidate budgets and depth_topk must be positive")

    def forward(self, features, lane_logits, k, transform, image_hw):
        batch, channels, h, w = features.shape
        depth_logits = self.depth(features).float()
        q = depth_logits.softmax(1)
        yy, xx = torch.meshgrid(
            torch.arange(h, device=features.device),
            torch.arange(w, device=features.device),
            indexing="ij",
        )
        uv = (
            torch.stack(
                [(xx + 0.5) * image_hw[1] / w - 0.5, (yy + 0.5) * image_hw[0] / h - 0.5], -1
            )
            .reshape(-1, 2)
            .float()
        )
        bev, masks, entropy_maps = [], [], []
        total = self.grid.height * self.grid.width
        for b in range(batch):
            check_calibration(k[b], transform[b])
            p = lane_logits[b, 0].sigmoid().flatten().float()
            if self.training:
                n = min(p.numel(), self.budget)
            else:
                n = min(
                    p.numel(),
                    self.budget,
                    max(min(self.min_keep, p.numel()), int((p >= self.threshold).sum())),
                )
            idx = p.topk(n).indices
            weights, bins = (
                q[b].reshape(len(self.bins), -1)[:, idx].topk(min(self.topk, len(self.bins)), dim=0)
            )
            selected_p = (p[idx] >= self.threshold).float() if self.reference else p[idx]
            weights = weights * selected_p[None]
            xyz = lift(
                uv[idx].expand(weights.shape[0], -1, -1),
                self.bins[bins],
                k[b].float(),
                transform[b].float(),
            ).reshape(-1, 3)
            row, col, valid = self.grid.cells(xyz)
            f = features[b].flatten(1).T[idx].float()
            f = f.expand(weights.shape[0], -1, -1).reshape(-1, channels)
            cell = row[valid] * self.grid.width + col[valid]
            values, mass = scatter_mean(f[valid], cell, weights.flatten()[valid], total)
            entropy = -(q[b].clamp_min(1e-8).log() * q[b]).sum(0).flatten()
            entropy = entropy / math.log(max(len(self.bins), 2))
            e = entropy[idx].expand(weights.shape[0], -1).reshape(-1, 1)
            emap, _ = scatter_mean(e[valid], cell, weights.flatten()[valid], total)
            bev.append(values.T.reshape(channels, self.grid.height, self.grid.width))
            masks.append((mass > 1e-6).reshape(1, self.grid.height, self.grid.width))
            entropy_maps.append(emap.T.reshape(1, self.grid.height, self.grid.width))
        return torch.stack(bev), torch.stack(masks), torch.stack(entropy_maps), depth_logits


class PointEncoder(nn.Module):
    def __init__(self, channels, grid):
        super().__init__()
        self.grid = grid
        self.mlp = nn.Sequential(nn.Linear(4, channels), nn.SiLU(), nn.Linear(channels, channels))

    def forward(self, points, template):
        channels, h, w = template.shape[1:]
        outputs, masks, densities = [], [], []
        for cloud in points:
            cloud = template.new_empty((0, 4)) if cloud is None else cloud.to(template)
            if cloud.ndim != 2 or cloud.shape[1] != 4:
                raise ValueError("LiDAR must have N x 4 ego-frame [x,y,z,intensity] values")
            row, col, valid = self.grid.cells(cloud[:, :3])
            valid &= torch.isfinite(cloud).all(-1)
            cloud = cloud[valid]
            idx = row[valid] * w + col[valid]
            features = self.mlp(cloud)
            out, mass = scatter_mean(features, idx, cloud.new_ones(len(cloud)), h * w)
            outputs.append(out.T.reshape(channels, h, w))
            masks.append((mass > 0).reshape(1, h, w))
            densities.append(mass.log1p().reshape(1, h, w))
        return torch.stack(outputs), torch.stack(masks), torch.stack(densities)


class ReliabilityFusion(nn.Module):
    def __init__(self, channels, reference=False):
        super().__init__()
        self.reference = reference
        self.camera = nn.Conv2d(channels, channels, 1, bias=False)
        self.lidar = nn.Conv2d(channels, channels, 1, bias=False)
        self.logits = nn.Conv2d(channels * 2 + 4, 2, 1)
        self.refine = conv(channels * 2 if reference else channels + 2, channels)

    def forward(self, camera, lidar, cmask, lmask, entropy, density):
        camera, lidar = self.camera(camera) * cmask, self.lidar(lidar) * lmask
        valid = torch.cat([cmask, lmask], 1).bool()
        logits = self.logits(
            torch.cat([camera, lidar, entropy, density, cmask.float(), lmask.float()], 1)
        )
        weights = logits.masked_fill(~valid, -1e4).softmax(1) * valid
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-6)
        if self.reference:
            merged = torch.cat([camera, lidar], 1)
        else:
            merged = torch.cat(
                [weights[:, :1] * camera + weights[:, 1:] * lidar, cmask.float(), lmask.float()], 1
            )
        union = valid.any(1, keepdim=True)
        return self.refine(merged) * union, union, weights


class SANet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg.copy()
        channels = cfg.get("width", 128)
        if channels % 4:
            raise ValueError("width must be divisible by 4")
        self.grid = BEVGrid(**cfg.get("bev", {}))
        self.encoder = CameraEncoder(
            channels, cfg.get("backbone", "resnet34"), cfg.get("fpn_stride", 8)
        )
        self.image_ampm = AMPM(channels)
        self.image_era = ERA(channels)
        self.seg = nn.Conv2d(channels, 1, 1)
        if "initial_lane_probability" in cfg:
            prior = float(cfg["initial_lane_probability"])
            if not 0 < prior < 1:
                raise ValueError("initial_lane_probability must be in (0,1)")
            nn.init.constant_(self.seg.bias, math.log(prior / (1 - prior)))
        self.image_emb = nn.Conv2d(channels, 4, 1)
        self.sfm = SparseLift(channels, cfg, self.grid)
        self.points = PointEncoder(channels, self.grid)
        self.fusion = ReliabilityFusion(channels, cfg.get("variant") == "reference")
        self.ampm = AMPM(channels)
        self.era = ERA(channels)
        self.head = nn.Conv2d(channels, 8, 1)  # occ, emb[4], lateral offset, height, logvar
        self.use_ampm = cfg.get("use_ampm", True)
        self.use_era = cfg.get("use_era", True)

    def forward(self, image, k=None, transform=None, points=None, metric_3d=False):
        features = self.encoder(image)
        image_features = features
        image_routing = None
        if self.use_ampm:
            image_features, image_routing = self.image_ampm(image_features)
        if self.use_era:
            image_features = self.image_era(image_features)
        seg = self.seg(image_features)
        result = {
            "seg": seg,
            "image_emb": self.image_emb(image_features),
            "image_routing": image_routing,
        }
        if not metric_3d:
            return result
        if k is None or transform is None:
            raise ValueError("Metric 3D reconstruction requires calibrated K and T_ego_camera")
        # Geometric lifting in float32 also under GPU autocast.
        with torch.autocast(device_type=image.device.type, enabled=False):
            camera, cmask, entropy, depth = self.sfm(
                features.float(), seg.float(), k.float(), transform.float(), image.shape[-2:]
            )
        points = [None] * len(image) if points is None else points
        if len(points) != len(image):
            raise ValueError("One point cloud or None is required per image")
        lidar, lmask, density = self.points(points, camera)
        if self.training and self.cfg.get("modality_dropout", 0) > 0:
            # Independently drop sensors, including all-missing cases.
            keep = torch.rand(len(image), 2, 1, 1, device=image.device)
            keep = keep >= self.cfg["modality_dropout"]
            cmask, lmask = cmask & keep[:, :1], lmask & keep[:, 1:]
        fused, valid, weights = self.fusion(camera, lidar, cmask, lmask, entropy, density)
        routing = None
        if self.use_ampm:
            fused, routing = self.ampm(fused, valid)
        if self.use_era:
            fused = self.era(fused, valid)
        prediction = self.head(fused)
        result.update(
            occ=prediction[:, :1],
            emb=prediction[:, 1:5],
            offset=prediction[:, 5:6].tanh() * self.grid.resolution / 2,
            height=prediction[:, 6:7],
            logvar=prediction[:, 7:8].clamp(-6, 6),
            valid=valid,
            fusion_weights=weights,
            routing=routing,
            depth=depth,
        )
        return result
