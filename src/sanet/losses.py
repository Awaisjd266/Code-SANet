"""Task-masked objectives; absent supervision contributes a differentiable zero."""

import torch
from torch.nn import functional as F


def masked_mean(values, valid):
    valid = valid.expand_as(values).bool()
    # where avoids NaN * 0 for unavailable target values.
    return torch.where(valid, values, 0.0).sum() / valid.sum().clamp_min(1)


def embedding_loss(embedding, instances, valid, margin_pull=0.5, margin_push=1.5):
    # Pairwise distances are unsupported in CPU bfloat16 and sensitive in fp16.
    embedding = embedding.float()
    loss = embedding.sum() * 0
    items = 0
    for features, labels, mask in zip(embedding, instances[:, 0], valid[:, 0]):
        centres = []
        for instance in labels[mask].unique():
            if instance <= 0:
                continue
            selected = features[:, (labels == instance) & mask].T
            centre = selected.mean(0)
            loss = (
                loss
                + (torch.linalg.vector_norm(selected - centre, dim=1) - margin_pull)
                .clamp_min(0)
                .square()
                .mean()
            )
            centres.append(centre)
            items += 1
        if len(centres) > 1:
            distances = torch.pdist(torch.stack(centres))
            loss = loss + (2 * margin_push - distances).clamp_min(0).square().mean()
            items += 1
    return loss / max(items, 1)


def image_supervision(pred, target, cfg):
    """Align predictions and labels without silently changing historical protocols.

    New input-resolution supervision retains every labeled lane pixel. The legacy
    feature protocol remains explicit so old experiments can still be reproduced.
    """
    resolution = cfg.get("image_resolution", "feature")
    if resolution == "input":
        shape = target["seg"].shape[-2:]
        logits = F.interpolate(pred["seg"].float(), shape, mode="bilinear", align_corners=False)
        embedding = F.interpolate(
            pred["image_emb"].float(), shape, mode="bilinear", align_corners=False
        )
        return (
            logits,
            target["seg"],
            target["seg_valid"].bool(),
            embedding,
            target["image_instance"],
        )
    if resolution != "feature":
        raise ValueError("image_resolution must be input or feature")
    shape = pred["seg"].shape[-2:]
    return (
        pred["seg"],
        F.interpolate(target["seg"], shape, mode="nearest"),
        F.interpolate(target["seg_valid"].float(), shape, mode="nearest").bool(),
        pred["image_emb"],
        F.interpolate(target["image_instance"].float(), shape, mode="nearest").long(),
    )


def compute_loss(pred, target, cfg, depth_bins=None):
    logits, seg, seg_valid, image_embedding, image_ids = image_supervision(pred, target, cfg)
    positive_weight = float(cfg.get("seg_positive_weight", 1.0))
    if not 0 < positive_weight <= 100:
        raise ValueError("seg_positive_weight must be in (0,100]")
    seg_bce = masked_mean(
        F.binary_cross_entropy_with_logits(
            logits, seg, reduction="none", pos_weight=logits.new_tensor(positive_weight)
        ),
        seg_valid,
    )
    p = logits.float().sigmoid()
    valid_float = seg_valid.float()
    intersection = (p * seg * valid_float).sum()
    dice = 1 - (2 * intersection + 1) / ((p + seg) * valid_float).sum().add(1)
    components = {
        "seg": seg_bce + dice,
        "emb2d": embedding_loss(image_embedding, image_ids, seg_valid),
    }
    zero = pred["seg"].float().sum() * 0
    for key in ["occ", "emb", "off", "z", "depth"]:
        components[key] = zero
    if "occ" in pred:
        valid = target["bev_valid"] & pred["valid"]
        occupied = valid & (target["occ"] > 0)
        components["occ"] = masked_mean(
            F.binary_cross_entropy_with_logits(pred["occ"], target["occ"], reduction="none"), valid
        )
        components["emb"] = embedding_loss(pred["emb"], target["instance"], occupied)
        regression = cfg.get("regression", "smooth_l1")
        for name, key in [("offset", "off"), ("height", "z")]:
            error = pred[name] - target[name]
            if cfg.get("uncertainty", False):
                values = 0.5 * (-pred["logvar"]).exp() * error.square() + 0.5 * pred["logvar"]
            elif regression == "mse":
                values = error.square()
            else:
                values = F.smooth_l1_loss(pred[name], target[name], reduction="none")
            components[key] = masked_mean(values, occupied)
        if depth_bins is not None:
            # Keep the nearest valid measurement when reducing sparse depth resolution.
            depth = target["depth"].masked_fill(~target["depth_valid"], float("inf"))
            reduced = -F.adaptive_max_pool2d(-depth, pred["depth"].shape[-2:])
            dvalid = torch.isfinite(reduced[:, 0])
            dvalid &= (reduced[:, 0] >= depth_bins[0]) & (reduced[:, 0] <= depth_bins[-1])
            labels = (reduced[:, 0, :, :, None] - depth_bins).abs().argmin(-1)
            components["depth"] = masked_mean(
                F.cross_entropy(pred["depth"], labels, reduction="none"), dvalid
            )
    weights = cfg.get("weights", {})
    total = sum(
        weights.get(key, 0.2 if key == "depth" else 1.0) * value
        for key, value in components.items()
    )
    return total, components
