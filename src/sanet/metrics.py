"""Diagnostic pixel metrics; explicitly distinct from official lane matching."""

import torch


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=precision, recall=recall, f1=f1)


def pixel_counts(logits, target, valid, threshold=0.5):
    predicted = logits.sigmoid() >= threshold
    positive = target > 0.5
    return torch.tensor(
        [
            (predicted & positive & valid).sum(),
            (predicted & ~positive & valid).sum(),
            (~predicted & positive & valid).sum(),
        ],
        dtype=torch.long,
    )


def calibration_bins(confidence, correct, bins=10):
    """Pixel confidence calibration; do not interpret as lane/geometric coverage."""
    result = []
    for i in range(bins):
        mask = (confidence >= i / bins) & (confidence < (i + 1) / bins)
        if i == bins - 1:
            mask |= confidence == 1
        count = int(mask.sum())
        result.append(
            dict(
                lower=i / bins,
                upper=(i + 1) / bins,
                count=count,
                confidence=float(confidence[mask].mean()) if count else None,
                accuracy=float(correct[mask].float().mean()) if count else None,
            )
        )
    return result
