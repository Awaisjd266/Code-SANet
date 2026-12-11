"""Row-wise, one-to-one lane association with configurable extent filters."""

import numpy as np


def decode_tracks(pred, image_hw, threshold, cfg):
    probability = pred["seg"][0, 0].sigmoid().detach().float().cpu().numpy()
    embedding = pred["image_emb"][0].detach().float().cpu().numpy()
    h, w = probability.shape
    min_row = int(h * cfg.get("min_y_fraction", 0.3))
    max_gap = cfg.get("max_row_gap", 12)
    max_distance = cfg.get("embedding_distance", 1.5)
    tracks = []
    for row in range(h - 1, min_row - 1, -1):
        cols = np.flatnonzero(probability[row] >= threshold)
        candidates = []
        for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
            if len(run):
                col = float(np.average(run, weights=probability[row, run]))
                centre = int(round(col))
                candidates.append((col, embedding[:, row, centre], float(probability[row, centre])))
        pairs = []
        for ti, track in enumerate(tracks):
            last_row, last_x, _ = track["points"][-1]
            gap = last_row - row
            if gap > max_gap:
                continue
            slope = 0.0
            if len(track["points"]) >= 2:
                older = track["points"][max(0, len(track["points"]) - 4)]
                slope = np.clip((last_x - older[1]) / (last_row - older[0]), -3.0, 3.0)
            expected_x = last_x + slope * (row - last_row)
            for ci, (col, feature, _) in enumerate(candidates):
                distance = float(np.linalg.norm(feature - track["embedding"]))
                lateral = abs(col - expected_x)
                gate = cfg.get("lateral_gate", 4.0) + gap * 0.3
                if lateral <= gate and distance <= max_distance:
                    pairs.append((lateral / gate + 0.5 * distance / max_distance, ti, ci))
        used_tracks, used_candidates = set(), set()
        for _, ti, ci in sorted(pairs):
            if ti in used_tracks or ci in used_candidates:
                continue
            col, feature, score = candidates[ci]
            track = tracks[ti]
            track["points"].append((row, col, score))
            track["embedding"] = 0.8 * track["embedding"] + 0.2 * feature
            used_tracks.add(ti)
            used_candidates.add(ci)
        for ci, (col, feature, score) in enumerate(candidates):
            if ci not in used_candidates and len(tracks) < cfg.get("max_tracks", 128):
                tracks.append(dict(points=[(row, col, score)], embedding=feature.copy()))
    lanes = []
    for track in tracks:
        points = np.asarray(track["points"], dtype=float)
        if len(points) < cfg.get("min_points", 8):
            continue
        span = float(points[:, 0].max() - points[:, 0].min())
        if span < h * cfg.get("min_span_fraction", 0.2):
            continue
        points = points[np.argsort(points[:, 0])]
        y = (points[:, 0] + 0.5) * image_hw[0] / h - 0.5
        x = (points[:, 1] + 0.5) * image_hw[1] / w - 0.5
        degree = cfg.get("polynomial_degree", 2)
        if degree:
            normal_y = 2 * (y - y.min()) / max(float(np.ptp(y)), 1.0) - 1
            x = np.polyval(np.polyfit(normal_y, x, min(degree, len(x) - 1)), normal_y)
        x = x.clip(0, image_hw[1] - 1)
        confidence = float(points[:, 2].mean())
        score = confidence * np.sqrt(span / h) * min(1.0, len(points) / (span + 1))
        lanes.append(
            dict(
                points=np.stack([x, y], -1).tolist(),
                frame="image_pixels",
                confidence=confidence,
                selection_score=float(score),
            )
        )
    lanes.sort(key=lambda lane: lane["selection_score"], reverse=True)
    return lanes[: cfg.get("max_lanes", 4)]
