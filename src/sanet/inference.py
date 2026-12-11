"""Offline image/video inference and lane exports."""

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from sanet.decoding import decode_tracks
from sanet.engine import device_for, load_checkpoint
from sanet.geometry import check_calibration, resize_intrinsics


def cluster_cells(embedding, selected, max_distance=1.0, spatial=None):
    """Greedy embedding association; configurable research decoder, no spline extrapolation."""
    groups, centres = [], []
    for i in range(len(selected)):
        feature = embedding[i]
        eligible = [
            j
            for j, centre in enumerate(centres)
            if np.linalg.norm(feature - centre) <= max_distance
        ]
        if spatial is not None:
            # Restrict implausible lateral jumps within a longitudinal neighbourhood.
            eligible = [j for j in eligible if abs(spatial[i, 1] - spatial[groups[j][-1], 1]) < 2.0]
        if eligible:
            j = min(eligible, key=lambda n: np.linalg.norm(feature - centres[n]))
            groups[j].append(i)
            centres[j] = embedding[groups[j]].mean(0)
        else:
            groups.append([i])
            centres.append(feature.copy())
    return groups


def decode_3d(pred, grid, threshold=0.5, embedding_distance=1.0, min_points=3, max_points=2000):
    probability = pred["occ"][0, 0].sigmoid().detach().cpu().numpy()
    valid = pred["valid"][0, 0].detach().cpu().numpy()
    cells = np.argwhere((probability >= threshold) & valid)
    if len(cells) > max_points:
        scores = probability[cells[:, 0], cells[:, 1]]
        cells = cells[np.argsort(scores)[-max_points:]]
    if not len(cells):
        return []
    cells = cells[np.lexsort((cells[:, 1], cells[:, 0]))]
    r, c = cells.T
    offset = pred["offset"][0, 0].detach().cpu().numpy()[r, c]
    z = pred["height"][0, 0].detach().cpu().numpy()[r, c]
    x, y = grid.centres(r, c)
    xyz = np.stack([x, y + offset, z], -1)
    emb = pred["emb"][0].detach().cpu().numpy()[:, r, c].T
    variance = pred["logvar"][0, 0].detach().cpu().exp().numpy()[r, c]
    lanes = []
    for group in cluster_cells(emb, cells, embedding_distance, xyz):
        if len(group) < min_points:
            continue
        # One point per longitudinal row; avoid duplicated x coordinates in a lane.
        chosen = {}
        for i in group:
            if (
                r[i] not in chosen
                or probability[r[i], c[i]] > probability[r[chosen[r[i]]], c[chosen[r[i]]]]
            ):
                chosen[r[i]] = i
        indices = list(chosen.values())
        if len(indices) < min_points:
            continue
        lanes.append(
            dict(
                points=xyz[indices].tolist(),
                frame="ego_forward_left_up_metres",
                confidence=float(probability[r[indices], c[indices]].mean()),
                variance=variance[indices].tolist(),
                valid=True,
            )
        )
    return lanes


def decode_2d(pred, image_hw, threshold=0.5, embedding_distance=1.0):
    p = pred["seg"][0, 0].sigmoid().detach().cpu().numpy()
    emb = pred["image_emb"][0].detach().cpu().numpy()
    cells, features = [], []
    # Row-run centres are less prone to merging adjacent lane boundaries than components.
    for row in range(0, p.shape[0], 2):
        cols = np.flatnonzero(p[row] >= threshold)
        for run in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
            if not len(run):
                continue
            col = int(np.round(np.average(run, weights=p[row, run])))
            cells.append([row, col])
            features.append(emb[:, row, col])
    if not cells:
        return []
    cells, features = np.asarray(cells), np.asarray(features)
    # Scale lateral gating into a nominal pixel unit appropriate to the small grid.
    spatial = cells.astype(float)
    spatial[:, 1] *= 10 / p.shape[1]
    lanes = []
    for group in cluster_cells(features, cells, embedding_distance, spatial):
        if len(group) < 3:
            continue
        xy = [
            [
                (cells[i, 1] + 0.5) * image_hw[1] / p.shape[1] - 0.5,
                (cells[i, 0] + 0.5) * image_hw[0] / p.shape[0] - 0.5,
            ]
            for i in group
        ]
        lanes.append(
            dict(
                points=xy,
                frame="image_pixels",
                confidence=float(np.mean([p[tuple(cells[i])] for i in group])),
            )
        )
    return lanes


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        self.device = device_for(device)
        self.model, self.payload = load_checkpoint(checkpoint, self.device)
        self.cfg = self.payload["config"]
        torch.set_num_threads(self.cfg.get("cpu_threads", 2))

    @torch.inference_mode()
    def image(self, image, threshold=0.5, calibration=None, points=None):
        start = time.perf_counter()
        image = image.convert("RGB")
        hw = tuple(self.cfg.get("image_size", [320, 800]))
        array = np.array(image.resize((hw[1], hw[0]), Image.Resampling.BILINEAR)).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().to(self.device) / 255
        tensor = tensor - tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        tensor /= tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        k = transform = None
        if calibration is not None:
            if not self.cfg.get("metric_3d", False):
                raise ValueError(
                    "This checkpoint was trained for 2D only; use a 3D-trained checkpoint for metric reconstruction"
                )
            if calibration.get("image_size") != [image.height, image.width]:
                raise ValueError(
                    "Calibration image_size must match the original input [height,width]"
                )
            k = torch.tensor(calibration["K"], dtype=torch.float32, device=self.device)
            transform = torch.tensor(
                calibration["T_ego_camera"], dtype=torch.float32, device=self.device
            )
            check_calibration(k, transform)
            k = resize_intrinsics(k, (image.height, image.width), hw)[None]
            transform = transform[None]
        if points is not None and calibration is None:
            raise ValueError("LiDAR fusion requires calibration")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        pred = self.model(
            tensor[None],
            k,
            transform,
            [None if points is None else torch.as_tensor(points).float().to(self.device)],
            metric_3d=calibration is not None,
        )
        decoder = self.cfg.get("decoder", {})
        lanes_2d = (
            decode_tracks(pred, (image.height, image.width), threshold, decoder)
            if decoder.get("mode") == "tracks"
            else decode_2d(pred, (image.height, image.width), threshold)
        )
        lanes_3d = decode_3d(pred, self.model.grid, threshold) if calibration else []
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for lane in lanes_2d:
            draw.line([tuple(p) for p in lane["points"]], fill=(255, 70, 30), width=3)
        warning = []
        if self.payload.get("synthetic") or self.payload.get("smoke"):
            warning.append("Synthetic/smoke checkpoint: outputs are not validated for real roads")
        else:
            warning.append(
                "Research checkpoint: official lane evaluation and road validation are incomplete"
            )
        if calibration is None:
            warning.append("Metric 3D disabled: calibration unavailable")
        elif points is None:
            warning.append("Camera-only metric 3D; LiDAR unavailable")
        result = dict(
            schema_version=1,
            lanes_2d=lanes_2d,
            lanes_3d=lanes_3d,
            metric_3d_enabled=calibration is not None,
            warnings=warning,
            uncertainty_calibrated=False,
            latency_ms=(time.perf_counter() - start) * 1000,
            input_size=[image.height, image.width],
            research_only=True,
        )
        return result, overlay


def export_predictions(result, out_dir, stem="prediction"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "lane", "point", "frame", "a", "b", "c", "confidence"])
        for task in ["lanes_2d", "lanes_3d"]:
            for lane_id, lane in enumerate(result[task]):
                for index, point in enumerate(lane["points"]):
                    xyz = point if len(point) == 3 else [*point, ""]
                    writer.writerow([task, lane_id, index, lane["frame"], *xyz, lane["confidence"]])


def infer_file(predictor, path, output, threshold=0.5, calibration=None, points=None):
    path, output = Path(path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]:
        with Image.open(path) as image:
            result, overlay = predictor.image(image, threshold, calibration, points)
        export_predictions(result, output)
        overlay.save(output / "annotated.png")
        return result
    if points is not None:
        raise ValueError(
            "Video LiDAR requires a synchronized per-frame manifest; use infer-manifest"
        )
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open recorded video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 25.0
    writer, frames = None, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result, overlay = predictor.image(image, threshold, calibration)
            result.update(frame_index=frames, timestamp_seconds=frames / fps)
            export_predictions(result, output / "frames", f"{frames:06d}")
            if writer is None:
                writer = cv2.VideoWriter(
                    str(output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, image.size
                )
                if not writer.isOpened():
                    raise RuntimeError("Video encoder could not open output")
            writer.write(cv2.cvtColor(np.array(overlay), cv2.COLOR_RGB2BGR))
            frames += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No decodable video frames")
    return dict(frames=frames, output=str(output), temporal_fusion=False)
