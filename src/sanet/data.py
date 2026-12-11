"""Manifest contract, official-format adapters, target rasterization and fixtures."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance
from torch.utils.data import Dataset

from sanet.geometry import BEVGrid, check_calibration, lidar_depth, project, resize_intrinsics


def read_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}. Run prepare after obtaining data.")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_manifest(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records), encoding="utf-8"
    )


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_split(sequence, seed=42):
    sequence = sequence.replace("\\", "/").strip("/")
    bucket = int(hashlib.sha256(f"{seed}:{sequence}".encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def prepare_culane(root, lists):
    records = []
    for split, list_name in lists.items():
        list_path = root / list_name
        if not list_path.is_file():
            raise FileNotFoundError(f"Official split list missing: {list_path}")
        for line in list_path.read_text().splitlines():
            if not line.strip():
                continue
            image = line.split()[0].lstrip("/")
            annotation = root / Path(image).with_suffix(".lines.txt")
            lanes = []
            if not annotation.is_file():
                raise FileNotFoundError(f"Lane annotation missing: {annotation}")
            for points in annotation.read_text().splitlines():
                xy = np.asarray([float(p) for p in points.split()])
                if len(xy) % 2:
                    raise ValueError(f"Odd lane coordinate count: {annotation}")
                if len(xy) >= 4:
                    lanes.append({"uv": xy.reshape(-1, 2).tolist()})
            records.append(
                dict(
                    id=image,
                    sequence=Path(image).parent.as_posix(),
                    timestamp=None,
                    image=image,
                    split=split,
                    split_source="official",
                    task_2d=True,
                    task_3d=False,
                    lidar=None,
                    lanes=lanes,
                    metadata={"dataset": "CULane"},
                )
            )
    return records


def prepare_openlane(root, annotation_dir):
    """OpenLane-v1 native Waymo-camera XYZ -> ego forward/left/up.

    Original extrinsic maps Waymo-camera (forward,left,up) to Waymo-vehicle.
    Pinhole lifting uses standard-camera (right,down,forward), so compose the
    fixed camera-basis transform. Do not apply evaluator-specific origin shifts.
    """
    basis = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    records = []
    paths = sorted((root / annotation_dir).rglob("*.json"))
    if not paths:
        raise FileNotFoundError("No OpenLane annotations found")
    for path in paths:
        raw = json.loads(path.read_text())
        if not {"intrinsic", "extrinsic", "lane_lines", "file_path"} <= raw.keys():
            raise ValueError(f"Not an OpenLane-v1 annotation: {path}")
        extrinsic = np.asarray(raw["extrinsic"], dtype=np.float32)
        t = extrinsic.copy()
        t[:3, :3] = extrinsic[:3, :3] @ basis
        lanes = []
        for lane in raw["lane_lines"]:
            xyz = np.asarray(lane["xyz"], dtype=np.float32).T
            visibility = np.asarray(lane.get("visibility", np.ones(len(xyz)))) > 0
            ego = xyz @ extrinsic[:3, :3].T + extrinsic[:3, 3]
            item = {
                "xyz": ego.tolist(),
                "visibility": visibility.tolist(),
                "category": lane.get("category", 0),
            }
            if "uv" in lane:
                item["uv"] = np.asarray(lane["uv"]).T.tolist()
            lanes.append(item)
        image = "images/" + raw["file_path"].removeprefix("images/")
        parts = Path(raw["file_path"]).parts
        split = "train" if "training" in parts else "val" if "validation" in parts else None
        if split is None:
            raise ValueError(f"Cannot identify official split for {path}")
        records.append(
            dict(
                id=raw["file_path"],
                sequence=Path(image).parent.name,
                timestamp=path.stem,
                image=image,
                split=split,
                split_source="official",
                K=raw["intrinsic"],
                T_ego_camera=t.tolist(),
                ego_pose=raw.get("pose"),
                task_2d=all("uv" in x for x in lanes),
                task_3d=True,
                lidar=None,
                lanes=lanes,
                metadata={"dataset": "OpenLane-v1", "annotation": str(path.relative_to(root))},
            )
        )
    return records


def validate(records, root, require_3d=False):
    errors, warnings, ids, images, sequences = [], [], {}, {}, {}
    content_digest = hashlib.sha256()
    counts = {s: 0 for s in ["train", "val", "test"]}
    for index, record in enumerate(records):
        prefix = record.get("id", str(index))
        try:
            for key in ["id", "sequence", "image", "split", "lanes", "task_2d", "task_3d"]:
                if key not in record:
                    raise ValueError(f"Missing required field: {key}")
            if record["split"] not in counts:
                raise ValueError("Unknown split")
            if record["id"] in ids:
                raise ValueError("Duplicate sample ID or split overlap")
            ids[record["id"]] = record["split"]
            image = root / record["image"]
            with Image.open(image) as img:
                img.verify()
            digest = file_hash(image)
            if digest in images:
                raise ValueError(f"Duplicate image content: {images[digest]}")
            images[digest] = prefix
            if record["task_3d"] or require_3d:
                check_calibration(
                    torch.tensor(record["K"], dtype=torch.float32),
                    torch.tensor(record["T_ego_camera"], dtype=torch.float32),
                )
            for lane in record["lanes"]:
                for name, dim in [("uv", 2), ("xyz", 3)]:
                    if name in lane:
                        points = np.asarray(lane[name])
                        if (
                            points.ndim != 2
                            or points.shape[1] != dim
                            or not np.isfinite(points).all()
                        ):
                            raise ValueError(f"Invalid {name} lane coordinates")
                        if "visibility" in lane and len(lane["visibility"]) != len(points):
                            raise ValueError("Visibility length does not match points")
                if record["task_3d"] and "xyz" not in lane:
                    raise ValueError("3D task requires ego-frame XYZ lane points")
                if record["task_2d"] and "uv" not in lane:
                    raise ValueError("2D task requires pixel UV lane points")
            if record.get("lidar"):
                cloud = np.load(root / record["lidar"], allow_pickle=False)
                if cloud.ndim != 2 or cloud.shape[1] != 4 or not np.isfinite(cloud).all():
                    raise ValueError("Invalid point cloud; expected finite Nx4 .npy")
                if not record.get("synchronized", False):
                    raise ValueError("LiDAR requires explicit synchronized=true")
            content_digest.update(
                json.dumps(
                    [
                        record["id"],
                        digest,
                        file_hash(root / record["lidar"]) if record.get("lidar") else None,
                    ],
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            sequences.setdefault(record["sequence"], set()).add(record["split"])
            counts[record["split"]] += 1
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            errors.append({"id": prefix, "reason": str(exc)})
    for sequence, splits in sequences.items():
        if len(splits) > 1:
            official = all(
                r.get("split_source") == "official" for r in records if r["sequence"] == sequence
            )
            item = {"sequence": sequence, "reason": "Sequence spans multiple splits"}
            (warnings if official else errors).append(item)
    if not records:
        errors.append({"reason": "Empty manifest"})
    return {
        "total": len(records),
        "valid_counts": counts,
        "excluded": len(errors),
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
        "content_sha256": content_digest.hexdigest(),
    }


def collate(samples):
    return {
        "image": torch.stack([s["image"] for s in samples]),
        "K": torch.stack([s["K"] for s in samples]),
        "transform": torch.stack([s["transform"] for s in samples]),
        "points": [s["points"] for s in samples],
        "target": {
            key: torch.stack([s["target"][key] for s in samples]) for key in samples[0]["target"]
        },
        "record": [s["record"] for s in samples],
    }


def visible_segments(lane, name):
    """Never bridge an annotated invisible interval."""
    pts = lane.get(name, [])
    visibility = lane.get("visibility", [True] * len(pts))
    segments, current = [], []
    for point, visible in zip(pts, visibility):
        if visible:
            current.append(point)
        else:
            if len(current) >= 2:
                segments.append(current)
            current = []
    if len(current) >= 2:
        segments.append(current)
    return segments


class LaneDataset(Dataset):
    def __init__(self, records, root, cfg, split):
        self.records = [r for r in records if r["split"] == split]
        if not self.records:
            raise ValueError(f"No samples in split={split}")
        self.root, self.cfg = Path(root), cfg
        self.hw = tuple(cfg.get("image_size", [320, 800]))
        self.split, self.epoch = split, 0
        self.grid = BEVGrid(**cfg["model"].get("bev", {}))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(self.root / record["image"]).convert("RGB")
        original = (image.height, image.width)
        h, w = self.hw
        resized = image.resize((w, h), Image.Resampling.BILINEAR)
        if self.split == "train" and self.cfg.get("augmentation", {}).get("photometric", False):
            rng = np.random.default_rng(
                np.random.SeedSequence([self.cfg.get("seed", 42), self.epoch, index])
            )
            resized = ImageEnhance.Brightness(resized).enhance(float(rng.uniform(0.7, 1.3)))
            resized = ImageEnhance.Contrast(resized).enhance(float(rng.uniform(0.75, 1.25)))
            resized = ImageEnhance.Color(resized).enhance(float(rng.uniform(0.7, 1.3)))
        array = np.array(resized).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255
        tensor = tensor - tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        tensor /= tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        labels = Image.new("I", (w, h), 0)
        draw = ImageDraw.Draw(labels)
        for lane_id, lane in enumerate(record["lanes"], 1):
            for segment in visible_segments(lane, "uv"):
                scaled = [
                    ((u + 0.5) * w / original[1] - 0.5, (v + 0.5) * h / original[0] - 0.5)
                    for u, v in segment
                ]
                draw.line(scaled, fill=lane_id, width=self.cfg.get("segmentation_width", 3))
        instance = torch.from_numpy(np.array(labels).copy()).long()[None]
        shape = (1, self.grid.height, self.grid.width)
        occ, offset, height = [torch.zeros(shape) for _ in range(3)]
        bev_instance = torch.zeros(shape, dtype=torch.long)
        for lane_id, lane in enumerate(record["lanes"], 1):
            for segment in visible_segments(lane, "xyz"):
                # Piecewise linear densification; no extrapolation across missing points.
                pts = torch.tensor(segment, dtype=torch.float32)
                for a, b in zip(pts[:-1], pts[1:]):
                    count = max(
                        2, int(torch.linalg.vector_norm(b - a) / (self.grid.resolution / 2)) + 1
                    )
                    dense = a + torch.linspace(0, 1, count)[:, None] * (b - a)
                    row, col, good = self.grid.cells(dense)
                    row, col, dense = row[good], col[good], dense[good]
                    _, lateral = self.grid.centres(row, col)
                    occ[0, row, col] = 1
                    offset[0, row, col] = dense[:, 1] - lateral
                    height[0, row, col] = dense[:, 2]
                    bev_instance[0, row, col] = lane_id
        has_calibration = "K" in record and "T_ego_camera" in record
        k = torch.tensor(record.get("K", np.eye(3).tolist()), dtype=torch.float32)
        k = resize_intrinsics(k, original, self.hw)
        transform = torch.tensor(
            record.get("T_ego_camera", np.eye(4).tolist()), dtype=torch.float32
        )
        cloud = None
        if record.get("lidar"):
            cloud = torch.from_numpy(
                np.load(self.root / record["lidar"], allow_pickle=False)
            ).float()
        # Depth targets are camera-Z measured by LiDAR, never inferred from lane labels.
        depth = torch.zeros((h, w))
        if cloud is not None and has_calibration:
            depth = lidar_depth(cloud, k, transform, (h, w))
        target = dict(
            seg=(instance > 0).float(),
            image_instance=instance,
            seg_valid=torch.full((1, h, w), bool(record["task_2d"])),
            occ=occ,
            offset=offset,
            height=height,
            instance=bev_instance,
            bev_valid=torch.full(shape, bool(record["task_3d"])),
            depth=depth[None],
            depth_valid=(depth > 0)[None],
        )
        return dict(
            image=tensor, K=k, transform=transform, points=cloud, target=target, record=record
        )


def make_synthetic(root, count=8):
    """Small generated fixture, explicitly not a real driving benchmark."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    k = torch.tensor([[100.0, 0, 79.5], [0, 100.0, 25.5], [0, 0, 1.0]])
    t = torch.tensor([[0.0, 0, 1, 0], [-1.0, 0, 0, 0], [0.0, -1, 0, 1.5], [0.0, 0, 0, 1.0]])
    records = []
    for i in range(count):
        rng = np.random.default_rng(42 + i)
        pixels = rng.integers(25, 45, (64, 160, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        lanes, clouds = [], []
        for side in [-1, 1]:
            x = torch.linspace(4, 23, 40)
            y = side * (1.5 + 0.1 * torch.sin(x / 6 + i / 8))
            xyz = torch.stack([x, y, torch.zeros_like(x)], -1)
            uv, _ = project(xyz, k, t)
            draw.line([tuple(p) for p in uv.tolist()], fill=(245, 240, 180), width=2)
            lanes.append(dict(xyz=xyz.tolist(), uv=uv.tolist(), visibility=[True] * len(x)))
            clouds.append(torch.cat([xyz, torch.ones(len(x), 1)], -1))
        image.save(root / f"synthetic_{i}.png")
        np.save(root / f"synthetic_{i}.npy", torch.cat(clouds).numpy())
        sequence = i // 2
        split = "train" if sequence < 2 else "val" if sequence == 2 else "test"
        records.append(
            dict(
                id=f"synthetic_{i}",
                sequence=f"synthetic_sequence_{sequence}",
                timestamp=i,
                image=f"synthetic_{i}.png",
                split=split,
                split_source="fixture",
                K=k.tolist(),
                T_ego_camera=t.tolist(),
                lanes=lanes,
                task_2d=True,
                task_3d=True,
                lidar=f"synthetic_{i}.npy",
                synchronized=True,
                metadata={"synthetic": True, "seed": 42 + i},
            )
        )
    write_manifest(records, root / "manifest.jsonl")
    return records
