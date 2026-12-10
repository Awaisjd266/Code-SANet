"""Command line entry points; execute with python -m sanet.cli --help."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sanet.config import load_config, resolve
from sanet.data import (
    make_synthetic,
    prepare_culane,
    prepare_openlane,
    read_manifest,
    validate,
    write_manifest,
)
from sanet.engine import device_for, doctor, evaluate_loader, get_data, load_checkpoint, train
from sanet.inference import Predictor, export_predictions, infer_file
from sanet.report import report


def prepare(cfg):
    data = cfg["data"]
    root = resolve(cfg, data["root"])
    kind = data["format"]
    if kind == "synthetic":
        records = make_synthetic(root)
    elif kind == "culane":
        records = prepare_culane(root, data["lists"])
    elif kind == "openlane":
        records = prepare_openlane(root, data.get("annotations", "lane3d_1000"))
    elif kind == "manifest":
        records = read_manifest(resolve(cfg, data["manifest"]))
    else:
        raise ValueError(f"Unsupported adapter {kind}; use the documented manifest contract")
    result = validate(records, root, cfg.get("metric_3d", False))
    destination = resolve(cfg, data["manifest"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    if not result["ok"]:
        raise ValueError(f"Validation failed: {result['errors'][:5]}")
    write_manifest(records, destination)
    return result


def benchmark(cfg, checkpoint, iterations, warmup):
    if iterations < 2 or warmup < 1:
        raise ValueError("Benchmark needs at least two iterations and one warmup")
    device = device_for(cfg["device"])
    model, payload = load_checkpoint(checkpoint, device)
    if cfg["model"] != payload["config"]["model"]:
        raise ValueError("Benchmark config must match checkpoint architecture")
    hw = cfg["image_size"]
    image = torch.zeros(1, 3, *hw, device=device)
    # Calibration is required for a 3D benchmark, sourced from a real/fixture manifest.
    k = transform = None
    if cfg.get("metric_3d"):
        loader, _, _ = get_data(cfg, "val")
        sample = next(iter(loader))
        image = sample["image"][:1].to(device)
        k, transform = sample["K"][:1].to(device), sample["transform"][:1].to(device)
    times = []
    torch.set_num_threads(cfg.get("cpu_threads", 2))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for i in range(warmup + iterations):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(image, k, transform, metric_3d=cfg.get("metric_3d", False))
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if i >= warmup:
                times.append(elapsed)
    result = dict(
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        fps_from_median=1000 / float(np.median(times)),
        iterations=iterations,
        warmup=warmup,
        input_shape=list(image.shape),
        batch_size=1,
        parameters=sum(p.numel() for p in model.parameters()),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        cpu_peak_memory="Not measured",
        flops="Not measured",
        includes="model only; camera-only path; excludes preprocessing and decoding",
        environment=doctor(),
        synthetic_checkpoint=payload.get("synthetic", False),
    )
    output = Path(checkpoint).parent / "benchmark.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def infer_manifest(cfg, checkpoint, split, output, threshold, official_format=None):
    predictor = Predictor(checkpoint, cfg["device"])
    root = resolve(cfg, cfg["data"]["root"])
    records = read_manifest(resolve(cfg, cfg["data"]["manifest"]))
    selected = [r for r in records if r["split"] == split]
    if not selected:
        raise ValueError(f"Empty {split} split")
    count = 0
    for record in selected:
        with Image.open(root / record["image"]) as image:
            calibration = None
            if cfg.get("metric_3d"):
                calibration = dict(
                    K=record["K"],
                    T_ego_camera=record["T_ego_camera"],
                    image_size=[image.height, image.width],
                )
            cloud = (
                np.load(root / record["lidar"], allow_pickle=False) if record.get("lidar") else None
            )
            result, _ = predictor.image(image, threshold, calibration, cloud)
        # Only use the path as a relative output key; reject traversal/absolute paths.
        relative = Path(record["image"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Manifest image output keys must be relative paths without traversal")
        destination = Path(output) / relative.with_suffix("")
        export_predictions(result, destination)
        if official_format == "culane":
            target = Path(output) / relative.with_suffix(".lines.txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "".join(
                    " ".join(f"{v:.4f}" for p in lane["points"] for v in p) + "\n"
                    for lane in result["lanes_2d"]
                ),
                encoding="utf-8",
            )
        elif official_format == "openlane":
            if not calibration:
                raise ValueError("OpenLane export requires calibrated metric 3D")
            extrinsic = np.asarray(record["T_ego_camera"])
            basis = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
            extrinsic[:3, :3] = extrinsic[:3, :3] @ basis.T
            # Category prediction is not implemented: unknown category is explicit.
            official = dict(
                file_path=relative.as_posix().removeprefix("images/"),
                intrinsic=record["K"],
                extrinsic=extrinsic.tolist(),
                lane_lines=[
                    dict(xyz=np.asarray(lane["points"]).T.tolist(), category=0)
                    for lane in result["lanes_3d"]
                ],
            )
            rel = Path(*relative.parts[1:]) if relative.parts[0] == "images" else relative
            target = Path(output) / rel.with_suffix(".json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(official, indent=2), encoding="utf-8")
        count += 1
    return dict(samples=count, output=str(output), official_evaluator_executed=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SA-Net offline research application")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    for name in ["prepare", "train", "evaluate", "benchmark", "infer-manifest"]:
        item = sub.add_parser(name)
        item.add_argument("--config", required=True)
        if name in ["evaluate", "benchmark", "infer-manifest"]:
            item.add_argument("--checkpoint", required=True)
        if name in ["evaluate", "infer-manifest"]:
            item.add_argument("--split", choices=["train", "val", "test"], default="val")
        if name == "train":
            item.add_argument("--epochs", type=int)
            item.add_argument("--smoke", action="store_true")
            item.add_argument("--resume")
            item.add_argument("--run-dir")
        if name == "benchmark":
            item.add_argument("--iterations", type=int, default=30)
            item.add_argument("--warmup", type=int, default=5)
        if name == "infer-manifest":
            item.add_argument("--output", required=True)
            item.add_argument("--threshold", type=float, default=0.5)
            item.add_argument("--official-format", choices=["culane", "openlane"])
    item = sub.add_parser("infer")
    item.add_argument("--checkpoint", required=True)
    item.add_argument("--input", required=True)
    item.add_argument("--output", required=True)
    item.add_argument("--device", default="cpu")
    item.add_argument("--threshold", type=float, default=0.5)
    item.add_argument("--calibration")
    item.add_argument("--lidar")
    item = sub.add_parser("report")
    item.add_argument("--run-dir", required=True)
    item = sub.add_parser("official-evaluate")
    item.add_argument("--output", required=True)
    item.add_argument("--evaluator-version", required=True, help="Official evaluator Git commit")
    item.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if hasattr(args, "config") else None
    if args.command == "doctor":
        result = doctor()
    elif args.command == "prepare":
        result = prepare(cfg)
    elif args.command == "train":
        result = train(cfg, args.epochs, args.smoke, args.resume, args.run_dir)
    elif args.command == "evaluate":
        device = device_for(cfg["device"])
        model, payload = load_checkpoint(args.checkpoint, device)
        if payload["config"]["model"] != cfg["model"]:
            raise ValueError("Evaluation config must match checkpoint architecture")
        loader, manifest_hash, _ = get_data(cfg, args.split)
        result = evaluate_loader(model, loader, cfg, device)
        result.update(
            split=args.split,
            manifest_sha256=manifest_hash,
            synthetic=payload.get("synthetic", False),
        )
        (Path(args.checkpoint).parent / f"evaluation_{args.split}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    elif args.command == "benchmark":
        result = benchmark(cfg, args.checkpoint, args.iterations, args.warmup)
    elif args.command == "infer-manifest":
        result = infer_manifest(
            cfg, args.checkpoint, args.split, args.output, args.threshold, args.official_format
        )
    elif args.command == "infer":
        calibration = json.loads(Path(args.calibration).read_text()) if args.calibration else None
        points = np.load(args.lidar, allow_pickle=False) if args.lidar else None
        result = infer_file(
            Predictor(args.checkpoint, args.device),
            args.input,
            args.output,
            args.threshold,
            calibration,
            points,
        )
    elif args.command == "report":
        result = report(args.run_dir)
    else:
        command = args.argv[1:] if args.argv and args.argv[0] == "--" else args.argv
        if not command:
            parser.error("Supply an official evaluator executable and its arguments after --")
        # No shell expansion; preserves evaluator raw output and failure status.
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        result = dict(
            argv=command,
            evaluator_version=args.evaluator_version,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        if completed.returncode:
            raise SystemExit(completed.returncode)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
