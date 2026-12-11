"""Resumable training and honest diagnostic evaluation."""

import csv
import json
import math
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from sanet.acquisition import atomic_json
from sanet.config import resolve
from sanet.data import LaneDataset, collate, file_hash, read_manifest, validate
from sanet.losses import compute_loss, image_supervision
from sanet.metrics import pixel_counts, precision_recall_f1
from sanet.models import SANet, initialize_backbone
from sanet.sampling import EpochBatchSampler


def doctor():
    memory = None
    if platform.system() == "Windows":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("physical", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong),
                ("page_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong),
                ("virtual_available", ctypes.c_ulonglong),
                ("extended", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = status.physical
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        physical_ram_bytes=memory,
        torch=str(torch.__version__),
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        cpu_threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        scope="offline research only",
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but this environment has no supported CUDA backend")
    return torch.device(name)


def get_data(cfg, split, shuffle=False, generator=None):
    manifest = resolve(cfg, cfg["data"]["manifest"])
    records = read_manifest(manifest)
    root = resolve(cfg, cfg["data"]["root"])
    report = validate(records, root, cfg.get("metric_3d", False))
    if not report["ok"]:
        raise ValueError(f"Dataset validation failed: {report['errors'][:5]}")
    dataset = LaneDataset(records, root, cfg, split)
    settings = cfg["training"]
    kwargs = dict(
        generator=generator, num_workers=settings.get("num_workers", 0), collate_fn=collate
    )
    if shuffle and settings.get("deterministic_epoch_sampler", False):
        kwargs["batch_sampler"] = EpochBatchSampler(
            len(dataset), settings.get("batch_size", 2), cfg["seed"]
        )
    else:
        kwargs.update(batch_size=settings.get("batch_size", 2), shuffle=shuffle)
    loader = DataLoader(dataset, **kwargs)
    return loader, file_hash(manifest), report


def move(batch, device):
    return dict(
        image=batch["image"].to(device),
        K=batch["K"].to(device),
        transform=batch["transform"].to(device),
        points=[None if p is None else p.to(device) for p in batch["points"]],
        target={k: v.to(device) for k, v in batch["target"].items()},
        record=batch["record"],
    )


def forward(model, batch, cfg):
    return model(
        batch["image"],
        batch["K"],
        batch["transform"],
        batch["points"],
        metric_3d=cfg.get("metric_3d", False),
    )


@torch.no_grad()
def evaluate_loader(model, loader, cfg, device):
    model.eval()
    loss_sum, samples = 0.0, 0
    counts = torch.zeros(3, dtype=torch.long)
    for batch in loader:
        batch = move(batch, device)
        pred = forward(model, batch, cfg)
        loss, _ = compute_loss(pred, batch["target"], cfg.get("loss", {}), model.sfm.bins)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        logits, labels, valid, _, _ = image_supervision(pred, batch["target"], cfg.get("loss", {}))
        counts += pixel_counts(logits, labels, valid)
        samples += len(batch["image"])
        loss_sum += float(loss) * len(batch["image"])
    return dict(
        loss=loss_sum / max(samples, 1),
        samples=samples,
        pixel_diagnostic=precision_recall_f1(*counts.tolist()),
        pixel_protocol=dict(
            resolution=cfg.get("loss", {}).get("image_resolution", "feature"),
            image_size=cfg.get("image_size"),
            threshold=0.5,
            segmentation_width=cfg.get("segmentation_width", 3),
            aggregation="micro",
            official=False,
        ),
        official_lane_metrics="Not run",
    )


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu"):
    # Load only trusted local checkpoints; restricted loader rejects arbitrary pickled classes.
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = SANet(payload["config"]["model"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model, payload


def train(cfg, epochs=None, smoke=False, resume=None, run_dir=None):
    seed_all(cfg["seed"])
    torch.set_num_threads(cfg.get("cpu_threads", 2))
    device = device_for(cfg["device"])
    epochs = cfg["training"].get("epochs", 50) if epochs is None else epochs
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if smoke:
        epochs = min(epochs, 1)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if resume:
        expected = Path(resume).resolve().parent
        if run_dir is not None and Path(run_dir).resolve() != expected:
            raise ValueError("Resume must use the checkpoint's existing run directory")
        run_dir = expected
    else:
        run_dir = Path(run_dir) if run_dir else resolve(cfg, cfg.get("runs", "../runs")) / run_id
        if any(
            (run_dir / name).exists()
            for name in [
                "history.jsonl",
                "provenance.json",
                "resolved_config.yaml",
                "last.pt",
                "best.pt",
            ]
        ):
            raise ValueError(
                "Run directory already contains artifacts; choose a new directory or resume"
            )
    generator = torch.Generator().manual_seed(cfg["seed"])
    train_loader, manifest_hash, data_report = get_data(cfg, "train", True, generator)
    val_loader, _, _ = get_data(cfg, "val")
    start, best, steps, bad_epochs = 0, -1.0, 0, 0
    next_batch, partial_losses = 0, []
    model = SANet(cfg["model"]).to(device)
    initialization = (
        None
        if resume
        else initialize_backbone(model.encoder, cfg["model"].get("initialization", "random"))
    )
    settings = cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.get("lr", 3e-4),
        weight_decay=settings.get("weight_decay", 1e-4),
    )
    evaluator_hash = (
        file_hash(resolve(cfg, cfg["official"]["executable"]))
        if settings.get("validation_metric") == "official_lane_f1"
        else None
    )
    accumulation = max(1, settings.get("accumulation", 1))
    batches = min(1, len(train_loader)) if smoke else len(train_loader)
    per_epoch = math.ceil(batches / accumulation)
    total_steps = max(1, epochs * per_epoch)
    warmup = min(settings.get("warmup_steps", 100), max(0, total_steps - 1))

    def schedule(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        fraction = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(fraction, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp = device.type == "cuda" and settings.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if resume:
        model, previous = load_checkpoint(resume, device)
        initialization = previous.get("initialization", {"mode": "random"})
        if previous["manifest_sha256"] != manifest_hash:
            raise ValueError("Resume rejected: dataset manifest changed")
        if previous.get("evaluator_sha256", evaluator_hash) != evaluator_hash:
            raise ValueError("Resume rejected: official evaluator executable changed")
        if (
            previous.get("dataset_content_sha256", data_report["content_sha256"])
            != data_report["content_sha256"]
        ):
            raise ValueError("Resume rejected: image/LiDAR content changed")
        if previous["config"]["model"] != cfg["model"]:
            raise ValueError("Resume rejected: architecture configuration changed")
        if previous["planned_epochs"] != epochs:
            raise ValueError(
                "Resume must preserve the original planned epoch budget and LR schedule"
            )
        for key, default in [
            ("training", {}),
            ("loss", {}),
            ("image_size", [320, 800]),
            ("seed", 42),
            ("metric_3d", False),
            ("segmentation_width", 3),
            ("augmentation", {}),
            ("decoder", {}),
        ]:
            if previous["config"].get(key, default) != cfg.get(key, default):
                raise ValueError(f"Resume rejected: {key} changed")
        if previous.get("smoke", False) != smoke:
            raise ValueError("Resume rejected: smoke mode changed")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=settings.get("lr", 3e-4),
            weight_decay=settings.get("weight_decay", 1e-4),
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        start = previous["epoch"] + int(previous.get("epoch_complete", True))
        best, steps = previous["best"], previous["steps"]
        next_batch = previous.get("next_batch", 0)
        partial_losses = previous.get("partial_losses", [])
        bad_epochs = previous.get("bad_epochs", 0)
        torch.set_rng_state(previous["rng"].cpu())
        generator.set_state(previous["loader_rng"].cpu())
        if device.type == "cuda" and previous.get("cuda_rng"):
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
    history = []
    if (run_dir / "history.jsonl").exists():
        history = [json.loads(x) for x in (run_dir / "history.jsonl").read_text().splitlines()]
    if (
        resume
        and previous.get("epoch_complete", True)
        and (len(history) != start or (history and history[-1]["steps"] != steps))
    ):
        raise ValueError(
            "Resume rejected: history and checkpoint disagree; preserve and inspect run artifacts"
        )
    if resume and not previous.get("epoch_complete", True):
        if not isinstance(train_loader.batch_sampler, EpochBatchSampler):
            raise ValueError("Mid-epoch resume requires deterministic_epoch_sampler")
        if next_batch % accumulation and next_batch != batches:
            raise ValueError("Checkpoint is not at an optimizer boundary")
        if len(partial_losses) != next_batch:
            raise ValueError("Checkpoint partial loss history is incomplete")
        history = previous["history"]
        if len(history) != start:
            raise ValueError("Checkpoint completed epoch history is inconsistent")
        # A crash can leave history one row ahead of its last atomic checkpoint.
        (run_dir / "history.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in history), encoding="utf-8"
        )
    if resume and previous.get("is_best", False):
        # Repair a crash between saving last.pt and its corresponding best.pt.
        best_path = run_dir / "best.pt"
        current_best = (
            torch.load(best_path, map_location="cpu", weights_only=True)
            if best_path.exists()
            else {}
        )
        if current_best.get("steps", -1) < previous["steps"]:
            save_checkpoint(best_path, previous)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (run_dir / "data_validation.json").write_text(
        json.dumps(data_report, indent=2), encoding="utf-8"
    )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cfg["project_root"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "uncommitted"
    provenance = dict(
        environment=doctor(),
        git_commit=commit,
        seed=cfg["seed"],
        manifest_sha256=manifest_hash,
        dataset_content_sha256=data_report["content_sha256"],
        evaluator_sha256=evaluator_hash,
        smoke=smoke,
        synthetic=all(r["metadata"].get("synthetic", False) for r in train_loader.dataset.records),
        official_lane_metrics="Not run",
        requested_epochs=epochs,
        initialization=initialization,
    )
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    writer = SummaryWriter(str(run_dir / "tensorboard"))
    selection = settings.get("validation_metric", "pixel_f1")
    if selection not in ["pixel_f1", "official_lane_f1"]:
        raise ValueError("Unknown validation metric")
    if (
        selection == "official_lane_f1"
        and not resolve(cfg, cfg["official"]["executable"]).is_file()
    ):
        raise FileNotFoundError(
            "Official validation evaluator is unavailable; refusing a pixel-score fallback"
        )

    def checkpoint(epoch, complete, index=0, losses=None):
        return dict(
            format_version=1,
            config=cfg,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            epoch=epoch,
            epoch_complete=complete,
            next_batch=0 if complete else index,
            partial_losses=[] if complete else list(losses),
            history=list(history),
            best=best,
            steps=steps,
            bad_epochs=bad_epochs,
            planned_epochs=epochs,
            manifest_sha256=manifest_hash,
            dataset_content_sha256=data_report["content_sha256"],
            evaluator_sha256=evaluator_hash,
            rng=torch.get_rng_state(),
            loader_rng=generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            synthetic=provenance["synthetic"],
            smoke=smoke,
            initialization=initialization,
            source_commit=commit,
        )

    try:
        for epoch in range(start, epochs):
            if isinstance(train_loader.batch_sampler, EpochBatchSampler):
                train_loader.batch_sampler.set_epoch(epoch, next_batch)
            elif next_batch:
                raise ValueError("Mid-epoch resume requires deterministic_epoch_sampler")
            train_loader.dataset.epoch = epoch
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses, began = list(partial_losses), time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            for index, batch in enumerate(train_loader, start=next_batch):
                if index >= batches:
                    break
                batch = move(batch, device)
                group_start = (index // accumulation) * accumulation
                divisor = min(accumulation, batches - group_start)
                with torch.autocast(device_type=device.type, enabled=amp):
                    pred = forward(model, batch, cfg)
                    loss, _ = compute_loss(
                        pred, batch["target"], cfg.get("loss", {}), model.sfm.bins
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss / divisor).backward()
                losses.append(float(loss.detach()))
                if (index + 1) % accumulation == 0 or index + 1 == batches:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), settings.get("clip_grad", 5.0)
                    )
                    if not torch.isfinite(norm):
                        raise FloatingPointError("Non-finite training gradients")
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    steps += 1
                    interval = settings.get("checkpoint_every_steps", 0)
                    if interval and steps % interval == 0:
                        if not isinstance(train_loader.batch_sampler, EpochBatchSampler):
                            raise ValueError(
                                "Periodic checkpoints require deterministic_epoch_sampler"
                            )
                        save_checkpoint(
                            run_dir / "last.pt", checkpoint(epoch, False, index + 1, losses)
                        )
                    if steps % settings.get("progress_every_steps", 25) == 0:
                        status = dict(
                            state="training",
                            epoch=epoch + 1,
                            batch=index + 1,
                            batches=batches,
                            steps=steps,
                            planned_epochs=epochs,
                            train_loss=float(np.mean(losses[-50:])),
                            updated_utc=datetime.now(timezone.utc).isoformat(),
                        )
                        atomic_json(run_dir / "progress.json", status)
                        print(json.dumps(status), flush=True)
            atomic_json(
                run_dir / "progress.json",
                dict(
                    state="validating",
                    epoch=epoch + 1,
                    steps=steps,
                    planned_epochs=epochs,
                    updated_utc=datetime.now(timezone.utc).isoformat(),
                ),
            )
            validation = evaluate_loader(model, val_loader, cfg, device)
            if selection == "official_lane_f1":
                from sanet.validation import official_validation

                validation["official"] = official_validation(
                    model, val_loader, cfg, device, run_dir / "validation" / f"epoch_{epoch + 1:03}"
                )
                score = validation["official"]["f1"]
            else:
                score = validation["pixel_diagnostic"]["f1"]
            improved = score > best
            best = max(best, score)
            bad_epochs = 0 if improved else bad_epochs + 1
            row = dict(
                epoch=epoch + 1,
                steps=steps,
                train_loss=float(np.mean(losses)),
                val_loss=validation["loss"],
                lr=learning_rate,
                seconds=time.perf_counter() - began,
                **{f"val_pixel_{k}": v for k, v in validation["pixel_diagnostic"].items()},
            )
            if selection == "official_lane_f1":
                row.update(
                    {
                        f"val_lane_{key}": validation["official"][key]
                        for key in ["tp", "fp", "fn", "precision", "recall", "f1"]
                    }
                )
            history.append(row)
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
                output = csv.DictWriter(stream, fieldnames=list(row))
                output.writeheader()
                output.writerows(history)
            for key, value in row.items():
                writer.add_scalar(key, value, epoch + 1)
            payload = checkpoint(epoch, True)
            payload["is_best"] = improved
            save_checkpoint(run_dir / "last.pt", payload)
            if improved:
                save_checkpoint(run_dir / "best.pt", payload)
            next_batch, partial_losses = 0, []
            print(json.dumps(row), flush=True)
            if bad_epochs >= settings.get("patience", 10):
                break
    finally:
        writer.close()
    result = dict(
        run_dir=str(run_dir),
        completed_epochs=len(history),
        optimizer_steps=steps,
        requested_epochs=epochs,
        selection_metric=selection,
        best_validation_score=best,
        official_lane_metrics="Validation only" if selection == "official_lane_f1" else "Not run",
        synthetic=provenance["synthetic"],
        smoke=smoke,
    )
    if selection == "pixel_f1":
        result["best_validation_pixel_f1"] = best
    atomic_json(
        run_dir / "progress.json",
        dict(
            state="training_finished",
            completed_epochs=len(history),
            requested_epochs=epochs,
            steps=steps,
            updated_utc=datetime.now(timezone.utc).isoformat(),
        ),
    )
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
