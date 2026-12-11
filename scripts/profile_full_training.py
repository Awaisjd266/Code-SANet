"""Measure full-resolution forward/backward resource requirements on local CUDA."""

import json
import time
from pathlib import Path

import torch

from sanet.losses import compute_loss
from sanet.models import SANet


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A supported CUDA runtime is required for this profile")
    records = []
    for batch, amp in [(1, False), (2, False), (4, False), (2, True)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = (
            SANet(dict(backbone="resnet34", width=64, fpn_stride=4, initial_lane_probability=0.05))
            .cuda()
            .train()
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        image = torch.randn(batch, 3, 320, 800, device="cuda")
        labels = torch.zeros(batch, 1, 320, 800, device="cuda")
        labels[:, :, 120:, 240:248] = 1
        labels[:, :, 120:, 550:558] = 1
        instances = labels.long()
        instances[:, :, :, 500:] *= 2
        target = dict(
            seg=labels,
            seg_valid=torch.ones_like(labels, dtype=torch.bool),
            image_instance=instances,
        )
        times = []
        try:
            for step in range(4):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.autocast("cuda", enabled=amp):
                    loss, _ = compute_loss(
                        model(image), target, dict(image_resolution="input", seg_positive_weight=4)
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                torch.cuda.synchronize()
                if step:
                    times.append(time.perf_counter() - started)
            record = dict(
                batch_size=batch,
                amp=amp,
                median_step_seconds=sorted(times)[1],
                images_per_second=batch / sorted(times)[1],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                finite_loss=bool(torch.isfinite(loss)),
            )
        except torch.cuda.OutOfMemoryError:
            record = dict(batch_size=batch, amp=amp, status="Out of memory")
        records.append(record)
        print(json.dumps(record), flush=True)
        del model, optimizer, image, labels, instances, target
        torch.cuda.empty_cache()
    result = dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        input_size=[320, 800],
        fpn_stride=4,
        width=64,
        results=records,
        synthetic_resource_profile=True,
        benchmark_accuracy=False,
    )
    path = Path(__file__).resolve().parents[2] / "runs/benchmark-setup/gpu_profile.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
