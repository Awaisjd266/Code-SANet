"""Publish permitted metrics and figures from the completed local pilot."""

import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sanet.cli import benchmark
from sanet.data import file_hash
from sanet.engine import forward, get_data, load_checkpoint, move
from sanet.losses import image_supervision
from sanet.metrics import precision_recall_f1


@torch.inference_mode()
def validation_curve(model, cfg):
    loader, digest, _ = get_data(cfg, "val")
    probabilities, labels = [], []
    model.eval()
    for batch in loader:
        batch = move(batch, torch.device("cpu"))
        prediction = forward(model, batch, cfg)
        logits, truth, valid, _, _ = image_supervision(prediction, batch["target"], cfg["loss"])
        probabilities.append(logits.sigmoid()[valid].cpu())
        labels.append((truth[valid] > 0.5).cpu())
    probability, truth = torch.cat(probabilities), torch.cat(labels)
    curve = []
    for threshold in np.linspace(0.05, 0.95, 19):
        positive = probability >= threshold
        curve.append(
            dict(
                threshold=float(threshold),
                **precision_recall_f1(
                    int((positive & truth).sum()),
                    int((positive & ~truth).sum()),
                    int((~positive & truth).sum()),
                ),
            )
        )
    return dict(
        split="val",
        pixels=len(truth),
        manifest_sha256=digest,
        image_size=cfg["image_size"],
        image_resolution="input",
        fixed_test_threshold=0.5,
        threshold_selection_performed=False,
        official_benchmark=False,
        curve=curve,
    )


def main():
    project = Path(__file__).resolve().parents[1]
    workspace = project.parent
    root = workspace / "runs/culane-pilot-balanced"
    selection = json.loads((root / "selected.json").read_text())
    target = project / "docs/results/culane-pilot"
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    names = ["full-seed42", "full-seed43", "full-seed44", "baseline-seed42", "ampm-seed42"]
    for name in names:
        source = root / name
        local = target / name
        local.mkdir(exist_ok=True)
        model, payload = load_checkpoint(source / "best.pt")
        cfg = payload["config"]
        summary = json.loads((source / "summary.json").read_text())
        evaluation = json.loads((source / "evaluation_val.json").read_text())
        timing = benchmark(cfg, source / "best.pt", 30, 5)
        row = dict(
            run=name,
            seed=cfg["seed"],
            completed_epochs=summary["completed_epochs"],
            requested_epochs=summary["requested_epochs"],
            optimizer_steps=summary["optimizer_steps"],
            checkpoint_epoch=evaluation["checkpoint_epoch"],
            validation=evaluation["pixel_diagnostic"],
            timing=timing,
            use_ampm=cfg["model"]["use_ampm"],
            use_era=cfg["model"]["use_era"],
        )
        rows.append(row)
        for filename in [
            "summary.json",
            "history.jsonl",
            "history.csv",
            "evaluation_val.json",
            "evaluation_test.json",
            "data_validation.json",
            "provenance.json",
            "benchmark.json",
            "report.md",
            "curves.png",
            "curves.svg",
        ]:
            path = source / filename
            if not path.exists():
                continue
            if filename == "summary.json":
                record = json.loads(path.read_text())
                record["run_dir"] = name
                (local / filename).write_text(json.dumps(record, indent=2), encoding="utf-8")
            else:
                shutil.copyfile(path, local / filename)
        if name == selection["run"]:
            pr = validation_curve(model, cfg)
            (target / "validation_pr.json").write_text(json.dumps(pr, indent=2), encoding="utf-8")
            # Store a portable inference card; no raw image or checkpoint is copied.
            inference = dict(
                checkpoint=f"../runs/culane-pilot-balanced/{name}/best.pt",
                checkpoint_sha256=file_hash(source / "best.pt"),
                input_size=cfg["image_size"],
                task="2D only",
                threshold=0.5,
                validation_status="development only",
            )
            (target / "inference_card.json").write_text(
                json.dumps(inference, indent=2), encoding="utf-8"
            )
    full = [r["validation"]["f1"] for r in rows if r["run"].startswith("full-")]
    tests = (workspace / "runs/pilot-verification/pytest.log").read_text(encoding="utf-8")
    match = re.search(r"(\d+) passed, (\d+) skipped in ([\d.]+)s", tests)
    if not match:
        raise ValueError("Final successful test record is required")
    clean = json.loads((workspace / "runs/pilot-verification/clean-smoke.json").read_text())
    preparation = json.loads((workspace / "data/culane-pilot/preparation.json").read_text())
    record = dict(
        runs=rows,
        full_validation_f1_mean=float(np.mean(full)),
        full_validation_f1_sample_std=float(np.std(full, ddof=1)),
        selection=selection,
        preparation=preparation,
        tests=dict(passed=int(match[1]), skipped=int(match[2]), seconds=float(match[3])),
        clean_environment=clean,
        official_benchmark=False,
    )
    (target / "pilot.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    shutil.copyfile(
        workspace / "runs/culane-pilot/interruption.json", target / "initial_interruption.json"
    )
    for name in ["full-seed42", "full-seed43", "full-seed44"]:
        source = workspace / "runs/culane-pilot" / name
        if (source / "history.jsonl").exists():
            local = target / "initial-random" / name
            local.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / "history.jsonl", local / "history.jsonl")
            if (source / "summary.json").exists():
                summary = json.loads((source / "summary.json").read_text())
                summary["run_dir"] = name
                (local / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for row in rows[:3]:
        history = [
            json.loads(line)
            for line in (root / row["run"] / "history.jsonl").read_text().splitlines()
        ]
        axes[0].plot(
            [r["epoch"] for r in history],
            [r["val_pixel_f1"] for r in history],
            label=str(row["seed"]),
        )
    axes[0].set(
        xlabel="Completed epoch", ylabel="Validation pixel F1", title="Full image path: three seeds"
    )
    axes[0].legend(title="Seed")
    matched = [rows[3], rows[4], rows[0]]
    axes[1].bar(["FPN only", "+ AMPM", "+ AMPM + ERA"], [r["validation"]["f1"] for r in matched])
    axes[1].set(ylabel="Best validation pixel F1", title="Matched seed-42 image-path ablation")
    pr = json.loads((target / "validation_pr.json").read_text())
    axes[2].plot(
        [r["recall"] for r in pr["curve"]], [r["precision"] for r in pr["curve"]], marker="."
    )
    axes[2].set(xlabel="Recall", ylabel="Precision", title="Selected checkpoint: validation pixels")
    fig.suptitle(
        "CULane development subset; input-resolution pixel diagnostics; NOT official lane scores"
    )
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(target / f"comparison.{extension}", dpi=150)
    plt.close(fig)
    lines = [
        "# Real-image development pilot",
        "",
        "This is a small development experiment, not an official CULane benchmark or a reproduced manuscript result.",
        "",
        f"Checks: **{match[1]} passed, {match[2]} CUDA-only skipped**. Clean packaged inference: **{clean['status']}**.",
        "",
        "## Protocol",
        "",
        "Existing local CULane archive prefix supplied 240 usable image/label pairs. We selected 64 training, "
        "16 validation and 16 held-out images by deterministic sequence hashing, with 64/16/14 distinct sequences "
        "and no cross-split overlap. All come from the official TRAIN partition; these are custom development splits. "
        "The partial archive is not representative of the full dataset.",
        "",
        "Each final run uses 96×256 images, 3-pixel target lines at that resized resolution, a stride-8 ResNet34/FPN "
        "with width 16, input-resolution bilinear logit/embedding supervision, positive BCE weight 20 plus Dice, "
        "AdamW LR 3e-4, physical batch 4, 10 planned epochs and threshold 0.5. The three full-model seeds are 42/43/44. "
        "Seed-42 ablations use identical data, schedule and ImageNet initialization. These are image-path AMPM/ERA ablations; "
        "SFM and real LiDAR/3D are not exercised.",
        "",
        "Backbone initialization explicitly uses "
        "[torchvision ResNet34 ImageNet-1K V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html). "
        "The cached file's URL, SHA256 and size are recorded in each provenance JSON. It is generic image-classification "
        "pretraining, not a pretrained lane model. Reloading a complete checkpoint works offline.",
        "",
        "The initial random/unweighted trial showed falling loss with foreground collapse on validation. It was interrupted "
        "before any held-out test evaluation; its completed/partial histories are preserved under "
        "[initial-random](results/culane-pilot/initial-random). Positive weighting and initialization were changed using "
        "training/validation evidence only. This recipe comparison changes multiple factors and does not isolate their effects.",
        "",
        "## Recorded validation results",
        "",
        "| Run | Epochs | Steps | Best epoch | Pixel P | Pixel R | Pixel F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        m = row["validation"]
        lines.append(
            f"| [{row['run']}](results/culane-pilot/{row['run']}/evaluation_val.json) | "
            f"{row['completed_epochs']}/{row['requested_epochs']} | {row['optimizer_steps']} | "
            f"{row['checkpoint_epoch']} | {m['precision']:.6f} | {m['recall']:.6f} | {m['f1']:.6f} |"
        )
    lines += [
        "",
        f"Full-model validation pixel F1 mean = **{np.mean(full):.6f}**, sample standard deviation "
        f"(ddof=1, three seeds) = **{np.std(full, ddof=1):.6f}**. Best-validation-epoch selection makes these "
        "development scores optimistic; no confidence interval or benchmark rank is inferred.",
        "",
    ]
    held = selection["evaluation"]["pixel_diagnostic"]
    lines += [
        "## Held-out development test",
        "",
        f"Selected **{selection['run']}** using validation only. Evaluated once on 16 held-out images at the "
        f"unchanged threshold 0.5: TP={held['tp']}, FP={held['fp']}, FN={held['fn']}; "
        f"pixel precision={held['precision']:.6f}, recall={held['recall']:.6f}, F1={held['f1']:.6f}. "
        "No threshold was tuned on test. These are pixel metrics on resized raster targets, not official "
        "30-pixel lane-IoU matching, geometric accuracy, or performance on the full official test set.",
        "",
        "![Executed pilot comparison](results/culane-pilot/comparison.png)",
        "",
        "Three-seed histories, single-seed matched ablations and a validation-only PR curve, generated from "
        "recorded predictions. The PR curve did not change the locked test threshold.",
        "",
        "## Runtime",
        "",
        "CPU, four threads, batch one, 96×256 input, 5 warmups and 30 measured model-forward iterations. "
        "No preprocessing/decoding is timed; peak memory and FLOPs remain unmeasured.",
        "",
        "| Seed-42 path | Median ms | p95 ms |",
        "|---|---:|---:|",
    ]
    for row in matched:
        lines.append(
            f"| {row['run']} | {row['timing']['median_ms']:.3f} | {row['timing']['p95_ms']:.3f} |"
        )
    lines += [
        "",
        "## Use and remaining work",
        "",
        "The local app defaults to the validation-selected pilot checkpoint when its selection file exists. "
        "It labels the model image-only and unvalidated for real roads. Adding calibration does not activate "
        "untrained 3D heads. Checkpoints, raw images and CULane overlays stay local; only metrics and permitted "
        "synthetic/UI figures are published.",
        "",
        "![Executed pilot interface](figures/application-pilot.jpg)",
        "",
        "Actual UI execution with the selected real-image development checkpoint on a generated synthetic fixture. "
        "It reports zero lane instances on this out-of-domain fixture, a failure example. The screenshot demonstrates "
        "checkpoint labeling and export controls; its single observed latency is distinct from repeated model-only timing.",
        "",
        "Full-size benchmark training/evaluation, real calibrated 3D data, sensor fusion experiments, weather "
        "generalization and official lane-instance scoring remain Not run. The small partial-archive study "
        "does not establish usable road performance or superiority of the proposed modules.",
        "",
        "Reproduce after preparing licensed data:",
        "",
        "```powershell",
        "python scripts/prepare_local_pilot.py",
        "python scripts/run_pilot.py --recipe balanced --max-minutes 20",
        "python scripts/pilot_report.py",
        "```",
        "",
        "Preparation refuses to overwrite an existing manifest. Orchestration preserves completed runs and "
        "rejects changed configuration/data. New experiments require new destinations or an explicitly documented recipe.",
    ]
    (project / "docs/development_pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            dict(full_validation_mean=float(np.mean(full)), test=held, tests_passed=int(match[1]))
        )
    )


if __name__ == "__main__":
    main()
