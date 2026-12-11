"""Publish abstract development measurements and plots from completed artifacts."""

import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sanet.acquisition import atomic_json
from sanet.data import file_hash
from sanet.engine import load_checkpoint


def main():
    project = Path(__file__).resolve().parents[1]
    root = project.parent
    run = root / "runs/culane-resolution-check"
    summary = json.loads((run / "development_result.json").read_text())
    if summary["completed_epochs"] != 10 or summary["test_evaluated"]:
        raise ValueError("Expected completed ten-epoch validation-only development check")
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    _, checkpoint = load_checkpoint(run / "best.pt")
    epoch = checkpoint["epoch"] + 1
    metrics_dir = run / "validation" / f"epoch_{epoch:03}" / "evaluation"
    metrics = json.loads((metrics_dir / "metrics.json").read_text())
    if abs(metrics["f1"] - checkpoint["best"]) > 1e-12:
        raise ValueError("Selected checkpoint and saved native validation metric differ")
    previous = json.loads(
        (root / "runs/benchmark-setup/previous-validation/result.json").read_text()
    )
    if metrics["image_list_sha256"] != previous["image_list_sha256"]:
        raise ValueError("Comparison validation image lists differ")
    # Estimate observed training throughput from progress intervals within each epoch.
    progress = [
        json.loads(line)
        for line in (root / "runs/benchmark-setup/resolution-training.log").read_text().splitlines()
        if line.startswith('{"state": "training"')
    ]
    intervals = []
    for a, b in zip(progress, progress[1:]):
        if a["epoch"] == b["epoch"]:
            seconds = (
                datetime.fromisoformat(b["updated_utc"]) - datetime.fromisoformat(a["updated_utc"])
            ).total_seconds()
            intervals.append(((b["batch"] - a["batch"]) * 4, seconds))
    throughput = sum(n for n, _ in intervals) / sum(s for _, s in intervals)
    result = dict(
        scope="Custom development validation from official TRAIN data; not full benchmark",
        training_images=64,
        validation_images=16,
        completed_epochs=10,
        test_evaluated=False,
        checkpoint_epoch=epoch,
        threshold=0.5,
        checkpoint_sha256=file_hash(run / "best.pt"),
        training_source_commit=checkpoint["source_commit"],
        initialization=checkpoint["initialization"],
        manifest_sha256=summary["manifest_sha256"],
        previous=previous,
        selected=metrics,
        observed_training_images_per_second=throughput,
        projected_full_50_epoch_training_days=50 * 88880 / throughput / 86400,
        timing_scope="Real development training intervals including loading/checkpointing; excludes epoch validation",
        comparison="Overall recipe comparison; resolution, width, loss, augmentation and decoder differ; not an isolated ablation",
    )
    output = project / "docs/results/culane-resolution-check"
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "results.json", result)
    shutil.copy2(run / "history.jsonl", output / "history.jsonl")
    raw = (metrics_dir / "native.txt").read_text().splitlines()
    raw[0] = "file: [local output path redacted]"
    (output / "native_selected.txt").write_text(
        "\n".join(raw) + "\n", encoding="utf-8", newline="\n"
    )
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for key in ["train_loss", "val_loss"]:
        axes[0].plot(epochs, [row[key] for row in history], marker="o", label=key)
    for key in ["precision", "recall", "f1"]:
        axes[1].plot(epochs, [row[f"val_lane_{key}"] for row in history], marker="o", label=key)
    axes[2].plot(epochs, [row["lr"] for row in history], marker="o")
    for ax, title in zip(
        axes, ["Recorded loss", "Native lane validation metrics", "Learning rate"]
    ):
        ax.set(title=title, xlabel="Completed epoch")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    axes[1].set_ylim(0, 1)
    fig.suptitle("64 train / 16 validation images | development check, not full CULane benchmark")
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(output / f"curves.{extension}", dpi=160)
    plt.close(fig)
    rows = []
    for name, item in [
        ("Previous pilot checkpoint", previous),
        ("Higher-resolution recipe", metrics),
    ]:
        rows.append(
            f"| {name} | {item['tp']} | {item['fp']} | {item['fn']} | {item['precision']:.6f} | {item['recall']:.6f} | {item['f1']:.6f} |"
        )
    report = [
        "# Higher-resolution development check",
        "",
        result["scope"] + ".",
        "",
        "Ten completed epochs, seed 42, 160 optimizer steps. Both test partitions remained unopened for this check.",
        f"Selected checkpoint epoch: {epoch}; selection: maximum native lane F1 on these 16 validation images, fixed threshold .5.",
        "",
        "| Recipe | TP | FP | FN | Precision | Recall | Lane F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The official authors' executable scored both outputs at lane width 30, image size 1640×590 and IoU .5.",
        "The validation list hashes match. The recipe comparison changes several settings and does not isolate an architectural cause.",
        "Pixel scores across resolutions are not directly comparable. Small-sample validation does not establish full benchmark accuracy.",
        "",
        "![Recorded development curves](curves.png)",
        "",
        f"Observed training intervals: {throughput:.3f} images/s; projected full 50-epoch training compute: {result['projected_full_50_epoch_training_days']:.1f} days, excluding validation.",
        "This projection uses a small development workload and is not a measured full-run duration.",
        "",
        f"Training source commit: `{checkpoint['source_commit']}`. Manifest SHA256: `{summary['manifest_sha256']}`.",
        "Checkpoints, per-image predictions, raw images and overlays remain local.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    if metrics["f1"] > previous["f1"]:
        atomic_json(
            run / "selected.json",
            dict(
                checkpoint="best.pt",
                threshold=0.5,
                checkpoint_sha256=result["checkpoint_sha256"],
                checkpoint_epoch=epoch,
                rule="Completed development run improves native lane F1 on the same custom validation list",
                official_benchmark=False,
                test_evaluated=False,
                validation=metrics,
            ),
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
