"""Generate tables and figures exclusively from recorded artifacts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(run_dir):
    run_dir = Path(run_dir)
    history = [json.loads(x) for x in (run_dir / "history.jsonl").read_text().splitlines()]
    provenance = json.loads((run_dir / "provenance.json").read_text())
    label = "Synthetic fixture" if provenance["synthetic"] else "Training run"
    label += " (smoke)" if provenance["smoke"] else ""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    epochs = [r["epoch"] for r in history]
    for key in ["train_loss", "val_loss"]:
        axes[0].plot(epochs, [r[key] for r in history], marker="o", label=key)
    for key in ["precision", "recall", "f1"]:
        axes[1].plot(epochs, [r[f"val_pixel_{key}"] for r in history], marker="o", label=key)
    axes[2].plot(epochs, [r["lr"] for r in history], marker="o")
    for ax, title in zip(
        axes, ["Loss", "Diagnostic pixel metrics (non-official)", "Learning rate"]
    ):
        ax.set(title=title, xlabel="Completed epoch")
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    fig.suptitle(f"{label} | {run_dir.name}")
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(run_dir / f"curves.{extension}", dpi=160)
    plt.close(fig)
    lines = [
        f"# {label}: {run_dir.name}",
        "",
        (
            "Native lane-instance validation scores are recorded below. Official test results are separate."
            if history and "val_lane_f1" in history[0]
            else "Official lane metrics: **Not run**."
        ),
        "",
        "| Epoch | Train loss | Validation loss | Pixel P | Pixel R | Pixel F1 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        lines.append(
            f"| {r['epoch']} | {r['train_loss']:.6f} | {r['val_loss']:.6f} | "
            f"{r['val_pixel_precision']:.6f} | {r['val_pixel_recall']:.6f} | "
            f"{r['val_pixel_f1']:.6f} |"
        )
    if history and "val_lane_f1" in history[0]:
        lines += [
            "",
            "Native validation scores require the run's partition/scope information; custom splits are not official benchmarks.",
            "",
            "| Epoch | Lane TP | Lane FP | Lane FN | Lane P | Lane R | Lane F1 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in history:
            lines.append(
                f"| {row['epoch']} | {row['val_lane_tp']} | {row['val_lane_fp']} | {row['val_lane_fn']} | "
                f"{row['val_lane_precision']:.6f} | {row['val_lane_recall']:.6f} | {row['val_lane_f1']:.6f} |"
            )
    lines += [
        "",
        "![Recorded curves](curves.png)",
        "",
        f"Manifest SHA-256: `{provenance['manifest_sha256']}`.",
    ]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": str(run_dir / "report.md"), "epochs": len(history)}
