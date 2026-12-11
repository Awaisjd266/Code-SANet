"""Full CULane recipe: official validation selection, then a single locked test export.

This is deliberately separate from the earlier small custom development pilot.
Fails when data/evaluator are unavailable; never substitutes synthetic accuracy.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sanet.acquisition import atomic_json
from sanet.config import load_config, resolve
from sanet.data import file_hash, prepare_culane, write_manifest
from sanet.engine import device_for, get_data, load_checkpoint, train
from sanet.locking import run_lock
from sanet.official import evaluate_culane, list_images
from sanet.validation import export_loader


def run(cfg, run_dir):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "pipeline_status.json"

    def status(state, **extra):
        atomic_json(
            status_path,
            dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **extra),
        )

    try:
        executable = resolve(cfg, cfg["official"]["executable"])
        if not executable.is_file():
            raise FileNotFoundError("Build and verify the official CULane evaluator first")
        root = resolve(cfg, cfg["data"]["root"])
        status("checking_official_data")
        records = prepare_culane(root, cfg["data"]["lists"])
        counts = {
            split: sum(r["split"] == split for r in records) for split in ["train", "val", "test"]
        }
        if counts != dict(train=88880, val=9675, test=34680):
            raise ValueError(
                f"Full benchmark requires unmodified official partitions; received {counts}"
            )
        for split, key in [("val", "validation_list"), ("test", "test_list")]:
            listed = list_images(resolve(cfg, cfg["official"][key]))
            expected = [record["image"] for record in records if record["split"] == split]
            if listed != expected:
                raise ValueError(f"Official evaluator list differs from prepared {split} partition")
        manifest = resolve(cfg, cfg["data"]["manifest"])
        # Resume requires an identical manifest; preserve rather than silently rewriting it.
        temporary = manifest.with_suffix(".prepared.jsonl")
        write_manifest(records, temporary)
        if manifest.exists() and file_hash(manifest) != file_hash(temporary):
            raise ValueError("Existing official manifest differs; inspect before replacing it")
        if not manifest.exists():
            temporary.replace(manifest)
        else:
            temporary.unlink()
        status("training", counts=counts, requested_epochs=cfg["training"]["epochs"])
        last = run_dir / "last.pt"
        if not (run_dir / "summary.json").is_file():
            train(cfg, run_dir=run_dir, resume=last if last.exists() else None)
        summary = json.loads((run_dir / "summary.json").read_text())
        if summary["completed_epochs"] != cfg["training"]["epochs"]:
            raise ValueError("Full training budget was not completed; test remains unopened")
        best = run_dir / "best.pt"
        model, checkpoint = load_checkpoint(best, device_for(cfg["device"]))
        for key in ["model", "training", "loss", "image_size", "augmentation", "decoder", "seed"]:
            if checkpoint["config"].get(key) != cfg.get(key):
                raise ValueError(f"Completed training configuration differs: {key}")
        if checkpoint["manifest_sha256"] != file_hash(manifest):
            raise ValueError("Selected checkpoint manifest mismatch")
        if checkpoint.get("evaluator_sha256", file_hash(executable)) != file_hash(executable):
            raise ValueError("Selected checkpoint official evaluator changed")

        def verified_loader(split):
            loader, _, report = get_data(cfg, split)
            if (
                checkpoint.get("dataset_content_sha256", report["content_sha256"])
                != report["content_sha256"]
            ):
                raise ValueError("Dataset content changed after training")
            return loader

        selection_path = run_dir / "decoder_selection.json"
        if selection_path.exists():
            selection = json.loads(selection_path.read_text())
            if selection["checkpoint_sha256"] != file_hash(best):
                raise ValueError("Locked decoder checkpoint changed")
        else:
            status("selecting_decoder_on_validation")
            loader = verified_loader("val")
            thresholds = [0.35, 0.5, 0.65]
            paths = {
                t: run_dir / "threshold_selection" / str(t) / "predictions" for t in thresholds
            }
            export_loader(model, loader, cfg, device_for(cfg["device"]), paths)
            measured = {}
            for threshold, path in paths.items():
                measured[str(threshold)] = evaluate_culane(
                    executable,
                    root,
                    path,
                    resolve(cfg, cfg["official"]["validation_list"]),
                    path.parent / "evaluation",
                )
            # Stable tie break: prefer the preregistered .5 threshold.
            threshold = max([0.5, 0.35, 0.65], key=lambda t: measured[str(t)]["f1"])
            selection = dict(
                threshold=threshold,
                criterion="official validation lane F1 at IoU .5",
                checkpoint_sha256=file_hash(best),
                checkpoint_epoch=checkpoint["epoch"] + 1,
                validation=measured,
                test_used_for_selection=False,
            )
            atomic_json(selection_path, selection)
        test_dir = run_dir / "official_test"
        completed_test = test_dir / "results.json"
        if completed_test.exists():
            result = json.loads(completed_test.read_text())
            if result["checkpoint_sha256"] != selection["checkpoint_sha256"]:
                raise ValueError("Existing test result refers to a different checkpoint")
        else:
            status(
                "evaluating_locked_test",
                checkpoint_epoch=selection["checkpoint_epoch"],
                threshold=selection["threshold"],
            )
            loader = verified_loader("test")
            predictions = test_dir / "predictions"
            # Interruption can repeat export for this same locked model, never retune it.
            export_loader(
                model, loader, cfg, device_for(cfg["device"]), {selection["threshold"]: predictions}
            )
            result = dict(
                checkpoint_sha256=selection["checkpoint_sha256"],
                threshold=selection["threshold"],
                selection=selection,
                counts=counts,
                manifest_sha256=file_hash(manifest),
                dataset_content_sha256=checkpoint.get("dataset_content_sha256"),
                requested_epochs=cfg["training"]["epochs"],
                completed_epochs=summary["completed_epochs"],
                official_test={},
                scenarios={},
                source_commit=checkpoint.get("source_commit"),
            )
            for iou in [0.5, 0.75]:
                result["official_test"][str(iou)] = evaluate_culane(
                    executable,
                    root,
                    predictions,
                    resolve(cfg, cfg["official"]["test_list"]),
                    test_dir / f"iou_{iou}",
                    iou=iou,
                )
            for listing in sorted(resolve(cfg, cfg["official"]["scenario_lists"]).glob("*.txt")):
                result["scenarios"][listing.stem] = evaluate_culane(
                    executable, root, predictions, listing, test_dir / "scenarios" / listing.stem
                )
            if len(result["scenarios"]) != 9:
                raise ValueError("Expected nine official CULane test scenarios")
            atomic_json(completed_test, result)
        status(
            "complete",
            result="official_test/results.json",
            completed_epochs=summary["completed_epochs"],
        )
        return result
    except Exception as exc:
        status(
            "blocked_or_failed",
            error_type=type(exc).__name__,
            error=str(exc),
            full_benchmark_complete=False,
        )
        raise


def publish(project, run_dir, result):
    """Publish only small abstract metrics, never datasets, checkpoints or road images."""
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=project, text=True
    ).strip()
    remote = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=project, text=True
    ).strip()
    if (
        branch != "feature/sa-net-plus-plus"
        or remote.removesuffix(".git") != "https://github.com/Awaisjd266/Code-SANet"
    ):
        raise ValueError(
            "Publication destination differs from the authorized feature branch/repository"
        )
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=project, text=True).strip():
        raise ValueError("Commit or preserve existing changes before automatic result publication")
    destination = project / "docs/results/culane-full"
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / "benchmark.json", result)
    history = Path(run_dir) / "history.jsonl"
    (destination / "history.jsonl").write_bytes(history.read_bytes())
    table = [
        "# Completed full CULane benchmark",
        "",
        f"Requested/completed epochs: {result['requested_epochs']}/{result['completed_epochs']}. Scores below use the official test partition.",
        f"Checkpoint SHA256: `{result['checkpoint_sha256']}`. Threshold selected on validation only: {result['threshold']}.",
        "",
        "| Test IoU | TP | FP | FN | Precision | Recall | F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for iou, item in result["official_test"].items():
        table.append(
            f"| {iou} | {item['tp']} | {item['fp']} | {item['fn']} | {item['precision']:.6f} | {item['recall']:.6f} | {item['f1']:.6f} |"
        )
    table += ["", "| Scenario | TP | FP | FN | Lane F1 |", "|---|---:|---:|---:|---:|"]
    for name, item in result["scenarios"].items():
        score = f"{item['f1']:.6f}" if item["tp"] + item["fn"] else "N/A (no annotated lanes)"
        table.append(f"| {name} | {item['tp']} | {item['fp']} | {item['fn']} | {score} |")
    table += [
        "",
        "Scores are fractions in [0,1], aggregated from counts. For scenarios without annotated lanes, false-positive counts are the relevant measurement.",
        "Full machine-readable provenance and metrics: [benchmark.json](benchmark.json). Epoch measurements: [history.jsonl](history.jsonl).",
    ]
    (destination / "README.md").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, "scripts/review_publication.py"], cwd=project, check=True)
    subprocess.run(
        [
            "git",
            "add",
            "--",
            "docs/results/culane-full/benchmark.json",
            "docs/results/culane-full/history.jsonl",
            "docs/results/culane-full/README.md",
        ],
        cwd=project,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Awaisjd266",
            "-c",
            "user.email=152088609+Awaisjd266@users.noreply.github.com",
            "commit",
            "-m",
            "Report completed full CULane training and official evaluation",
        ],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["git", "-c", "credential.interactive=never", "push", "origin", branch],
        cwd=project,
        check=True,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
    )


def main():
    parser = argparse.ArgumentParser()
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", default=str(project / "configs/culane_full.yaml"))
    parser.add_argument("--run-dir", default=str(project.parent / "runs/culane-full-seed42"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--publish-results", action="store_true")
    args = parser.parse_args()
    if args.download:
        subprocess.run(
            [
                sys.executable,
                str(project / "scripts/download_culane_full.py"),
                "--root",
                str(resolve(load_config(args.config), load_config(args.config)["data"]["root"])),
            ],
            cwd=project,
            check=True,
        )
    with run_lock(args.run_dir):
        result = run(load_config(args.config), args.run_dir)
        if args.publish_results:
            publish(project, args.run_dir, result)


if __name__ == "__main__":
    main()
