"""Bounded five-epoch real-image development runs; never an official benchmark.

No network access. Fixed split/config/threshold; evaluate the held-out test once,
after selecting a full-model checkpoint using validation only.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sanet.config import load_config
from sanet.data import file_hash
from sanet.engine import device_for, evaluate_loader, get_data, load_checkpoint, train
from sanet.report import report

MATRIX = {
    "full-seed42": (42, True, True),
    "full-seed43": (43, True, True),
    "full-seed44": (44, True, True),
    "baseline-seed42": (42, False, False),
    "ampm-seed42": (42, True, False),
}


def experiment_config(project, name, recipe="basic"):
    filename = "culane_balanced.yaml" if recipe == "balanced" else "culane_pilot.yaml"
    cfg = load_config(project / "configs" / filename)
    seed, ampm, era = MATRIX[name]
    cfg["seed"] = seed
    cfg["model"].update(use_ampm=ampm, use_era=era)
    return cfg


def pilot_root(project, recipe):
    return (
        project.parent
        / "runs"
        / ("culane-pilot-balanced" if recipe == "balanced" else "culane-pilot")
    )


def run_one(project, name, recipe):
    cfg = experiment_config(project, name, recipe)
    run = pilot_root(project, recipe) / name
    if (run / "summary.json").exists():
        _, payload = load_checkpoint(run / "last.pt")
        if payload["config"]["model"] != cfg["model"] or payload["config"]["seed"] != cfg["seed"]:
            raise ValueError(
                "Existing pilot configuration differs; preserve it and choose a new experiment"
            )
        if payload["manifest_sha256"] != file_hash(
            project.parent / "data/culane-pilot/manifest.jsonl"
        ):
            raise ValueError("Existing pilot used a different manifest")
        for key in ["training", "loss", "image_size", "segmentation_width", "metric_3d"]:
            if payload["config"].get(key) != cfg.get(key):
                raise ValueError(f"Existing pilot {key} differs; never reinterpret completed runs")
        print(f"Preserving existing run {name}", flush=True)
    else:
        checkpoint = run / "last.pt"
        train(cfg, run_dir=run, resume=checkpoint if checkpoint.exists() else None)
    model, payload = load_checkpoint(run / "best.pt")
    loader, digest, _ = get_data(cfg, "val")
    evaluation = evaluate_loader(model, loader, cfg, device_for(cfg["device"]))
    evaluation.update(
        split="val",
        manifest_sha256=digest,
        seed=cfg["seed"],
        checkpoint_epoch=payload["epoch"] + 1,
        synthetic=False,
        official_benchmark=False,
    )
    (run / "evaluation_val.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    report(run)
    print(json.dumps(dict(run=name, validation=evaluation)), flush=True)


def select_and_test(project, recipe):
    root = pilot_root(project, recipe)
    # Deliberately exclude ablations from seed selection; test only after all runs finish.
    candidates = []
    for name in MATRIX:
        if not (root / name / "evaluation_val.json").is_file():
            raise ValueError("All planned pilot runs must finish before the test is opened")
        if name.startswith("full-"):
            score = json.loads((root / name / "evaluation_val.json").read_text())[
                "pixel_diagnostic"
            ]["f1"]
            candidates.append((score, name))
    _, name = max(candidates, key=lambda pair: (pair[0], pair[1]))
    selected_path = root / "selected.json"
    if selected_path.exists():
        existing = json.loads(selected_path.read_text())
        if existing["run"] != name:
            raise ValueError(
                "Selection changed after opening test; start a new documented experiment"
            )
        print("Preserving the existing one-time held-out test", flush=True)
        return
    checkpoint = root / name / "best.pt"
    cfg = experiment_config(project, name, recipe)
    model, payload = load_checkpoint(checkpoint)
    loader, digest, _ = get_data(cfg, "test")
    result = evaluate_loader(model, loader, cfg, device_for(cfg["device"]))
    result.update(
        split="test",
        manifest_sha256=digest,
        seed=cfg["seed"],
        checkpoint_epoch=payload["epoch"] + 1,
        synthetic=False,
        official_benchmark=False,
    )
    (root / name / "evaluation_test.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    selection = dict(
        run=name,
        checkpoint=f"{name}/best.pt",
        checkpoint_sha256=file_hash(checkpoint),
        rule="Maximum validation input-resolution pixel F1 among the three full-model seeds",
        held_out_test_evaluations=1,
        evaluation=result,
        official_benchmark=False,
    )
    selected_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(MATRIX))
    parser.add_argument("--recipe", choices=["basic", "balanced"], default="basic")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=20)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    if args.only:
        run_one(project, args.only, args.recipe)
        return
    if not 0 < args.max_minutes <= 20:
        raise ValueError(
            "The pilot orchestration budget must be greater than zero and at most 20 minutes"
        )
    root = pilot_root(project, args.recipe)
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.max_minutes * 60
    env = os.environ.copy()
    env.update(
        PYTHONUNBUFFERED="1",
        MPLCONFIGDIR=str(project.parent / "cache/matplotlib"),
        TORCH_HOME=str(project.parent / "cache/torch"),
    )
    records = []
    for name in MATRIX:
        command = [sys.executable, "scripts/run_pilot.py", "--recipe", args.recipe, "--only", name]
        began = datetime.now(timezone.utc).isoformat()
        log_path = root / f"{name}.log"
        epochs = experiment_config(project, name, args.recipe)["training"]["epochs"]
        print(
            f"Starting {args.recipe}/{name}; {epochs} epochs, fixed development split", flush=True
        )
        with log_path.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT, text=True
            )
            try:
                code = process.wait(timeout=max(1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = 124
        row = dict(
            experiment=name,
            argv=command[1:],
            started_utc=began,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            returncode=code,
            log=log_path.name,
        )
        records.append(row)
        (root / "commands.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        with (project.parent / "COMMAND_LOG.md").open("a", encoding="utf-8") as stream:
            stream.write(f"\n```json\n{json.dumps(row, indent=2)}\n```\n")
        print(log_path.read_text(encoding="utf-8")[-3500:], flush=True)
        if code:
            raise SystemExit(code)
    if not args.skip_test:
        select_and_test(project, args.recipe)


if __name__ == "__main__":
    main()
