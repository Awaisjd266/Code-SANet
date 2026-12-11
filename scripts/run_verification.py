"""Execute local checks/demos and record timestamps, exit codes and exact argv."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-only", action="store_true")
    options = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    workspace = project.parent
    logs = workspace / "runs/verification"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        MPLCONFIGDIR=str(workspace / "cache/matplotlib"),
        TORCH_HOME=str(workspace / "cache/torch"),
        PIP_CACHE_DIR=str(workspace / "cache/pip"),
        PYTHONPATH=str(project / "src"),
        PYTHONUNBUFFERED="1",
    )
    commands = [
        ["-m", "sanet.cli", "doctor"],
        ["-m", "ruff", "check", "."],
        ["-m", "pytest", "-q"],
        ["-m", "sanet.cli", "prepare", "--config", "configs/synthetic.yaml"],
        [
            "-m",
            "sanet.cli",
            "train",
            "--config",
            "configs/synthetic.yaml",
            "--epochs",
            "1",
            "--smoke",
            "--run-dir",
            "../runs/synthetic-smoke",
        ],
        [
            "-m",
            "sanet.cli",
            "train",
            "--config",
            "configs/synthetic.yaml",
            "--run-dir",
            "../runs/synthetic-three-epochs",
        ],
        [
            "-m",
            "sanet.cli",
            "evaluate",
            "--config",
            "configs/synthetic.yaml",
            "--checkpoint",
            "../runs/synthetic-three-epochs/best.pt",
            "--split",
            "test",
        ],
        [
            "-m",
            "sanet.cli",
            "benchmark",
            "--config",
            "configs/synthetic.yaml",
            "--checkpoint",
            "../runs/synthetic-three-epochs/best.pt",
            "--iterations",
            "30",
        ],
        [
            "-m",
            "sanet.cli",
            "infer",
            "--checkpoint",
            "../runs/synthetic-smoke/best.pt",
            "--input",
            "../data/synthetic/synthetic_6.png",
            "--output",
            "../runs/synthetic-smoke/demo",
        ],
        ["-m", "sanet.cli", "report", "--run-dir", "../runs/synthetic-three-epochs"],
    ]
    if options.real_only:
        commands = []
    if (workspace / "data/culane-subset/manifest.jsonl").exists():
        commands += [
            ["-m", "sanet.cli", "prepare", "--config", "configs/culane_smoke.yaml"],
            [
                "-m",
                "sanet.cli",
                "train",
                "--config",
                "configs/culane_smoke.yaml",
                "--epochs",
                "1",
                "--smoke",
                "--run-dir",
                "../runs/culane-real-smoke",
            ],
            [
                "-m",
                "sanet.cli",
                "evaluate",
                "--config",
                "configs/culane_smoke.yaml",
                "--checkpoint",
                "../runs/culane-real-smoke/best.pt",
                "--split",
                "val",
            ],
            [
                "-m",
                "sanet.cli",
                "benchmark",
                "--config",
                "configs/culane_smoke.yaml",
                "--checkpoint",
                "../runs/culane-real-smoke/best.pt",
                "--iterations",
                "30",
            ],
            ["-m", "sanet.cli", "report", "--run-dir", "../runs/culane-real-smoke"],
        ]
    records = []
    for index, args in enumerate(commands):
        started = datetime.now(timezone.utc).isoformat()
        print(f"[{index + 1}/{len(commands)}] {' '.join(args)}", flush=True)
        completed = subprocess.run(
            [sys.executable, *args],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        prefix = "real-" if options.real_only else ""
        log = logs / f"{prefix}{index:02d}.log"
        log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        row = dict(
            started_utc=started,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            executable=sys.executable,
            argv=args,
            returncode=completed.returncode,
            output=str(log.relative_to(workspace)),
        )
        records.append(row)
        with (workspace / "COMMAND_LOG.md").open("a", encoding="utf-8") as stream:
            stream.write(f"\n### {started}\n\n```json\n{json.dumps(row, indent=2)}\n```\n")
        print(completed.stdout[-2500:] + completed.stderr[-1000:], flush=True)
        (logs / f"{prefix}commands.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        if completed.returncode:
            raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
