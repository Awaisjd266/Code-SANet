"""Higher-resolution development check on the existing 64/16 custom split.

Uses the official evaluator implementation, but never reports this small custom
split as an official benchmark. Does not evaluate the custom or official test set.
"""

import json
from pathlib import Path

from sanet.acquisition import atomic_json
from sanet.config import load_config
from sanet.data import file_hash, read_manifest
from sanet.engine import train
from sanet.locking import run_lock


def run_check():
    project = Path(__file__).resolve().parents[1]
    root = project.parent
    run = root / "runs/culane-resolution-check"
    run.mkdir(parents=True, exist_ok=True)
    cfg = load_config(project / "configs/culane_full.yaml")
    cfg["data"].update(root="../data/culane-subset", manifest="../data/culane-pilot/manifest.jsonl")
    cfg["training"].update(
        epochs=10,
        accumulation=1,
        warmup_steps=8,
        patience=10,
        checkpoint_every_steps=8,
        progress_every_steps=4,
    )
    records = read_manifest(root / "data/culane-pilot/manifest.jsonl")
    listing = run / "validation_images.txt"
    listing.write_text(
        "".join(f"/{r['image']}\n" for r in records if r["split"] == "val"),
        encoding="utf-8",
        newline="\n",
    )
    cfg["official"]["validation_list"] = str(listing)
    checkpoint = run / "last.pt"
    if not (run / "summary.json").is_file():
        result = train(cfg, run_dir=run, resume=checkpoint if checkpoint.exists() else None)
    else:
        result = json.loads((run / "summary.json").read_text())
    result.update(
        official_benchmark=False,
        split_source="custom development split from official training partition",
        training_images=64,
        validation_images=16,
        test_evaluated=False,
        manifest_sha256=file_hash(root / "data/culane-pilot/manifest.jsonl"),
    )
    atomic_json(run / "development_result.json", result)
    print(json.dumps(result), flush=True)


def main():
    run = Path(__file__).resolve().parents[2] / "runs/culane-resolution-check"
    with run_lock(run):
        run_check()


if __name__ == "__main__":
    main()
