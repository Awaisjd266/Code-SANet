"""Build a bounded, sequence-disjoint development manifest without network access."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from sanet.data import prepare_culane, sequence_split, validate, write_manifest


def choose_sequences(paths, count):
    """Prefer sequence diversity before selecting more frames from a sequence."""
    grouped = defaultdict(list)
    for path in sorted(paths):
        grouped[Path(path).parent.as_posix()].append(path)
    sequences = sorted(grouped, key=lambda key: hashlib.sha256(key.encode()).hexdigest())
    chosen = []
    for index in range(max((len(v) for v in grouped.values()), default=0)):
        for sequence in sequences:
            if index < len(grouped[sequence]):
                chosen.append(grouped[sequence][index])
                if len(chosen) == count:
                    return chosen
    raise ValueError(f"Need {count} examples; only {len(chosen)} available")


def prepare_pilot(root, output, counts=None):
    root, output = Path(root), Path(output)
    counts = counts or {"train": 64, "val": 16, "test": 16}
    if any(n < 1 for n in counts.values()):
        raise ValueError("Each requested development split must be positive")
    original = {
        line.split()[0].lstrip("/") for line in (root / "list/train.txt").read_text().splitlines()
    }
    groups = defaultdict(list)
    # Only inspect already downloaded JPEGs; no archive re-extraction or download.
    for image in (root / "driver_161_90frame").rglob("*.jpg"):
        relative = image.relative_to(root).as_posix()
        if relative in original and image.with_suffix(".lines.txt").is_file():
            groups[sequence_split(image.parent.relative_to(root).as_posix())].append(relative)
    lists = {}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    if manifest.exists():
        raise ValueError("Pilot manifest exists; preserve it or select a new output directory")
    for split, count in counts.items():
        selected = choose_sequences(groups[split], count)
        path = output / f"{split}.txt"
        path.write_text("\n".join(selected) + "\n", encoding="utf-8")
        lists[split] = str(path.resolve())
    records = prepare_culane(root, lists)
    for record in records:
        record["split_source"] = "sequence_hash_seed42"
        record["metadata"].update(
            subset=True, official_source_split="train", experiment="culane-development-pilot-v1"
        )
    report = validate(records, root)
    if not report["ok"]:
        raise ValueError(report["errors"])
    write_manifest(records, manifest)
    report.update(
        available_paired_images=sum(map(len, groups.values())),
        available_hash_splits={s: len(p) for s, p in groups.items()},
        selected_sequences={
            s: len({r["sequence"] for r in records if r["split"] == s}) for s in counts
        },
        split_rule="SHA256(seed=42, normalized sequence); 80/10/10 buckets",
        selection="hash order of sequences; round-robin frames",
        official_benchmark=False,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )
    (output / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../data/culane-subset")
    parser.add_argument("--output", default="../data/culane-pilot")
    arguments = parser.parse_args()
    print(json.dumps(prepare_pilot(arguments.root, arguments.output), indent=2))
