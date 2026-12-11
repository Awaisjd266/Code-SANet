"""Import manually downloaded official archives, including the Baidu split archive.

Inputs are preserved unless --remove-verified-archives is explicitly selected.
All extraction is traversal-checked, atomic per file, and verified with gzip CRC.
"""

import argparse
import json
from pathlib import Path

from sanet.acquisition import atomic_json, extract_verified


def main():
    parser = argparse.ArgumentParser()
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", default=str(project.parent / "data/culane"))
    parser.add_argument("--archives")
    parser.add_argument("--remove-verified-archives", action="store_true")
    parser.add_argument("--strict-google-sizes", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    source = Path(args.archives).resolve() if args.archives else root / "downloads"
    inventory = json.loads((project / "configs/culane_archives.json").read_text())
    sizes = {item["name"]: item["bytes"] for item in inventory}
    sizes.update({"list.tar.gz": 1115197, "annotations_new.tar.gz": 39894810})
    split_names = ["driver_23_30frame_part1.tar.gz", "driver_23_30frame_part2.tar.gz"]
    names = ["list.tar.gz"] + [item["name"] for item in inventory]
    if not (source / "driver_23_30frame.tar.gz").exists():
        names = [name for name in names if name != "driver_23_30frame.tar.gz"] + split_names
    names.append("annotations_new.tar.gz")  # corrected labels must be applied last
    completed = []
    training_changed = False
    for name in names:
        archive = source / name
        marker = root / "downloads" / (name + ".extracted.json")
        if marker.exists() and not (name == "annotations_new.tar.gz" and training_changed):
            completed.append(json.loads(marker.read_text()))
            continue
        if not archive.is_file():
            raise FileNotFoundError(f"Official archive not available: {archive}")
        if args.strict_google_sizes and name in sizes and archive.stat().st_size != sizes[name]:
            raise ValueError(
                f"Archive size differs from official Google inventory: {name}. Preserve and inspect this mirror version before use."
            )
        info = extract_verified(archive, root, replace_existing=name == "annotations_new.tar.gz")
        info.update(
            source="manually obtained official Google/Baidu archive",
            archive_bytes=archive.stat().st_size,
        )
        info["google_inventory_size_matches"] = (
            archive.stat().st_size == sizes[name] if name in sizes else None
        )
        atomic_json(marker, info)
        completed.append(info)
        if name.startswith(("driver_23_", "driver_161_", "driver_182_")):
            training_changed = True
        if args.remove_verified_archives and name.startswith("driver_"):
            target = archive.resolve()
            if target.parent != source or target.name != name:
                raise ValueError("Cleanup path escapes the supplied archive directory")
            target.unlink()
    atomic_json(root / "downloads/manual_import.json", dict(complete=True, archives=completed))
    print(json.dumps(dict(complete=True, imported=len(completed))), flush=True)


if __name__ == "__main__":
    main()
