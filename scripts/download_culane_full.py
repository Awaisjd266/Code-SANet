"""Retrieve official CULane partitions, retaining resumable progress and provenance."""

import argparse
import json
from pathlib import Path

from sanet.acquisition import atomic_json, download_drive, extract_verified

TRAIN = ["driver_161_90frame.tar.gz", "driver_182_30frame.tar.gz", "driver_23_30frame.tar.gz"]
TEST = ["driver_37_30frame.tar.gz", "driver_100_30frame.tar.gz", "driver_193_90frame.tar.gz"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "test", "all"], default="all")
    parser.add_argument("--root", default="../data/culane")
    parser.add_argument(
        "--inventory",
        default=str(Path(__file__).resolve().parents[1] / "configs/culane_archives.json"),
    )
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    inventory = {item["name"]: item for item in json.loads(Path(args.inventory).read_text())}
    names = TRAIN if args.stage == "train" else TEST if args.stage == "test" else TRAIN + TEST
    small = [("list.tar.gz", "18alVEPAMBA9Hpr3RDAAchqSj5IxZNRKd", 1115197)]
    if args.stage in ["train", "all"]:
        small.append(("annotations_new.tar.gz", "1QbB1TOk9Fy6Sk0CoOsR3V8R56_eG6Xnu", 39894810))
    all_results = []
    # Split lists first; corrected annotations last so archives cannot overwrite corrections.
    work = [small[0]]
    for name in names:
        item = inventory[name]
        work.append((name, item["id"], item["bytes"]))
    work.extend(small[1:])
    for name, file_id, size in work:
        marker = downloads / (name + ".extracted.json")
        if marker.exists():
            all_results.append(json.loads(marker.read_text()))
            print(f"Preserving completed extraction {name}", flush=True)
            continue
        archive = download_drive(file_id, downloads / name, size)
        info = extract_verified(
            archive,
            root,
            downloads / (name + ".progress.json"),
            replace_existing=name == "annotations_new.tar.gz",
        )
        info.update(
            google_drive_id=file_id,
            archive_bytes=size,
            official_source="https://xingangpan.github.io/projects/CULane.html",
        )
        atomic_json(marker, info)
        all_results.append(info)
        # Only remove this verified, script-owned temporary archive inside downloads.
        if not args.keep_archives and name in TRAIN + TEST:
            target = archive.resolve()
            if not target.is_relative_to(downloads.resolve()) or target.name != name:
                raise ValueError("Archive cleanup target is outside the downloads directory")
            target.unlink()
        atomic_json(
            downloads / f"stage_{args.stage}.json",
            dict(
                stage=args.stage,
                completed=len(all_results),
                planned=len(work),
                archives=all_results,
            ),
        )
    print(json.dumps(dict(stage=args.stage, complete=True, archives=all_results), indent=2))


if __name__ == "__main__":
    main()
