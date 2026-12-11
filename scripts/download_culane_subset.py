"""Bounded official CULane retrieval for a local smoke experiment, never a benchmark.

CULane non-commercial license and citation:
https://xingangpan.github.io/projects/CULane.html
No dataset files or modified images may be redistributed in this repository.
"""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import gdown
import requests

from sanet.data import prepare_culane, validate, write_manifest

FOLDER = "https://drive.google.com/drive/folders/1mSLgwVTiaUMAb4AVOWwlCD5JcWdrwpvu"
LIST_ID = "18alVEPAMBA9Hpr3RDAAchqSj5IxZNRKd"
IMAGE_ID = "1AQjQZwOAkeBTSG_1I9fYn8KBcxBBbYyk"
ANNOTATION_ID = "1QbB1TOk9Fy6Sk0CoOsR3V8R56_eG6Xnu"


def safe_extract(archive, root, partial=False, allowed=None):
    root = root.resolve()
    extracted = []
    try:
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if not member.isfile():
                    continue
                if (
                    allowed is not None
                    and Path(member.name).as_posix().removeprefix("./") not in allowed
                ):
                    continue
                destination = (root / member.name).resolve()
                if not destination.is_relative_to(root):
                    raise ValueError("Archive path escapes data root")
                content = stream.extractfile(member)
                data = content.read()
                if len(data) != member.size:
                    break
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                extracted.append(destination.relative_to(root).as_posix())
    except (EOFError, tarfile.ReadError, OSError):
        if not partial:
            raise
    return extracted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="../data/culane-subset")
    parser.add_argument("--max-mib", type=int, default=64)
    parser.add_argument("--samples-per-split", type=int, default=8)
    parser.add_argument(
        "--allow-train-holdout",
        action="store_true",
        help="If official val is unavailable, hold out whole training sequences",
    )
    args = parser.parse_args()
    if not 1 <= args.max_mib <= 128:
        raise ValueError("Smoke retrieval cap must be 1..128 MiB")
    root = Path(args.root)
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    split_archive = downloads / "list.tar.gz"
    if not split_archive.exists():
        gdown.download(id=LIST_ID, output=str(split_archive), quiet=False, use_cookies=False)
    safe_extract(split_archive, root)
    archive = downloads / "driver_161_90frame.prefix.tar.gz.part"
    maximum = args.max_mib * 1024 * 1024
    response = requests.get(
        "https://drive.usercontent.google.com/download",
        params={"id": IMAGE_ID, "export": "download", "confirm": "t"},
        headers={"Range": f"bytes=0-{maximum - 1}"},
        stream=True,
        timeout=60,
    )
    response.raise_for_status()
    if response.status_code != 206 or "application/octet-stream" not in response.headers.get(
        "Content-Type", ""
    ):
        response.close()
        raise RuntimeError("Server did not honor bounded archive range; full download refused")
    written = 0
    with archive.open("wb") as stream:
        for block in response.iter_content(1024 * 1024):
            remaining = maximum - written
            stream.write(block[:remaining])
            written += min(len(block), remaining)
            if written >= maximum:
                break
    response.close()
    extracted = safe_extract(archive, root, partial=True)
    # The official corrected annotations are 39894810 bytes. Complete them locally
    # because an archive prefix need not contain matching labels for each JPEG.
    corrected = downloads / "annotations_new.tar.gz"
    if not corrected.exists():
        annotation_response = requests.get(
            "https://drive.usercontent.google.com/download",
            params={"id": ANNOTATION_ID, "export": "download", "confirm": "t"},
            headers={"Range": "bytes=0-67108863"},
            stream=True,
            timeout=60,
        )
        annotation_response.raise_for_status()
        total = int(annotation_response.headers.get("Content-Range", "0/0").split("/")[-1])
        if annotation_response.status_code != 206 or not 0 < total <= 64 * 1024 * 1024:
            annotation_response.close()
            raise RuntimeError("Corrected annotation archive exceeded 64 MiB budget")
        data = annotation_response.content
        annotation_response.close()
        if len(data) != total:
            raise RuntimeError("Incomplete corrected annotations")
        corrected.write_bytes(data)
    image_labels = {
        p.relative_to(root).with_suffix(".lines.txt").as_posix() for p in root.rglob("*.jpg")
    }
    safe_extract(corrected, root, allowed=image_labels)
    existing = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    selected_lists, selection = {}, {}
    custom_holdout = False
    for split, filename in [("train", "train.txt"), ("val", "val.txt")]:
        source = root / "list" / filename
        available = []
        lines = source.read_text().splitlines()
        for line in lines:
            relative = line.split()[0].lstrip("/")
            if (
                relative in existing
                and Path(relative).with_suffix(".lines.txt").as_posix() in existing
            ):
                available.append(line)
        chosen = available[: args.samples_per_split]
        if not chosen and split == "val" and args.allow_train_holdout:
            # This is a new development split of official TRAIN data, not official val.
            from sanet.data import sequence_split

            train_source = (root / "list/train.txt").read_text().splitlines()
            available_train = []
            for line in train_source:
                relative = line.split()[0].lstrip("/")
                if (
                    relative in existing
                    and Path(relative).with_suffix(".lines.txt").as_posix() in existing
                ):
                    available_train.append(line)
            grouped = {"train": [], "val": []}
            for line in available_train:
                sequence = str(Path(line.split()[0]).parent)
                assigned = sequence_split(sequence)
                if assigned in grouped:
                    grouped[assigned].append(line)
            for new_split, entries in grouped.items():
                subset = entries[: args.samples_per_split]
                if not subset:
                    raise RuntimeError(
                        "Archive prefix lacks enough independent sequences for holdout"
                    )
                new_list = f"list/subset_{new_split}.txt"
                (root / new_list).write_text("\n".join(subset) + "\n")
                selected_lists[new_split] = new_list
                selection[new_split] = dict(
                    official_source_split="train",
                    selected=len(subset),
                    rule="SHA256(seed=42, sequence), 80/10/10 buckets",
                )
            custom_holdout = True
            break
        if not chosen:
            raise RuntimeError(f"No {split} examples in prefix; increase cap within 128 MiB")
        relative_list = f"list/subset_{split}.txt"
        (root / relative_list).write_text("\n".join(chosen) + "\n")
        selected_lists[split] = relative_list
        selection[split] = dict(
            official_list_count=len(lines),
            available_in_prefix=len(available),
            selected=len(chosen),
            omitted_from_smoke=len(lines) - len(chosen),
        )
    records = prepare_culane(root, selected_lists)
    for record in records:
        record["metadata"].update(
            subset=True,
            selection="first available official-split samples in bounded archive prefix",
        )
        if custom_holdout:
            record["split_source"] = "sequence_hash_seed42"
            record["metadata"].update(
                official_source_split="train", selection="sequence holdout from archive prefix"
            )
    report = validate(records, root)
    if not report["ok"]:
        raise ValueError(report["errors"])
    write_manifest(records, root / "manifest.jsonl")
    provenance = dict(
        source_folder=FOLDER,
        image_archive_id=IMAGE_ID,
        range=response.headers.get("Content-Range"),
        downloaded_bytes=written,
        archive_prefix_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        corrected_annotations_bytes=corrected.stat().st_size,
        corrected_annotations_sha256=hashlib.sha256(corrected.read_bytes()).hexdigest(),
        extracted_files=len(extracted),
        selection=selection,
        validation=report,
        custom_sequence_holdout=custom_holdout,
        official_benchmark=False,
        redistribution="prohibited; keep data local",
    )
    (root / "download_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
