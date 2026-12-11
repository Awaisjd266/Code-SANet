"""Strict wrapper around the pinned CULane authors' native evaluator."""

import os
import re
import subprocess
from pathlib import Path

from sanet.acquisition import atomic_json
from sanet.data import file_hash


def list_images(path):
    images = [
        line.split()[0].lstrip("/") for line in Path(path).read_text().splitlines() if line.strip()
    ]
    if not images or len(set(images)) != len(images):
        raise ValueError("Evaluation list is empty or contains duplicates")
    if any(Path(item).is_absolute() or ".." in Path(item).parts for item in images):
        raise ValueError("Unsafe path in evaluation list")
    return images


def evaluate_culane(
    executable, annotation_root, prediction_root, image_list, output, iou=0.5, threads=4
):
    executable = Path(executable).resolve()
    annotation_root, prediction_root = (
        Path(annotation_root).resolve(),
        Path(prediction_root).resolve(),
    )
    image_list, output = Path(image_list).resolve(), Path(output).resolve()
    if not 0 < iou < 1:
        raise ValueError("IoU must be between zero and one")
    images = list_images(image_list)
    for image in images:
        lane_file = Path(image).with_suffix(".lines.txt")
        for root in [annotation_root, prediction_root]:
            if not (root / lane_file).is_file():
                raise FileNotFoundError(
                    f"Missing evaluation annotation/prediction: {root / lane_file}"
                )
    output.mkdir(parents=True, exist_ok=True)
    # Native evaluator expects only image paths, with leading slashes and LF.
    native_list = output / "images.txt"
    native_list.write_text("".join(f"/{item}\n" for item in images), encoding="utf-8", newline="\n")
    raw_path = output / "native.txt"
    command = [
        str(executable),
        "-a",
        annotation_root.as_posix(),
        "-d",
        prediction_root.as_posix(),
        "-i",
        annotation_root.as_posix(),
        "-l",
        native_list.as_posix(),
        "-w",
        "30",
        "-t",
        str(iou),
        "-c",
        "1640",
        "-r",
        "590",
        "-f",
        "1",
        "-o",
        raw_path.as_posix(),
    ]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    (output / "stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (output / "stderr.txt").write_text(completed.stderr, encoding="utf-8")
    completed.check_returncode()
    raw = raw_path.read_text()
    match = re.search(r"tp:\s*(\d+)\s+fp:\s*(\d+)\s+fn:\s*(\d+)", raw)
    if not match:
        raise ValueError("Native evaluator did not return TP/FP/FN counts")
    tp, fp, fn = map(int, match.groups())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    result = dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        images=len(images),
        iou=iou,
        lane_width=30,
        image_size=[590, 1640],
        evaluator="CULane SCNN native",
        executable_sha256=file_hash(executable),
        image_list_sha256=file_hash(image_list),
        zero_denominator_policy="zero",
        official_protocol=True,
    )
    atomic_json(output / "metrics.json", result)
    return result
