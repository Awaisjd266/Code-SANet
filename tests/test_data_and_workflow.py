import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from sanet.data import (
    prepare_culane,
    prepare_openlane,
    sequence_split,
    validate,
    visible_segments,
)
from sanet.engine import load_checkpoint, train
from sanet.inference import Predictor, decode_3d, infer_file
from sanet.metrics import calibration_bins, precision_recall_f1


def test_fixture_and_leakage_validation(fixture_data):
    root, records, _, _ = fixture_data
    assert validate(records, root)["ok"]
    records.append(records[0].copy())
    assert not validate(records, root)["ok"]


def test_sequence_overlap_rejected(fixture_data):
    root, records, _, _ = fixture_data
    records[0]["sequence"] = records[-1]["sequence"]
    assert not validate(records, root)["ok"]


def test_missing_calibration_rejected(fixture_data):
    root, records, _, _ = fixture_data
    del records[0]["K"]
    assert not validate(records, root)["ok"]


def test_deterministic_split():
    assert sequence_split("drive42") == sequence_split("drive42")
    assert sequence_split("/drive/sequence") == sequence_split("\\drive\\sequence")
    assert {sequence_split(f"drive{i}") for i in range(1000)} == {"train", "val", "test"}


def test_visibility_does_not_bridge():
    lane = dict(uv=[[i, i] for i in range(5)], visibility=[1, 1, 0, 1, 1])
    assert len(visible_segments(lane, "uv")) == 2


def test_culane_adapter(fixture_data):
    root, _, _, _ = fixture_data
    (root / "train.txt").write_text("/synthetic_0.png label.png 1 1 0 0\n")
    (root / "synthetic_0.lines.txt").write_text("20 30 22 40 25 50\n")
    records = prepare_culane(root, {"train": "train.txt"})
    assert len(records) == 1 and not records[0]["task_3d"]
    assert records[0]["lanes"][0]["uv"][0] == [20.0, 30.0]


def test_openlane_basis(tmp_path):
    folder = tmp_path / "labels/training/segment-1"
    folder.mkdir(parents=True)
    raw = dict(
        intrinsic=np.eye(3).tolist(),
        extrinsic=np.eye(4).tolist(),
        file_path="training/segment-1/1.jpg",
        lane_lines=[dict(xyz=[[10, 20], [1, 1], [0, 0]], uv=[[1, 2], [3, 4]], visibility=[1, 1])],
    )
    (folder / "1.json").write_text(json.dumps(raw))
    record = prepare_openlane(tmp_path, "labels")[0]
    t = torch.tensor(record["T_ego_camera"])
    torch.testing.assert_close(
        t[:3, :3] @ torch.tensor([0.0, 0, 10.0]), torch.tensor([10.0, 0, 0.0])
    )
    assert record["lanes"][0]["xyz"][0] == [10.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "values,expected", [((10, 5, 5), 2 / 3), ((0, 0, 0), 0.0), ((1, 0, 0), 1.0)]
)
def test_metric_fixtures(values, expected):
    assert precision_recall_f1(*values)["f1"] == pytest.approx(expected)


def test_calibration_bins_empty():
    bins = calibration_bins(torch.tensor([0.1, 0.9, 1.0]), torch.tensor([0, 1, 1]))
    assert sum(x["count"] for x in bins) == 3


def test_lane_decoder(model_cfg):
    from sanet.geometry import BEVGrid

    grid = BEVGrid(**model_cfg["bev"])
    h, w = grid.height, grid.width
    occ = torch.full((1, 1, h, w), -10.0)
    occ[:, :, 2:10, 3] = 10
    pred = dict(
        occ=occ,
        valid=torch.ones_like(occ, dtype=torch.bool),
        emb=torch.zeros(1, 4, h, w),
        offset=torch.zeros_like(occ),
        height=torch.zeros_like(occ),
        logvar=torch.zeros_like(occ),
    )
    lanes = decode_3d(pred, grid)
    assert len(lanes) == 1
    assert lanes[0]["points"][0] == [2.5, -0.5, 0.0]
    assert len(lanes[0]["points"]) == 8


def test_checkpoint_and_image_video_integration(fixture_data, tmp_path):
    root, _, cfg, _ = fixture_data
    cfg.update(
        project_root=str(tmp_path),
        seed=42,
        device="cpu",
        cpu_threads=2,
        metric_3d=True,
        data=dict(root=str(root), manifest=str(root / "manifest.jsonl")),
        training=dict(epochs=1, batch_size=2, lr=0.001, accumulation=1),
    )
    out = tmp_path / "run"
    result = train(cfg, smoke=True, run_dir=out)
    assert result["optimizer_steps"] == 1
    model, payload = load_checkpoint(out / "best.pt")
    assert payload["epoch"] == 0 and not model.training
    predictor = Predictor(out / "best.pt")
    result, image = predictor.image(Image.open(root / "synthetic_0.png"))
    assert not result["metric_3d_enabled"]
    assert image.size == (160, 64)
    video_path = tmp_path / "recorded.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 64))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((64, 160, 3), dtype=np.uint8))
    writer.release()
    video = infer_file(predictor, video_path, tmp_path / "video")
    assert video["frames"] == 2
    assert (tmp_path / "video/annotated.mp4").stat().st_size > 0
    # Completed-budget resume must load successfully and perform no extra steps.
    resumed = train(cfg, smoke=True, resume=out / "last.pt")
    assert resumed["optimizer_steps"] == 1
    with pytest.raises(ValueError, match="epoch budget"):
        train(cfg, epochs=2, resume=out / "last.pt")


def test_streamlit_launch():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py", default_timeout=30
    ).run()
    assert not app.exception
    assert app.title[0].value == "SA-Net lane perception"
