"""Full-run infrastructure checks use generated data, never benchmark road images."""

import json

import pytest
import torch
from test_training_protocol import training_config

import sanet.engine as engine
from sanet.data import LaneDataset
from sanet.decoding import decode_tracks
from sanet.locking import run_lock
from sanet.models import SANet
from sanet.official import evaluate_culane
from sanet.sampling import EpochBatchSampler


def test_epoch_sampler_continues_without_duplicates():
    sampler = EpochBatchSampler(17, 4, 42)
    sampler.set_epoch(3)
    full = list(sampler)
    sampler.set_epoch(3, 2)
    assert list(sampler) == full[2:]
    assert len(sampler) == 3
    assert sorted(sum(full, [])) == list(range(17))


def test_stride_four_preserves_more_spatial_detail(model_cfg):
    cfg = dict(model_cfg, backbone="resnet34", fpn_stride=4, initial_lane_probability=0.05)
    model = SANet(cfg).eval()
    with torch.no_grad():
        pred = model(torch.randn(1, 3, 64, 160), metric_3d=False)
    assert pred["seg"].shape == (1, 1, 16, 40)
    assert model.seg.bias.sigmoid().item() == pytest.approx(0.05)


def test_tracks_reject_short_fragments_and_keep_distinct_lanes():
    seg = torch.full((1, 1, 80, 200), -15.0)
    emb = torch.zeros(1, 4, 80, 200)
    for x in [50, 150]:
        seg[0, 0, 30:, x] = 15.0
    seg[0, 0, 70:74, 100] = 15.0  # disconnected false positive
    lanes = decode_tracks(dict(seg=seg, image_emb=emb), (590, 1640), 0.5, {})
    assert len(lanes) == 2
    for lane in lanes:
        points = lane["points"]
        assert len({p[1] for p in points}) == len(points)
        assert points[0][1] < points[-1][1]
        assert points[0][1] >= 30 * 590 / 80


def test_photometric_augmentation_is_epoch_deterministic(fixture_data):
    root, records, cfg, _ = fixture_data
    cfg = dict(cfg, augmentation={"photometric": True})
    dataset = LaneDataset(records, root, cfg, "train")
    first = dataset[0]
    torch.testing.assert_close(first["image"], dataset[0]["image"], rtol=0, atol=0)
    dataset.epoch = 1
    second = dataset[0]
    assert not torch.equal(first["image"], second["image"])
    torch.testing.assert_close(first["target"]["seg"], second["target"]["seg"])


def test_mid_epoch_resume_matches_uninterrupted(fixture_data, tmp_path, monkeypatch):
    cfg = training_config(fixture_data)
    cfg["augmentation"] = {"photometric": True}
    cfg["training"].update(
        batch_size=1, accumulation=2, checkpoint_every_steps=1, deterministic_epoch_sampler=True
    )
    complete, interrupted = tmp_path / "complete", tmp_path / "interrupted"
    engine.train(cfg, run_dir=complete)
    save = engine.save_checkpoint

    def stop(path, payload):
        save(path, payload)
        if not payload.get("epoch_complete", True) and payload["steps"] == 1:
            raise RuntimeError("simulated mid-epoch interruption")

    monkeypatch.setattr(engine, "save_checkpoint", stop)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.train(cfg, run_dir=interrupted)
    monkeypatch.setattr(engine, "save_checkpoint", save)
    engine.train(cfg, resume=interrupted / "last.pt")
    _, a = engine.load_checkpoint(complete / "last.pt")
    _, b = engine.load_checkpoint(interrupted / "last.pt")
    assert a["steps"] == b["steps"] == 4
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    a_history = [json.loads(x) for x in (complete / "history.jsonl").read_text().splitlines()]
    b_history = [json.loads(x) for x in (interrupted / "history.jsonl").read_text().splitlines()]
    assert [r["train_loss"] for r in a_history] == [r["train_loss"] for r in b_history]


def test_native_wrapper_rejects_missing_prediction(tmp_path):
    listing = tmp_path / "list.txt"
    listing.write_text("/example.jpg\n")
    (tmp_path / "example.lines.txt").write_text("0 0 10 10\n")
    with pytest.raises(FileNotFoundError, match="Missing evaluation"):
        evaluate_culane("unused", tmp_path, tmp_path / "pred", listing, tmp_path / "out")


def test_run_lock_prevents_concurrent_writers_and_releases(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="already owns"):
            with run_lock(tmp_path):
                pass
    with run_lock(tmp_path):
        pass
