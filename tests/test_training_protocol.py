"""Regression coverage for thin labels, artifact preservation and real resume."""

import copy

import pytest
import torch

import sanet.engine as engine
from sanet.inference import Predictor
from sanet.losses import compute_loss, image_supervision
from sanet.metrics import pixel_counts
from sanet.models import SANet


def training_config(fixture_data):
    root, _, cfg, _ = fixture_data
    return dict(
        **cfg,
        project_root=str(root),
        seed=42,
        device="cpu",
        cpu_threads=2,
        metric_3d=True,
        data=dict(root=str(root), manifest=str(root / "manifest.jsonl")),
        loss={"image_resolution": "input"},
        training=dict(epochs=2, batch_size=2, lr=0.001, accumulation=1),
    )


def test_thin_labels_survive_input_supervision():
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    pred = {"seg": logits, "image_emb": torch.zeros(1, 4, 2, 2, requires_grad=True)}
    labels = torch.zeros(1, 1, 8, 8)
    labels[:, :, :, 1] = 1  # nearest-neighbour reduction to 2x2 misses this entire lane
    target = dict(
        seg=labels,
        seg_valid=torch.ones_like(labels, dtype=torch.bool),
        image_instance=labels.long(),
    )
    legacy = image_supervision(pred, target, {"image_resolution": "feature"})
    current = image_supervision(pred, target, {"image_resolution": "input"})
    assert legacy[1].sum() == 0
    assert current[1].sum() == 8
    assert current[0].shape == labels.shape
    counts = pixel_counts(torch.ones_like(current[0]) * 10, current[1], current[2])
    assert counts.tolist() == [8, 56, 0]
    loss, _ = compute_loss(pred, target, {"image_resolution": "input"})
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_rejected_new_run_preserves_artifacts(fixture_data, tmp_path):
    cfg = training_config(fixture_data)
    run = tmp_path / "existing"
    run.mkdir()
    (run / "provenance.json").write_text('{"original":true}')
    (run / "resolved_config.yaml").write_text("original: true")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match="already contains"):
        engine.train(cfg, run_dir=run)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


def test_epoch_boundary_resume_matches_uninterrupted(fixture_data, tmp_path, monkeypatch):
    cfg = training_config(fixture_data)
    complete = tmp_path / "complete"
    interrupted = tmp_path / "interrupted"
    engine.train(cfg, run_dir=complete)
    save = engine.save_checkpoint

    def stop_after_epoch(path, payload):
        save(path, payload)
        if path.name == "best.pt" and payload["epoch"] == 0:
            raise RuntimeError("simulated epoch-boundary interruption")

    monkeypatch.setattr(engine, "save_checkpoint", stop_after_epoch)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.train(cfg, run_dir=interrupted)
    monkeypatch.setattr(engine, "save_checkpoint", save)
    before = (interrupted / "resolved_config.yaml").read_bytes()
    changed = copy.deepcopy(cfg)
    changed["loss"]["image_resolution"] = "feature"
    with pytest.raises(ValueError, match="loss changed"):
        engine.train(changed, resume=interrupted / "last.pt")
    assert (interrupted / "resolved_config.yaml").read_bytes() == before
    resumed = engine.train(cfg, resume=interrupted / "last.pt")
    assert resumed["optimizer_steps"] == 4
    _, a = engine.load_checkpoint(complete / "last.pt")
    _, b = engine.load_checkpoint(interrupted / "last.pt")
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)


@pytest.mark.parametrize("epochs", [0, -1])
def test_invalid_epoch_budget_rejected(fixture_data, epochs):
    with pytest.raises(ValueError, match="positive"):
        engine.train(training_config(fixture_data), epochs=epochs)


def test_2d_checkpoint_cannot_enable_untrained_3d(fixture_data, model_cfg, tmp_path):
    from PIL import Image

    root, records, _, _ = fixture_data
    checkpoint = tmp_path / "image_only.pt"
    torch.save(
        dict(
            format_version=1,
            model=SANet(model_cfg).state_dict(),
            config=dict(model=model_cfg, metric_3d=False, image_size=[64, 160]),
        ),
        checkpoint,
    )
    predictor = Predictor(checkpoint)
    calibration = dict(
        K=records[0]["K"], T_ego_camera=records[0]["T_ego_camera"], image_size=[64, 160]
    )
    with pytest.raises(ValueError, match="2D only"):
        predictor.image(Image.open(root / records[0]["image"]), calibration=calibration)


def test_foreground_weight_strengthens_positive_gradients():
    labels = torch.zeros(1, 1, 4, 4)
    labels[:, :, 1, 1] = 1
    target = dict(
        seg=labels,
        seg_valid=torch.ones_like(labels, dtype=torch.bool),
        image_instance=labels.long(),
    )
    gradients = []
    for weight in [1.0, 20.0]:
        logits = torch.full_like(labels, -3.0, requires_grad=True)
        pred = dict(seg=logits, image_emb=torch.zeros(1, 4, 4, 4, requires_grad=True))
        loss, _ = compute_loss(
            pred, target, dict(image_resolution="input", seg_positive_weight=weight)
        )
        loss.backward()
        gradients.append(logits.grad.clone())
    assert gradients[1][0, 0, 1, 1].abs() > 5 * gradients[0][0, 0, 1, 1].abs()
    torch.testing.assert_close(gradients[1][0, 0, 0, 0], gradients[0][0, 0, 0, 0])


def test_pretrained_checkpoint_reload_is_offline(model_cfg, tmp_path, monkeypatch):
    cfg = dict(model_cfg, backbone="resnet34", initialization="imagenet1k_v1")
    model = SANet(cfg)
    path = tmp_path / "pretrained_backbone.pt"
    torch.save(dict(format_version=1, config={"model": cfg}, model=model.state_dict()), path)

    def no_network(*args, **kwargs):
        raise AssertionError("Checkpoint reload must not download pretrained weights")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", no_network)
    restored, _ = engine.load_checkpoint(path)
    torch.testing.assert_close(restored.encoder.stem[0].weight, model.encoder.stem[0].weight)


def test_resume_repairs_interrupted_best_checkpoint(fixture_data, tmp_path, monkeypatch):
    cfg = training_config(fixture_data)
    run = tmp_path / "interrupted_best"
    save = engine.save_checkpoint

    def stop_after_last(path, payload):
        save(path, payload)
        if path.name == "last.pt" and payload.get("epoch_complete") and payload["epoch"] == 0:
            raise RuntimeError("simulated interruption before best checkpoint")

    monkeypatch.setattr(engine, "save_checkpoint", stop_after_last)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.train(cfg, run_dir=run)
    assert not (run / "best.pt").exists()
    monkeypatch.setattr(engine, "save_checkpoint", save)
    engine.train(cfg, resume=run / "last.pt")
    _, best = engine.load_checkpoint(run / "best.pt")
    _, last = engine.load_checkpoint(run / "last.pt")
    assert best["best"] == last["best"]


def test_resume_rejects_changed_image_bytes(fixture_data, tmp_path, monkeypatch):
    from PIL import Image

    cfg = training_config(fixture_data)
    root, records, _, _ = fixture_data
    run = tmp_path / "image_changed"
    save = engine.save_checkpoint

    def stop(path, payload):
        save(path, payload)
        if path.name == "best.pt":
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(engine, "save_checkpoint", stop)
    with pytest.raises(RuntimeError, match="simulated"):
        engine.train(cfg, run_dir=run)
    monkeypatch.setattr(engine, "save_checkpoint", save)
    image_path = root / records[0]["image"]
    with Image.open(image_path) as image:
        changed = image.copy()
    changed.putpixel((0, 0), (255, 0, 0))
    changed.save(image_path)
    with pytest.raises(ValueError, match="image/LiDAR content changed"):
        engine.train(cfg, resume=run / "last.pt")
