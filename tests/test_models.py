import pytest
import torch

from sanet.losses import compute_loss
from sanet.models import AMPM, ERA, ReliabilityFusion, SANet


@pytest.mark.parametrize("shape", [(2, 8, 3, 7), (1, 8, 1, 5), (1, 8, 4, 1)])
def test_era_broadcast(shape):
    x = torch.randn(shape, requires_grad=True)
    y = ERA(8)(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_dynamic_routing_weights_and_kernels():
    module = AMPM(8)
    x = torch.randn(2, 8, 6, 8, requires_grad=True)
    y, weights = module(x)
    torch.testing.assert_close(weights.sum(-1), torch.ones(2))
    assert not torch.allclose(weights[0], weights[1])
    y.square().mean().backward()
    assert module.bases.grad.abs().sum() > 0
    assert module.kernel_route.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "camera,lidar", [(True, True), (True, False), (False, True), (False, False)]
)
def test_modality_masks(camera, lidar):
    fusion = ReliabilityFusion(8)
    x = torch.randn(2, 8, 4, 6)
    cm = torch.full((2, 1, 4, 6), camera)
    lm = torch.full_like(cm, lidar)
    out, valid, weights = fusion(x, x, cm, lm, x[:, :1] * 0, x[:, :1] * 0)
    assert torch.isfinite(out).all() and torch.isfinite(weights).all()
    expected = (
        torch.ones_like(weights[:, 0]) if camera or lidar else torch.zeros_like(weights[:, 0])
    )
    torch.testing.assert_close(weights.sum(1), expected)
    assert bool(valid.any()) == (camera or lidar)
    if not camera and not lidar:
        assert out.abs().sum() == 0


@pytest.mark.parametrize("variant", ["reference", "plusplus"])
@pytest.mark.parametrize("cloud", ["present", "empty", "missing"])
def test_finite_forward_backward(fixture_data, model_cfg, variant, cloud):
    _, _, _, batch = fixture_data
    model_cfg["variant"] = variant
    model_cfg["depth_topk"] = 999  # clamps to available depth bins
    model = SANet(model_cfg)
    clouds = batch["points"]
    if cloud == "empty":
        clouds = [torch.empty(0, 4)] * 2
    elif cloud == "missing":
        clouds = [None] * 2
    pred = model(batch["image"], batch["K"], batch["transform"], clouds, metric_3d=True)
    loss, _ = compute_loss(pred, batch["target"], {}, model.sfm.bins)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_no_calibration_fails(model_cfg):
    model = SANet(model_cfg)
    with pytest.raises(ValueError, match="requires calibrated"):
        model(torch.randn(1, 3, 32, 64), metric_3d=True)


def test_all_invalid_cells(model_cfg):
    model = SANet(model_cfg)
    model.eval()
    t = torch.eye(4)[None]
    t[:, 0, 3] = -1000
    pred = model(torch.randn(1, 3, 32, 64), torch.eye(3)[None], t, [None], metric_3d=True)
    assert not pred["valid"].any()
    assert pred["fusion_weights"].abs().sum() == 0
    assert torch.isfinite(pred["occ"]).all()


def test_missing_labels_zero_loss(fixture_data, model_cfg):
    _, _, _, batch = fixture_data
    model = SANet(model_cfg)
    pred = model(batch["image"], batch["K"], batch["transform"], batch["points"], metric_3d=True)
    for key in ["bev_valid", "seg_valid", "depth_valid"]:
        batch["target"][key].fill_(False)
    loss, _ = compute_loss(pred, batch["target"], {}, model.sfm.bins)
    assert loss.item() == 0
    loss.backward()


def test_empty_lane_target(fixture_data, model_cfg):
    _, _, _, batch = fixture_data
    for key in ["occ", "seg", "instance", "image_instance"]:
        batch["target"][key].zero_()
    model = SANet(model_cfg)
    pred = model(batch["image"])
    loss, _ = compute_loss(pred, batch["target"], {})
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize(
    "regression,uncertainty", [("mse", False), ("smooth_l1", False), ("smooth_l1", True)]
)
def test_regression_modes(fixture_data, model_cfg, regression, uncertainty):
    _, _, _, batch = fixture_data
    model = SANet(model_cfg)
    pred = model(batch["image"], batch["K"], batch["transform"], batch["points"], metric_3d=True)
    loss, _ = compute_loss(
        pred,
        batch["target"],
        {"regression": regression, "uncertainty": uncertainty},
        model.sfm.bins,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.head.weight.grad).all()


def test_one_batch_overfit(fixture_data, model_cfg):
    _, _, _, batch = fixture_data
    model = SANet(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    recorded = []
    for _ in range(20):
        optimizer.zero_grad()
        pred = model(batch["image"])
        loss, _ = compute_loss(pred, batch["target"], {})
        recorded.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    assert recorded[-1] < recorded[0] * 0.8


def test_mixed_precision_3d_scatter(fixture_data, model_cfg):
    _, _, _, batch = fixture_data
    model = SANet(model_cfg)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred = model(
            batch["image"], batch["K"], batch["transform"], batch["points"], metric_3d=True
        )
        loss, _ = compute_loss(pred, batch["target"], {}, model.sfm.bins)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_resnet34_fpn_cpu(model_cfg):
    model_cfg["backbone"] = "resnet34"
    model = SANet(model_cfg).eval()
    with torch.inference_mode():
        pred = model(torch.randn(1, 3, 64, 160))
    assert pred["seg"].shape == (1, 1, 8, 20)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Supported CUDA runtime unavailable")
def test_optional_gpu_parity(model_cfg):
    cpu = SANet(model_cfg).eval()
    gpu = SANet(model_cfg).cuda().eval()
    gpu.load_state_dict(cpu.state_dict())
    image = torch.randn(1, 3, 32, 64)
    with torch.inference_mode():
        torch.testing.assert_close(
            cpu(image)["seg"], gpu(image.cuda())["seg"].cpu(), atol=1e-4, rtol=1e-3
        )
