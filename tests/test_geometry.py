import pytest
import torch

from sanet.geometry import (
    BEVGrid,
    check_calibration,
    lidar_depth,
    lift,
    project,
    resize_intrinsics,
    scatter_mean,
)


def test_projection_round_trip():
    k = torch.tensor([[300.0, 0, 100], [0, 300.0, 80], [0, 0, 1.0]])
    t = torch.eye(4)
    t[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    uv = torch.tensor([[50.0, 30.0], [120.0, 90.0]])
    depth = torch.tensor([10.0, 25.0])
    xyz = lift(uv, depth, k, t)
    recovered, z = project(xyz, k, t)
    torch.testing.assert_close(recovered, uv)
    torch.testing.assert_close(z, depth)


def test_known_bev_cells_and_bounds():
    grid = BEVGrid()
    xyz = torch.tensor([[0.25, -11.75, 0], [79.75, 11.75, 0], [80.0, 0, 0], [-1.0, 0, 0]])
    row, col, good = grid.cells(xyz)
    assert row.tolist()[:2] == [0, 159]
    assert col.tolist()[:2] == [0, 47]
    assert good.tolist() == [True, True, False, False]


def test_resize_pixel_centres():
    k = torch.tensor([[100.0, 0, 79.5], [0, 100, 31.5], [0, 0, 1.0]])
    resized = resize_intrinsics(k, (64, 160), (32, 80))
    assert resized[0, 2].item() == 39.5
    assert resized[1, 2].item() == 15.5


def test_nearest_depth_occlusion():
    points = torch.tensor([[0.0, 0, 10.0, 1.0], [0.0, 0, 5.0, 1.0]])
    k = torch.eye(3)
    image = lidar_depth(points, k, torch.eye(4), (4, 4))
    assert image[0, 0] == 5
    assert (image > 0).sum() == 1


def test_scatter_gradient_and_empty():
    features = torch.tensor([[2.0, 3.0], [4.0, 5.0]], requires_grad=True)
    weights = torch.tensor([0.2, 0.8], requires_grad=True)
    out, mass = scatter_mean(features, torch.tensor([0, 0]), weights, 2)
    torch.testing.assert_close(out[0], torch.tensor([3.6, 4.6]))
    assert mass[1] == 0
    out.sum().backward()
    assert torch.isfinite(features.grad).all() and weights.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["singular", "nan", "rotation", "homogeneous"])
def test_invalid_calibration(kind):
    k, t = torch.eye(3), torch.eye(4)
    if kind == "singular":
        k[0, 0] = 0
    elif kind == "nan":
        k[0, 0] = float("nan")
    elif kind == "rotation":
        t[0, 0] = 2
    else:
        t[3, 3] = 0
    with pytest.raises(ValueError):
        check_calibration(k, t)


def test_grid_memory_guard():
    with pytest.raises(ValueError):
        BEVGrid(resolution=0.01)
