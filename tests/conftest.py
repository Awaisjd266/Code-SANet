import pytest
import torch

from sanet.data import LaneDataset, collate, make_synthetic


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(42)
    torch.set_num_threads(2)


@pytest.fixture
def model_cfg():
    return dict(
        backbone="tiny",
        width=8,
        variant="plusplus",
        depth_bins=4,
        depth_min=3.0,
        depth_max=24.0,
        candidate_budget=64,
        min_candidates=8,
        depth_topk=2,
        bev=dict(x_min=0.0, x_max=24.0, y_min=-4.0, y_max=4.0, resolution=1.0),
    )


@pytest.fixture
def fixture_data(tmp_path, model_cfg):
    records = make_synthetic(tmp_path)
    cfg = dict(model=model_cfg, image_size=[64, 160])
    dataset = LaneDataset(records, tmp_path, cfg, "train")
    return tmp_path, records, cfg, collate([dataset[0], dataset[1]])
