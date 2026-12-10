"""Generate BEV/3D failure-case figures from actual synthetic inference."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from sanet.data import read_manifest
from sanet.inference import Predictor, export_predictions


def main():
    project = Path(__file__).resolve().parents[1]
    workspace = project.parent
    root = workspace / "data/synthetic"
    record = read_manifest(root / "manifest.jsonl")[-1]
    predictor = Predictor(workspace / "runs/synthetic-three-epochs/best.pt")
    calibration = dict(K=record["K"], T_ego_camera=record["T_ego_camera"], image_size=[64, 160])
    (root / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    result, overlay = predictor.image(
        Image.open(root / record["image"]),
        calibration=calibration,
        points=np.load(root / record["lidar"], allow_pickle=False),
    )
    output = project / "docs/figures"
    export_predictions(
        result, project / "docs/results/synthetic-three-epochs", "calibrated-prediction"
    )
    overlay.save(output / "synthetic-calibrated-overlay.png")
    fig = plt.figure(figsize=(10, 4.5))
    bev = fig.add_subplot(121)
    space = fig.add_subplot(122, projection="3d")
    for index, lane in enumerate(record["lanes"]):
        xyz = np.asarray(lane["xyz"])
        bev.plot(
            xyz[:, 1],
            xyz[:, 0],
            "--",
            color="grey",
            label="Generated truth" if index == 0 else None,
        )
        space.plot(*xyz.T, "--", color="grey")
    for index, lane in enumerate(result["lanes_3d"]):
        xyz = np.asarray(lane["points"])
        bev.plot(xyz[:, 1], xyz[:, 0], label="Actual prediction" if index == 0 else None)
        space.plot(*xyz.T)
    bev.set(xlabel="Ego left (m)", ylabel="Ego forward (m)", title="BEV")
    bev.legend()
    space.set(xlabel="Forward (m)", ylabel="Left (m)", zlabel="Up (m)", title="Metric 3D")
    fig.suptitle("Synthetic fixture; three-epoch checkpoint; unvalidated failure example")
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(output / f"synthetic-bev-3d.{extension}", dpi=150)
    plt.close(fig)
    print(
        json.dumps(
            dict(
                lanes_3d=len(result["lanes_3d"]),
                synthetic=True,
                metric_3d_enabled=result["metric_3d_enabled"],
            )
        )
    )


if __name__ == "__main__":
    main()
