"""Batched inference exports for the authors' official lane-instance evaluator."""

from pathlib import Path

import torch
from PIL import Image

from sanet.config import resolve
from sanet.decoding import decode_tracks
from sanet.official import evaluate_culane


@torch.no_grad()
def export_loader(model, loader, cfg, device, outputs):
    from sanet.engine import forward, move

    model.eval()
    root = resolve(cfg, cfg["data"]["root"])
    for original in loader:
        pred = forward(model, move(original, device), cfg)
        for index, record in enumerate(original["record"]):
            with Image.open(root / record["image"]) as image:
                hw = (image.height, image.width)
            single = {key: pred[key][index : index + 1] for key in ["seg", "image_emb"]}
            for threshold, directory in outputs.items():
                lanes = decode_tracks(single, hw, threshold, cfg.get("decoder", {}))
                path = Path(directory) / Path(record["image"]).with_suffix(".lines.txt")
                path.parent.mkdir(parents=True, exist_ok=True)
                text = "".join(
                    " ".join(f"{x:.3f} {y:.3f}" for x, y in lane["points"]) + "\n" for lane in lanes
                )
                path.write_text(text, encoding="utf-8", newline="\n")


def official_validation(model, loader, cfg, device, output):
    output = Path(output)
    settings = cfg["official"]
    predictions = output / "predictions"
    export_loader(
        model, loader, cfg, device, {cfg.get("decoder", {}).get("threshold", 0.5): predictions}
    )
    return evaluate_culane(
        resolve(cfg, settings["executable"]),
        resolve(cfg, cfg["data"]["root"]),
        predictions,
        resolve(cfg, settings["validation_list"]),
        output / "evaluation",
        threads=settings.get("threads", 4),
    )
