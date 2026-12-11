"""Configuration loading with explicit, portable path resolution."""

from pathlib import Path

import yaml


def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a mapping")
    cfg["project_root"] = str(path.parent.parent)
    cfg["config_path"] = str(path)
    cfg.setdefault("seed", 42)
    cfg.setdefault("device", "cpu")
    return cfg


def resolve(cfg, path):
    path = Path(path)
    return path if path.is_absolute() else Path(cfg["project_root"]) / path
