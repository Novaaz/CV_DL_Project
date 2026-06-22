"""
Unified training entrypoint.

Reads a YAML config, dispatches to the correct trainer (YOLO or Faster R-CNN),
and saves metrics. Called from modal_app.py or directly from notebooks.

Usage:
    from src.train import train
    train("configs/yolov8s.yaml")
"""

from __future__ import annotations

import json
import yaml
from pathlib import Path

from src.env import get_paths, seed_everything, get_env_info
from src.models.yolo_wrapper import train_yolo
from src.models.fasterrcnn import train_frcnn


def load_config(config_path: str | Path) -> dict:
    """Load experiment config from YAML file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def train(config_path: str | Path, override_aug: dict | None = None) -> dict:
    """
    Train a model from a YAML config file.

    Args:
        config_path:  path to YAML config (e.g., 'configs/yolov8s.yaml')
        override_aug: optional dict to override config['augment'] (for ablation)

    Returns:
        dict with validation metrics
    """
    config = load_config(config_path)
    paths = get_paths()

    # Log environment info
    env_info = get_env_info()
    print(f"[ENV] {json.dumps(env_info, indent=2)}")

    # Seed
    seed_everything(config.get("seed", 42))

    # Dispatch
    model_type = config.get("model_type", "yolo")

    if model_type == "yolo":
        return train_yolo(config, paths, override_aug=override_aug)
    elif model_type == "fasterrcnn":
        return train_frcnn(config, paths)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'yolo' or 'fasterrcnn'.")


def train_from_dict(config: dict, paths: dict | None = None) -> dict:
    """
    Train a model from an already-loaded config dict (used by notebooks).

    Args:
        config: experiment config dict
        paths:  path dict from get_paths() (auto-detected if None)

    Returns:
        dict with validation metrics
    """
    if paths is None:
        paths = get_paths()

    seed_everything(config.get("seed", 42))

    model_type = config.get("model_type", "yolo")

    if model_type == "yolo":
        return train_yolo(config, paths)
    elif model_type == "fasterrcnn":
        return train_frcnn(config, paths)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
