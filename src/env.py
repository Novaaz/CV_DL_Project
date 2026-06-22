"""
Environment detection, path resolution, and reproducibility utilities.

Adapted from CV_DL_project_2026_AI_Univr/src/env.py pattern.
Supports two environments via CLIMBING_ENV env var:
  - local  (default): paths relative to repo root (notebooks, local dev)
  - modal:           volumes mounted at /data and /outputs (Modal GPU)
"""

import os
import random
from pathlib import Path

import numpy as np
import torch


def get_device() -> torch.device:
    """Auto-detect best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_paths() -> dict[str, Path]:
    """
    Resolve all project paths from CLIMBING_ENV environment variable.

    Returns dict with keys: data, processed, configs, checkpoints, results, figures.
    """
    env = os.environ.get("CLIMBING_ENV", "local")

    if env == "local":
        root = Path(__file__).resolve().parent.parent
        return {
            "data": root / "data",
            "processed": root / "data" / "processed",
            "configs": root / "configs",
            "checkpoints": root / "checkpoints",
            "results": root / "results",
            "figures": root / "reports" / "figures",
        }
    elif env == "modal":
        return {
            "data": Path("/data"),
            "processed": Path("/data"),       # volume mounted at /data, contains images/ annotations/ data.yaml
            "configs": Path("/root/project/configs"),
            "checkpoints": Path("/outputs/checkpoints"),
            "results": Path("/outputs/results"),
            "figures": Path("/outputs/figures"),
        }
    else:
        raise ValueError(f"Unknown CLIMBING_ENV: {env!r}. Choose 'local' or 'modal'.")


def get_env_info() -> dict:
    """Return environment info dict for logging alongside run configs."""
    device = get_device()
    return {
        "env": os.environ.get("CLIMBING_ENV", "local"),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "torch_version": torch.__version__,
    }


def seed_everything(seed: int = 42) -> None:
    """Set random seed for reproducibility across torch, numpy, random."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def set_matplotlib_backend() -> None:
    """Set Agg backend only in headless environments (Modal).

    Must be called *before* importing matplotlib.pyplot.
    """
    env = os.environ.get("CLIMBING_ENV", "local")
    if env == "modal":
        import matplotlib
        matplotlib.use("Agg")
