"""
Modal.com cloud training entrypoint for climbing hold detection.

Usage:
    modal run modal_app.py::setup_data
    modal run modal_app.py::train_experiment --experiment-name exp1_yolov8s [--debug] [--epochs N]
    modal run modal_app.py::download_results --experiment-name exp1_yolov8s
    modal run modal_app.py::list_outputs
"""

from __future__ import annotations

import json
import yaml
from pathlib import Path

import modal

app = modal.App("climbing-hold-detection")

data_volume = modal.Volume.from_name("climbing-data", create_if_missing=True)
outputs_volume = modal.Volume.from_name("climbing-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir(".", "/root/project", copy=True, ignore=[".git"])
    .env({"PYTHONPATH": "/root/project"})
)

_GPU_FUNCTION_KWARGS = dict(
    image=image,
    gpu="T4",
    timeout=3600 * 6,
    volumes={"/data": data_volume, "/outputs": outputs_volume},
    secrets=[modal.Secret.from_dict({"CLIMBING_ENV": "modal"})],
)

_FRCNN_GPU_KWARGS = dict(
    image=image,
    gpu="A10G",
    timeout=3600 * 6,
    volumes={"/data": data_volume, "/outputs": outputs_volume},
    secrets=[modal.Secret.from_dict({"CLIMBING_ENV": "modal"})],
)

CONFIG_FILES = {
    "exp1_yolov5s": "yolov5s.yaml",
    "exp1_yolov8s": "yolov8s.yaml",
    "exp1_frcnn": "fasterrcnn.yaml",
    "exp2_yolov8n": "yolov8n.yaml",
    "exp2_yolov8m": "yolov8m.yaml",
    "exp3_yolov8s_aug_none": "exp3_yolov8s_aug_none.yaml",
    "exp3_yolov8s_aug_aggressive": "exp3_yolov8s_aug_aggressive.yaml",
    "yolo_debug": "yolov8s.yaml",
    "frcnn_debug": "fasterrcnn.yaml",
}


def _load_config(experiment_name: str, paths: dict) -> dict:
    """Load config YAML for the given experiment name."""
    key = experiment_name.replace("_debug", "")
    fname = CONFIG_FILES.get(key)
    if fname is None:
        raise ValueError(
            f"Unknown experiment: {experiment_name}. "
            f"Choose from {list(CONFIG_FILES)}"
        )

    config_path = Path("/root/project/configs") / fname
    with open(config_path) as f:
        config = yaml.safe_load(f)

    config["experiment"] = experiment_name

    return config


def _run_training(experiment_name: str, debug: bool = False, epochs: int | None = None,
                  retrain: bool = False):
    """
    Shared training logic used by train_experiment and train_frcnn.

    Args:
        experiment_name: key in CONFIG_FILES
        debug:           if True, use 2 epochs for pipeline validation
        epochs:          override number of epochs
        retrain:         if True, delete existing checkpoints & disable resume
    """
    import shutil
    from src.env import get_paths
    from src.train import train_from_dict

    paths = get_paths()
    config = _load_config(experiment_name, paths)

    if retrain:
        ckpt_dir = paths["results"] / experiment_name / "checkpoints"
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
            print(f"[RETRAIN] Deleted {ckpt_dir}")
        ultralytics_dir = paths["results"] / experiment_name
        if (ultralytics_dir / "weights").exists():
            shutil.rmtree(ultralytics_dir / "weights")
            print(f"[RETRAIN] Deleted {ultralytics_dir / 'weights'}")
        config["resume"] = False

    if debug:
        config["epochs"] = epochs or 2
        config["experiment"] = f"{experiment_name}_debug"
        print(f"[DEBUG MODE] epochs={config['epochs']}")
    elif epochs:
        config["epochs"] = epochs

    if config.get("epochs", 0) == 0:
        print(f"\n{'='*60}")
        print(f"Config has epochs=0 — skipping training, running evaluation")
        print(f"{'='*60}\n")
        return _run_eval(config, paths)

    print(f"\n{'='*60}")
    print(f"Training: {config['experiment']}")
    print(f"Model: {config.get('model_type', 'yolo')}")
    print(f"Epochs: {config['epochs']}")
    print(f"{'='*60}\n")

    val_metrics = train_from_dict(config, paths)

    outputs_volume.commit()

    print(f"\n{'='*60}")
    print(f"Training complete — {config['experiment']}")
    print(f"mAP@0.5: {val_metrics.get('mAP@0.5', 0):.4f}")
    print(f"mAP@0.5:0.95: {val_metrics.get('mAP@0.5:0.95', 0):.4f}")
    print(f"{'='*60}")
    outputs_volume.commit()

    from src.evaluate import aggregate_results_csv
    aggregate_results_csv(
        results_dir=paths["results"],
        output_path=paths["results"] / "results.csv",
    )

    outputs_volume.commit()
    return val_metrics


@app.function(**_GPU_FUNCTION_KWARGS)
def train_experiment(experiment_name: str, debug: bool = False, epochs: int | None = None,
                     retrain: bool = False):
    """
    Train a YOLO experiment on Modal GPU (T4).

    Args:
        experiment_name: key in CONFIG_FILES (e.g., 'exp1_yolov8s')
        debug:           if True, use fewer epochs for pipeline validation
        epochs:          override number of epochs
        retrain:         if True, delete checkpoints & train from scratch
    """
    return _run_training(experiment_name, debug, epochs, retrain=retrain)


@app.function(**_FRCNN_GPU_KWARGS)
def train_frcnn_experiment(experiment_name: str = "exp1_frcnn", debug: bool = False, epochs: int | None = None,
                           retrain: bool = False):
    """
    Train Faster R-CNN on Modal GPU (A10G).

    Args:
        experiment_name: experiment name (default: 'exp1_frcnn')
        debug:           if True, use fewer epochs for pipeline validation
        epochs:          override number of epochs
        retrain:         if True, delete checkpoints & train from scratch
    """
    return _run_training(experiment_name, debug, epochs, retrain=retrain)


EXPERIMENT_PLANS = {
    "all_yolo": [
        "exp1_yolov5s",
        "exp1_yolov8s",
        "exp2_yolov8n",
        "exp2_yolov8m",
        "exp3_yolov8s_aug_none",
        "exp3_yolov8s_aug_aggressive",
    ],
    "all_frcnn": [
        "exp1_frcnn",
    ],
    "all": [
        "exp1_yolov5s",
        "exp1_yolov8s",
        "exp2_yolov8n",
        "exp2_yolov8m",
        "exp3_yolov8s_aug_none",
        "exp3_yolov8s_aug_aggressive",
    ],
}


@app.local_entrypoint()
def train_all(plan: str = "all_yolo", debug: bool = False, epochs: int | None = None,
              retrain: bool = False):
    """
    Run all experiments in a plan sequentially on T4 GPUs.

    Usage:
        modal run modal_app.py::train_all
        modal run modal_app.py::train_all --plan all_yolo --debug
        modal run modal_app.py::train_all --plan all
        modal run modal_app.py::train_all --retrain
    """
    exps = EXPERIMENT_PLANS.get(plan)
    if exps is None:
        print(f"Unknown plan: {plan}. Choose from: {list(EXPERIMENT_PLANS)}")
        return

    for exp_name in exps:
        train_experiment.remote(exp_name, debug=debug, epochs=epochs, retrain=retrain)


@app.local_entrypoint()
def train_all_frcnn(debug: bool = False, epochs: int | None = None, retrain: bool = False):
    """
    Run Faster R-CNN training on A10G GPU.

    Usage:
        modal run modal_app.py::train_all_frcnn
        modal run modal_app.py::train_all_frcnn --debug
        modal run modal_app.py::train_all_frcnn --retrain
    """
    train_frcnn_experiment.remote("exp1_frcnn", debug=debug, epochs=epochs, retrain=retrain)


def _run_eval(config: dict, paths: dict) -> dict:
    """Run evaluation for an eval-only config."""
    model_type = config.get("model_type", "yolo")
    experiment = config["experiment"]

    print(f"[EVAL] Evaluating {experiment}...")

    if model_type == "yolo":
        from src.models.yolo_wrapper import evaluate_yolo
        metrics = evaluate_yolo(config, paths)
    else:
        from src.models.fasterrcnn import evaluate_frcnn
        metrics = evaluate_frcnn(config, paths)

    out_path = paths["results"] / experiment / "test_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[OK] Metrics saved → {out_path}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, list):
            print(f"  {k}: {v}")

    outputs_volume.commit()
    return metrics


@app.function(**_GPU_FUNCTION_KWARGS)
def setup_data():
    """
    One-time setup: convert raw dataset to YOLO + COCO format on Modal volume.

    Run after uploading raw dataset to the 'climbing-data' volume:
        modal volume put climbing-data data/processed /data/processed
        modal run modal_app.py::setup_data
    """
    from src.datasets import yolo_to_coco

    data_root = Path("/data/processed")
    splits = ["train", "val", "test"]

    print("[SETUP] Converting YOLO labels to COCO JSON...")
    for split in splits:
        img_dir = data_root / "images" / split
        lbl_dir = data_root / "labels" / split

        if not img_dir.exists() or not lbl_dir.exists():
            print(f"  [{split}] SKIP — images or labels directory not found")
            continue

        ann_dir = data_root / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        output_path = ann_dir / f"{split}.json"

        coco_dict = yolo_to_coco(
            img_dir=img_dir,
            labels_dir=lbl_dir,
            output_path=output_path,
        )

        n_images = len(coco_dict["images"])
        n_anns = len(coco_dict["annotations"])
        print(f"  [{split}] {n_images} images, {n_anns} annotations → {output_path}")

    data_volume.commit()
    print("[OK] setup_data() completed.")


@app.function(**_GPU_FUNCTION_KWARGS)
def evaluate_experiment(experiment_name: str):
    """
    Evaluate a trained model on the test set.

    Args:
        experiment_name: experiment to evaluate (e.g., 'exp1_yolov8s')
    """
    from src.env import get_paths
    from src.models.yolo_wrapper import evaluate_yolo
    from src.models.fasterrcnn import evaluate_frcnn

    paths = get_paths()
    config = _load_config(experiment_name, paths)

    print(f"[EVAL] Evaluating {experiment_name}...")

    model_type = config.get("model_type", "yolo")
    if model_type == "yolo":
        metrics = evaluate_yolo(config, paths)
    else:
        metrics = evaluate_frcnn(config, paths)

    out_path = paths["results"] / experiment_name / "test_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n[OK] Metrics saved → {out_path}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, list):
            print(f"  {k}: {v}")

    outputs_volume.commit()


@app.local_entrypoint()
def download_results(experiment_name: str):
    """Download experiment results from Modal volume to local disk."""
    import subprocess
    import shutil
    import json

    modal_cmd = shutil.which("modal") or "/home/leo/miniconda3/envs/cv_env/bin/modal"

    local_dir = Path(f"./results/runs/{experiment_name}")

    result = subprocess.run(
        [modal_cmd, "volume", "ls", "climbing-outputs", f"/results/{experiment_name}", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"[WARN] Failed to list remote files for {experiment_name}")
        print(f"  stderr: {result.stderr.strip()}")
        return

    entries = json.loads(result.stdout)
    remote_prefix = f"/results/{experiment_name}/"

    file_count = 0
    for entry in entries:
        if entry["type"] != "file":
            continue
        remote_path = entry["filename"]
        rel_path = remote_path.removeprefix(remote_prefix)
        dest = local_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        r = subprocess.run(
            [modal_cmd, "volume", "get", "climbing-outputs", remote_path, str(dest)],
            check=False,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(f"  [WARN] Failed: {remote_path} — {r.stderr.strip()}")
        else:
            file_count += 1

    print(f"[OK] Downloaded {file_count} files → {local_dir}")


def list_outputs():
    """List all experiment outputs stored on the volume."""
    for entry in outputs_volume.listdir("/results/"):
        print(f"  {entry.path}")


@app.local_entrypoint()
def download_all():
    """Download ALL experiment results from Modal volume (metrics + checkpoints + figures)."""
    import subprocess
    import json
    import shutil

    modal_cmd = shutil.which("modal") or "/home/leo/miniconda3/envs/cv_env/bin/modal"

    local_root = Path("./results/runs")
    if local_root.exists():
        shutil.rmtree(local_root)
    local_root.mkdir(parents=True, exist_ok=True)

    def _list_all_files(remote_dir: str) -> list[str]:
        """Walk remote_dir recursively via modal volume ls and return file paths."""
        files = []
        stack = [remote_dir]
        while stack:
            cur = stack.pop()
            r = subprocess.run(
                [modal_cmd, "volume", "ls", "climbing-outputs", cur, "--json"],
                check=False, capture_output=True, text=True,
            )
            if r.returncode != 0:
                continue
            try:
                entries = json.loads(r.stdout)
            except json.JSONDecodeError:
                continue
            for e in entries:
                if e["type"] == "dir":
                    stack.append(e["filename"])
                else:
                    files.append(e["filename"])
        return files

    result = subprocess.run(
        [modal_cmd, "volume", "ls", "climbing-outputs", "/results", "--json"],
        check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"[WARN] Failed to list /results: {result.stderr.strip()}")
        return

    entries = json.loads(result.stdout)
    exp_dirs = [e["filename"] for e in entries if e["type"] == "dir"]

    allowed_patterns = [
        "test_metrics.json",
        "epoch_history.json",
        "results.csv",
        "best.pt",
        "predictions.json",
        ".png",
        ".jpg",
    ]

    file_count = 0
    for exp_dir in exp_dirs:
        remote_files = _list_all_files(exp_dir)

        for remote_path in remote_files:
            matched = any(remote_path.endswith(pat) for pat in allowed_patterns)
            if not matched:
                continue

            rel = remote_path.removeprefix("results/")
            dest = local_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)

            r = subprocess.run(
                [modal_cmd, "volume", "get", "climbing-outputs", remote_path, str(dest)],
                check=False, capture_output=True, text=True,
            )
            if r.returncode != 0:
                print(f"  [WARN] Failed: {remote_path} — {r.stderr.strip()}")
            else:
                file_count += 1
                print(f"  ✓ {remote_path}")

    print(f"\n[OK] Downloaded {file_count} files → {local_root}")
