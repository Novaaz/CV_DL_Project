from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

import yaml
import torch
import numpy as np
from ultralytics import YOLO

from src.datasets import CLIMBING_CLASSES, yolo_to_coco
from src.env import get_device, seed_everything


def train_yolo(
    config: dict,
    paths: dict,
    override_aug: Optional[dict] = None,
) -> dict:
    """
    Train a YOLOv8 model using Ultralytics' built-in training loop.
    """
    experiment = config["experiment"]
    seed = config.get("seed", 42)
    seed_everything(seed)

    output_dir = paths["results"] / experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_yaml_path = _create_data_yaml(config, paths)

    model_size = config.get("model_size", "s")
    yolo_version = config.get("yolo_version", 8)
    device = get_device()
    resume_last = config.get("resume", True)

    resume_candidates = [
        ckpt_dir / "last.pt",
        output_dir.parent / experiment / "weights" / "last.pt",
        output_dir / "checkpoints" / "last.pt",
    ]
    resume_path = None
    for p in resume_candidates:
        if p.exists():
            resume_path = p
            break

    if resume_last and resume_path is not None:
        model = YOLO(str(resume_path))
        print(f"  [RESUME] Loaded {resume_path}")
    else:
        model_name = f"yolov{yolo_version}{model_size}.pt"
        model = YOLO(model_name)
        print(f"  YOLOv{yolo_version}{model_size} — model_name={model_name}")

    aug = override_aug if override_aug is not None else config.get("augment", {})
    hsv_h = aug.get("hsv_h", 0.015)
    hsv_s = aug.get("hsv_s", 0.7)
    hsv_v = aug.get("hsv_v", 0.4)
    scale = aug.get("scale", 0.5)
    fliplr = aug.get("fliplr", 0.5)
    mosaic = aug.get("mosaic", 1.0)
    mixup = aug.get("mixup", 0.0)
    degrees = aug.get("degrees", 0.0)
    translate = aug.get("translate", 0.1)
    shear = aug.get("shear", 0.0)
    perspective = aug.get("perspective", 0.0)

    print(f"\n{'='*60}")
    print(f"Training {experiment} — YOLOv{yolo_version}{model_size}")
    print(f"Device: {device}  |  Epochs: {config['epochs']}  |  ImgSz: {config['imgsz']}")
    print(f"Aug: hsv=({hsv_h},{hsv_s},{hsv_v}) mosaic={mosaic} mixup={mixup} scale={scale}")
    print(f"{'='*60}\n")

    model.train(
        data=str(data_yaml_path),
        imgsz=config["imgsz"],
        epochs=config["epochs"],
        batch=config.get("batch_size", 16),
        optimizer=config.get("optimizer", "AdamW").lower(),
        lr0=config.get("lr0", 0.001),
        lrf=config.get("lrf", 0.01),
        weight_decay=config.get("weight_decay", 0.0005),
        warmup_epochs=config.get("warmup_epochs", 3),
        patience=config.get("patience", 20),
        seed=seed,
        device=device,
        amp=config.get("amp", True),
        cos_lr=config.get("cos_lr", False),
        dropout=config.get("dropout", 0.0),
        cache=True,
        hsv_h=hsv_h, hsv_s=hsv_s, hsv_v=hsv_v,
        scale=scale, fliplr=fliplr, mosaic=mosaic,
        mixup=mixup, degrees=degrees, translate=translate,
        shear=shear, perspective=perspective,
        project=str(output_dir.parent),
        name=experiment,
        exist_ok=True,
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,
    )

    ultralytics_dir = _find_ultralytics_output(output_dir, experiment)

    print(f"\n[VALIDATE] Running final evaluation on TEST set...")
    val_metrics = _validate_yolo(model, config, paths, experiment, split="test")

    print(f"\n[FPS] Measuring inference speed...")
    fps = _measure_fps_yolo(model, device, config["imgsz"])
    val_metrics["fps"] = round(fps, 2)
    val_metrics["ms_per_img"] = round(1000.0 / fps, 2)
    print(f"  FPS: {val_metrics['fps']}  |  ms/img: {val_metrics['ms_per_img']}")

    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(val_metrics, f, indent=2)
    print(f"[OK] Metrics saved → {metrics_path}")

    if ultralytics_dir:
        weights_dir = ultralytics_dir / "weights"
        for ckpt_name in ["best.pt", "last.pt"]:
            src = weights_dir / ckpt_name
            if src.exists():
                shutil.copy(src, ckpt_dir / ckpt_name)
                print(f"[OK] {ckpt_name} → {ckpt_dir / ckpt_name}")

    _save_epoch_history(ultralytics_dir, output_dir)
    _append_to_results_csv(config, val_metrics, paths)

    return val_metrics


def evaluate_yolo(config: dict, paths: dict) -> dict:
    experiment = config["experiment"]
    ckpt_path = paths["results"] / experiment / "checkpoints" / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = YOLO(str(ckpt_path))
    metrics = _validate_yolo(model, config, paths, experiment, split="test")

    device = get_device()
    model.to(device)
    print(f"\n[FPS] Measuring inference speed...")
    fps = _measure_fps_yolo(model, device, config["imgsz"])
    metrics["fps"] = round(fps, 2)
    metrics["ms_per_img"] = round(1000.0 / fps, 2)
    print(f"  FPS: {metrics['fps']}  |  ms/img: {metrics['ms_per_img']}")

    return metrics


def _create_data_yaml(config: dict, paths: dict) -> Path:
    processed = paths["processed"]
    data_yaml = {
        "path": str(processed),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLIMBING_CLASSES),
        "names": [CLIMBING_CLASSES[i] for i in sorted(CLIMBING_CLASSES)],
    }
    yaml_path = processed / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    return yaml_path


def _measure_fps_yolo(model, device: torch.device, imgsz: int,
                      num_warmup: int = 50, num_iter: int = 200) -> float:
    model.eval()
    dummy = torch.randn(1, 3, imgsz, imgsz).to(device)
    for _ in range(num_warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_iter):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return num_iter / (time.time() - t0)


def _find_ultralytics_output(output_dir: Path, experiment: str) -> Optional[Path]:
    ultralytics_dir = output_dir.parent / experiment
    if (ultralytics_dir / "weights").exists():
        return ultralytics_dir
    candidates = sorted(output_dir.parent.glob(f"{experiment}*/weights"))
    if candidates:
        return candidates[0].parent
    return None


def _validate_yolo(
    model,
    config: dict,
    paths: dict,
    experiment: str,
    split: str = "val",
) -> dict:
    """
    Run Ultralytics validation and extract COCO-style metrics.

    category_id shift is conditional: only applied if predictions are 0-indexed
    (min cat_id == 0), to avoid double-shifting when Ultralytics already outputs
    1-indexed category_ids.
    """
    data_yaml_path = _create_data_yaml(config, paths)
    device = get_device()

    results = model.val(
        data=str(data_yaml_path),
        imgsz=config["imgsz"],
        batch=config.get("batch_size", 16),
        device=device,
        split=split,
        verbose=False,
        save_json=True,
        project=str(paths["results"]),
        name=experiment,
        exist_ok=True,
    )

    metrics = {
        "mAP@0.5:0.95": float(results.box.map) if results.box.map is not None else 0.0,
        "mAP@0.5": float(results.box.map50) if results.box.map50 is not None else 0.0,
        "mAP@0.75": float(results.box.map75) if results.box.map75 is not None else 0.0,
        "AP_small": 0.0,
        "AP_medium": 0.0,
        "AP_large": 0.0,
        "AP_per_class": [],
    }

    if hasattr(results, "box") and hasattr(results.box, "maps"):
        metrics["AP_per_class"] = [float(v) for v in results.box.maps]

    try:
        from src.evaluate import compute_map_metrics

        processed = paths["processed"]

        # Use the pre-generated COCO annotation file to guarantee consistent
        # image_ids with the GT used during training/evaluation, instead of
        # calling yolo_to_coco() again (which may produce different image_ids
        # due to filesystem ordering).
        ann_file = processed / "annotations" / f"{split}.json"
        if not ann_file.exists():
            # Fallback: generate on the fly
            from src.datasets import yolo_to_coco
            img_dir = processed / "images" / split
            lbl_dir = processed / "labels" / split
            coco_gt_dict = yolo_to_coco(img_dir=img_dir, labels_dir=lbl_dir)
            import tempfile
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
            json.dump(coco_gt_dict, tmp)
            tmp.close()
            ann_file = Path(tmp.name)

        pred_json = paths["results"] / experiment / "predictions.json"

        if pred_json.exists():
            coco_metrics = compute_map_metrics(ann_file, pred_json)
            metrics["AP_small"]   = coco_metrics.get("AP_small", 0.0)
            metrics["AP_medium"]  = coco_metrics.get("AP_medium", 0.0)
            metrics["AP_large"]   = coco_metrics.get("AP_large", 0.0)
            if abs(coco_metrics.get("mAP@0.5", 0.0) - metrics["mAP@0.5"]) <= 0.05:
                metrics["mAP@0.5:0.95"] = coco_metrics["mAP@0.5:0.95"]
                metrics["mAP@0.5"]      = coco_metrics["mAP@0.5"]
                metrics["mAP@0.75"]     = coco_metrics["mAP@0.75"]

        # Clean up temp file if created
        if hasattr(ann_file, 'name') and str(ann_file).endswith('.json') and 'tmp' in str(ann_file):
            Path(str(ann_file)).unlink(missing_ok=True)

    except Exception as e:
        print(f"[WARN] COCOeval scale-split AP failed: {e}")

    return metrics


def _save_epoch_history(ultralytics_dir: Optional[Path], output_dir: Path) -> None:
    if ultralytics_dir is None:
        return
    csv_path = ultralytics_dir / "results.csv"
    if not csv_path.exists():
        print(f"[WARN] No results.csv found at {csv_path}")
        return

    import csv
    history = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            entry = {"epoch": int(float(row.get("epoch", 0)))}
            for col, val in row.items():
                col_clean = col.strip().replace("/", "_")
                try:
                    entry[col_clean] = float(val)
                except (ValueError, TypeError):
                    entry[col_clean] = val
            history.append(entry)

    out_path = output_dir / "epoch_history.json"
    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[OK] Epoch history saved → {out_path} ({len(history)} epochs)")


def _append_to_results_csv(config: dict, metrics: dict, paths: dict) -> None:
    import csv
    from datetime import datetime

    csv_path = paths["results"] / "results.csv"
    fieldnames = [
        "timestamp", "experiment", "model_type", "model_size",
        "epochs", "augmentation",
        "mAP@0.5", "mAP@0.5:0.95", "mAP@0.75",
        "AP_small", "AP_medium", "AP_large",
    ]
    row = {
        "timestamp": datetime.now().isoformat(),
        "experiment": config["experiment"],
        "model_type": config.get("model_type", "yolo"),
        "model_size": config.get("model_size", "s"),
        "epochs": config["epochs"],
        "augmentation": config.get("augment", {}).get("mosaic", "default"),
        "mAP@0.5": metrics.get("mAP@0.5", 0.0),
        "mAP@0.5:0.95": metrics.get("mAP@0.5:0.95", 0.0),
        "mAP@0.75": metrics.get("mAP@0.75", 0.0),
        "AP_small": metrics.get("AP_small", 0.0),
        "AP_medium": metrics.get("AP_medium", 0.0),
        "AP_large": metrics.get("AP_large", 0.0),
    }
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"[OK] Results appended → {csv_path}")
