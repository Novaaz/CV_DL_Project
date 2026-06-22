from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from src.datasets import ClimbingHoldDataset, collate_fn, yolo_to_coco
from src.augmentations import get_frcnn_train_transforms, get_frcnn_val_transforms
from src.env import get_device, seed_everything


def build_frcnn(config: dict) -> torch.nn.Module:
    """
    Build Faster R-CNN model from config.
    num_classes = 7: background (0) + 6 hold classes (1..6).
    """
    num_classes = config.get("num_classes", 7)
    trainable_layers = config.get("trainable_backbone_layers", 3)

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights_backbone="ResNet50_Weights.IMAGENET1K_V1",
        num_classes=num_classes,
        trainable_backbone_layers=trainable_layers,
    )
    return model


def _ensure_coco_annotations(processed: Path) -> None:
    """
    Pre-generate COCO JSON annotation files for all splits if they don't exist.

    Annotations must be generated once and reused so that image_ids in the
    DataLoader are consistent with the image_ids used in COCOeval ground truth.
    Re-generating yolo_to_coco() on every validation call causes image_id
    mismatches because file ordering may differ between calls.
    """
    ann_dir = processed / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        ann_file = ann_dir / f"{split}.json"
        if not ann_file.exists():
            img_dir = processed / "images" / split
            lbl_dir = processed / "labels" / split
            if img_dir.exists() and lbl_dir.exists():
                print(f"  [COCO] Generating {split}.json ...")
                coco_dict = yolo_to_coco(
                    img_dir=img_dir,
                    labels_dir=lbl_dir,
                    output_path=ann_file,
                )
                print(f"  [COCO] {split}.json: {len(coco_dict['images'])} images, "
                      f"{len(coco_dict['annotations'])} annotations")
            else:
                print(f"  [WARN] {split} split not found at {img_dir}")


def train_frcnn(config: dict, paths: dict) -> dict:
    """
    Train Faster R-CNN with manual training loop.
    """
    experiment = config["experiment"]
    seed = config.get("seed", 42)
    seed_everything(seed)

    device = get_device()
    print(f"\n{'='*60}")
    print(f"Training {experiment} — Faster R-CNN R50-FPN")
    print(f"Device: {device}  |  Epochs: {config['epochs']}")
    print(f"{'='*60}\n")

    output_dir = paths["results"] / experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    processed = paths["processed"]
    _ensure_coco_annotations(processed)

    imgsz_max = config.get("imgsz_max", 800)
    flip_prob = config.get("augment", {}).get("horizontal_flip", 0.5)
    aug_level = config.get("augment", {}).get("level", "standard")

    train_dataset = ClimbingHoldDataset(
        img_dir=processed / "images" / "train",
        ann_file=processed / "annotations" / "train.json",
        transforms=get_frcnn_train_transforms(img_size=imgsz_max, flip_prob=flip_prob, aug_level=aug_level),
    )
    val_dataset = ClimbingHoldDataset(
        img_dir=processed / "images" / "val",
        ann_file=processed / "annotations" / "val.json",
        transforms=get_frcnn_val_transforms(img_size=imgsz_max),
    )

    batch_size = config.get("batch_size", 4)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=config.get("workers", 2),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=config.get("workers", 2),
        pin_memory=True,
    )

    print(f"Train images: {len(train_dataset)}  |  Val images: {len(val_dataset)}")

    model = build_frcnn(config)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    lr0 = config.get("lr0", 0.005)
    optimizer = SGD(
        params, lr=lr0,
        momentum=config.get("momentum", 0.9),
        weight_decay=config.get("weight_decay", 0.0005),
    )
    milestones = config.get("lr_milestones", [30, 40])
    gamma = config.get("lr_gamma", 0.1)
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    warmup_epochs = config.get("warmup_epochs", 3)
    warmup_lr0 = config.get("warmup_lr0", 0.0001)

    resume_enabled = config.get("resume", True)
    start_epoch = 1
    best_map = 0.0
    patience_counter = 0
    epoch_history = []

    if resume_enabled:
        last_ckpt = ckpt_dir / "last.pt"
        if last_ckpt.exists():
            print(f"  [RESUME] Found checkpoint: {last_ckpt}")
            checkpoint = torch.load(last_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_map = checkpoint.get("best_map", 0.0)
            patience_counter = checkpoint.get("patience_counter", 0)
            epoch_history = checkpoint.get("epoch_history", [])
            print(f"  [RESUME] Resuming from epoch {start_epoch} (best mAP@0.5={best_map:.4f})")

    patience = config.get("patience", 15)
    epochs = config["epochs"]

    for epoch in range(start_epoch, epochs + 1):
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            warmup_factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr0 + (lr0 - warmup_lr0) * warmup_factor

        model.train()
        epoch_losses = {"loss_box_reg": 0.0, "loss_classifier": 0.0,
                        "loss_objectness": 0.0, "loss_rpn_box_reg": 0.0}
        num_batches = 0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items() if k != "orig_size"}
                       for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            for k in epoch_losses:
                epoch_losses[k] += loss_dict.get(k, 0.0)
            num_batches += 1

        for k in epoch_losses:
            epoch_losses[k] = (epoch_losses[k] / max(num_batches, 1))
            if hasattr(epoch_losses[k], "item"):
                epoch_losses[k] = epoch_losses[k].item()
        total_loss = sum(epoch_losses.values())

        if epoch > warmup_epochs:
            scheduler.step()

        val_metrics = _validate_frcnn(model, val_loader, paths, config, device, split="val")
        current_map = val_metrics.get("mAP@0.5", 0.0)

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{epochs}  "
              f"Loss: {total_loss:.4f}  "
              f"box={epoch_losses['loss_box_reg']:.4f}  "
              f"cls={epoch_losses['loss_classifier']:.4f}  "
              f"obj={epoch_losses['loss_objectness']:.4f}  "
              f"RPN={epoch_losses['loss_rpn_box_reg']:.4f}  "
              f"mAP@0.5={current_map:.4f}  LR={lr:.6f}")

        total_loss_val = total_loss.item() if hasattr(total_loss, "item") else total_loss
        epoch_history.append({
            "epoch": epoch,
            "total_loss": total_loss_val,
            "loss_box_reg": epoch_losses["loss_box_reg"],
            "loss_classifier": epoch_losses["loss_classifier"],
            "loss_objectness": epoch_losses["loss_objectness"],
            "loss_rpn_box_reg": epoch_losses["loss_rpn_box_reg"],
            "mAP@0.5": current_map,
            "mAP@0.5:0.95": val_metrics.get("mAP@0.5:0.95", 0.0),
            "lr": lr,
        })

        if current_map > best_map:
            best_map = current_map
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_map": best_map,
                "patience_counter": patience_counter,
                "epoch_history": epoch_history,
                "config": config,
            }, ckpt_dir / "best.pt")
        else:
            patience_counter += 1

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_map": best_map,
            "patience_counter": patience_counter,
            "epoch_history": epoch_history,
            "config": config,
        }, ckpt_dir / "last.pt")

        if patience_counter >= patience:
            print(f"\n[EARLY STOP] No improvement for {patience} epochs at epoch {epoch}")
            break

    print(f"\n[VALIDATE] Loading best checkpoint (mAP@0.5={best_map:.4f})...")
    best_ckpt = ckpt_dir / "best.pt"
    if best_ckpt.exists():
        checkpoint = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    test_loader = _create_test_loader(config, paths, imgsz_max)
    val_metrics = _validate_frcnn(model, test_loader, paths, config, device, split="test")

    print(f"\n[FPS] Measuring inference speed...")
    fps = _measure_fps(model, device, imgsz=imgsz_max)
    val_metrics["fps"] = round(fps, 2)
    val_metrics["ms_per_img"] = round(1000.0 / fps, 2)
    print(f"  FPS: {val_metrics['fps']}  |  ms/img: {val_metrics['ms_per_img']}")

    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(val_metrics, f, indent=2)
    print(f"[OK] Metrics saved → {metrics_path}")

    history_path = output_dir / "epoch_history.json"
    with open(history_path, "w") as f:
        json.dump(epoch_history, f, indent=2)

    _append_to_results_csv(config, val_metrics, paths)
    return val_metrics


def evaluate_frcnn(config: dict, paths: dict) -> dict:
    device = get_device()
    experiment = config["experiment"]
    ckpt_path = paths["results"] / experiment / "checkpoints" / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = build_frcnn(config)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    imgsz_max = config.get("imgsz_max", 800)
    test_loader = _create_test_loader(config, paths, imgsz_max)
    metrics = _validate_frcnn(model, test_loader, paths, config, device, split="test")

    print(f"\n[FPS] Measuring inference speed...")
    fps = _measure_fps(model, device, imgsz=imgsz_max)
    metrics["fps"] = round(fps, 2)
    metrics["ms_per_img"] = round(1000.0 / fps, 2)
    print(f"  FPS: {metrics['fps']}  |  ms/img: {metrics['ms_per_img']}")

    return metrics


@torch.no_grad()
def _validate_frcnn(
    model: torch.nn.Module,
    data_loader: DataLoader,
    paths: dict,
    config: dict,
    device: torch.device,
    split: str = "val",
) -> dict:
    """
    Loads GT from pre-generated annotations/{split}.json to ensure consistent
    image_ids between DataLoader and COCOeval.
    """
    model.eval()

    processed = paths["processed"]
    ann_file = processed / "annotations" / f"{split}.json"

    if not ann_file.exists():
        _ensure_coco_annotations(processed)

    with open(ann_file) as f:
        coco_gt_dict = json.load(f)
    gt_img_ids = set(img["id"] for img in coco_gt_dict["images"])

    predictions = []
    imgsz_max = config.get("imgsz_max", 800)

    for images, targets in data_loader:
        image_ids = [t["image_id"].item() for t in targets]
        orig_sizes = [t["orig_size"].tolist() for t in targets]
        images = [img.to(device) for img in images]

        outputs = model(images)

        for img_id, output, (orig_h, orig_w) in zip(image_ids, outputs, orig_sizes):
            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()

            scale = imgsz_max / max(orig_w, orig_h)
            inv_scale = 1.0 / scale if scale > 0 else 1.0

            for box, score, label in zip(boxes, scores, labels):
                if int(label) == 0:
                    continue
                x1, y1, x2, y2 = (box * inv_scale).tolist()
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w <= 0 or h <= 0:
                    continue
                predictions.append({
                    "image_id": int(img_id),
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "score": float(score),
                    "category_id": int(label),
                })

    metrics = {
        "mAP@0.5:0.95": 0.0, "mAP@0.5": 0.0, "mAP@0.75": 0.0,
        "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0, "AP_per_class": [],
    }

    if not predictions:
        print("[WARN] No predictions generated — all metrics = 0.0")
        return metrics

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO()
        coco_gt.dataset = coco_gt_dict
        coco_gt.createIndex()

        valid_preds = [p for p in predictions if p["image_id"] in gt_img_ids]
        if not valid_preds:
            print("[WARN] No predictions matched GT image_ids")
            return metrics

        coco_dt = coco_gt.loadRes(valid_preds)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        s = coco_eval.stats
        metrics["mAP@0.5:0.95"] = float(s[0])
        metrics["mAP@0.5"] = float(s[1])
        metrics["mAP@0.75"] = float(s[2])
        metrics["AP_small"] = float(s[3])
        metrics["AP_medium"] = float(s[4])
        metrics["AP_large"] = float(s[5])

        cat_ids = sorted(set(p["category_id"] for p in valid_preds))
        ap_per_class = []
        for cat_id in cat_ids:
            coco_eval_cat = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval_cat.params.catIds = [cat_id]
            coco_eval_cat.evaluate()
            coco_eval_cat.accumulate()
            coco_eval_cat.summarize()
            ap_per_class.append(float(coco_eval_cat.stats[1]))
        metrics["AP_per_class"] = ap_per_class

    except Exception as e:
        print(f"[WARN] COCOeval failed: {e}")

    # Save predictions to disk for later analysis (notebook PR curves etc.)
    # Only save for test split to avoid overwriting during per-epoch validation.
    if split == "test":
        try:
            import json as _json
            pred_path = paths["results"] / config["experiment"] / "predictions.json"
            with open(pred_path, "w") as f:
                _json.dump(predictions, f)
            print(f"[OK] Predictions saved → {pred_path} ({len(predictions)} boxes)")
        except Exception as e:
            print(f"[WARN] Failed to save predictions.json: {e}")

    return metrics


def _create_test_loader(config: dict, paths: dict, imgsz_max: int) -> DataLoader:
    processed = paths["processed"]
    test_dataset = ClimbingHoldDataset(
        img_dir=processed / "images" / "test",
        ann_file=processed / "annotations" / "test.json",
        transforms=get_frcnn_val_transforms(img_size=imgsz_max),
    )
    return DataLoader(
        test_dataset,
        batch_size=config.get("batch_size", 4),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.get("workers", 2),
        pin_memory=True,
    )


def _measure_fps(model: torch.nn.Module, device: torch.device,
                 imgsz: int = 800, num_warmup: int = 50, num_iter: int = 200) -> float:
    model.eval()
    dummy = [torch.randn(3, imgsz, imgsz).to(device)]
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for _ in range(num_iter):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return num_iter / (time.time() - t0)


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
        "model_type": config.get("model_type", "frcnn"),
        "model_size": config.get("model_size", "r50"),
        "epochs": config["epochs"],
        "augmentation": config.get("augment", {}).get("level", "standard"),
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
