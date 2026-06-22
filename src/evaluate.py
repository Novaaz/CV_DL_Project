"""
Evaluation and metrics utilities.

Provides:
  - compute_map_metrics():  mAP via COCOeval (full coco API)
  - compute_fps():          inference speed (ms/img, FPS)
  - compute_pr_curve():     precision-recall data for plotting
  - compute_ap_at_iou():    AP at a specific IoU threshold
  - compute_confusion_matrix(): per-class confusion matrix
  - aggregate_results_csv(): read all test_metrics.json → results.csv
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _remap_predictions(raw_pred: list[dict], coco_gt) -> list[dict]:
    """
    Normalise a list of prediction dicts so that:

    1. ``image_id`` is always an *int* matching a GT image id.
       YOLO stores the filename stem (e.g. ``"img_001"``) as image_id.
       Resolution order:
         a. exact ``file_name`` match  (e.g. ``"img_001.jpg"``)
         b. ``image_id + extension``   (.jpg .jpeg .png .JPG)
         c. stem-only match            (``Path(file_name).stem``)
       Predictions whose image_id cannot be resolved are dropped.

    2. ``category_id`` is shifted from 0-indexed to 1-indexed when
       ``min(all category_ids) < 1``.
       GT produced by yolo_to_coco() is always 1-indexed (class 0 → id 1).
       Ultralytics saves predictions with 0-indexed category_id.
       Faster R-CNN already writes 1-indexed ids → no shift applied.

       NOTE: we inspect the *minimum across all predictions*, not just the
       first element.  The first prediction may coincidentally have id=1
       even in a 0-indexed file (e.g. no class-0 detections on that image),
       which would make the old first-element check silently skip the shift.

    Returns a *new* list (original dicts are not mutated).
    """
    if not raw_pred:
        return raw_pred

    gt_images = coco_gt.dataset["images"]

    # Build lookup maps: exact file_name, file_name+ext, stem
    fname_to_id: dict[str, int] = {}
    stem_to_id:  dict[str, int] = {}
    for img in gt_images:
        fn = img["file_name"]
        fname_to_id[fn] = img["id"]
        stem_to_id[Path(fn).stem] = img["id"]

    # Determine whether we need to remap image_ids
    needs_id_remap = isinstance(raw_pred[0].get("image_id"), str)

    # Determine whether we need to shift category_ids.
    # Use min over ALL predictions — the first element alone is unreliable
    # (it may have cat_id=1 even in a 0-indexed file if no class-0 box
    # appears first).
    all_cat_ids = [ann["category_id"] for ann in raw_pred if "category_id" in ann]
    needs_cat_shift = bool(all_cat_ids) and min(all_cat_ids) < 1

    # NEW: detect the OPPOSITE case — predictions are 1-indexed (min >= 1)
    # but GT categories are 0-indexed (min gt cat_id == 0). In this case we
    # need to shift predictions DOWN by 1 to align with 0-indexed GT.
    gt_cat_ids = [c["id"] for c in coco_gt.dataset.get("categories", [])]
    needs_cat_shift_down = (
        bool(all_cat_ids) and min(all_cat_ids) >= 1
        and bool(gt_cat_ids) and min(gt_cat_ids) == 0
    )

    if not needs_id_remap and not needs_cat_shift and not needs_cat_shift_down:
        return raw_pred  # nothing to do

    out = []
    for ann in raw_pred:
        ann = dict(ann)  # shallow copy — don't mutate caller's data

        # ── image_id resolution ──────────────────────────────────────────────
        if needs_id_remap:
            raw_id = str(ann["image_id"])
            resolved = fname_to_id.get(raw_id)
            if resolved is None:
                for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
                    resolved = fname_to_id.get(raw_id + ext)
                    if resolved is not None:
                        break
            if resolved is None:
                resolved = stem_to_id.get(Path(raw_id).stem)
            if resolved is None:
                continue  # drop unresolvable prediction
            ann["image_id"] = resolved

        # ── category_id shift (0-indexed → 1-indexed) ────────────────────────
        if needs_cat_shift:
            ann["category_id"] = ann["category_id"] + 1

        # ── category_id shift (1-indexed → 0-indexed) ────────────────────────
        if needs_cat_shift_down:
            ann["category_id"] = ann["category_id"] - 1

        out.append(ann)

    return out


def _load_coco_dt(coco_gt, pred_json_path: str | Path):
    """
    Load prediction JSON, remap ids if needed, and return a COCOeval-ready
    coco_dt object.  Uses a temporary file to avoid modifying disk data.
    """
    with open(str(pred_json_path)) as f:
        raw_pred = json.load(f)

    remapped = _remap_predictions(raw_pred, coco_gt)

    if remapped is raw_pred:
        # No remapping needed — load directly from disk (faster)
        return coco_gt.loadRes(str(pred_json_path))

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(remapped, tmp)
    tmp.close()
    try:
        coco_dt = coco_gt.loadRes(tmp.name)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return coco_dt


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_map_metrics(gt_json_path: str | Path, pred_json_path: str | Path) -> dict:
    """
    Compute COCO-style mAP metrics given GT and prediction JSON files.

    Args:
        gt_json_path:   path to COCO ground truth JSON
        pred_json_path: path to COCO predictions JSON

    Returns:
        dict with mAP@0.5:0.95, mAP@0.5, mAP@0.75, AP_small, AP_medium, AP_large
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO(str(gt_json_path))
        coco_dt = _load_coco_dt(coco_gt, pred_json_path)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        s = coco_eval.stats
        return {
            "mAP@0.5:0.95": float(s[0]),
            "mAP@0.5":       float(s[1]),
            "mAP@0.75":      float(s[2]),
            "AP_small":      float(s[3]),
            "AP_medium":     float(s[4]),
            "AP_large":      float(s[5]),
        }
    except Exception as e:
        print(f"[ERROR] COCOeval failed: {e}")
        return {
            "mAP@0.5:0.95": 0.0, "mAP@0.5": 0.0, "mAP@0.75": 0.0,
            "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0,
        }


def compute_fps(
    model: torch.nn.Module,
    device: torch.device,
    input_size: tuple[int, int, int] = (3, 640, 640),
    num_warmup: int = 50,
    num_iter: int = 200,
) -> dict:
    """
    Measure inference speed.

    Args:
        model:      PyTorch model in eval mode
        device:     torch device
        input_size: (C, H, W) of dummy input
        num_warmup: warmup iterations
        num_iter:   measurement iterations

    Returns:
        dict with fps, ms_per_img
    """
    model.eval()
    dummy = torch.randn(1, *input_size).to(device)

    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_iter):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    fps = num_iter / elapsed
    ms_per_img = (elapsed / num_iter) * 1000
    return {"fps": round(fps, 2), "ms_per_img": round(ms_per_img, 2)}


def compute_pr_curve(
    gt_json_path: str | Path,
    pred_json_path: str | Path,
    class_id: int | None = 0,
    iou_thresh: float = 0.5,
) -> dict:
    """
    Compute precision-recall data.

    Args:
        gt_json_path:   COCO GT JSON path
        pred_json_path: predictions JSON path
        class_id:       class ID (0-based). If None, average over all classes.
        iou_thresh:     IoU threshold

    Returns:
        dict with recall (list), precision (list), ap (float)
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO(str(gt_json_path))
        coco_dt = _load_coco_dt(coco_gt, pred_json_path)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        if class_id is not None:
            # COCOeval catIds are 1-indexed; our class_id is 0-based
            coco_eval.params.catIds = [class_id + 1]
        coco_eval.params.iouThrs = np.array([iou_thresh])
        coco_eval.evaluate()
        coco_eval.accumulate()

        # precision shape: [T, R, K, A, M]  T=1, R=101, K=num_cats, A=4, M=3
        precision = coco_eval.eval["precision"]
        if class_id is not None:
            prec = precision[0, :, 0, 0, 2]
        else:
            # mean over all classes, area=all (idx 0), maxDet=100 (idx 2)
            prec = precision[0, :, :, 0, 2].mean(axis=1)

        prec = prec[prec > -1]
        if len(prec) == 0:
            return {"recall": [], "precision": [], "ap": 0.0}

        recall = np.linspace(0.0, 1.0, len(prec))
        ap = float(np.trapezoid(prec, recall)) if len(prec) > 1 else 0.0
        return {"recall": recall.tolist(), "precision": prec.tolist(), "ap": ap}

    except Exception as e:
        print(f"[ERROR] PR curve computation failed: {e}")
        return {"recall": [], "precision": [], "ap": 0.0}


def compute_ap_at_iou(
    gt_json_path: str | Path,
    pred_json_path: str | Path,
    iou_thresh: float = 0.75,
) -> float:
    """
    Compute AP at a specific IoU threshold (e.g., AP@0.5 or AP@0.75).

    Args:
        gt_json_path:   path to COCO GT JSON
        pred_json_path: path to predictions JSON
        iou_thresh:     IoU threshold

    Returns:
        AP value (float)
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO(str(gt_json_path))
        coco_dt = _load_coco_dt(coco_gt, pred_json_path)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.iouThrs = np.array([iou_thresh])
        coco_eval.evaluate()
        coco_eval.accumulate()

        precision = coco_eval.eval["precision"]
        prec  = precision[0, :, 0, 0, 2]
        valid = prec[prec > -1]
        return float(np.mean(valid)) if len(valid) > 0 else 0.0

    except Exception as e:
        print(f"[ERROR] AP@{iou_thresh} computation failed: {e}")
        return 0.0


def compute_confusion_matrix(
    gt_json_path: str | Path,
    pred_json_path: str | Path,
    num_classes: int = 6,
    iou_thresh: float = 0.5,
) -> np.ndarray:
    """
    Compute confusion matrix: rows = GT classes, cols = predicted classes.
    Last row/col = background (false negatives / false positives).

    Args:
        gt_json_path:   path to COCO GT JSON
        pred_json_path: path to COCO predictions JSON
        num_classes:    number of real classes (background added automatically)
        iou_thresh:     IoU threshold for a match

    Returns:
        (num_classes+1, num_classes+1) numpy array.
        Entry [i, j]: GT class i matched to pred class j.
        Index num_classes = background (FN row / FP col).
    """
    try:
        from pycocotools.coco import COCO
    except ImportError:
        print("[WARN] pycocotools not available — confusion matrix skipped")
        return np.zeros((num_classes + 1, num_classes + 1))

    coco_gt = COCO(str(gt_json_path))
    coco_dt = _load_coco_dt(coco_gt, pred_json_path)

    # Build per-image lookups
    gt_by_img: dict[int, list] = {}
    for ann in coco_gt.dataset["annotations"]:
        gt_by_img.setdefault(ann["image_id"], []).append(
            (ann["bbox"], ann["category_id"], ann["id"])
        )

    pred_by_img: dict[int, list] = {}
    for ann in coco_dt.dataset["annotations"]:
        pred_by_img.setdefault(ann["image_id"], []).append(
            (ann["bbox"], ann["category_id"], ann.get("score", 1.0), ann["id"])
        )
    for img_id in pred_by_img:
        pred_by_img[img_id].sort(key=lambda x: x[2], reverse=True)

    def bbox_iou(b1, b2):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xA, yA = max(x1, x2), max(y1, y2)
        xB, yB = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
        inter = max(0.0, xB - xA) * max(0.0, yB - yA)
        union = w1 * h1 + w2 * h2 - inter
        return inter / union if union > 0 else 0.0

    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    for img_id in set(gt_by_img) | set(pred_by_img):
        gts   = gt_by_img.get(img_id, [])
        preds = pred_by_img.get(img_id, [])
        matched_gt: set[int] = set()

        for pred_box, pred_cat, pred_score, pred_id in preds:
            best_iou, best_gt_idx, best_gt_cat = iou_thresh, -1, num_classes
            for gi, (gt_box, gt_cat, gt_id) in enumerate(gts):
                if gt_id in matched_gt:
                    continue
                iou = bbox_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou, best_gt_idx, best_gt_cat = iou, gi, gt_cat
            if best_gt_idx >= 0:
                matched_gt.add(gts[best_gt_idx][2])
                cm[best_gt_cat, pred_cat] += 1
            else:
                cm[num_classes, pred_cat] += 1  # FP

        for gt_box, gt_cat, gt_id in gts:
            if gt_id not in matched_gt:
                cm[gt_cat, num_classes] += 1    # FN

    return cm


def aggregate_results_csv(
    results_dir: str | Path,
    output_path: Optional[str | Path] = None,
) -> list[dict]:
    """
    Scan results/runs/ for test_metrics.json files and build a list of result dicts.
    Optionally writes to a CSV file.

    Args:
        results_dir: path to results/runs/ directory
        output_path: if provided, write CSV to this path

    Returns:
        list of dicts, one per experiment
    """
    results_dir = Path(results_dir)
    rows = []

    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        metrics_file = exp_dir / "test_metrics.json"
        if not metrics_file.exists():
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)
        row = {"experiment": exp_dir.name}
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[k] = v
        rows.append(row)

    if output_path is not None and rows:
        import csv
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[OK] Aggregated {len(rows)} experiments → {output_path}")

    return rows
