"""
Visualization utilities — bbox drawing, PR curves, training curves,
comparison tables, confusion matrices, error galleries.

All figures are report-ready: axis labels, legends, consistent palette, DPI >= 150.

Adapted from CV_DL_project_2026_AI_Univr/src/visualization.py pattern.
"""

from __future__ import annotations

import numpy as np
import torch
from pathlib import Path
from typing import Optional

from src.env import set_matplotlib_backend

set_matplotlib_backend()
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as mticker

# Consistent color palette
COLORS = plt.cm.tab10.colors
HOLD_COLOR = COLORS[0]  # blue for 'hold' class
GT_COLOR = (0.2, 0.8, 0.2)   # green for ground truth
PRED_COLOR = (0.9, 0.3, 0.3)  # red for predictions


def set_plot_style():
    """Set matplotlib rcParams for publication-quality figures."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "figure.figsize": (10, 6),
        "font.family": "serif",
    })


def draw_bboxes(
    image: np.ndarray,
    boxes: list,
    labels: Optional[list] = None,
    scores: Optional[list] = None,
    class_names: Optional[dict[int, str]] = None,
    color: tuple = PRED_COLOR,
    linewidth: int = 2,
    fontsize: int = 10,
) -> np.ndarray:
    """
    Draw bounding boxes on an image.

    Args:
        image:       numpy array (H, W, 3) uint8 or float [0,1]
        boxes:       list of [x1, y1, x2, y2] in absolute pixels
        labels:      optional list of class IDs
        scores:      optional list of confidence scores
        class_names: optional dict {class_id: name}
        color:       RGB tuple [0,1] for box color
        linewidth:   box line width
        fontsize:    label font size

    Returns:
        numpy array with drawn boxes (H, W, 3)
    """
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(image)
    ax.axis("off")

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1

        rect = patches.Rectangle(
            (x1, y1), w, h,
            linewidth=linewidth, edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)

        # Label
        label_parts = []
        if labels is not None and i < len(labels):
            cls_id = labels[i]
            if class_names and cls_id in class_names:
                label_parts.append(class_names[cls_id])
            else:
                label_parts.append(f"cls_{cls_id}")
        if scores is not None and i < len(scores):
            label_parts.append(f"{scores[i]:.2f}")

        if label_parts:
            ax.text(
                x1, y1 - 5, " ".join(label_parts),
                fontsize=fontsize, color="white", weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.8),
            )

    fig.tight_layout(pad=0)
    # Render to numpy
    fig.canvas.draw()
    result = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    result = result.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return result


def plot_pr_curve(
    recall: list[float],
    precision: list[float],
    ap: float,
    class_name: str = "hold",
    save_path: Optional[str | Path] = None,
):
    """Plot precision-recall curve for a single class."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.plot(recall, precision, color=HOLD_COLOR, linewidth=2,
            label=f"{class_name} (AP={ap:.3f})")
    ax.fill_between(recall, precision, alpha=0.2, color=HOLD_COLOR)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {class_name}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        return fig


def plot_train_curves(
    epoch_history: list[dict],
    metrics: list[str],
    experiment_name: str = "",
    save_path: Optional[str | Path] = None,
):
    """
    Plot training metrics over epochs.

    Args:
        epoch_history: list of dicts with 'epoch' and metric keys
        metrics:       list of metric keys to plot (e.g., ['train_loss', 'val_mAP@0.5'])
        experiment_name: label for the title
        save_path:     optional save path
    """
    set_plot_style()
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(n_metrics * 6, 5))

    if n_metrics == 1:
        axes = [axes]

    epochs = [e["epoch"] for e in epoch_history]

    for ax, metric in zip(axes, metrics):
        values = [e.get(metric, 0.0) for e in epoch_history]
        ax.plot(epochs, values, marker="o", markersize=3, color=HOLD_COLOR)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Training Curves — {experiment_name}", fontsize=16)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        return fig


def plot_comparison_table(
    metrics_dict: dict[str, dict],
    metric_keys: Optional[list[str]] = None,
    save_path: Optional[str | Path] = None,
):
    """
    Plot a formatted comparison table of metrics across experiments.

    Args:
        metrics_dict: {experiment_name: {metric_name: value}}
        metric_keys:  list of metric keys to include
        save_path:    optional save path
    """
    set_plot_style()

    if metric_keys is None:
        # Collect all metric keys
        metric_keys = set()
        for exp_metrics in metrics_dict.values():
            metric_keys.update(exp_metrics.keys())
        metric_keys = sorted([k for k in metric_keys if isinstance(
            list(metrics_dict.values())[0].get(k, 0.0), (int, float)
        )])

    experiments = list(metrics_dict.keys())
    n_exps = len(experiments)
    n_metrics = len(metric_keys)

    fig, ax = plt.subplots(figsize=(n_metrics * 2.5, n_exps * 0.6 + 2))
    ax.axis("off")

    # Build table data
    col_labels = ["Experiment"] + metric_keys
    cell_text = []
    for exp in experiments:
        row = [exp]
        for mk in metric_keys:
            val = metrics_dict[exp].get(mk, "-")
            if isinstance(val, float):
                row.append(f"{val:.4f}")
            else:
                row.append(str(val))
        cell_text.append(row)

    table = ax.table(
        cellText=cell_text, colLabels=col_labels,
        cellLoc="center", loc="center",
        colWidths=[0.25] + [0.15] * n_metrics,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#40466e")
        table[0, j].set_text_props(color="white", weight="bold")

    # Style rows
    for i in range(n_exps):
        for j in range(len(col_labels)):
            if i % 2 == 0:
                table[i + 1, j].set_facecolor("#f0f0f0")

    ax.set_title("Experiment Comparison", fontsize=16, pad=20)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    normalize: bool = True,
    save_path: Optional[str | Path] = None,
):
    """
    Plot confusion matrix.

    Args:
        cm:          confusion matrix (N_classes x N_classes)
        class_names: list of class name strings
        normalize:   if True, normalize rows to sum 1
        save_path:   optional save path
    """
    set_plot_style()

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm = cm.astype(float) / row_sums

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(n * 1.5 + 2, n * 1.5 + 1))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0,
                   vmax=1 if normalize else cm.max())

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))

    # Annotate cells
    fmt = ".2f" if normalize else "d"
    for i in range(n):
        for j in range(n):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > (0.5 if normalize else cm.max() / 2) else "black",
                    fontsize=10)

    fig.colorbar(im, ax=ax, shrink=0.8)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        return fig


def plot_error_gallery(
    images: list[np.ndarray],
    captions: list[str],
    title: str = "Error Gallery",
    n_cols: int = 5,
    save_path: Optional[str | Path] = None,
):
    """
    Plot a grid of images with captions (FP, FN examples).

    Args:
        images:   list of (H,W,3) numpy arrays
        captions: list of caption strings
        title:    overall title
        n_cols:   number of columns
        save_path: optional save path
    """
    set_plot_style()
    n = len(images)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = np.atleast_1d(axes).flatten()

    for i in range(n_rows * n_cols):
        ax = axes[i]
        ax.axis("off")
        if i < n:
            ax.imshow(images[i])
            ax.set_title(captions[i], fontsize=9)
        else:
            ax.set_visible(False)

    fig.suptitle(title, fontsize=16)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        return fig


# ── Fixed validation images ──────────────────────────────────────────────────

FIXED_IMG_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "fixed_val_images.yaml"
CLASS_NAMES = {0: "Jug", 1: "Crimp", 2: "Pinch", 3: "Slope", 4: "Pocket", 5: "Volume"}
CLASS_COLORS = {0: "lime", 1: "cyan", 2: "magenta", 3: "gold", 4: "orange", 5: "tomato"}


def load_fixed_images(paths: dict) -> list[tuple[np.ndarray, str]]:
    """
    Load fixed validation images specified in configs/fixed_val_images.yaml.

    Returns list of (image_array, filename) sorted by filename.
    """
    import yaml

    with open(FIXED_IMG_CONFIG) as f:
        cfg = yaml.safe_load(f)

    split = cfg["split"]
    img_dir = paths["processed"] / "images" / split
    images = []
    for fname in cfg["images"]:
        img_path = img_dir / fname
        if img_path.exists():
            from PIL import Image
            img = np.array(Image.open(img_path).convert("RGB"))
            images.append((img, fname))
    return images


def load_fixed_ground_truth(paths: dict) -> dict[str, list]:
    """
    Load ground truth bboxes for fixed images from COCO JSON.

    Returns {filename: [(bbox, class_id), ...]}.
    """
    import json
    import yaml
    from collections import defaultdict

    with open(FIXED_IMG_CONFIG) as f:
        cfg = yaml.safe_load(f)

    split = cfg["split"]
    ann_file = paths["processed"] / "annotations" / f"{split}.json"
    with open(ann_file) as f:
        coco = json.load(f)

    fname_to_id = {img["file_name"]: img["id"] for img in coco["images"]}
    gt = defaultdict(list)
    for ann in coco["annotations"]:
        for fname in cfg["images"]:
            if ann["image_id"] == fname_to_id.get(fname):
                x, y, w, h = ann["bbox"]
                gt[fname].append(([x, y, x + w, y + h], ann["category_id"]))
    return dict(gt)


def predict_and_compare(
    model,
    model_type: str,
    paths: dict,
    config: dict,
    conf_threshold: float = 0.25,
    max_images: int = 4,
    save_path: Optional[str | Path] = None,
):
    """
    Run inference on fixed validation images and plot GT vs predictions side-by-side.

    Args:
        model:          YOLO or FRCNN model in eval mode
        model_type:     "yolo" or "fasterrcnn"
        paths:          path dict from get_paths()
        config:         experiment config dict
        conf_threshold: confidence threshold
        max_images:     number of images to show
        save_path:      optional save path for figure
    """
    set_plot_style()

    images = load_fixed_images(paths)[:max_images]
    gt_dict = load_fixed_ground_truth(paths)
    device = next(model.parameters()).device if model_type == "fasterrcnn" else None

    n = len(images)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for row, (img_arr, fname) in enumerate(images):
        img_h, img_w = img_arr.shape[:2]

        # ── Ground Truth ──
        ax_gt = axes[row, 0]
        ax_gt.imshow(img_arr)
        for box, cls_id in gt_dict.get(fname, []):
            x1, y1, x2, y2 = box
            color = CLASS_COLORS.get(cls_id, "red")
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 fill=False, edgecolor=color, linewidth=2)
            ax_gt.add_patch(rect)
            ax_gt.text(x1, y1 - 4, CLASS_NAMES.get(cls_id, f"c{cls_id}"),
                       color=color, fontsize=7,
                       bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"))
        ax_gt.set_title(f"GT — {fname[:25]}...", fontsize=10)
        ax_gt.axis("off")

        # ── Prediction ──
        ax_pred = axes[row, 1]
        ax_pred.imshow(img_arr)

        if model_type == "yolo":
            results = model(img_arr, conf=conf_threshold)
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()
                labels = results[0].boxes.cls.int().cpu().numpy()

                for box, score, cls_id in zip(boxes_xyxy, scores, labels):
                    x1, y1, x2, y2 = map(float, box)
                    color = CLASS_COLORS.get(int(cls_id), "red")
                    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                         fill=False, edgecolor=color, linewidth=2)
                    ax_pred.add_patch(rect)
                    label = CLASS_NAMES.get(int(cls_id), f"c{int(cls_id)}")
                    ax_pred.text(x1, y1 - 4, f"{label} {score:.2f}",
                                 color=color, fontsize=7,
                                 bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"))

        elif model_type == "fasterrcnn":
            from src.augmentations import get_frcnn_val_transforms
            from PIL import Image

            transform = get_frcnn_val_transforms(img_size=config.get("imgsz_max", 800))
            pil_img = Image.fromarray(img_arr)
            img_tensor, _ = transform(pil_img, {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64)})
            img_tensor = img_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(img_tensor)

            if outputs and len(outputs[0]["boxes"]) > 0:
                boxes = outputs[0]["boxes"].cpu().numpy()
                scores = outputs[0]["scores"].cpu().numpy()
                labels = outputs[0]["labels"].cpu().numpy()

                keep = scores >= conf_threshold
                for box, score, cls_id in zip(boxes[keep], scores[keep], labels[keep]):
                    x1, y1, x2, y2 = map(float, box)
                    color = CLASS_COLORS.get(int(cls_id), "red")
                    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                         fill=False, edgecolor=color, linewidth=2)
                    ax_pred.add_patch(rect)
                    label = CLASS_NAMES.get(int(cls_id), f"c{int(cls_id)}")
                    ax_pred.text(x1, y1 - 4, f"{label} {score:.2f}",
                                 color=color, fontsize=7,
                                 bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"))

        ax_pred.set_title(f"Pred — {fname[:25]}...", fontsize=10)
        ax_pred.axis("off")

    fig.suptitle(f"Model: {config.get('experiment', model_type)}", fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Comparison figure saved → {save_path}")
    else:
        return fig
