"""
Dataset classes for climbing hold detection.

Provides:
  - ClimbingHoldDataset: torch.utils.data.Dataset for Faster R-CNN (COCO format).
  - yolo_to_coco():              convert YOLO txt annotations to COCO JSON.
  - collate_fn():                custom collate for variable-size targets.
  - CLIMBING_CLASSES:            class id → class name mapping.

YOLO uses its own internal loader; this module serves Faster R-CNN + evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# ── Class mapping ────────────────────────────────────────────────────────────
# 6 hold types: Jug, Crimp, Pinch, Slope, Pocket, Volume
CLIMBING_CLASSES = {0: "Jug", 1: "Crimp", 2: "Pinch", 3: "Slope", 4: "Pocket", 5: "Volume"}


# ── Climbing Hold Dataset (COCO format, for Faster R-CNN) ────────────────────

class ClimbingHoldDataset(Dataset):
    """
    PyTorch Dataset for climbing hold detection in COCO format.

    Compatible with torchvision detection models (Faster R-CNN, RetinaNet).
    Returns (image_tensor, target_dict) where target_dict has keys:
      boxes (FloatTensor[N,4]), labels (Int64Tensor[N]),
      image_id (Int64Tensor[]), area (FloatTensor[N]), iscrowd (Int64Tensor[N]).

    Args:
        img_dir:   path to images/ directory
        ann_file:  path to COCO JSON annotation file
        transforms: optional callable(image, target) → (image, target)
    """

    def __init__(
        self,
        img_dir: str | Path,
        ann_file: str | Path,
        transforms: Optional[callable] = None,
    ):
        self.img_dir = Path(img_dir)
        self.transforms = transforms

        with open(ann_file) as f:
            self.coco = json.load(f)

        # Build image lookup: image_id → file_name
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.img_ids = sorted(self.images.keys())

        # Build annotation lookup: image_id → list of annotations
        self.anns: dict[int, list[dict]] = {}
        for ann in self.coco["annotations"]:
            img_id = ann["image_id"]
            self.anns.setdefault(img_id, []).append(ann)

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_id = self.img_ids[idx]
        img_info = self.images[img_id]

        # Load image
        img_path = self.img_dir / img_info["file_name"]
        image = Image.open(img_path).convert("RGB")

        # Collect annotations for this image
        anns = self.anns.get(img_id, [])
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            # COCO bbox: [x, y, width, height] (absolute pixels)
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])  # [x1, y1, x2, y2]
            labels.append(ann["category_id"])
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

        # Build target dict
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area": torch.tensor(areas, dtype=torch.float32) if areas else torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.tensor(iscrowd, dtype=torch.int64) if iscrowd else torch.zeros((0,), dtype=torch.int64),
            "orig_size": torch.tensor([img_info["height"], img_info["width"]], dtype=torch.int64),
        }

        # Apply user transforms
        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


# ── Collate function ──────────────────────────────────────────────────────────

def collate_fn(batch: list) -> tuple:
    """
    Custom collate for torchvision detection models.
    Images and targets are kept as tuples (variable-size targets).
    """
    return tuple(zip(*batch))


# ── YOLO → COCO conversion ───────────────────────────────────────────────────

def yolo_to_coco(
    img_dir: str | Path,
    labels_dir: str | Path,
    class_names: Optional[dict[int, str]] = None,
    output_path: Optional[str | Path] = None,
) -> dict:
    """
    Convert YOLO-format annotations (txt) to COCO JSON format.

    YOLO format per line: class_id cx cy w h  (all normalized to [0,1])
    COCO format: bbox = [x, y, width, height] in absolute pixels.

    Args:
        img_dir:      path to directory containing images
        labels_dir:   path to directory containing YOLO .txt labels
        class_names:  optional dict {class_id: name} for categories
        output_path:  if provided, save COCO JSON to this path

    Returns:
        COCO-format dict with keys: images, annotations, categories.
    """
    img_dir = Path(img_dir)
    labels_dir = Path(labels_dir)

    if class_names is None:
        # Auto-detect: scan all labels to find unique class IDs
        class_ids = set()
        for lbl_file in labels_dir.glob("*.txt"):
            for line in lbl_file.read_text().splitlines():
                parts = line.strip().split()
                if parts:
                    class_ids.add(int(parts[0]))
        class_names = {cid: f"class_{cid}" for cid in sorted(class_ids)}

    images = []
    annotations = []
    # IMPORTANT: shift category IDs by +1 so that background=0 and real classes start at 1
    # (torchvision detection models expect label 0 = background)
    categories = [
        {"id": cid + 1, "name": cname, "supercategory": "hold"}
        for cid, cname in sorted(class_names.items())
    ]

    # Collect image files
    img_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    img_files = sorted(
        [f for f in img_dir.iterdir() if f.suffix in img_extensions]
    )

    ann_id = 0
    for img_id, img_path in enumerate(img_files, start=1):
        # Get image dimensions
        with Image.open(img_path) as im:
            w_img, h_img = im.size

        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w_img,
            "height": h_img,
        })

        # Read corresponding label file
        label_path = labels_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            # YOLO format: class_id cx cy w h [optional extra columns]
            class_id = int(parts[0])
            cx = float(parts[1])
            cy = float(parts[2])
            nw = float(parts[3])
            nh = float(parts[4])

            # Clamp to [0,1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))

            if nw < 1e-6 or nh < 1e-6:
                continue

            # Convert to COCO absolute format
            x_abs = (cx - nw / 2.0) * w_img
            y_abs = (cy - nh / 2.0) * h_img
            w_abs = nw * w_img
            h_abs = nh * h_img

            ann_id += 1
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": class_id + 1,  # shift: 0→1 so torchvision background=0 works
                "bbox": [round(x_abs, 2), round(y_abs, 2),
                         round(w_abs, 2), round(h_abs, 2)],
                "area": round(w_abs * h_abs, 2),
                "iscrowd": 0,
                "segmentation": [],
            })

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    if output_path is not None:
        with open(output_path, "w") as f:
            json.dump(coco_dict, f, indent=2)

    return coco_dict
