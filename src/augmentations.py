"""
Augmentation pipelines for torchvision-based trainers (Faster R-CNN).

YOLO uses built-in Ultralytics augmentations — not affected by these transforms.

Transforms use the torchvision detection pattern:
    callable(image, target) -> (image, target)

Where image is a PIL Image and target is a dict with 'boxes', 'labels', etc.
Bbox coordinates are scaled to match the resized image.
"""

import random
import torch
import torchvision.transforms.functional as F
from torchvision.transforms import ColorJitter


class DetectionCompose:
    """Compose transforms that operate on (image, target) tuples."""

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class DetectionResize:
    """
    Resize image keeping aspect ratio (longest side = target_size).
    Bboxes are scaled accordingly.
    """

    def __init__(self, target_size: int = 800):
        self.target_size = target_size

    def __call__(self, image, target):
        w, h = image.size
        scale = self.target_size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        image = F.resize(image, (new_h, new_w))

        # Scale bboxes
        if "boxes" in target and len(target["boxes"]) > 0:
            target["boxes"] = target["boxes"].float() * scale

        return image, target


class DetectionRandomHorizontalFlip:
    """Random horizontal flip (image + bboxes) with given probability."""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            w = image.size[0]
            image = F.hflip(image)

            if "boxes" in target and len(target["boxes"]) > 0:
                boxes = target["boxes"]
                # Flip x coordinates: x1, x2 → w - x2, w - x1
                flipped = boxes.clone()
                flipped[:, 0] = w - boxes[:, 2]
                flipped[:, 2] = w - boxes[:, 0]
                target["boxes"] = flipped

        return image, target


class DetectionToTensor:
    """Convert PIL image to tensor (C,H,W), float in [0,1]. Target unchanged."""

    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target


class ImageOnlyTransform:
    """
    Wrap a single-argument transform (e.g., ColorJitter) for (image, target) pipeline.
    Only image is modified; target is passed through unchanged.
    """

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image, target):
        return self.transform(image), target


# ── Public API: build transforms for training / validation ────────────────────

class DetectionColorJitter:
    """Apply ColorJitter to image only (target unchanged)."""

    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        self.jitter = ColorJitter(brightness=brightness, contrast=contrast,
                                  saturation=saturation, hue=hue)

    def __call__(self, image, target):
        return self.jitter(image), target


# ── Aggressive augmentation preset (closer to YOLO mosaic/scale) ──

FRCNN_AUG_PRESETS = {
    "none": {
        "horizontal_flip": 0.0,
        "color_jitter": None,
        "scale_range": None,
    },
    "standard": {
        "horizontal_flip": 0.5,
        "color_jitter": (0.015, 0.7, 0.4, 0.1),  # (brightness, contrast, saturation, hue)
        "scale_range": (0.8, 1.2),
    },
    "aggressive": {
        "horizontal_flip": 0.5,
        "color_jitter": (0.03, 1.0, 0.6, 0.15),
        "scale_range": (0.5, 1.5),
    },
}


def get_frcnn_train_transforms(
    img_size: int = 800,
    flip_prob: float = 0.5,
    aug_level: str = "standard",
):
    """Training transforms for Faster R-CNN.

    Args:
        img_size:  max side for resize
        flip_prob: horizontal flip probability
        aug_level: 'none', 'standard', or 'aggressive' — preset from FRCNN_AUG_PRESETS
    """
    preset = FRCNN_AUG_PRESETS.get(aug_level, FRCNN_AUG_PRESETS["standard"])
    flip_prob = preset.get("horizontal_flip", flip_prob)
    color_jitter = preset.get("color_jitter")
    scale_range = preset.get("scale_range")

    transforms = [DetectionResize(target_size=img_size)]

    if flip_prob > 0:
        transforms.append(DetectionRandomHorizontalFlip(prob=flip_prob))

    if color_jitter is not None:
        transforms.append(DetectionColorJitter(
            brightness=color_jitter[0],
            contrast=color_jitter[1],
            saturation=color_jitter[2],
            hue=color_jitter[3],
        ))

    transforms.append(DetectionToTensor())
    return DetectionCompose(transforms)


def get_frcnn_val_transforms(img_size: int = 800):
    """Validation transforms for Faster R-CNN (no augmentation)."""
    return DetectionCompose([
        DetectionResize(target_size=img_size),
        DetectionToTensor(),
    ])
