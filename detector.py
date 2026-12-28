"""Shared inference with optional instance export and full-resolution rendering."""
import os
import sys
from functools import lru_cache

import numpy as np

from leaf_coverage import visible_coverage


def get_model_path(filename):
    root = sys._MEIPASS if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, filename)


@lru_cache(maxsize=1)
def load_model():
    """Only cache a successful load. Never substitute or fetch generic weights."""
    path = get_model_path("resources/model.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError("Place a trusted leaf segmentation checkpoint at resources/model.pt and retry.")
    from ultralytics import YOLO
    import torch
    from ultralytics.nn.tasks import SegmentationModel

    with torch.serialization.safe_globals([SegmentationModel]):
        model = YOLO(path)
    if model.task != "segment":
        raise ValueError("Expected a segmentation checkpoint at resources/model.pt")
    return model


def measure(img, model, on_mask=None):
    """Reduce original-resolution detections without stacking instance arrays."""
    result = model.predict(source=img, conf=0.25, save=False, retina_masks=True)[0]
    masks = () if result.masks is None else result.masks.data

    def predictions():
        for item in masks:
            pixels = item.cpu().numpy()
            if pixels.shape != img.shape[:2]:
                raise ValueError("Unexpected prediction dimensions. Use original-resolution masks.")
            if on_mask is not None:
                on_mask(pixels > 0.5)
            yield pixels

    return visible_coverage(predictions(), img.shape)


def detect_leaves(image_path, *, on_mask=None, render=True):
    """Return (BGR preview or None, count, visible pixels, (width, height))."""
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read the selected image")
    height, width = img.shape[:2]
    count, covered = measure(img, load_model(), on_mask)
    total_pixels = int(np.count_nonzero(covered))
    if not render:
        return None, count, total_pixels, (width, height)
    if total_pixels:
        # Saturating addition on just the green channel, no RGB overlay allocation.
        green = img[:, :, 1]
        green[covered] = np.minimum(green[covered].astype(np.uint16) + 128, 255)
    for y, text, color in (
        (40, f"Leaf Count: {count}", (255, 255, 255)),
        (80, f"Leaf Pixels: {total_pixels}", (144, 238, 144)),
        (120, f"Image Size: {width}x{height}", (173, 216, 230)),
    ):
        cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return img, count, total_pixels, (width, height)


def measure_file(image_path, *, on_mask=None):
    return detect_leaves(image_path, on_mask=on_mask, render=False)
