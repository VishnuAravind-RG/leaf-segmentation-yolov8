import os
import sys
from ultralytics import YOLO
import torch
import ultralytics.nn.tasks
import cv2
import numpy as np
from leaf_coverage import visible_coverage
# Fix for PyTorch 2.6+
torch.serialization.add_safe_globals([ultralytics.nn.tasks.SegmentationModel])

# Path-aware model loading
def get_model_path(filename):
    if getattr(sys, 'frozen', False):
        # Running in a PyInstaller bundle
        base_path = sys._MEIPASS
    else:
        # Running as script
        base_path = os.path.dirname(os.path.abspath(__file__))

    return os.path.join(base_path, filename)

model = YOLO(get_model_path("resources/model.pt"))
def detect_leaves(image_path, *, on_mask=None):
    """Optionally stream each original-resolution binary mask to a callback."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read the selected image")
    height, width = img.shape[:2]
    # Request original-resolution masks to avoid stretching padded predictions.
    result = model.predict(source=img, conf=0.25, save=False, retina_masks=True)[0]
    masks = () if result.masks is None else result.masks.data
    def predictions():
        for item in masks:
            pixels = item.cpu().numpy()
            if on_mask is not None:
                if pixels.shape != img.shape[:2]:
                    raise ValueError("Unexpected prediction dimensions")
                on_mask(pixels > 0.5)
            yield pixels

    count, covered = visible_coverage(predictions(), img.shape)
    total_pixels = int(np.count_nonzero(covered))
    if total_pixels:
        overlay = np.zeros_like(img)
        overlay[:, :, 1] = covered.astype(np.uint8) * 255
        img = cv2.addWeighted(img, 1.0, overlay, 0.5, 0)

    # Overlay info
    cv2.putText(img, f"Leaf Count: {count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(img, f"Leaf Pixels: {total_pixels}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (144, 238, 144), 2)
    cv2.putText(img, f"Image Size: {width}x{height}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (173, 216, 230), 2)

    return img, count, total_pixels, (width, height)
