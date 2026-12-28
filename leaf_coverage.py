"""Compute visible leaf coverage in original image coordinates."""
import numpy as np


def visible_coverage(masks, image_shape):
    """Return instance count and union mask without stacking all instances."""
    covered = np.zeros(image_shape[:2], dtype=bool)
    count = 0
    for mask in masks:
        pixels = np.asarray(mask)
        if pixels.shape != covered.shape:
            raise ValueError("Expected original image dimensions. Use retina_masks=True.")
        covered |= pixels > 0.5
        count += 1
    return count, covered
