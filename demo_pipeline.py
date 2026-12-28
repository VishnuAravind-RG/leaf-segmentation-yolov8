"""Exercise batch coverage, PNG export and evaluation with synthetic masks only."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from batch_coverage import export
from evaluate_masks import evaluate
from export_masks import export_masks
from leaf_coverage import visible_coverage


def demo(folder):
    """Generate two overlapping ellipses and a deliberately shifted reference."""
    folder.mkdir(exist_ok=False)
    predictions, reference = folder / "predictions", folder / "reference"
    predictions.mkdir()
    reference.mkdir()
    y, x = np.ogrid[:160, :320]

    def ellipse(center):
        return ((x - center) / 90) ** 2 + ((y - 80) / 50) ** 2 <= 1

    masks = [ellipse(115), ellipse(205)]
    truth = ellipse(115) | ellipse(215)
    name = "scene.png"
    Image.fromarray(truth.astype("uint8") * 255).save(reference / name)

    def synthetic(path, *, on_mask=None):
        if on_mask:
            for mask in masks:
                on_mask(mask)
        count, union = visible_coverage(masks, truth.shape)
        return None, count, int(union.sum()), (320, 160)

    export_masks(name, folder / "instances", synthetic, union_path=predictions / name)
    with (folder / "coverage.csv").open("x", encoding="utf-8", newline="") as out:
        if export([Path(name)], out, synthetic):
            raise ValueError("Synthetic coverage export failed")
    report = evaluate(reference, predictions)
    with (folder / "scores.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    row = report["micro"]
    print(f"Synthetic only | 2 masks | {row['tp'] + row['fp']} visible pixels | "
          f"IoU {row['iou']:.4f} | Dice {row['dice']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New directory for the synthetic run")
    try:
        demo(parser.parse_args().folder)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Use a new writable output directory.")
