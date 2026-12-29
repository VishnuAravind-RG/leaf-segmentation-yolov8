"""Inspect a single binary leaf-mask pair in an offline HTML report."""
import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_masks import load_mask, scores


# Bit 1 is the reference, bit 0 is the prediction.
PALETTE = bytes.fromhex("17212b e69f00 56b4e9 009e73")


def png_uri(labels, palette):
    image = Image.frombytes("P", labels.shape[::-1], labels.tobytes())
    image.putpalette(palette)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render(reference, prediction):
    if reference.samefile(prediction):
        raise ValueError("Choose two distinct files")
    truth = load_mask(reference)
    guess = load_mask(prediction)
    if truth.shape != guess.shape:
        raise ValueError(f"Shape mismatch (height, width) {truth.shape} vs {guess.shape}")

    labels = truth.astype(np.uint8)
    labels <<= 1
    labels |= guess
    background, extra, missed, correct = np.bincount(labels.ravel(), minlength=4).tolist()
    result = scores(correct, extra, missed)
    summary = f"IoU {result['iou']:.4f} · Dice {result['dice']:.4f}"
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leaf mask comparison</title>
<style>
body {{max-width:58rem;margin:auto;padding:1rem;font:1rem/1.6 system-ui;color:#18332d;overflow-wrap:anywhere}}
img {{display:block;width:100%;image-rendering:pixelated;margin:1rem 0}}
summary {{cursor:pointer;font-weight:bold;padding:.6rem;background:#edf4f2}}
details {{margin-block:.6rem}}
</style>
<h1>Leaf mask comparison</h1>
<p>Reference · {escape(reference.name)}<br>Prediction · {escape(prediction.name)}</p>
<h2>{summary}</h2>
<p>{labels.shape[1]} × {labels.shape[0]} pixels · Green correct leaf {correct}
· Orange extra {extra} · Blue missed {missed} · Dark background {background}</p>
<img alt="Pixel agreement map. Counts listed above." src="{png_uri(labels, PALETTE)}">
<p>Expand a category to isolate it in white.</p>"""
    for code, title in enumerate(("Extra", "Missed", "Correct leaf"), start=1):
        palette = bytearray(PALETTE[:3] * 4)
        palette[3 * code:3 * code + 3] = bytes([255] * 3)
        html += f"""
<details><summary>{title}</summary>
<img alt="{title} pixels in white" src="{png_uri(labels, bytes(palette))}"></details>"""
    return summary, html + "\n</html>\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("output", type=Path, help="New .html file outside mask directories")
    args = parser.parse_args(argv)
    try:
        if args.output.suffix.lower() != ".html":
            raise ValueError("Use an .html output file")
        if args.output.resolve().parent in (args.reference.resolve().parent,
                                             args.prediction.resolve().parent):
            raise ValueError("Save the report outside both mask directories")
        summary, html = render(args.reference, args.prediction)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(html)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(summary)


if __name__ == "__main__":
    main()
