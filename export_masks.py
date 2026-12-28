"""Write a fresh directory of PNG instance masks for mask_explorer.html."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def export_masks(image, folder, detect, *, union_path=None):
    """Optionally save one semantic prediction outside the instance directory."""
    if union_path is not None:
        union_path = Path(union_path)
        if (union_path.suffix.lower() != ".png" or not union_path.parent.is_dir()
                or union_path.exists()):
            raise ValueError("Use a new .png path in an existing predictions directory")
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    written = 0
    union = None

    def write(mask):
        nonlocal written, union
        if union_path is not None:
            if union is None:
                union = np.zeros(mask.shape, dtype=bool)
            if mask.shape != union.shape:
                raise ValueError("Instance mask dimensions differ")
            union |= mask > 0.5
        pixels = mask.astype("uint8") * 255
        destination = folder / f"leaf-{written + 1:04d}.png"
        with destination.open("xb") as output:
            Image.fromarray(pixels).save(output, format="PNG")
        written += 1

    _, count, visible, (width, height) = detect(str(image), on_mask=write)
    if written != count:
        raise ValueError("Detector count and exported mask count differ")
    if union_path is not None:
        if union is None:
            union = np.zeros((height, width), dtype=bool)
        if union.shape != (height, width) or np.count_nonzero(union) != visible:
            raise ValueError("Exported union disagrees with detector dimensions or coverage")
        with union_path.open("xb") as output:
            Image.fromarray(union.astype("uint8") * 255).save(output, format="PNG")
    return written, visible, width * height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("folder", type=Path, help="New output folder in an existing directory")
    parser.add_argument("--union", type=Path, help="New full-image PNG for evaluate_masks.py")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Select an existing image file")
    if args.folder.exists():
        parser.error("Choose a new folder to keep images from different runs separate")
    try:
        from detector import detect_leaves
        count, pixels, total = export_masks(args.image, args.folder, detect_leaves, union_path=args.union)
    except Exception as exc:
        parser.error(f"{exc}. Any partial export must be discarded before analysis.")
    print(f"{count} masks, {pixels} visible pixels, {100 * pixels / total:.2f}% coverage")
    if count:
        print("Open mask_explorer.html and select the exported PNGs together.")
    else:
        print("No instances detected. The output folder is empty.")


if __name__ == "__main__":
    main()
