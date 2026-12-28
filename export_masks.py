"""Write a fresh directory of PNG instance masks for mask_explorer.html."""
import argparse
from pathlib import Path

from PIL import Image


def export_masks(image, folder, detect):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    written = 0

    def write(mask):
        nonlocal written
        pixels = mask.astype("uint8") * 255
        destination = folder / f"leaf-{written + 1:04d}.png"
        with destination.open("xb") as output:
            Image.fromarray(pixels).save(output, format="PNG")
        written += 1

    _, count, visible, (width, height) = detect(str(image), on_mask=write)
    if written != count:
        raise ValueError("Detector count and exported mask count differ")
    return written, visible, width * height


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("folder", type=Path, help="New output folder in an existing directory")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Select an existing image file")
    if args.folder.exists():
        parser.error("Choose a new folder to keep images from different runs separate")
    try:
        from detector import detect_leaves
        count, pixels, total = export_masks(args.image, args.folder, detect_leaves)
    except Exception as exc:
        parser.error(f"{exc}. Any partial export must be discarded before analysis.")
    print(f"{count} masks, {pixels} visible pixels, {100 * pixels / total:.2f}% coverage")
    if count:
        print("Open mask_explorer.html and select the exported PNGs together.")
    else:
        print("No instances detected. The output folder is empty.")


if __name__ == "__main__":
    main()
