"""Compare full-resolution binary leaf masks without a model or network."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def index(folder):
    if not folder.is_dir():
        raise ValueError(f"Expected a mask directory at {folder}")
    files = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            raise ValueError(f"Only flat PNG directories are supported. Check {path}")
        files[path.name] = path
    return files


def load_mask(path):
    try:
        with Image.open(path, formats=["PNG"]) as image:
            if (image.mode != "L" or image.n_frames != 1
                    or "transparency" in image.info):
                raise ValueError("use a single opaque 8-bit grayscale PNG")
            pixels = np.asarray(image)
            if not np.all((pixels == 0) | (pixels == 255)):
                raise ValueError("use only 0 for background and 255 for leaf")
            return pixels == 255
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid mask {path} ({exc})") from exc


def scores(tp, fp, fn):
    union = tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "iou": tp / union if union else 1.0,
        "dice": 2 * tp / (union + tp) if union else 1.0,
    }


def scene_summary(rows):
    """Separate segmentation quality from false alarms on leaf-free images."""
    positive = [row for row in rows if row["tp"] + row["fn"]]
    empty = len(rows) - len(positive)
    alarms = sum(row["fp"] > 0 for row in rows if not (row["tp"] + row["fn"]))
    return {
        "positive_images": len(positive),
        "positive_macro": {
            key: sum(row[key] for row in positive) / len(positive)
            for key in ("iou", "dice")
        } if positive else None,
        "empty_references": empty,
        "false_alarm_images": alarms,
        "false_alarm_rate": alarms / empty if empty else None,
    }


def evaluate(reference, prediction):
    if reference.resolve() == prediction.resolve():
        raise ValueError("Choose distinct reference and prediction directories")
    refs, preds = index(reference), index(prediction)
    if refs.keys() != preds.keys():
        missing = sorted(refs.keys() - preds.keys())
        extra = sorted(preds.keys() - refs.keys())
        raise ValueError(f"Missing predictions {missing!r}. Unexpected predictions {extra!r}")
    if not refs:
        raise ValueError("No mask pairs found. Supply at least one PNG per directory")

    rows = []
    for name in sorted(refs):
        truth = load_mask(refs[name])
        guess = load_mask(preds[name])
        if truth.shape != guess.shape:
            raise ValueError(f"{name} shape mismatch (height, width) "
                             f"reference {truth.shape}, prediction {guess.shape}")
        tp = int(np.count_nonzero(truth & guess))
        fp = int(np.count_nonzero(guess)) - tp
        fn = int(np.count_nonzero(truth)) - tp
        rows.append(dict(name=name, height=truth.shape[0], width=truth.shape[1],
                         **scores(tp, fp, fn)))

    return {
        "images": rows,
        "scenes": scene_summary(rows),
        "both_empty": sum(row["tp"] + row["fp"] + row["fn"] == 0 for row in rows),
        "macro": {k: sum(row[k] for row in rows) / len(rows) for k in ("iou", "dice")},
        "micro": scores(*(sum(row[k] for row in rows) for k in ("tp", "fp", "fn"))),
    }


def demo(folder):
    """Generate a partial overlap, a perfect match and an empty scene."""
    folder.mkdir(exist_ok=False)
    for side, partial in (("reference", [1, 1, 0, 0]), ("prediction", [0, 1, 1, 0])):
        dest = folder / side
        dest.mkdir()
        for name, row in (("partial", partial), ("perfect", [1, 0]), ("empty", [0, 0])):
            Image.fromarray(np.array([row], dtype=np.uint8) * 255).save(dest / f"{name}.png")
    return evaluate(folder / "reference", folder / "prediction")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("prediction", type=Path, nargs="?")
    parser.add_argument("--demo", type=Path, help="Create and score a fresh synthetic dataset")
    parser.add_argument("--json", type=Path, help="Write full results to a new file")
    parser.add_argument("--scenes", action="store_true",
                        help="Show positive-reference scores and empty-scene false alarms")
    args = parser.parse_args(argv)
    if args.demo is not None:
        if args.reference or args.prediction:
            parser.error("Use --demo alone or supply two mask directories")
    elif not (args.reference and args.prediction):
        parser.error("Supply reference and prediction directories or --demo DIR")
    try:
        report = demo(args.demo) if args.demo else evaluate(args.reference, args.prediction)
        if args.json:
            with args.json.open("x", encoding="utf-8") as out:
                json.dump(report, out, indent=2, allow_nan=False)
                out.write("\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    for row in report["images"]:
        print(f"{row['name']!r}  IoU {row['iou']:.4f}  Dice {row['dice']:.4f}")
    print(f"{len(report['images'])} pairs, {report['both_empty']} both empty")
    for kind in ("macro", "micro"):
        print(f"{kind}  IoU {report[kind]['iou']:.4f}  Dice {report[kind]['dice']:.4f}")

    if args.scenes:
        scenes = report["scenes"]
        positive = scenes["positive_macro"]
        rate = scenes["false_alarm_rate"]
        metrics = (f"IoU {positive['iou']:.4f}  Dice {positive['dice']:.4f}"
                   if positive else "n/a")
        percent = f"{rate:.1%}" if rate is not None else "n/a"
        print(f"Leaf present ({scenes['positive_images']})  {metrics}")
        print(f"Empty reference false alarms  {scenes['false_alarm_images']}/"
              f"{scenes['empty_references']} ({percent})")


if __name__ == "__main__":
    main()
