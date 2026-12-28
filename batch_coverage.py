"""Export visible leaf coverage for a directory without modifying the images."""
import argparse
import csv
from pathlib import Path


def export(images, stream, detect):
    writer = csv.writer(stream)
    writer.writerow(["image", "width", "height", "instances", "visible_pixels",
                     "coverage_percent", "status"])
    failures = 0
    for path in images:
        # Keep spreadsheet readers from interpreting unusual names as formulas.
        name = path.name
        if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
            name = "'" + name
        try:
            _, count, pixels, (width, height) = detect(str(path))
            if min(width, height) <= 0 or not 0 <= pixels <= width * height:
                raise ValueError("Invalid image dimensions or coverage")
            fraction = 100 * pixels / (width * height)
        except Exception as exc:
            failures += 1
            writer.writerow([name, "", "", "", "", "", type(exc).__name__])
        else:
            writer.writerow([name, width, height, count, pixels, f"{fraction:.4f}", "ok"])
    return failures


def main(argv=None, detect=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path, help="New .csv path, never overwritten")
    args = parser.parse_args(argv)
    if not args.folder.is_dir() or args.report.suffix.lower() != ".csv":
        parser.error("Choose an existing image directory and a .csv output path")
    images = sorted(p for p in args.folder.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not images:
        parser.error("No PNG or JPEG images found")
    if args.report.exists():
        parser.error("Report already exists, choose a new path")
    if detect is None:
        from detector import detect_leaves
        detect = detect_leaves
    try:
        with args.report.open("x", newline="", encoding="utf-8") as stream:
            failures = export(images, stream, detect)
    except OSError as exc:
        parser.error(str(exc))
    print(f"{len(images) - failures} of {len(images)} images processed. Report saved to {args.report}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
