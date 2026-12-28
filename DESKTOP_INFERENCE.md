# Leaf counting and coverage

## Try the mask explorer first

Open [mask_explorer.html](mask_explorer.html) from a local checkout in a modern browser. On GitHub, download the HTML file first. The page is self-contained and uses no network resources. The example uses four generated shapes so you can inspect the counting logic without any research images, model weights or installations.

Choose **Instances** to see each layer, **Union** for total visible area or **Overlap** for pixels belonging to at least two masks. The table lists each input in selection order. Empty masks appear in the table but do not increase the nonempty count. Changing the view never changes the measurements.

To inspect your own results, select one PNG per instance from the same image at the same dimensions. Use foreground 255 and background 0. The viewer considers a pixel foreground when its alpha and all three colour channels are at least 128. A 0/1 integer mask must first be scaled to 0/255. Do not use annotated RGB photos, colour class maps or masks from different frames.

For a quick check, overlap masks covering columns 1–2 and 2–3 of a four-pixel row. The viewer should report three visible pixels, one shared pixel and 75% coverage. A third mask covering only column 2 should leave those results unchanged.

The viewer accepts up to 128 masks, 16 MB each, 8192 pixels per side, 12 million pixels per image and 120 million pixels across the selection. Files are decoded sequentially. If a selection fails, the previous completed result stays visible.

Run `node --test test_mask_explorer.cjs` with Node 20 or newer. These offline tests simulate image decoding and canvas operations. They check counting and state transitions independently of browser rendering.

## Run the desktop app

From the repository root, install the project dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Run inference using the trained segmentation model:

```bash
yolo task=segment mode=predict model=resources/model.pt source=your_images/ save=True
```

Place your trusted, leaf-trained segmentation checkpoint at `resources/model.pt`. A generic COCO checkpoint does not supply the trained leaf class. Start the desktop app from the repository root with `python main.py`, select an image, then count leaves.

The desktop detector requests masks at the input resolution. Leaf count is the number of predicted instances. Total Leaf Pixels counts the union of the masks above 0.5, so a pixel shared by two detections contributes once. This measures visible area in pixels, not physical surface area.

Run `python -m unittest test_leaf_coverage` with NumPy installed to check overlap, empty predictions, thresholding and mask dimensions without loading weights or starting Qt.

## Inspect a prediction in the explorer

With the desktop dependencies and trained weights installed, run `python export_masks.py photo.jpg sample_masks`. The destination must be new. Each instance is saved as a separate full-resolution grayscale PNG. Open `mask_explorer.html` locally and select all PNGs from that folder together. Compare the visible pixel count with the command output. The detector's annotated preview is not a mask.

If inference fails, do not use a partial folder. Retry with a new output path. If no instances are found the folder is empty. Run `python -m unittest test_export_masks` with NumPy and Pillow to verify PNG round-tripping without loading a model.

## Compare images in a folder

With the same checkpoint installed, run `python batch_coverage.py your_images coverage.csv`. The command scans the top level for JPEG and PNG files in filename order. It leaves existing reports untouched.

For example, three overlapping leaves covering six distinct pixels in a four by three image would produce this illustrative row.

```csv
image,width,height,instances,visible_pixels,coverage_percent,status
example.png,4,3,3,6,50.0000,ok
```

Coverage is the fraction of the image covered by any leaf. Compare photos with consistent framing. A failed image gets a blank measurement and an error type in the status column. Other images continue processing and the command exits with status 1 if any failed. A successful detection with no leaves records zero.

Run `python -m unittest test_batch_coverage test_leaf_coverage` for offline tests using simulated detections and masks.
