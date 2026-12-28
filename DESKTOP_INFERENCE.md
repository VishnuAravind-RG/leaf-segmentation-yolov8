# Leaf counting and coverage

## Try the mask explorer first

Open [mask_explorer.html](mask_explorer.html) from a local checkout in a modern browser. On GitHub, download the HTML file first. The page is self-contained and uses no network resources. The example uses four generated shapes so you can inspect the counting logic without any research images, model weights or installations.

Choose **Instances** to see each layer, **Union** for total visible area or **Overlap** for pixels belonging to at least two masks. The table lists each input in selection order. Empty masks appear in the table but do not increase the nonempty count. Changing the view never changes the measurements.

To inspect your own results, select one PNG per instance from the same image at the same dimensions. Use foreground 255 and background 0. The viewer considers a pixel foreground when its alpha and all three colour channels are at least 128. A 0/1 integer mask must first be scaled to 0/255. Do not use annotated RGB photos, colour class maps or masks from different frames.

For a quick check, overlap masks covering columns 1–2 and 2–3 of a four-pixel row. The viewer should report three visible pixels, one shared pixel and 75% coverage. A third mask covering only column 2 should leave those results unchanged.

The viewer accepts up to 128 masks, 16 MB each, 8192 pixels per side, 12 million pixels per image and 120 million pixels across the selection. Files are decoded sequentially. If a selection fails, the previous completed result stays visible.

Run `node --test test_mask_explorer.cjs` with Node 20 or newer. These offline tests simulate image decoding and canvas operations. They check counting and state transitions independently of browser rendering.

## Run the desktop app

From the repository root, install the desktop dependencies in a Python 3.10+ virtual environment with `python -m pip install -r requirements.txt`. Use compatible builds of Ultralytics and PyTorch with `torch.serialization.safe_globals` support. Put a **trusted, leaf-trained segmentation checkpoint** at `resources/model.pt`. Do not use an unknown checkpoint or a generic COCO model. Keep weights and field images outside version control.

Start with `python main.py`. You can open and preview photos without loading weights. The first count loads the model in the worker. The process reuses a successful load. Restart after replacing loaded weights.

| Action | Shortcut | Behaviour |
|---|---|---|
| Open | Ctrl+O | Select a JPEG or PNG, or drop one on the window |
| Count or retry | Ctrl+Enter | Start one inference at a time |
| Original | Ctrl+R | Switch between the source and the annotated result |
| Save overlay | Ctrl+S | Save the full-resolution result even when inspecting the original |

Selecting another image during inference discards the previous result and waits for that job to finish before enabling Count. Closing also waits for the worker. A stalled inference can delay shutdown. If a count fails, check the image, installed dependencies and checkpoint, then retry. A zero count is a completed prediction.

The model requests original-resolution masks at confidence 0.25. Leaf count is the number of predicted instances. Visible area is the union of pixels above 0.5 in the masks. Repeated overlap contributes once. The preview scales to the window. CSV and PNG exports skip drawing the preview.

For a separate Ultralytics prediction run with the same trusted weights, use

```sh
yolo task=segment mode=predict model=resources/model.pt source=your_images/ conf=0.25 retina_masks=True save=True
```

## Regression checks

From the project root, run the following with NumPy, Pillow, PyQt5 and Node 20+ installed. The first command uses synthetic data and simulated predictions. The widget tests select the offscreen Qt platform by default and skip when PyQt5 is unavailable. No test requires a model.

```sh
python -m unittest test_leaf_coverage test_detector test_batch_coverage test_export_masks test_evaluate_masks test_demo_pipeline
python -m unittest test_desktop
node --test test_mask_explorer.cjs
```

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
