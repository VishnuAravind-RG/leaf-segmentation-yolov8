# Leaf counting with the desktop app

From the repository root, install the project dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Run inference using the trained segmentation model:

```bash
yolo task=segment mode=predict model=resources/model.pt source=your_images/ save=True
```

Place your trusted, leaf-trained segmentation checkpoint at `resources/model.pt`. A generic COCO checkpoint does not supply the trained leaf class. Start the desktop app from the repository root with `python main.py`, select an image, then count leaves.

The desktop detector requests masks at the input resolution. Leaf count is the number of predicted instances. Total Leaf Pixels counts the union of the masks above 0.5, so a pixel shared by two detections contributes once. This measures visible area in pixels, not physical surface area.

Run `python -m unittest test_leaf_coverage` with NumPy installed to check overlap, empty predictions, thresholding and mask dimensions without loading weights or starting Qt.

## Compare images in a folder

With the same checkpoint installed, run `python batch_coverage.py your_images coverage.csv`. The command scans the top level for JPEG and PNG files in filename order. It leaves existing reports untouched.

For example, three overlapping leaves covering six distinct pixels in a four by three image would produce this illustrative row.

```csv
image,width,height,instances,visible_pixels,coverage_percent,status
example.png,4,3,3,6,50.0000,ok
```

Coverage is the fraction of the image covered by any leaf. Compare photos with consistent framing. A failed image gets a blank measurement and an error type in the status column. Other images continue processing and the command exits with status 1 if any failed. A successful detection with no leaves records zero.

Run `python -m unittest test_batch_coverage test_leaf_coverage` for offline tests using simulated detections and masks.
