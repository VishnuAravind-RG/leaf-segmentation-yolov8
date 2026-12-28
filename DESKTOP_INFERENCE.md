# Leaf counting with the desktop app

From the repository root, install the project dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

Run inference using the trained segmentation model:

```bash
yolo task=segment mode=predict model=resources/model.pt source=your_images/ save=True
```

Place your trusted, leaf-trained segmentation checkpoint at `resources/model.pt`. A generic COCO checkpoint does not supply the trained leaf class. Start the desktop app from the repository root with `python main.py`, select an image, then count leaves.

The desktop detector requests masks at the input resolution. Leaf count is the number of predicted instances. Total Leaf Pixels counts the union of the masks above 0.5, so a pixel shared by two detections contributes once. This measures visible area in pixels, not physical surface area.

Run `python -m unittest test_leaf_coverage` with NumPy installed to check overlap, empty predictions, thresholding and mask dimensions without loading weights or starting Qt.
