# Leaf Segmentation Using YOLOv8 for Precision Agriculture

This project implements a leaf segmentation model using the YOLOv8-nano segmentation architecture to support precision agriculture. Unlike detection-based approaches, this model performs pixel-wise segmentation of leaves to provide accurate area estimates, enabling downstream analysis such as plant growth monitoring, stress detection, and health classification.

## Evaluate leaf masks offline

This independent extension follows the original IISc internship work. It measures
binary leaf foreground overlap. It cannot measure instance separation, detection
mAP or physical leaf area. The synthetic checks below say nothing about the
trained model's performance. See [desktop and batch usage](DESKTOP_INFERENCE.md)
for the existing preview, mask explorer and coverage report.

### Reproduce a known result

From the project root in a Python 3.10+ virtual environment, install NumPy
and Pillow if needed. The evaluator runs offline without Qt, weights or a GPU.

```sh
python -m pip install numpy Pillow
python evaluate_masks.py --demo synthetic --json scores.json
python evaluate_masks.py synthetic/reference synthetic/prediction --json replay.json
python -m unittest test_evaluate_masks test_export_masks test_leaf_coverage test_batch_coverage
```

Both evaluations should produce identical JSON and print the following.

```text
'empty.png'  IoU 1.0000  Dice 1.0000
'partial.png'  IoU 0.3333  Dice 0.5000
'perfect.png'  IoU 1.0000  Dice 1.0000
3 pairs, 1 both empty
macro  IoU 0.7778  Dice 0.8333
micro  IoU 0.5000  Dice 0.6667
```

The partial reference covers pixels 1 and 2. Its prediction covers pixels
2 and 3. One pixel intersects out of three in the union.

### Score your own held-out images

Prepare two separate flat folders containing only PNG masks. Each photo
needs one reference and one prediction with the **same case-sensitive filename**.
Use one opaque 8-bit grayscale PNG per image with background 0 and leaf 255.
Combine all leaf instances by union. Match the source image's orientation,
dimensions and crop exactly. The evaluator never resizes. Equal dimensions
alone cannot establish alignment.

For example, start with a local photo `plant.jpg` and a hand-labelled
`reference/plant.png`. For inference only, install the desktop requirements
and place your trusted leaf-trained checkpoint at `resources/model.pt`.
A generic YOLO segmentation checkpoint cannot substitute for leaf training.

```sh
mkdir predictions
python export_masks.py plant.jpg plant_instances --union predictions/plant.png
python evaluate_masks.py reference predictions --json plant-scores.json
```

Repeat the export per photo with a fresh instance directory and matching PNG
name before scoring a larger set. Each export keeps the individual masks for
the explorer and writes the union separately. Zero detections produce an
all-black union. Never use a preview or an incomplete export as a mask.
Use fresh paths for demo directories and JSON reports. Existing outputs are
protected. A validation failure exits with code 2 before writing a report.
Fix missing or extra names, invalid pixel values or inconsistent shapes and rerun.

### Read the results

The JSON records dimensions, true-positive (TP), false-positive (FP) and
false-negative (FN) pixel counts per image. IoU is TP / (TP + FP + FN).
Dice is 2TP / (2TP + FP + FN). **Macro** averages each score over images
equally. **Micro** pools the pixel counts before computing the scores.
If only one mask is empty both scores are zero. If both are empty both
scores are one, including for an entirely empty pooled union. Inspect
`both_empty` because empty pairs can raise the macro average without
adding any foreground evidence to the pooled counts.

## Objective

The aim is to develop a lightweight, real-time, and robust segmentation model that can run efficiently on edge devices and be accessible to non-technical users in agricultural environments.

## Dataset

* Total Images: 358 RGB images (1280×720 resolution)
* Source: Field-captured at IISc Bangalore
* Annotation: Polygon masks for 4,812 leaves (average \~13 leaves per image)
* Diversity: Includes various leaf types with occlusion, overlapping, and real lighting conditions

## Model Architecture

* Base: YOLOv8-nano segmentation model
* Segmentation Head: 4 transposed convolutions (kernel size = 3, stride = 2)
* Output Mask Size: 160×160, upsampled to 640×640
* Total Parameters: \~3.1M

## Training Details

* Epochs: 100
* Batch Size: 16
* Optimizer: SGD (momentum = 0.937, weight decay = 0.0005)
* Learning Rate: Cosine decay from 0.01 to 0.001
* Loss Function:
  ℒ = 0.7 × ℒ\_mask + 0.3 × ℒ\_detect
  ℒ\_mask = Binary Cross-Entropy + Dice Loss

## Evaluation Metrics

| Metric            | Value                    |
| ----------------- | ------------------------ |
| Mask Precision    | 0.654                    |
| Mask Recall       | 0.725                    |
| mAP\@0.5          | 0.674                    |
| mAP\@0.5:0.95     | 0.543                    |
| Inference Latency | \~78 ms (Snapdragon 855) |

## Why Segmentation Over Detection

While detection models identify leaf locations using bounding boxes, segmentation provides detailed mask-level data, allowing:

* Accurate leaf area computation
* Better differentiation in overlapping or occluded scenarios
* Support for tasks like classifying growing vs. withering leaves

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/VishnuAravind-RG/leaf-segmentation-yolov8.git
cd leaf-segmentation-yolov8
pip install -r requirements.txt
```

## Running Inference

Run inference using the trained segmentation model:

```bash
yolo task=segment mode=predict model=yolov8n-seg.pt source=your_images/ save=True
```

Ensure the `yolov8n-seg.pt` model file is placed in the working directory or specify the correct path.

## Future Work

* Integration of classification for healthy vs. withering leaves
* Improvement in performance on blurred or low-light images
* Development of a mobile/web interface for real-time usage
* Semi-supervised annotation tools to speed up dataset expansion

## Acknowledgments

* Indian Institute of Science (IISc), Bangalore – for data collection and support
* Ultralytics – for the YOLOv8 framework
* Roboflow – for annotation and dataset processing tools
