# Improved YOLOv8 for Plant Disease, Pest, and Weed Detection

**YOLO-Agriculture** is an improved YOLOv8-based object detection model developed for identifying plant diseases, pests, and weeds in agricultural images.

## Overview

Accurate detection of agricultural threats is essential for effective crop monitoring and management. This project modifies the YOLOv8 architecture to improve feature extraction and attention to relevant visual information while maintaining an efficient detection framework.

## Model Architecture

![Proposed YOLOv8 Architecture](images/model_architecture.png)

The proposed model is based on **YOLOv8m** and incorporates three main modifications:

- **GhostConv:** Replaces selected standard convolution layers in the backbone to reduce computational cost.
- **CBAM:** Added after the SPPF module to enhance channel and spatial feature attention.
- **C3Ghost:** Replaces C2f blocks in the neck to improve feature processing through Ghost Bottleneck modules.

The original C2f backbone blocks and two standard downsampling convolution layers in the neck are retained. Detection is performed at three feature scales (P3, P4, and P5).

## Technologies

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV

## Project Structure

```text
YOLO-Agriculture/
├── models/
│   └── v8/
│      └── yolov8.yaml
├── ultralytics/
│   └── nn/
│       └── modules/
│          └── __init__.py
│          └── block.py
│          └── conv.py
│          └── head.py
│          └── transformer.py
│          └── utils.py
├── yolo/
│   └── v8/
│      └── detect/
│         └── __init__.py
│         └── predict.py
│         └── train.py
│         └── val.py
└── README.md
```

## Getting Started

Install the required dependencies:

```bash
pip install ultralytics torch torchvision opencv-python
```

Train the model using your dataset configuration:

```bash
yolo detect train model=models/improved_yolov8.yaml data=path/to/data.yaml
```

Replace `path/to/data.yaml` with the path to your dataset configuration.

## Evaluation

Model performance will be reported using standard object detection metrics, including:

- Precision
- Recall
- mAP@50
- mAP@50–95
- Inference speed

## Datasets

YOLO-Agriculture uses four datasets to address three agricultural object detection tasks: pest detection, plant disease detection, and weed detection. The datasets represent different object categories and image acquisition conditions, providing a varied basis for evaluating the proposed model.

| Dataset | Detection task | Description |
|---|---|---|
| **IP102** | Pest detection | Contains more than 75,000 images across 102 pest categories. Its object detection subset provides bounding-box annotations for 97 classes. |
| **ArTaxOr** | Arthropod detection | Contains images of arthropods, including insects, spiders, crustaceans, and centipedes. Images are provided in JPEG format, with bounding-box annotations in JSON format. |
| **PlantDoc** | Plant disease detection | Contains 2,598 images representing 13 plant species and 17 disease categories. |
| **Weed Detection** | Weed detection | Includes images of crops and weeds captured under controlled greenhouse conditions and in agricultural fields. |

The datasets cover a range of visual conditions, including differences in object size, appearance, background, and lighting. They provide a basis for assessing the model's ability to detect agricultural pests, identify plant diseases, and distinguish weeds from cultivated crops.

Before training, annotations from each dataset must be converted into a consistent YOLO-compatible format, with class labels and bounding-box coordinates standardized for the detection task.

## Experimental Results

The proposed YOLOv8-based model was evaluated on four datasets: IP102, ArTaxOr, Weed Detection, and PlantDoc.

On IP102, the model achieved **73.7% mAP@50** across 97 pest classes. On ArTaxOr, it reached **87.7% mAP@50**, with an overall precision of 89.1%. For Weed Detection, the model achieved **73.7% mAP@50** and 74.2% recall. On PlantDoc, it obtained **40.5% mAP@50**.

Ablation studies showed that combining **CBAM, C3Ghost, and GhostConv** achieved the best detection performance on the IP102 experiments, reaching **61.8% mAP@50** and **75.5% recall**.
