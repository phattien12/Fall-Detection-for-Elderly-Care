# 🚨 Fall Detection for Elderly Care

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?logo=yolo&logoColor=white" alt="YOLOv8"/>
  <img src="https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white" alt="CUDA"/>
  <img src="https://img.shields.io/badge/License-ODbL--1.0-blue" alt="License"/>
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab"/>
</p>

<p align="center">
  A real-time <b>Fall Detection</b> system for elderly care powered by <b>YOLOv8</b>.<br>
  Four model versions benchmarked: <b>YOLOv8n</b> → <b>YOLOv8s v2</b> → <b>YOLOv8s v3 (Heavy Aug)</b> → <b>YOLOv8m v4</b><br>
  Detects three states in real-time: <b>Fall Detected</b> | <b>Walking</b> | <b>Sitting</b>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Classes](#classes)
- [Pipeline](#pipeline)
- [Models](#models)
  - [v1: YOLOv8n — Baseline](#v1-yolov8n--baseline)
  - [v2: YOLOv8s — Larger Backbone](#v2-yolov8s--larger-backbone)
  - [v3: YOLOv8s — Heavy Augmentation](#v3-yolov8s--heavy-augmentation-best-speed)
  - [v4: YOLOv8m — Maximum Capacity](#v4-yolov8m--maximum-capacity-best-recall)
- [Evaluation Results](#evaluation-results)
- [Model Comparison](#model-comparison)
- [Installation](#installation)
- [Usage](#usage)
- [Inference](#inference)
- [Dependencies](#dependencies)
- [Hardware](#hardware)
- [Analysis & Insights](#analysis--insights)
- [Known Issues & Improvements](#known-issues--improvements)
- [References](#references)

---

## 🧭 Overview

This project builds a **fall detection** system for elderly care using **YOLOv8 Object Detection**. Four model versions are trained and compared following a progressive complexity strategy — from a lightweight nano baseline to a medium-scale model with aggressive augmentation.

| Version | Model | Epochs | Img Size | Batch | mAP50 | mAP50-95 |
|---------|-------|--------|----------|-------|-------|----------|
| **v1** | YOLOv8n | 30 | 640 | 8 | 0.838 | 0.599 |
| **v2** | YOLOv8s | 80 | 640 | 8 | 0.651 | 0.374 |
| **v3** | YOLOv8s + Heavy Aug | 100 | 640 | 8 | **0.853** | **0.595** |
| **v4** | YOLOv8m | 120 | 768 | 4 | 0.836 | 0.579 |

> **Best overall:** YOLOv8s v3 (Heavy Augmentation) — mAP50=**0.853**, mAP50-95=**0.595**, faster than YOLOv8m with comparable accuracy.

---

## 📁 Project Structure

```
fall-detection/
│
├── Fall detection for elderly care.ipynb    # Main notebook
│
├── datasets/
│   └── fall_dataset/
│       ├── images/
│       │   ├── train/     # 374 training images
│       │   └── val/       # 111 validation images
│       ├── labels/
│       │   ├── train/     # YOLO format labels (.txt)
│       │   └── val/
│       └── data.yaml      # Dataset config file
│
└── fall_detection/
    ├── yolov8n_fall/
    │   └── weights/
    │       ├── best.pt    # Best YOLOv8n checkpoint (mAP50=0.838)
    │       └── last.pt
    ├── yolov8s_upgrade_v2/
    │   └── weights/
    │       ├── best.pt    # Best YOLOv8s v2 checkpoint (mAP50=0.651)
    │       └── last.pt
    ├── yolov8s_upgrade_v3_aug/
    │   └── weights/
    │       ├── best.pt    # Best YOLOv8s v3 checkpoint (mAP50=0.853) ← BEST
    │       └── last.pt
    └── yolov8m_upgrade_v4/
        └── weights/
            ├── best.pt    # Best YOLOv8m checkpoint (mAP50=0.836)
            └── last.pt
```

---

## 📦 Dataset

**Source:** [Kaggle — Fall Detection Dataset (uttejkumarkandagatla)](https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset)

| Info | Value |
|------|-------|
| Training images | **374** |
| Validation images | **111** |
| Validation instances | **114** |
| Label format | YOLO (`.txt`) |
| Archive size | ~49.7 MB |
| License | ODbL-1.0 |

### Dataset Config (`data.yaml`)

```yaml
path: /content/datasets/fall_dataset

train: images/train
val:   images/val

names:
  0: Fall Detected
  1: Walking
  2: Sitting
```

### Label Format (YOLO)

Each `.txt` file corresponds to one image. Each line represents one object:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values are normalized to [0, 1] relative to image dimensions.

---

## 🏷️ Classes

| Class ID | Name | Description | BBox Color |
|----------|------|-------------|-----------|
| `0` | **Fall Detected** | Person falling or already on the ground | Red |
| `1` | **Walking** | Person walking or standing upright | Green |
| `2` | **Sitting** | Person sitting on a chair or surface | Blue |

> **Why include Walking and Sitting?** To reduce false positives — a person sitting on the floor could be misclassified as a fall if only two classes were used.

---

## ⚙️ Pipeline

```
Kaggle Dataset (~50MB)
        │
        ▼
  [Download & Extract]
  fall-detection-dataset.zip → fall_dataset/
        │
        ▼
  [Data Config]
  Create data.yaml (3 classes: Fall, Walking, Sitting)
        │
        ▼
  [Visualization]
  Preview 5 random training images to verify data integrity
        │
        ▼
  [Training — 4 Versions]
  ┌──────────────────────────────────────────────────────────────┐
  │ v1: YOLOv8n — 30 epochs, 640px, bs=8, auto optimizer        │
  ├──────────────────────────────────────────────────────────────┤
  │ v2: YOLOv8s — 80 epochs, 640px, bs=8, AdamW                 │
  ├──────────────────────────────────────────────────────────────┤
  │ v3: YOLOv8s — 100 epochs, 640px, bs=8, AdamW + Heavy Aug    │
  ├──────────────────────────────────────────────────────────────┤
  │ v4: YOLOv8m — 120 epochs, 768px, bs=4, AdamW + CosLR        │
  └──────────────────────────────────────────────────────────────┘
        │
        ▼
  [Validation]
  Evaluate best.pt on val set → P / R / mAP50 / mAP50-95
        │
        ▼
  [Inference]
  Predict on 12–15 random val images, visualize bounding boxes
```

---

## 🏗️ Models

### v1: YOLOv8n — Baseline

The smallest and fastest model, used as a **baseline** for comparison.

#### Architecture

```
YOLOv8n — Nano variant
├── Backbone: CSPDarknet (nano scale)
├── Neck:     PANet (Path Aggregation Network)
├── Head:     Detect (3 classes)
├── Params:   3,011,433
├── GFLOPs:   8.2
└── File size: 6.2 MB
```

#### Training Config

```python
model.train(
    data     = "data.yaml",
    epochs   = 30,
    imgsz    = 640,
    batch    = 8,
    device   = 0,
    workers  = 2,
    amp      = True,
    cache    = False,
    patience = 10,
    project  = "/content/fall_detection",
    name     = "yolov8n_fall"
)
```

#### Optimizer (auto-selected by Ultralytics)

```
AdamW(lr=0.001429, momentum=0.9)
Parameter groups:
  57 weight (decay=0.0)
  64 weight (decay=0.0005)
  63 bias   (decay=0.0)
```

#### Default Augmentation

```
Albumentations: Blur, MedianBlur, ToGray, CLAHE (each p=0.01)
Built-in YOLO:  Mosaic, RandomFlip, HSV jitter
close_mosaic=10 (mosaic disabled for last 10 epochs)
```

---

### v2: YOLOv8s — Larger Backbone

Upgraded to **YOLOv8s** (Small) with AdamW optimizer and 80 epochs.

#### Architecture

```
YOLOv8s — Small variant
├── Backbone: CSPDarknet (small scale)
├── Params:   11,136,761
├── GFLOPs:   28.7
└── File size: 22.5 MB
```

#### Training Config

```python
model_v2.train(
    data      = "data.yaml",
    epochs    = 80,
    imgsz     = 640,
    batch     = 8,
    device    = 0,
    optimizer = "AdamW",
    patience  = 20,
    project   = "/content/fall_detection",
    name      = "yolov8s_upgrade_v2"
)
```

**Key observation:** mAP50 = 0 for epochs 1–5 (model failed to learn early on). Stable learning only began from epoch 6 onward. Final performance was worse than v1 despite a larger backbone — indicating the need for more augmentation and a lower learning rate.

---

### v3: YOLOv8s — Heavy Augmentation (Best Speed)

Same YOLOv8s backbone, but with **aggressive augmentation**, **Cosine Annealing LR**, and **100 epochs**.

#### Training Config

```python
model_v3.train(
    data      = "data.yaml",
    epochs    = 100,
    imgsz     = 640,
    batch     = 8,

    # Optimizer
    optimizer = "AdamW",
    lr0       = 0.001,
    cos_lr    = True,        # Cosine Annealing LR scheduler

    # Color augmentation
    hsv_h = 0.02,            # Hue jitter ±2%
    hsv_s = 0.8,             # Saturation jitter ±80%
    hsv_v = 0.5,             # Brightness jitter ±50%

    # Geometric augmentation
    degrees   = 10.0,        # Random rotation ±10°
    translate = 0.15,        # Random translation ±15%
    scale     = 0.6,         # Random scale 40%–160%
    shear     = 2.0,         # Random shear ±2°

    fliplr    = 0.5,         # Horizontal flip probability 50%
    flipud    = 0.1,         # Vertical flip probability 10%

    # Advanced augmentation
    mosaic      = 1.0,       # Mosaic augmentation (always on)
    mixup       = 0.2,       # MixUp: blend 2 random images
    copy_paste  = 0.1,       # Copy-paste object augmentation

    close_mosaic = 15,       # Disable mosaic for last 15 epochs

    patience  = 30,
    project   = "/content/fall_detection",
    name      = "yolov8s_upgrade_v3_aug"
)
```

#### Cosine Annealing LR Schedule

```
lr(t) = lr_min + 0.5 × (lr_max - lr_min) × (1 + cos(π × t / T))
Decays smoothly from 0.001 → ~0.00001 over 100 epochs
```

#### MixUp Augmentation

```python
# Blend two random images with mixing ratio λ ~ Beta(α, α)
image_mixed = λ × image_1 + (1 - λ) × image_2
# Both sets of labels are retained for the blended image
```

#### Copy-Paste Augmentation

```python
# Randomly copy object instances from one image
# and paste them onto another image
# Increases instance diversity without new data collection
```

---

### v4: YOLOv8m — Maximum Capacity (Best Recall)

Largest model (**YOLOv8m**), highest resolution (**768×768**), longest training (**120 epochs**).

#### Architecture

```
YOLOv8m — Medium variant
├── Backbone: CSPDarknet (medium scale)
├── Params:   25,858,057
├── GFLOPs:   79.1
└── File size: 52.1 MB
```

#### Training Config

```python
model_v4.train(
    data      = "data.yaml",
    epochs    = 120,
    imgsz     = 768,         # Increased from 640 → 768
    batch     = 4,           # Reduced from 8 → 4 (VRAM constraint)

    # Optimizer
    optimizer    = "AdamW",
    lr0          = 0.001,
    lrf          = 0.01,     # Final LR = lr0 × lrf = 0.00001
    cos_lr       = True,
    weight_decay = 0.0005,

    # Moderate augmentation
    hsv_h = 0.015,
    hsv_s = 0.7,
    hsv_v = 0.4,
    degrees   = 10,
    translate = 0.15,
    scale     = 0.5,
    shear     = 2,
    fliplr    = 0.5,
    flipud    = 0.1,
    mosaic    = 1.0,
    mixup     = 0.15,        # Lighter than v3 (0.2 → 0.15)

    close_mosaic = 10,
    patience     = 40,

    project = "/content/fall_detection",
    name    = "yolov8m_upgrade_v4"
)
```

#### Optimizer

```
AdamW(lr=0.001, momentum=0.937)
Parameter groups:
  77 weight (decay=0.0)
  84 weight (decay=0.0005)
  83 bias   (decay=0.0)
```

---

## 📊 Evaluation Results

### Metrics Definition

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Precision (P)** | TP / (TP + FP) | Of all predicted falls, what fraction are correct |
| **Recall (R)** | TP / (TP + FN) | Of all real falls, what fraction the model detected |
| **mAP50** | Mean AP @ IoU=0.50 | Primary detection metric at 50% overlap threshold |
| **mAP50-95** | Mean AP @ IoU=0.50:0.95 | Stricter metric averaged over multiple IoU thresholds |

> **For medical applications like fall detection, Recall is more important than Precision** — missing a real fall is more dangerous than a false alarm.

---

### v1: YOLOv8n — Final Validation Results

```
==================================================
EVALUATION — YOLOv8n Baseline (30 epochs)
==================================================
         Class  Images  Instances      P       R   mAP50  mAP50-95
           all     111        114  0.782   0.739   0.838     0.599
 Fall Detected      72         72  0.929   0.915   0.962     0.680
       Walking      22         23  0.694   0.565   0.748     0.506
       Sitting      19         19  0.722   0.737   0.803     0.612

Speed:  0.3ms preprocess | 3.3ms inference | 3.0ms postprocess
Model:  3,006,233 params | 8.1 GFLOPs | 6.2 MB
```

#### Training Loss Curve

| Epoch | box_loss | cls_loss | dfl_loss | mAP50 | mAP50-95 |
|-------|----------|----------|----------|-------|----------|
| 1 | 1.135 | 2.624 | 1.372 | 0.557 | 0.330 |
| 5 | 1.297 | 1.918 | 1.484 | 0.440 | 0.248 |
| 10 | 1.209 | 1.637 | 1.418 | 0.733 | 0.452 |
| 15 | 1.130 | 1.413 | 1.353 | 0.686 | 0.421 |
| 20 | 1.073 | 1.194 | 1.315 | **0.824** | **0.549** |
| 25 | 0.831 | 0.939 | 1.208 | 0.817 | 0.575 |
| 30 | 0.728 | 0.790 | 1.117 | 0.824 | 0.595 |

> Epoch 20 achieved peak mAP50 (0.824) right before mosaic was disabled. The model stabilized in the final epochs.

---

### v2: YOLOv8s — Final Validation Results

```
==================================================
EVALUATION — YOLOv8s v2 (80 epochs)
==================================================
         Class  Images  Instances      P       R   mAP50  mAP50-95
           all     111        114  0.701   0.609   0.651     0.374
 Fall Detected      72         72  0.760   0.703   0.748     0.441
       Walking      22         23  0.835   0.439   0.635     0.360
       Sitting      19         19  0.509   0.684   0.569     0.321

Speed:  0.9ms preprocess | 4.6ms inference | 3.6ms postprocess
Model:  11,126,745 params | 28.4 GFLOPs | 22.5 MB
```

> Underperformed v1 despite a larger backbone. Root cause: default lr0=0.01 is too aggressive for AdamW on a small dataset, and default augmentation was insufficient.

---

### v3: YOLOv8s + Heavy Aug — Final Validation Results 🏆

```
==================================================
EVALUATION — YOLOv8s v3 Heavy Augmentation (100 epochs)
==================================================
         Class  Images  Instances      P       R   mAP50  mAP50-95
           all     111        114  0.855   0.777   0.853     0.595
 Fall Detected      72         72  0.983   0.812   0.968     0.679
       Walking      22         23  0.817   0.783   0.827     0.535
       Sitting      19         19  0.764   0.737   0.765     0.570

Speed:  0.5ms preprocess | 5.1ms inference | 3.8ms postprocess
Model:  11,126,745 params | 28.4 GFLOPs | 22.5 MB
```

#### Training Loss Curve (selected epochs)

| Epoch | box_loss | cls_loss | dfl_loss | mAP50 | mAP50-95 |
|-------|----------|----------|----------|-------|----------|
| 1 | 1.663 | 2.411 | 1.818 | 0.300 | 0.127 |
| 10 | 1.552 | 1.844 | 1.739 | 0.597 | 0.323 |
| 17 | 1.515 | 1.730 | 1.694 | 0.783 | 0.436 |
| 39 | 1.338 | 1.357 | 1.570 | 0.861 | 0.533 |
| 50 | 1.233 | 1.218 | 1.483 | 0.842 | 0.577 |
| 74 | 1.061 | 0.988 | 1.366 | 0.858 | 0.569 |
| 83 | 0.980 | 0.886 | 1.321 | **0.859** | **0.586** |
| 100 | 0.766 | 0.500 | 1.194 | 0.854 | 0.584 |

---

### v4: YOLOv8m — Final Validation Results

```
==================================================
EVALUATION — YOLOv8m v4 (120 epochs, 768px)
==================================================
         Class  Images  Instances      P       R   mAP50  mAP50-95
           all     111        114  0.757   0.844   0.836     0.579
 Fall Detected      72         72  0.942   0.917   0.964     0.645
       Walking      22         23  0.753   0.826   0.785     0.576
       Sitting      19         19  0.577   0.789   0.758     0.517

Speed:  0.7ms preprocess | 11.3ms inference | 2.1ms postprocess
Model:  25,841,497 params | 78.7 GFLOPs | 52.1 MB
```

#### Training Loss Curve (selected epochs)

| Epoch | box_loss | cls_loss | dfl_loss | mAP50 | mAP50-95 |
|-------|----------|----------|----------|-------|----------|
| 1 | 1.728 | 2.648 | 2.065 | 0.236 | 0.095 |
| 16 | 1.616 | 2.051 | 1.956 | 0.600 | 0.335 |
| 37 | 1.447 | 1.703 | 1.795 | 0.774 | 0.453 |
| 65 | 1.287 | 1.359 | 1.639 | 0.839 | 0.506 |
| 86 | 1.164 | 1.134 | 1.558 | 0.836 | 0.580 |
| 102 | 1.066 | 1.041 | 1.479 | 0.823 | 0.571 |
| 120 | 0.791 | 0.608 | 1.342 | 0.779 | 0.541 |

---

## 🏆 Model Comparison

### Overall Performance

| Model | Params | GFLOPs | Size | Inference | mAP50 | mAP50-95 | Fall P | Fall R |
|-------|--------|--------|------|-----------|-------|----------|--------|--------|
| **YOLOv8n v1** | 3.0M | 8.1 | 6.2 MB | **3.3ms** | 0.838 | 0.599 | 0.929 | 0.915 |
| YOLOv8s v2 | 11.1M | 28.4 | 22.5 MB | 4.6ms | 0.651 | 0.374 | 0.760 | 0.703 |
| **YOLOv8s v3** | 11.1M | 28.4 | 22.5 MB | 5.1ms | **0.853** | **0.595** | **0.983** | 0.812 |
| YOLOv8m v4 | 25.8M | 78.7 | 52.1 MB | 11.3ms | 0.836 | 0.579 | 0.942 | **0.917** |

### Per-class mAP50 Comparison

| Class | v1 (YOLOv8n) | v2 (YOLOv8s) | v3 (YOLOv8s+Aug) | v4 (YOLOv8m) |
|-------|-------------|-------------|-----------------|-------------|
| Fall Detected | 0.962 | 0.748 | **0.968** | 0.964 |
| Walking | 0.748 | 0.635 | **0.827** | 0.785 |
| Sitting | **0.803** | 0.569 | 0.765 | 0.758 |
| **Overall mAP50** | 0.838 | 0.651 | **0.853** | 0.836 |

### Deployment Recommendations

| Scenario | Recommended Model | Reason |
|----------|------------------|--------|
| **Edge device / Embedded camera** | YOLOv8n v1 | 6.2 MB, 3.3ms inference, mAP50=0.838 |
| **Server / Cloud real-time** | YOLOv8s v3 | Best mAP50, optimal speed-accuracy tradeoff |
| **High-accuracy / Safety-critical** | YOLOv8m v4 | Highest Fall Recall (0.917), fewest missed falls |

---

## 🚀 Installation

### 1. Setup Google Colab with GPU Runtime

Open the notebook in Google Colab → Runtime → Change runtime type → **T4 GPU**.

### 2. Install Dependencies

```bash
pip install ultralytics kaggle
```

### 3. Setup Kaggle API

```bash
# Upload kaggle.json from Kaggle Account → Settings → Create New Token
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 4. Download Dataset

```bash
mkdir -p /content/datasets
cd /content/datasets

kaggle datasets download -d uttejkumarkandagatla/fall-detection-dataset
unzip fall-detection-dataset.zip
```

### 5. Verify Dataset Structure

```
fall_dataset/
├── images/
│   ├── train/     # 374 images (.jpg / .png)
│   └── val/       # 111 images
└── labels/
    ├── train/     # 374 YOLO label files (.txt)
    └── val/       # 111 YOLO label files
```

### 6. Create `data.yaml`

```bash
cat > /content/datasets/fall_dataset/data.yaml << EOF
path: /content/datasets/fall_dataset
train: images/train
val:   images/val
names:
  0: Fall Detected
  1: Walking
  2: Sitting
EOF
```

---

## 💻 Usage

### Train YOLOv8n (Fastest Baseline)

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.train(
    data     = "/content/datasets/fall_dataset/data.yaml",
    epochs   = 30,
    imgsz    = 640,
    batch    = 8,
    device   = 0,
    amp      = True,
    patience = 10,
    project  = "/content/fall_detection",
    name     = "yolov8n_fall"
)
```

### Train YOLOv8s v3 (Best mAP50)

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")
results = model.train(
    data         = "/content/datasets/fall_dataset/data.yaml",
    epochs       = 100,
    imgsz        = 640,
    batch        = 8,
    device       = 0,
    amp          = True,
    optimizer    = "AdamW",
    lr0          = 0.001,
    cos_lr       = True,
    # Heavy augmentation
    hsv_h=0.02,   hsv_s=0.8,   hsv_v=0.5,
    degrees=10.0, translate=0.15, scale=0.6, shear=2.0,
    fliplr=0.5,   flipud=0.1,
    mosaic=1.0,   mixup=0.2,   copy_paste=0.1,
    close_mosaic = 15,
    patience     = 30,
    project      = "/content/fall_detection",
    name         = "yolov8s_v3_aug"
)
```

### Train YOLOv8m v4 (Highest Recall)

```python
from ultralytics import YOLO

model = YOLO("yolov8m.pt")
results = model.train(
    data         = "/content/datasets/fall_dataset/data.yaml",
    epochs       = 120,
    imgsz        = 768,
    batch        = 4,
    device       = 0,
    amp          = True,
    optimizer    = "AdamW",
    lr0          = 0.001,
    lrf          = 0.01,
    cos_lr       = True,
    weight_decay = 0.0005,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=10,  translate=0.15, scale=0.5, shear=2,
    fliplr=0.5,  flipud=0.1,
    mosaic=1.0,  mixup=0.15,
    close_mosaic = 10,
    patience     = 40,
    project      = "/content/fall_detection",
    name         = "yolov8m_v4"
)
```

---

## 🔍 Inference

### Single Image Prediction

```python
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Load best model
model = YOLO("/content/fall_detection/yolov8s_upgrade_v3_aug/weights/best.pt")

# Run inference
results = model.predict(
    source  = "your_image.jpg",
    conf    = 0.25,     # Confidence threshold
    verbose = False
)

# Visualize annotated result
annotated = results[0].plot()
annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 8))
plt.imshow(annotated)
plt.axis("off")
plt.title("Fall Detection Result")
plt.show()

# Access prediction details
for box in results[0].boxes:
    cls_id     = int(box.cls)
    conf       = float(box.conf)
    class_name = model.names[cls_id]
    xyxy       = box.xyxy[0].tolist()
    print(f"[{class_name}] conf={conf:.2f} | bbox={xyxy}")
```

### Batch Inference on Validation Set

```python
import os, random, cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

model    = YOLO("/content/fall_detection/yolov8s_upgrade_v3_aug/weights/best.pt")
test_dir = "/content/datasets/fall_dataset/images/val"

all_images = [f for f in os.listdir(test_dir)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]
sample = random.sample(all_images, min(15, len(all_images)))

cols = 3
rows = (len(sample) + cols - 1) // cols
plt.figure(figsize=(18, rows * 6))

for idx, img_name in enumerate(sample):
    img_path  = os.path.join(test_dir, img_name)
    results   = model.predict(source=img_path, conf=0.25, verbose=False)
    annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)
    plt.subplot(rows, cols, idx + 1)
    plt.imshow(annotated)
    plt.title(img_name, fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()
```

### Video / Real-time Webcam Stream

```python
from ultralytics import YOLO

model = YOLO("/content/fall_detection/yolov8s_upgrade_v3_aug/weights/best.pt")

# Run on a video file
model.predict(source="video.mp4", conf=0.3, save=True)

# Real-time webcam stream with alert
results = model.predict(source=0, stream=True, conf=0.3)
for r in results:
    if any(int(b.cls) == 0 for b in r.boxes):
        print("⚠️  FALL DETECTED — Alert triggered!")
```

### Evaluate on Validation Set

```python
from ultralytics import YOLO

model   = YOLO("/content/fall_detection/yolov8s_upgrade_v3_aug/weights/best.pt")
metrics = model.val()

print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `ultralytics` | YOLOv8 training, inference, and evaluation framework |
| `torch` | Deep learning backend |
| `torchvision` | Image transformation utilities |
| `opencv-python` | Image I/O and annotation rendering |
| `matplotlib` | Results visualization |
| `numpy` | Numerical array operations |
| `kaggle` | Dataset download via Kaggle API |
| `albumentations` | Advanced augmentation pipeline (auto-used by Ultralytics) |

```bash
# Single install command — ultralytics pulls all required dependencies
pip install ultralytics kaggle
```

---

## 🖥️ Hardware

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA Tesla T4 (14,913 MiB VRAM) |
| **CUDA** | 13.0 |
| **Driver** | 580.82.07 |
| **PyTorch** | 2.10.0+cu128 |
| **Ultralytics** | 8.4.48 |
| **Platform** | Google Colab |

### Training Time Summary

| Model | Epochs | Time/Epoch | Total Time |
|-------|--------|-----------|------------|
| YOLOv8n v1 | 30 | ~7–11s | **~4.6 min** |
| YOLOv8s v2 | 80 | ~9–10s | **~13 min** |
| YOLOv8s v3 | 100 | ~10s | **~19 min** |
| YOLOv8m v4 | 120 | ~23s | **~77 min** |

### GPU Memory Usage

| Model | Config | GPU Memory |
|-------|--------|-----------|
| YOLOv8n | bs=8, 640px | ~1.37 GB |
| YOLOv8s | bs=8, 640px | ~2.71–2.80 GB |
| YOLOv8m | bs=4, 768px | ~3.60 GB |

---

## 🔍 Analysis & Insights

### Why did v2 (YOLOv8s) underperform v1 (YOLOv8n)?

| Root Cause | Details |
|------------|---------|
| **Learning rate too high** | v2 used default lr0=0.01; v3 reduced it to lr0=0.001 (10× lower) |
| **Insufficient augmentation** | Default augmentation is inadequate for a 374-image dataset |
| **Larger model needs more epochs** | 80 epochs was not enough for YOLOv8s to converge |
| **Zero mAP in early epochs** | mAP=0 for epochs 1–5 wasted early training capacity |

### Why did v3 outperform all others?

Heavy augmentation proved to be the decisive factor on this small dataset:

- **MixUp (0.2) + Copy-Paste (0.1)** dramatically increased sample diversity without collecting new data
- **lr0=0.001 + CosineAnnealingLR** produced smooth, stable learning rate decay avoiding late-stage oscillation
- **patience=30** allowed the model to push through local minima instead of stopping prematurely
- **close_mosaic=15** provided fine-grained feature learning in the final training phase

### Why did v4 (YOLOv8m) not surpass v3?

- **Dataset too small (374 images):** a 25.8M-parameter model is prone to overfitting on this scale
- **768px + batch=4:** fewer gradient updates per epoch introduce noisier optimization
- **120 epochs still insufficient** for a medium model to fully converge on limited data
- **However, v4 achieves the highest Fall Recall (0.917)** — it misses fewer real falls than any other model

### Fall Detection: Precision vs. Recall Trade-off

```
v1:  Fall P=0.929, R=0.915  → Well-balanced, strong all-around
v3:  Fall P=0.983, R=0.812  → Very high precision, fewer false alarms
v4:  Fall P=0.942, R=0.917  → Highest recall, fewest missed falls
```

**For safety-critical medical deployment:** v4 or v1 are preferable due to higher Recall — missing a real fall event is far more dangerous than a false alarm triggering a check.

### Mosaic Closing Effect

In both v3 and v4, disabling mosaic augmentation (`close_mosaic`) caused:

- A **sudden drop in training loss** (the model was no longer trained on harder composite images)
- A **gradual increase in mAP** stability
- The model began learning finer, class-specific features instead of compositional patterns

---

## ⚠️ Known Issues & Improvements

### Current Limitations

| Issue | Description | Severity |
|-------|-------------|----------|
| Small training dataset | 374 training images is limited; large models risk overfitting | High |
| No dedicated test set | All evaluation is on the validation set; generalization is untested | Medium |
| No temporal tracking | Per-frame detection only; no confirmation across time | Medium |
| Missing temporal context | A fall is a dynamic event; a single frame may be ambiguous | High |
| Class imbalance | Sitting class has only 19 val instances; metrics are unstable | Medium |

### Proposed Improvements

**Data:**
- [ ] Collect more images, especially for `Sitting` and `Walking` classes
- [ ] Apply additional augmentations: random crop, cutout, grid distortion
- [ ] Add background-only (no-person) negative samples to reduce false positives
- [ ] Incorporate video data to exploit temporal motion cues

**Model:**
- [ ] Add **multi-object tracking** (BotSort / ByteTrack) to confirm falls across frames
- [ ] Experiment with **YOLOv8-Pose** to use skeleton keypoints instead of bounding boxes
- [ ] Export to **ONNX / TensorRT** for faster deployment on edge hardware
- [ ] Benchmark **YOLOv9 / YOLOv10 / RT-DETR** for potential accuracy gains

**Training:**
- [ ] Apply **class-weighted loss** to handle the Fall / Sitting imbalance
- [ ] Implement **K-Fold cross-validation** given the small dataset size
- [ ] Try **progressive resizing** (start at 320px, increase to 640px)
- [ ] Fine-tune from a model pretrained on human-centric detection tasks

**Deployment:**
- [ ] Build a real-time alert system (Telegram / SMS / push notification) on fall detection
- [ ] Integrate with IP cameras via **RTSP stream**
- [ ] Deploy on edge devices such as **NVIDIA Jetson Nano** or **Raspberry Pi + Coral TPU**
- [ ] Add a configurable confidence threshold UI for caregivers

---

## 📖 References

- **YOLOv8:** Jocher et al. (2023) — [Ultralytics YOLOv8 GitHub](https://github.com/ultralytics/ultralytics)
- **MixUp:** Zhang et al. (2017) — *mixup: Beyond Empirical Risk Minimization* (ICLR 2018)
- **Copy-Paste Aug:** Ghiasi et al. (2021) — *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation* (CVPR 2021)
- **Cosine Annealing LR:** Loshchilov & Hutter (2016) — *SGDR: Stochastic Gradient Descent with Warm Restarts* (ICLR 2017)
- **AdamW:** Loshchilov & Hutter (2017) — *Decoupled Weight Decay Regularization* (ICLR 2019)
- **Dataset:** [Fall Detection Dataset @ Kaggle — uttejkumarkandagatla](https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset)
- **Albumentations:** [albumentations.ai](https://albumentations.ai/)
- **ODbL License:** [Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/)

---

## 📄 License

**Dataset:** [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/)  
**Code:** MIT License

---

<p align="center">
  Made with ❤️ for Elderly Safety | Google Colab + YOLOv8 + PyTorch<br>
  <b>YOLOv8n</b> → <b>YOLOv8s</b> → <b>YOLOv8s + Heavy Aug</b> → <b>YOLOv8m</b>
</p>