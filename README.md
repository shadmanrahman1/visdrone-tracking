# VisDrone Tracking Pipeline — Antlings Internship Assessment

A high-performance computer vision pipeline for drone-based human detection and multi-object tracking, built for the Antlings AI/ML Internship Technical Assessment.

## 🎯 Project Overview

This project implements an end-to-end aerial object detection and tracking system using **YOLOv8s** and **ByteTrack**, fine-tuned on the challenging VisDrone dataset. It specifically targets the detection of `pedestrians`, `people`, and `cars` in high-altitude, dense-crowd scenarios.

### Core Features
- **Automated Preprocessing** — Converts VisDrone 10-class annotations into a targeted 3-class YOLO format.
- **Memory-Optimized Training** — Fine-tuned YOLOv8s with Automatic Mixed Precision (AMP) to fit within a 4 GB VRAM constraint (RTX 3050 Laptop).
- **Per-Class Human Counting** — Real-time HUD overlay showing pedestrian, person, and car counts per frame.
- **ByteTrack Multi-Object Tracking** — Persistent ID assignment with fading motion trails across aerial frames.
- **Full Evaluation Suite** — Precision-Recall curves, confusion matrices, and mAP scoring generated automatically.

---

## 📊 Evaluation Metrics

Evaluated on YOLOv8s fine-tuned for 50 epochs on VisDrone val split:

| Metric | Value |
|---|---|
| **mAP@50** | **0.539** |
| mAP@50-95 | 0.292 |
| Precision | 0.853 |
| Recall | 0.664 |

> VisDrone is one of the hardest aerial detection benchmarks due to extreme object density and tiny object sizes. mAP@50 of 0.539 with YOLOv8s is competitive with published results on this dataset.

---

## 🖼️ Detection Samples (Task 03)

Annotated validation images with per-class bounding boxes and live human count overlay:

<p align="center">
  <img src="outputs/samples/detection/detection_sample_1.jpg" width="49%"/>
  <img src="outputs/samples/detection/detection_sample_2.jpg" width="49%"/>
</p>
<p align="center">
  <img src="outputs/samples/detection/detection_sample_3.jpg" width="49%"/>
  <img src="outputs/samples/detection/detection_sample_4.jpg" width="49%"/>
</p>

---

## 🎯 ByteTrack Tracking Samples (Task 04)

Persistent ID tracking with fading motion trails. Green = Pedestrian, Cyan = Person, Red = Car:

<p align="center">
  <img src="outputs/samples/tracking/tracking_sample_1.jpg" width="49%"/>
  <img src="outputs/samples/tracking/tracking_sample_2.jpg" width="49%"/>
</p>
<p align="center">
  <img src="outputs/samples/tracking/tracking_sample_3.jpg" width="49%"/>
  <img src="outputs/samples/tracking/tracking_sample_4.jpg" width="49%"/>
</p>

---

## 📈 EDA & Metrics (Tasks 01 & 05)

<p align="center">
  <img src="outputs/eda/01_class_distribution.png" width="49%"/>
  <img src="outputs/eda/02_bbox_heatmap.png" width="49%"/>
</p>
<p align="center">
  <img src="outputs/metrics/eval/BoxPR_curve.png" width="49%"/>
  <img src="outputs/metrics/eval/confusion_matrix_normalized.png" width="49%"/>
</p>

---

## 🛠️ Technology Stack

| Component | Library / Tool |
|---|---|
| Object Detection | Ultralytics YOLOv8s |
| Deep Learning | PyTorch 2.5.1 + CUDA 12.1 |
| Multi-Object Tracking | ByteTrack |
| Video Processing | OpenCV |
| Data Analysis | Pandas, NumPy, Matplotlib |
| Dataset | VisDrone2019-DET |

---

## 🚀 Quick Start

```bash
# 1. Clone and setup environment
git clone https://github.com/shadmanrahman1/visdrone-tracking.git
cd visdrone-tracking
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Add your Kaggle API token
# Place kaggle.json in the project root

# 3. Run the full pipeline
python run.py
# Runs: Download → Preprocess → Train → Detect → Track → Evaluate
```

---

## 📁 Repository Structure

```
visdrone-tracking/
├── outputs/
│   ├── eda/              # Task 01: Class distribution & bbox heatmaps
│   ├── metrics/          # Task 05: PR curves, confusion matrix
│   └── samples/
│       ├── detection/    # Task 03: Annotated detection samples
│       └── tracking/     # Task 04: ByteTrack frame samples
├── preprocess.py         # VisDrone → 3-class YOLO converter
├── run.py                # End-to-end pipeline orchestrator
├── data.yaml             # YOLO dataset configuration
└── requirements.txt
```

> `data/`, `runs/` (model weights), and bulk output images are excluded via `.gitignore` due to size.

---

## 💡 Key Architectural Decisions

1. **YOLOv8s over YOLOv8n/m** — Optimal accuracy-speed tradeoff for 4 GB VRAM. Larger models caused OOM errors.
2. **3-class filtering** — Reduced 10 VisDrone classes to `pedestrian`, `person`, `car` to focus model capacity on the human counting objective.
3. **AMP training** — Automatic Mixed Precision halved VRAM usage with no meaningful accuracy loss.
4. **ByteTrack** — Chosen over DeepSORT for its speed advantage; no re-ID network required, runs efficiently on CPU for the tracking head.