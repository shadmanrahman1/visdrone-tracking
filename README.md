# VisDrone Tracking Pipeline - Antlings Internship Assessment

A high-performance computer vision pipeline for drone-based human detection and multi-object tracking, built for the Antlings AI/ML Internship Technical Assessment.

## 🎯 Project Overview

This project implements an end-to-end aerial object detection and tracking system using **YOLOv8s** and **ByteTrack**, fine-tuned on the challenging VisDrone dataset. It specifically targets the detection of `pedestrians`, `people`, and `cars` in high-altitude, dense-crowd scenarios.

### Core Features:
- **Zero-C Drive Local Setup**: Fully configured to run in isolated local environments (`F:` drive caching) bypassing system defaults.
- **Automated Preprocessing**: Custom scripts to normalize VisDrone 10-class YOLO format into a targeted 3-class structure.
- **Memory-Optimized Training**: Fine-tuned YOLOv8s utilizing Automatic Mixed Precision (AMP) and optimized batching to fit within a 4GB VRAM constraint (RTX 3050).
- **Persistent Multi-Object Tracking**: Integration of ByteTrack for stable identity assignment across sparsely sampled aerial frames.
- **Automated Metric Evaluation**: Generation of Precision-Recall curves, confusion matrices, and mAP scoring.

## 📊 Evaluation Metrics

The model achieved highly competitive results given the tiny-object nature of the VisDrone dataset:

*   **mAP@50:** `0.539`
*   **mAP@50-95:** `0.292`
*   **Precision:** `0.853`
*   **Recall:** `0.664`

*(Evaluated on YOLOv8s over 50 epochs)*

## 🛠️ Technology Stack
*   **Deep Learning Framework**: PyTorch 2.5.1 (CUDA 12.1)
*   **Computer Vision**: Ultralytics YOLOv8, OpenCV
*   **Tracking**: ByteTrack
*   **Data Manipulation**: Pandas, NumPy, Matplotlib

## 🚀 Quick Start Pipeline

The entire pipeline is orchestrated through a single modular script `run.py`.

```bash
# 1. Setup Virtual Environment
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run Full Pipeline (EDA -> Train -> Detect -> Track -> Eval)
python run.py
```

## 📁 Repository Structure

```text
visdrone-tracking/
├── outputs/            # Tracking videos, EDA plots, and metrics
├── preprocess.py       # VisDrone 10-class to 3-class fast filter
├── run.py              # Main execution pipeline
├── data.yaml           # YOLO dataset configuration
├── requirements.txt    # Pinned dependencies
└── README.md
```
*(Note: `data/`, `runs/`, and raw prediction images are excluded from version control due to size constraints).*

## 💡 Key Architectural Decisions

1. **Model Selection (YOLOv8s)**: Chosen for the optimal balance between inference speed and accuracy, which is critical for small object detection on edge devices or low-VRAM GPUs.
2. **Class Filtering**: Reduced the original 10 VisDrone classes down to 3 (`pedestrian`, `person`, `car`) to focus the model's capacity on the assessment's core objective (Human Counting).
3. **Tracking Codec Fallbacks**: Implemented multi-codec fallback (`avc1`, `H264`, `mp4v`, `XVID`) to ensure video output reliability across different operating systems.
