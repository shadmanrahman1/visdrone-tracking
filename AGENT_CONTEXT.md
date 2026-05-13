# MASTER CONTEXT — Antlings Drone Detection Project
# Read this ENTIRE file before writing any code.
# Do NOT deviate from the paths, class names, or structure defined here.

## Project
Antlings Internship Phase 2 — Drone Human Detection & Counting
Deadline: May 16, 2026, 11:59 PM

## Absolute Paths (never use C: drive)
- Project root:   F:\Skill_WORK\CODE\ANTLS\
- Data:           F:\Skill_WORK\CODE\ANTLS\data\
- Outputs:        F:\Skill_WORK\CODE\ANTLS\outputs\
- Training runs:  F:\Skill_WORK\CODE\ANTLS\runs\
- Venv:           F:\DevEnv\venvs\antls\
- pip cache:      F:\DevCache\pip\
- torch cache:    F:\DevCache\torch\
- matplotlib cfg: F:\DevCache\matplotlib\

## Environment
- Python: 3.13.5
- GPU: NVIDIA RTX 3050 Laptop, 4 GB VRAM
- CUDA: 12.1
- torch: cuda build (installed via https://download.pytorch.org/whl/cu121)
- Key packages: ultralytics>=8.3.0, opencv-python, matplotlib, pandas, kaggle, lapx

## Dataset
- Name: VisDrone 2019 DET
- Kaggle slug: banuprasadb/visdrone-dataset
- Raw location after download: F:\Skill_WORK\CODE\ANTLS\data\raw\
- After preprocessing:
    F:\Skill_WORK\CODE\ANTLS\data\images\train\   (.jpg)
    F:\Skill_WORK\CODE\ANTLS\data\images\val\     (.jpg)
    F:\Skill_WORK\CODE\ANTLS\data\labels\train\   (.txt YOLO format)
    F:\Skill_WORK\CODE\ANTLS\data\labels\val\     (.txt YOLO format)

## VisDrone Annotation Format (raw)
Each line: x, y, w, h, score, category_id, truncation, occlusion
Category mapping (only these 3 kept):
  category_id 1 → class 0 (pedestrian)
  category_id 2 → class 1 (person)
  category_id 4 → class 2 (car)
  All other category_ids → SKIP

## YOLO Label Format (output of preprocessing)
Each line: class_id cx cy w h   (all values normalized 0.0–1.0)

## data.yaml (already exists at project root)
path: F:/Skill_WORK/CODE/ANTLS/data
train: images/train
val:   images/val
nc: 3
names: {0: pedestrian, 1: person, 2: car}

## Class Colors (BGR for OpenCV)
pedestrian (0): (50, 220, 50)   # green
person     (1): (50, 200, 255)  # yellow
car        (2): (50, 50, 255)   # red

## Main Entry Point
File: F:\Skill_WORK\CODE\ANTLS\run.py
- Already exists with full pipeline skeleton
- Tasks are labelled as comments: # TASK 01, # TASK 02, etc.

## Assessment Tasks (map code to these exactly)
- Task 01: Dataset Understanding & Preprocessing (20%)
- Task 02: Model Training — YOLOv8s fine-tune (30%)
- Task 03: Detection + Human Counting with overlay (20%)
- Task 04: ByteTrack Tracking — BONUS
- Task 05: Evaluation — mAP50, mAP50-95, precision, recall (15%)

## Training Config (tuned for RTX 3050 4 GB)
model:    yolov8s
epochs:   50
imgsz:    640
batch:    8
amp:      True    ← MUST be True to fit in 4 GB
cache:    False
patience: 15
device:   0

## Output Structure
outputs/
  eda/              ← Task 01 plots (class_dist, bbox_heatmap, sample_annotations)
  predictions/      ← Task 03 annotated images
  tracking/         ← Task 04 tracked_output.mp4
  metrics/          ← Task 05 val metrics

## Rules for Code Generation
1. Every script sets these env vars at the top before any imports:
   os.environ["TORCH_HOME"]    = "F:/DevCache/torch"
   os.environ["MPLCONFIGDIR"] = "F:/DevCache/matplotlib"
   os.environ["TMPDIR"]       = "F:/DevEnv/temp"

2. All Path() objects use forward slashes: Path("F:/Skill_WORK/CODE/ANTLS/...")

3. matplotlib backend is always "Agg" (no display): matplotlib.use("Agg")

4. Never hardcode C:\ paths anywhere.

5. Model predictions use conf=0.25 as default threshold.

6. Count overlay format on every output image:
   Line 1: "Pedestrians: N"
   Line 2: "Persons:     N"
   Line 3: "Cars:        N"
   Line 4: "Total Humans: N"   ← humans = pedestrians + persons

7. ByteTrack is called via: model.track(..., tracker="bytetrack.yaml", persist=True)

## What NOT to do
- Do NOT install packages globally — always assume venv is active
- Do NOT use plt.show() — always save to file
- Do NOT use imgsz > 640 (will OOM on 4 GB VRAM)
- Do NOT create new files outside the structure above
- Do NOT use relative imports — use absolute Path() from ROOT
