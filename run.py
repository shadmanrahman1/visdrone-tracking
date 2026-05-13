"""
Antlings Internship — Phase 2 Technical Assessment
Drone Human Detection & Counting System
========================================
Tasks covered:
  Task 01 — Dataset Understanding & Preprocessing
  Task 02 — Model Training (YOLOv8s fine-tuned on VisDrone)
  Task 03 — Human & Car Detection with Human Counting
  Task 04 — Object Tracking with ByteTrack (Bonus)
  Task 05 — Evaluation & Visualization

Usage:
  python run.py                         # full run
  python run.py --skip-download         # dataset already present
  python run.py --skip-train            # use existing best.pt
  python run.py --model yolov8n         # smaller model if VRAM < 4 GB
  python run.py --video path/to/vid.mp4 # custom video for tracking
"""

import os, sys, argparse, shutil, random, collections, subprocess
from pathlib import Path

# ── All caches stay on F: ─────────────────────────────────────────────────
os.environ.update({
    "PIP_CACHE_DIR":       "F:/DevCache/pip",
    "TORCH_HOME":          "F:/DevCache/torch",
    "ULTRALYTICS_DIR":     "F:/DevCache/ultralytics",
    "MPLCONFIGDIR":        "F:/DevCache/matplotlib",
    "TMPDIR":              "F:/DevEnv/temp",
})

ROOT     = Path("F:/Skill_WORK/CODE/ANTLS")
DATA_DIR = ROOT / "data"
OUT_DIR  = ROOT / "outputs"
RUNS_DIR = ROOT / "runs"

# VisDrone category_id → YOLO class (only humans + car)
CAT_MAP     = {1: 0, 2: 1, 4: 2}   # pedestrian, people, car
CLASS_NAMES = {0: "pedestrian", 1: "person", 2: "car"}
COLORS_BGR  = {0: (50, 220, 50), 1: (50, 200, 255), 2: (50, 50, 255)}

KAGGLE_SLUG = "banuprasadb/visdrone-dataset"
RAW_BASE    = DATA_DIR / "raw/VisDrone_Dataset"  # actual unzipped folder name

SPLITS = {
    "train": RAW_BASE / "VisDrone2019-DET-train",
    "val":   RAW_BASE / "VisDrone2019-DET-val",
}


def banner(msg):
    print(f"\n{'─'*60}\n  {msg}\n{'─'*60}")


# ──────────────────────────────────────────────────────────────────────────
# STEP 0  Environment
# ──────────────────────────────────────────────────────────────────────────
def setup_env():
    banner("STEP 0 — Installing dependencies")
    subprocess.run(
        "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q",
        shell=True, check=False
    )
    subprocess.run(
        "pip install ultralytics opencv-python matplotlib pandas seaborn "
        "kaggle lapx tqdm pillow ipykernel -q",
        shell=True, check=True
    )
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  Device: {gpu}")


# ──────────────────────────────────────────────────────────────────────────
# STEP 1  Download dataset
# ──────────────────────────────────────────────────────────────────────────
def download():
    banner("STEP 1 — Downloading VisDrone dataset from Kaggle")
    raw = DATA_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # Accept kaggle.json from F:\DevEnv
    cfg = Path("F:/DevEnv/kaggle.json")
    if cfg.exists():
        os.environ["KAGGLE_CONFIG_DIR"] = str(cfg.parent)

    subprocess.run(
        f"kaggle datasets download -d {KAGGLE_SLUG} -p {raw} --unzip",
        shell=True, check=True
    )
    print(f"  ✅ Dataset downloaded to {raw}")


# ──────────────────────────────────────────────────────────────────────────
# TASK 01  Preprocess + EDA
# ──────────────────────────────────────────────────────────────────────────
def preprocess_and_eda():
    banner("TASK 01 — Preprocessing & EDA")
    from PIL import Image
    from tqdm import tqdm
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    import cv2

    splits = SPLITS  # use hardcoded paths from top of file

    if not any(p.exists() for p in splits.values()):
        print("  [ERROR] Dataset folders not found. Check data/raw/VisDrone_Dataset/")
        return

    all_labels = []  # (cls, w_norm, h_norm)

    for split, sdir in splits.items():
        img_src = sdir / "images"
        ann_src = sdir / "annotations"
        img_dst = DATA_DIR / "images" / split
        lbl_dst = DATA_DIR / "labels" / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        imgs = sorted(img_src.glob("*.jpg"))
        for ip in tqdm(imgs, desc=f"  [{split}]"):
            ap = ann_src / (ip.stem + ".txt")
            if not ap.exists():
                continue
            with Image.open(ip) as im:
                iw, ih = im.size
            lines = []
            for row in ap.read_text().splitlines():
                p = row.strip().split(",")
                if len(p) < 6:
                    continue
                x, y, w, h, cat = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[5])
                if cat not in CAT_MAP or w == 0 or h == 0:
                    continue
                cls = CAT_MAP[cat]
                cx = min(max((x + w/2)/iw, 0), 1)
                cy = min(max((y + h/2)/ih, 0), 1)
                nw = min(w/iw, 1)
                nh = min(h/ih, 1)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                if split == "train":
                    all_labels.append((cls, nw, nh))
            shutil.copy2(ip, img_dst / ip.name)
            (lbl_dst / (ip.stem + ".txt")).write_text("\n".join(lines))

    # ── EDA plots ─────────────────────────────────────────────────────────
    eda = OUT_DIR / "eda"
    eda.mkdir(parents=True, exist_ok=True)
    PLT_STYLE = dict(facecolor="#1a1a2e")
    AX_STYLE  = dict(facecolor="#16213e")
    TC = "white"

    # 1. Class distribution
    counts = collections.Counter(c for c, *_ in all_labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(PLT_STYLE["facecolor"])
    ax.set_facecolor(AX_STYLE["facecolor"])
    clrs = ["#00e676", "#00b0ff", "#ff1744"]
    bars = ax.bar([CLASS_NAMES[k] for k in sorted(counts)],
                  [counts[k] for k in sorted(counts)], color=clrs, edgecolor="#333")
    for b, v in zip(bars, [counts[k] for k in sorted(counts)]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+200,
                f"{v:,}", ha="center", color=TC, fontweight="bold")
    ax.set_title("Class Distribution — VisDrone Train Split", color=TC, pad=10)
    ax.tick_params(colors=TC)
    ax.set_ylabel("Instance Count", color=TC)
    [s.set_edgecolor("#555") for s in ax.spines.values()]
    plt.tight_layout()
    plt.savefig(eda/"01_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. BBox size heatmap (shows tiny object challenge)
    ws = np.array([w*100 for _, w, _ in all_labels])
    hs = np.array([h*100 for _, _, h in all_labels])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(PLT_STYLE["facecolor"])
    for ax in axes:
        ax.set_facecolor(AX_STYLE["facecolor"])
        ax.tick_params(colors=TC)
    axes[0].hist2d(ws, hs, bins=60, cmap="plasma")
    axes[0].set_title("BBox Size Heatmap (% of image)", color=TC)
    axes[0].set_xlabel("Width %", color=TC); axes[0].set_ylabel("Height %", color=TC)
    axes[1].hist(ws, bins=60, color="#00b0ff", alpha=0.8, label="width")
    axes[1].hist(hs, bins=60, color="#ff1744", alpha=0.6, label="height")
    axes[1].set_title("Width & Height Distribution", color=TC)
    axes[1].set_xlabel("% of image dimension", color=TC)
    axes[1].legend(facecolor="#1a1a2e", labelcolor=TC)
    fig.suptitle("⚠  Most objects < 2% image size — core tiny-object challenge",
                 color="#ffeb3b", fontsize=11)
    plt.tight_layout()
    plt.savefig(eda/"02_bbox_size_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Sample images with ground-truth boxes
    img_dir = DATA_DIR / "images/train"
    lbl_dir = DATA_DIR / "labels/train"
    sample_imgs = random.sample(sorted(img_dir.glob("*.jpg")), min(9, len(list(img_dir.glob("*.jpg")))))
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    fig.patch.set_facecolor("#0d0d1a")
    clr_map = {0:"#00e676", 1:"#00b0ff", 2:"#ff1744"}
    for ax, ip in zip(axes.flatten(), sample_imgs):
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        ih, iw = img.shape[:2]
        ax.imshow(img)
        lp = lbl_dir / (ip.stem + ".txt")
        if lp.exists():
            for ln in lp.read_text().splitlines():
                p = ln.split()
                if len(p) == 5:
                    cls, cx, cy, w, h = int(p[0]), *map(float, p[1:])
                    x1 = (cx-w/2)*iw; y1 = (cy-h/2)*ih
                    rect = mpatches.Rectangle((x1,y1), w*iw, h*ih,
                           linewidth=1, edgecolor=clr_map[cls], facecolor="none")
                    ax.add_patch(rect)
        ax.set_title(ip.name[:22], color=TC, fontsize=7)
        ax.axis("off")
    legend_patches = [mpatches.Patch(color=clr_map[i], label=CLASS_NAMES[i]) for i in range(3)]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3,
               facecolor="#1a1a2e", labelcolor=TC, fontsize=10)
    fig.suptitle("VisDrone — Sample Images with Ground Truth Annotations", color=TC, fontsize=13)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(eda/"03_sample_annotations.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"\n  ✅ EDA plots saved to {eda}")
    print(f"     Total train instances: {len(all_labels):,}")
    for k in sorted(counts):
        print(f"       {CLASS_NAMES[k]}: {counts[k]:,}")


# ──────────────────────────────────────────────────────────────────────────
# TASK 02  Train YOLOv8
# ──────────────────────────────────────────────────────────────────────────
def train(model_name, epochs, imgsz, batch):
    banner("TASK 02 — Training YOLOv8")
    from ultralytics import YOLO
    model = YOLO(f"{model_name}.pt")
    model.train(
        data        = str(ROOT / "data.yaml"),
        epochs      = epochs,
        imgsz       = imgsz,
        batch       = batch,
        workers     = 4,
        project     = str(RUNS_DIR),
        name        = "train",
        exist_ok    = True,
        device      = 0,
        amp         = True,       # Mixed precision — halves VRAM on RTX 3050
        cache       = False,
        patience    = 15,
        save_period = 10,
        plots       = True,
        # Augmentation tuned for tiny aerial objects
        degrees     = 5.0,
        translate   = 0.1,
        scale       = 0.5,
        fliplr      = 0.5,
        mosaic      = 1.0,
    )
    best = RUNS_DIR / "train/weights/best.pt"
    print(f"  ✅ Best weights: {best}")
    return best


# ──────────────────────────────────────────────────────────────────────────
# TASK 03  Detection + Human Counting
# ──────────────────────────────────────────────────────────────────────────
def detect_and_count(weights: Path):
    banner("TASK 03 — Detection & Human Counting")
    import cv2
    from ultralytics import YOLO
    model   = YOLO(str(weights))
    src     = DATA_DIR / "images/val"
    dst     = OUT_DIR / "predictions"
    dst.mkdir(parents=True, exist_ok=True)

    imgs = sorted(src.glob("*.jpg"))[:60]
    for ip in imgs:
        frame = cv2.imread(str(ip))
        res   = model.predict(frame, conf=0.25, verbose=False)[0]

        counts = {}
        for box in res.boxes:
            c = int(box.cls.item())
            counts[c] = counts.get(c, 0) + 1

        ann = res.plot()
        total_humans = counts.get(0, 0) + counts.get(1, 0)

        # Count overlay — clean, readable
        overlay = ann.copy()
        cv2.rectangle(overlay, (0, 0), (260, 110), (15, 15, 30), -1)
        cv2.addWeighted(overlay, 0.7, ann, 0.3, 0, ann)
        cv2.putText(ann, f"Pedestrians: {counts.get(0,0)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS_BGR[0], 2)
        cv2.putText(ann, f"Persons:     {counts.get(1,0)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS_BGR[1], 2)
        cv2.putText(ann, f"Cars:        {counts.get(2,0)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS_BGR[2], 2)
        cv2.putText(ann, f"Total Humans: {total_humans}", (10, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        cv2.imwrite(str(dst / ip.name), ann)

    print(f"  ✅ {len(imgs)} annotated images → {dst}")


# ──────────────────────────────────────────────────────────────────────────
# TASK 04  ByteTrack Tracking (Bonus)
# ──────────────────────────────────────────────────────────────────────────
def track(weights: Path, video_src: str | None):
    banner("TASK 04 — ByteTrack Object Tracking (Bonus)")
    import cv2
    from collections import defaultdict
    from ultralytics import YOLO

    # Build proxy clip from val images if no video given
    if not video_src:
        imgs = sorted((DATA_DIR / "images/val").glob("*.jpg"))[:150]
        if not imgs:
            print("  [SKIP] No val images found.")
            return
        sample = cv2.imread(str(imgs[0]))
        h, w   = sample.shape[:2]
        clip   = OUT_DIR / "val_clip.mp4"
        wri    = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 8, (w, h))
        for ip in imgs:
            wri.write(cv2.imread(str(ip)))
        wri.release()
        video_src = str(clip)
        print(f"  Built proxy clip from {len(imgs)} val images")

    model   = YOLO(str(weights))
    dst     = OUT_DIR / "tracking"
    dst.mkdir(parents=True, exist_ok=True)
    cap     = cv2.VideoCapture(video_src)
    W       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps     = cap.get(cv2.CAP_PROP_FPS) or 8
    out_vid = dst / "tracked_output.mp4"
    writer  = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    history = defaultdict(list)
    TRAIL   = 30

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res    = model.track(frame, conf=0.25, tracker="bytetrack.yaml",
                              persist=True, verbose=False)[0]
        counts = {}

        if res.boxes.id is not None:
            for tid, cls, xyxy in zip(res.boxes.id.int().tolist(),
                                       res.boxes.cls.int().tolist(),
                                       res.boxes.xyxy.tolist()):
                x1, y1, x2, y2 = map(int, xyxy)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                col    = COLORS_BGR.get(cls, (200, 200, 200))

                history[tid].append((cx, cy))
                if len(history[tid]) > TRAIL:
                    history[tid].pop(0)
                for i in range(1, len(history[tid])):
                    cv2.line(frame, history[tid][i-1], history[tid][i], col, 2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"{CLASS_NAMES.get(cls, cls)} #{tid}",
                            (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
                counts[cls] = counts.get(cls, 0) + 1

        total_humans = counts.get(0, 0) + counts.get(1, 0)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, 120), (15, 15, 30), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        y = 28
        for cid, name in CLASS_NAMES.items():
            cv2.putText(frame, f"{name}: {counts.get(cid,0)}", (8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS_BGR[cid], 2)
            y += 28
        cv2.putText(frame, f"Total Humans: {total_humans}", (8, y+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        writer.write(frame)

    cap.release(); writer.release()
    print(f"  ✅ Tracked video → {out_vid}")


# ──────────────────────────────────────────────────────────────────────────
# TASK 05  Evaluation summary
# ──────────────────────────────────────────────────────────────────────────
def evaluate(weights: Path):
    banner("TASK 05 — Evaluation")
    from ultralytics import YOLO
    model   = YOLO(str(weights))
    metrics = model.val(data=str(ROOT / "data.yaml"), verbose=True,
                        project=str(OUT_DIR / "metrics"), name="val_run", exist_ok=True)
    mp  = metrics.box.mp
    mr  = metrics.box.mr
    map50    = metrics.box.map50
    map5095  = metrics.box.map
    print(f"\n  Precision:   {mp:.4f}")
    print(f"  Recall:      {mr:.4f}")
    print(f"  mAP@50:      {map50:.4f}")
    print(f"  mAP@50-95:   {map5095:.4f}")
    print(f"\n  ✅ Full metrics + curves saved to {OUT_DIR / 'metrics'}")


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────
def parse():
    p = argparse.ArgumentParser(description="Antlings Phase 2 — Drone Detection Pipeline")
    p.add_argument("--skip-download", action="store_true", help="Skip Kaggle download")
    p.add_argument("--skip-train",    action="store_true", help="Use existing best.pt")
    p.add_argument("--model",  default="yolov8s",  help="yolov8n/s/m (default: yolov8s)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz",  type=int, default=640)
    p.add_argument("--batch",  type=int, default=8,  help="8 for RTX 3050 4 GB")
    p.add_argument("--video",  default=None,         help="Video path for tracking demo")
    return p.parse_args()


if __name__ == "__main__":
    args = parse()

    setup_env()

    if not args.skip_download:
        download()

    preprocess_and_eda()   # Task 01

    weights = RUNS_DIR / "train/weights/best.pt"
    if not args.skip_train:
        weights = train(args.model, args.epochs, args.imgsz, args.batch)  # Task 02

    detect_and_count(weights)       # Task 03
    track(weights, args.video)      # Task 04 (bonus)
    evaluate(weights)               # Task 05

    banner("PIPELINE COMPLETE")
    print(f"""
  outputs/eda/               ← Task 01 visualizations
  outputs/predictions/       ← Task 03 detection + counting
  outputs/tracking/          ← Task 04 tracking video
  outputs/metrics/           ← Task 05 mAP, precision, recall
  runs/train/weights/best.pt ← trained model
""")
