"""
preprocess.py  —  Filter VisDrone 10-class YOLO labels → 3-class (pedestrian, people, car)
Labels are already normalized YOLO format. Just remap class IDs and drop others.

VisDrone original:  0=pedestrian, 1=people, 3=car  (we keep these)
Our output:         0=pedestrian, 1=person,  2=car
"""

import os, shutil, random, collections
from pathlib import Path
from tqdm import tqdm

os.environ["MPLCONFIGDIR"] = "F:/DevCache/matplotlib"

ROOT    = Path("F:/Skill_WORK/CODE/ANTLS")
RAW     = ROOT / "data/raw/VisDrone_Dataset"
OUT     = ROOT / "data"

# VisDrone class_id → our class_id  (None = skip)
REMAP = {0: 0, 1: 1, 3: 2}

SPLITS = {
    "train": RAW / "VisDrone2019-DET-train",
    "val":   RAW / "VisDrone2019-DET-val",
}


def process_split(split, src_dir):
    img_src = src_dir / "images"
    lbl_src = src_dir / "labels"
    img_dst = OUT / "images" / split
    lbl_dst = OUT / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    images = sorted(img_src.glob("*.jpg"))
    kept_labels = []

    for ip in tqdm(images, desc=f"  [{split}]"):
        lp = lbl_src / (ip.stem + ".txt")
        if not lp.exists():
            continue

        out_lines = []
        for line in lp.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            orig_cls = int(parts[0])
            if orig_cls not in REMAP:
                continue
            new_cls = REMAP[orig_cls]
            out_lines.append(f"{new_cls} {' '.join(parts[1:])}")
            kept_labels.append((new_cls, float(parts[3]), float(parts[4])))

        shutil.copy2(ip, img_dst / ip.name)
        (lbl_dst / (ip.stem + ".txt")).write_text("\n".join(out_lines))

    return kept_labels


if __name__ == "__main__":
    all_labels = []
    for split, src in SPLITS.items():
        print(f"\nProcessing {split}...")
        labels = process_split(split, src)
        all_labels.extend(labels if split == "train" else [])
        print(f"  Done — {len(labels):,} instances kept")

    # Quick stats
    counts = collections.Counter(c for c, *_ in all_labels)
    names  = {0: "pedestrian", 1: "person", 2: "car"}
    print("\n--- Train class distribution ---")
    for k in sorted(counts):
        print(f"  {names[k]}: {counts[k]:,}")
    print(f"\n✅ Preprocessing complete. Data ready at {OUT}")
