"""
Phase 2: Build YOLO directory layout and write data.yaml.

Reads split.json, then symlinks images and label files into:
  images/train/  images/val/  images/test/
  labels/train/  labels/val/  labels/test/

data.yaml is written to the project root.
"""

import json
import os
from pathlib import Path

ROOT       = Path(__file__).parent
IMAGES_DIR = ROOT / "images"
LABELS_DIR = ROOT / "labels"
SPLIT_JSON = ROOT / "split.json"
DATA_YAML  = ROOT / "data.yaml"


def symlink_force(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def setup_split_dirs(split: dict):
    for subset, names in split.items():
        img_dir = IMAGES_DIR / subset
        lbl_dir = LABELS_DIR / subset
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_name in names:
            stem = Path(img_name).stem

            src_img = IMAGES_DIR / img_name
            dst_img = img_dir / img_name
            symlink_force(src_img.resolve(), dst_img)

            src_lbl = LABELS_DIR / f"{stem}.txt"
            dst_lbl = lbl_dir / f"{stem}.txt"
            symlink_force(src_lbl.resolve(), dst_lbl)

        print(f"  {subset:5s}: {len(names)} images → {img_dir}")


def write_data_yaml():
    content = f"""\
# YOLOv8-pose dataset config — microcentrifuge tube orientation
path: {ROOT.resolve()}
train: images/train
val:   images/val
test:  images/test

nc: 1
names: ['tube']

# 2 keypoints × 3 values (x, y, visibility)
kpt_shape: [2, 3]

# Horizontal flip: keypoint indices do NOT swap (joint stays joint, tab stays tab).
# Only their pixel positions are mirrored — YOLO handles that automatically.
flip_idx: [0, 1]
"""
    DATA_YAML.write_text(content)
    print(f"  written → {DATA_YAML}")


def main():
    split = json.loads(SPLIT_JSON.read_text())
    print(f"Split loaded: {', '.join(f'{k}={len(v)}' for k, v in split.items())}")

    print("Creating split directories (symlinks) …")
    setup_split_dirs(split)

    print("Writing data.yaml …")
    write_data_yaml()

    # quick sanity count
    print("\nSanity check — files reachable via symlinks:")
    for subset in ("train", "val", "test"):
        imgs   = list((IMAGES_DIR / subset).glob("*.png"))
        labels = list((LABELS_DIR / subset).glob("*.txt"))
        print(f"  {subset:5s}: {len(imgs)} images, {len(labels)} labels")

    print("\nPhase 2 complete.")


if __name__ == "__main__":
    main()
