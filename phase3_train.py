"""
Phase 3: Train YOLOv8n-pose on the microcentrifuge tube dataset.

Model  : yolov8n-pose (COCO-pretrained)
Task   : pose estimation — 2 keypoints (joint, tab) per tube
Epochs : 150
imgsz  : 640
batch  : 8  (safe for 8 GB VRAM; bump to 16 if GPU memory allows)

Augmentation overrides that matter for orientation:
  degrees=180   full rotation range (tubes appear at any angle)
  fliplr=0.5    horizontal flip (flip_idx=[0,1] keeps joint/tab identity)
  flipud=0.5    vertical flip
  scale=0.3     ±30 % scale jitter
  translate=0.1 ±10 % translation
  hsv_h/s/v     colour jitter for varied surfaces
  mosaic=1.0    mosaic (helps with small-dataset generalisation)
"""

from pathlib import Path
from ultralytics import YOLO
import torch

ROOT      = Path(__file__).parent
DATA_YAML = ROOT / "data.yaml"
RUNS_DIR  = ROOT / "runs"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"  GPU : {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {mem_gb:.1f} GB")

    model = YOLO("yolov8n-pose.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=150,
        imgsz=640,
        batch=8,
        device=device,
        project=str(RUNS_DIR),
        name="tube_pose",
        exist_ok=True,

        # ── augmentation ──────────────────────────────────────────────────
        degrees=180,     # full rotation — tubes can point any direction
        fliplr=0.5,
        flipud=0.5,
        scale=0.3,
        translate=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.1,

        # ── misc ──────────────────────────────────────────────────────────
        patience=30,     # early-stop if val metric flat for 30 epochs
        save_period=25,  # checkpoint every 25 epochs in addition to best/last
        workers=4,
        verbose=True,
    )

    best = RUNS_DIR / "tube_pose" / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best}")


if __name__ == "__main__":
    main()
