# Microcentrifuge Tube Orientation Detection

Detects microcentrifuge tubes in overhead images and estimates each tube's **center position** and **full 360° rotation angle** (joint→tab direction) using YOLOv8-pose with 2 keypoints per tube.

## Results

| Metric | Value |
|--------|-------|
| Precision | 100.0% |
| Recall | 98.8% |
| F1 | 99.4% |
| Mean angle error | 4.60° |
| Median angle error | 3.91° |
| Within 10° | 94.9% |
| Within 20° | 98.7% |

*Evaluated on 15 held-out test images (79 tubes). Split: 35 train / 20 val / 15 test.*

## Dataset

- `images/` — 70 PNG images, 640×480 RGB
- `annotations.csv` — 371 ground-truth tubes with center, bbox, and angle
- `labels/` — YOLO-pose label files (auto-generated)
- `split.json` — frozen train/val/test split (seed 42)

### Angle convention
- Origin: top-left, x right, y **down**
- Angle 0° = +x (rightward), increases **counter-clockwise**
- Direction vector for angle θ: `(cos θ, −sin θ)` in image space

### Keypoint geometry
```
r     = (bbox_w + bbox_h) / 4
joint = (cx − r·cos θ,  cy + r·sin θ)   ← hinge / back of cap
tab   = (cx + r·cos θ,  cy − r·sin θ)   ← tab tip / front of cap
angle = atan2(-(tab.y − joint.y), tab.x − joint.x)  mod 360
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> **GPU note:** `requirements.txt` pins `torch==2.6.0+cu124` (CUDA 12.4).  
> For CPU-only or a different CUDA version, install PyTorch separately first:  
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`  
> then `pip install ultralytics scipy matplotlib opencv-python`.

## Reproduce from scratch

```bash
# Phase 1 — build YOLO-pose label files + visualisations
python phase1_build_labels.py

# Phase 2 — create train/val/test directory layout
python phase2_setup_data.py

# Phase 3 — train YOLOv8n-pose (requires GPU; ~15–25 min on RTX 4060)
python phase3_train.py

# Phase 4 — run inference on test set (with spatial NMS)
python phase4_inference.py

# Phase 5 — evaluate: precision, recall, F1, angle metrics
python phase5_evaluate.py

# Phase 6 — plots, best/worst visualisations, analysis.md
python phase6_analysis.py
```

## Key design decisions

| Decision | Reason |
|----------|--------|
| 2-keypoint pose (joint + tab) | Encodes full 360° without wrap-around ambiguity |
| `flip_idx: [0, 1]` | Joint/tab don't swap on horizontal flip — only positions mirror |
| `degrees=180` augmentation | Tubes appear at any orientation |
| Spatial NMS (15 px) | Suppresses duplicate box-fires that IoU-based NMS misses for pose models |
| Hungarian matching (20 px threshold) | Optimal assignment for evaluation; treats unmatched pairs as FP/FN |

## Output files

| File | Description |
|------|-------------|
| `labels/*.txt` | YOLO-pose labels (11 tokens/line) |
| `split.json` | Frozen train/val/test image names |
| `data.yaml` | YOLO dataset config |
| `predictions.csv` | Test-set detections with center, angle, confidence |
| `analysis.md` | Full evaluation write-up |
| `viz/phase1/` | Keypoint geometry sanity-check images |
| `viz/phase6/` | Angle error histogram + best/worst prediction overlays |
| `runs/tube_pose/` | Training curves and plots (weights excluded via .gitignore) |
