"""
Phase 4: Run inference on test images using best.pt.

For each detection:
  center  = midpoint(joint, tab)
  angle   = atan2(-(tab.y - joint.y), tab.x - joint.x)  mod 360

Output: predictions.csv  with columns:
  image, center_x, center_y, angle_deg, confidence
"""

import csv
import json
import math
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT            = Path(__file__).parent
SPLIT_JSON      = ROOT / "split.json"
IMAGES_DIR      = ROOT / "images"
WEIGHTS         = ROOT / "runs" / "tube_pose" / "weights" / "best.pt"
OUT_CSV         = ROOT / "predictions.csv"
SPATIAL_NMS_R   = 15   # suppress duplicate detections within this pixel radius


def recover_angle(joint, tab):
    dx = tab[0] - joint[0]
    dy = tab[1] - joint[1]
    return math.degrees(math.atan2(-dy, dx)) % 360


def spatial_nms(detections, radius):
    """Keep highest-confidence detection; suppress any within `radius` px of it."""
    detections = sorted(detections, key=lambda x: -x["confidence"])
    keep = []
    for d in detections:
        if all(math.hypot(d["cx"] - k["cx"], d["cy"] - k["cy"]) > radius
               for k in keep):
            keep.append(d)
    return keep


def main():
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Weights not found: {WEIGHTS}\nRun phase3_train.py first.")

    split     = json.loads(SPLIT_JSON.read_text())
    test_imgs = split["test"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {WEIGHTS.name} on {device} …")
    model = YOLO(str(WEIGHTS))

    rows = []
    for img_name in sorted(test_imgs):
        img_path = IMAGES_DIR / img_name
        results  = model.predict(str(img_path), imgsz=640, conf=0.25,
                                 device=device, verbose=False)
        result   = results[0]

        if result.keypoints is None or len(result.keypoints) == 0:
            print(f"  {img_name}: no detections")
            continue

        kpts  = result.keypoints.xy.cpu().numpy()   # (N, 2, 2)
        confs = result.boxes.conf.cpu().numpy()      # (N,)

        detections = []
        for kp, conf in zip(kpts, confs):
            joint = kp[0]
            tab   = kp[1]
            cx    = float((joint[0] + tab[0]) / 2)
            cy    = float((joint[1] + tab[1]) / 2)
            detections.append({
                "cx": cx, "cy": cy,
                "angle_deg":  recover_angle(joint, tab),
                "confidence": float(conf),
            })

        detections = spatial_nms(detections, SPATIAL_NMS_R)

        for i, d in enumerate(detections):
            rows.append({
                "image":      img_name,
                "center_x":   round(d["cx"], 2),
                "center_y":   round(d["cy"], 2),
                "angle_deg":  round(d["angle_deg"], 2),
                "confidence": round(d["confidence"], 4),
            })
            print(f"  {img_name}  tube {i+1}: center=({d['cx']:.1f},{d['cy']:.1f})  "
                  f"angle={d['angle_deg']:.1f}°  conf={d['confidence']:.3f}")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image","center_x","center_y",
                                               "angle_deg","confidence"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} detections saved → {OUT_CSV}")


if __name__ == "__main__":
    main()
