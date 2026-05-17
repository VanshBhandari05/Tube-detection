"""
Phase 1: Build YOLO-pose labels and verification visualizations.

Keypoint geometry (image coords: origin top-left, y-down, CCW angles):
  r      = (bbox_w + bbox_h) / 4
  joint  = (cx - r*cos(θ),  cy + r*sin(θ))   ← hinge / back of cap
  tab    = (cx + r*cos(θ),  cy - r*sin(θ))   ← tab tip / front of cap
  angle  = atan2(-(tab.y - joint.y), tab.x - joint.x) mod 360  [round-trip]

YOLO-pose line format (one tube per line, 11 tokens):
  0  cx_n cy_n w_n h_n  jx_n jy_n 2  tx_n ty_n 2
  (all xy values normalized to [0,1])
"""

import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent
IMAGES_DIR = ROOT / "images"
LABELS_DIR = ROOT / "labels"
VIZ_DIR    = ROOT / "viz" / "phase1"
ANNO_CSV   = ROOT / "annotations.csv"
SPLIT_JSON = ROOT / "split.json"

IMG_W, IMG_H = 640, 480
BBOX_MARGIN  = 0.3   # fraction of r added as padding around the keypoint envelope
VIZ_N        = 8     # number of images to visualize
RANDOM_SEED  = 42

TRAIN_N, VAL_N, TEST_N = 50, 10, 10


# ── helpers ────────────────────────────────────────────────────────────────

def keypoints_from_row(row):
    """Return (joint_xy, tab_xy) in pixel coords from one annotation row."""
    cx    = float(row["center_x"])
    cy    = float(row["center_y"])
    bw    = float(row["bbox_w"])
    bh    = float(row["bbox_h"])
    angle = float(row["angle_deg"])

    r   = (bw + bh) / 4.0
    rad = math.radians(angle)

    joint = (cx - r * math.cos(rad),  cy + r * math.sin(rad))
    tab   = (cx + r * math.cos(rad),  cy - r * math.sin(rad))
    return joint, tab, r


def axis_aligned_bbox(joint, tab, margin_px):
    """Axis-aligned bbox that contains both keypoints plus a pixel margin."""
    xs = [joint[0], tab[0]]
    ys = [joint[1], tab[1]]
    x1 = max(0,     min(xs) - margin_px)
    y1 = max(0,     min(ys) - margin_px)
    x2 = min(IMG_W, max(xs) + margin_px)
    y2 = min(IMG_H, max(ys) + margin_px)
    cx_n = ((x1 + x2) / 2) / IMG_W
    cy_n = ((y1 + y2) / 2) / IMG_H
    w_n  = (x2 - x1) / IMG_W
    h_n  = (y2 - y1) / IMG_H
    return cx_n, cy_n, w_n, h_n


def round_trip_angle(joint, tab):
    """Recover angle from keypoints — used for validation."""
    dx = tab[0] - joint[0]
    dy = tab[1] - joint[1]
    return math.degrees(math.atan2(-dy, dx)) % 360


# ── load annotations ───────────────────────────────────────────────────────

def load_annotations():
    data = {}   # image_name → list of row dicts
    with open(ANNO_CSV, newline="") as f:
        for row in csv.DictReader(f):
            data.setdefault(row["image"], []).append(row)
    return data


# ── build labels ───────────────────────────────────────────────────────────

def build_labels(data):
    LABELS_DIR.mkdir(exist_ok=True)
    errors = []

    for img_name, rows in data.items():
        stem  = Path(img_name).stem
        lines = []

        for row in rows:
            joint, tab, r = keypoints_from_row(row)
            margin = r * BBOX_MARGIN

            cx_n, cy_n, w_n, h_n = axis_aligned_bbox(joint, tab, margin)

            jx_n = joint[0] / IMG_W
            jy_n = joint[1] / IMG_H
            tx_n = tab[0]   / IMG_W
            ty_n = tab[1]   / IMG_H

            # sanity: all normalized values in [0, 1]
            for name, val in [("jx", jx_n), ("jy", jy_n), ("tx", tx_n), ("ty", ty_n),
                               ("cx", cx_n), ("cy", cy_n), ("w", w_n), ("h", h_n)]:
                if not (0.0 <= val <= 1.0):
                    errors.append(f"{img_name}: {name}={val:.4f} out of [0,1]")

            # round-trip angle check
            rt = round_trip_angle(joint, tab)
            orig = float(row["angle_deg"])
            diff = min(abs(rt - orig), 360 - abs(rt - orig))
            if diff > 0.01:
                errors.append(f"{img_name}: angle round-trip error {diff:.4f}°")

            line = (f"0 {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f} "
                    f"{jx_n:.6f} {jy_n:.6f} 2 {tx_n:.6f} {ty_n:.6f} 2")
            lines.append(line)

        (LABELS_DIR / f"{stem}.txt").write_text("\n".join(lines) + "\n")

    return errors


# ── build split ────────────────────────────────────────────────────────────

def build_split(image_names):
    names = sorted(image_names)
    rng   = random.Random(RANDOM_SEED)
    rng.shuffle(names)

    split = {
        "train": names[:TRAIN_N],
        "val":   names[TRAIN_N:TRAIN_N + VAL_N],
        "test":  names[TRAIN_N + VAL_N:TRAIN_N + VAL_N + TEST_N],
    }
    SPLIT_JSON.write_text(json.dumps(split, indent=2))
    return split


# ── visualize ──────────────────────────────────────────────────────────────

def draw_arrow(img, pt1, pt2, color, tip_length=0.25):
    """Draw a filled-arrow line between two float-coord points."""
    p1 = (int(round(pt1[0])), int(round(pt1[1])))
    p2 = (int(round(pt2[0])), int(round(pt2[1])))
    cv2.arrowedLine(img, p1, p2, color, thickness=2, tipLength=tip_length)


def visualize(data, n=VIZ_N):
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    rng    = random.Random(RANDOM_SEED + 1)
    names  = rng.sample(sorted(data.keys()), k=n)

    for img_name in names:
        img_path = IMAGES_DIR / img_name
        img      = cv2.imread(str(img_path))
        if img is None:
            print(f"  [warn] could not read {img_path}")
            continue

        for row in data[img_name]:
            joint, tab, r = keypoints_from_row(row)
            angle = float(row["angle_deg"])
            margin = r * BBOX_MARGIN

            # axis-aligned YOLO bbox (denormalized for drawing)
            xs = [joint[0], tab[0]]
            ys = [joint[1], tab[1]]
            x1 = int(max(0,     min(xs) - margin))
            y1 = int(max(0,     min(ys) - margin))
            x2 = int(min(IMG_W, max(xs) + margin))
            y2 = int(min(IMG_H, max(ys) + margin))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)  # yellow bbox

            # arrow joint → tab (blue)
            draw_arrow(img, joint, tab, (255, 80, 0))

            # joint = green circle, tab = red circle
            jpt = (int(round(joint[0])), int(round(joint[1])))
            tpt = (int(round(tab[0])),   int(round(tab[1])))
            cv2.circle(img, jpt, 4, (0, 220, 0),   -1)   # green = joint
            cv2.circle(img, tpt, 4, (0,   0, 220),  -1)  # red   = tab

            # angle label near center
            cx = int((joint[0] + tab[0]) / 2)
            cy = int((joint[1] + tab[1]) / 2)
            cv2.putText(img, f"{angle:.1f}", (cx + 5, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        out_path = VIZ_DIR / img_name
        cv2.imwrite(str(out_path), img)
        print(f"  saved viz: {out_path.name}")


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print("Loading annotations …")
    data = load_annotations()
    print(f"  {sum(len(v) for v in data.values())} annotations, {len(data)} images")

    print("Building YOLO-pose labels …")
    errors = build_labels(data)
    if errors:
        print(f"  ERRORS ({len(errors)}):")
        for e in errors:
            print("   ", e)
    else:
        print(f"  OK — {len(data)} label files written to {LABELS_DIR}/")

    print("Building split …")
    split = build_split(list(data.keys()))
    print(f"  train={len(split['train'])}  val={len(split['val'])}  test={len(split['test'])}")
    print(f"  saved → {SPLIT_JSON}")

    print(f"Generating {VIZ_N} visualizations …")
    visualize(data)

    print("\nPhase 1 complete.")
    print("  labels/   → YOLO-pose .txt files")
    print("  split.json → frozen train/val/test split")
    print("  viz/phase1/ → sanity-check images")


if __name__ == "__main__":
    main()
