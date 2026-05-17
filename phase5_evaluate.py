"""
Phase 5: Evaluate predictions against ground truth.

Matching:
  - Per-image Hungarian matching on pairwise center distance
  - Pairs with distance > MATCH_THRESHOLD px are treated as FP / FN

Detection metrics: precision, recall, F1
Angle metrics (matched pairs only):
  circular error = min(|pred - gt|, 360 - |pred - gt|)
  Reports: mean, median, % within 10° / 20° / 45°
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT            = Path(__file__).parent
SPLIT_JSON      = ROOT / "split.json"
ANNO_CSV        = ROOT / "annotations.csv"
PRED_CSV        = ROOT / "predictions.csv"
MATCH_THRESHOLD = 20   # pixels


# ── loaders ────────────────────────────────────────────────────────────────

def load_ground_truth(test_images):
    gt = defaultdict(list)
    with open(ANNO_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["image"] in test_images:
                gt[row["image"]].append({
                    "cx":    float(row["center_x"]),
                    "cy":    float(row["center_y"]),
                    "angle": float(row["angle_deg"]),
                })
    return gt


def load_predictions():
    preds = defaultdict(list)
    with open(PRED_CSV, newline="") as f:
        for row in csv.DictReader(f):
            preds[row["image"]].append({
                "cx":    float(row["center_x"]),
                "cy":    float(row["center_y"]),
                "angle": float(row["angle_deg"]),
                "conf":  float(row["confidence"]),
            })
    return preds


# ── matching ───────────────────────────────────────────────────────────────

def circular_error(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def match_image(gt_list, pred_list):
    """Hungarian matching; returns (tp_pairs, n_fp, n_fn).
    tp_pairs = list of (gt_angle, pred_angle).
    """
    if not gt_list or not pred_list:
        return [], len(pred_list), len(gt_list)

    G = len(gt_list)
    P = len(pred_list)
    cost = np.zeros((G, P))
    for i, g in enumerate(gt_list):
        for j, p in enumerate(pred_list):
            cost[i, j] = math.hypot(g["cx"] - p["cx"], g["cy"] - p["cy"])

    row_ind, col_ind = linear_sum_assignment(cost)

    tp_pairs  = []
    matched_g = set()
    matched_p = set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= MATCH_THRESHOLD:
            tp_pairs.append((gt_list[r]["angle"], pred_list[c]["angle"]))
            matched_g.add(r)
            matched_p.add(c)

    n_fp = P - len(matched_p)
    n_fn = G - len(matched_g)
    return tp_pairs, n_fp, n_fn


# ── main ───────────────────────────────────────────────────────────────────

def main():
    split       = json.loads(SPLIT_JSON.read_text())
    test_images = set(split["test"])

    gt    = load_ground_truth(test_images)
    preds = load_predictions()

    total_tp     = 0
    total_fp     = 0
    total_fn     = 0
    angle_errors = []

    for img in sorted(test_images):
        pairs, fp, fn = match_image(gt.get(img, []), preds.get(img, []))
        total_tp += len(pairs)
        total_fp += fp
        total_fn += fn
        for (ga, pa) in pairs:
            angle_errors.append(circular_error(pa, ga))
        print(f"  {img}: TP={len(pairs)}  FP={fp}  FN={fn}")

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall    = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    print()
    print("=" * 45)
    print("DETECTION METRICS")
    print(f"  TP={total_tp}  FP={total_fp}  FN={total_fn}")
    print(f"  Precision : {precision:.4f}  ({precision*100:.1f}%)")
    print(f"  Recall    : {recall:.4f}  ({recall*100:.1f}%)")
    print(f"  F1        : {f1:.4f}  ({f1*100:.1f}%)")

    if angle_errors:
        errs = np.array(angle_errors)
        print()
        print("ANGLE METRICS  (matched pairs only)")
        print(f"  N matched   : {len(errs)}")
        print(f"  Mean error  : {errs.mean():.2f}°")
        print(f"  Median error: {np.median(errs):.2f}°")
        print(f"  Within 10°  : {(errs <= 10).mean()*100:.1f}%")
        print(f"  Within 20°  : {(errs <= 20).mean()*100:.1f}%")
        print(f"  Within 45°  : {(errs <= 45).mean()*100:.1f}%")
    else:
        print("\nNo matched pairs — cannot compute angle metrics.")

    print("=" * 45)


if __name__ == "__main__":
    main()
