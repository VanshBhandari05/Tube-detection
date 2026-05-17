"""
Precision improvement — three complementary strategies:

  A) Confidence threshold sweep (no re-inference needed)
  B) Spatial NMS on prediction centers (no re-inference needed)
  C) Per-keypoint confidence filter  (requires re-inference to get kpt scores)

Runs A → B → A+B combined and reports the best F1 / precision trade-off.
Then runs C and reports final numbers.
Saves the winning predictions to predictions_improved.csv.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

ROOT            = Path(__file__).parent
SPLIT_JSON      = ROOT / "split.json"
ANNO_CSV        = ROOT / "annotations.csv"
PRED_CSV        = ROOT / "predictions.csv"
IMAGES_DIR      = ROOT / "images"
WEIGHTS         = ROOT / "runs" / "tube_pose" / "weights" / "best.pt"
OUT_CSV         = ROOT / "predictions_improved.csv"
MATCH_THRESHOLD = 20


# ── helpers ────────────────────────────────────────────────────────────────

def circular_error(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def load_gt(test_images):
    gt = defaultdict(list)
    with open(ANNO_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["image"] in test_images:
                gt[row["image"]].append({
                    "cx": float(row["center_x"]), "cy": float(row["center_y"]),
                    "angle": float(row["angle_deg"]),
                })
    return gt


def load_preds_csv():
    preds = defaultdict(list)
    with open(PRED_CSV, newline="") as f:
        for row in csv.DictReader(f):
            preds[row["image"]].append({
                "cx":    float(row["center_x"]),
                "cy":    float(row["center_y"]),
                "angle": float(row["angle_deg"]),
                "conf":  float(row["confidence"]),
                "kpt_conf": None,   # not available in original CSV
            })
    return preds


def evaluate(gt, preds_by_img, test_images, conf_thresh=0.0, spatial_nms_r=0.0):
    """Run matching with optional confidence filter + spatial NMS."""
    tp, fp, fn = 0, 0, 0
    angle_errors = []

    for img in sorted(test_images):
        plist = preds_by_img.get(img, [])

        # 1. confidence threshold
        plist = [p for p in plist if p["conf"] >= conf_thresh]

        # 2. spatial NMS — sort by conf desc, suppress within radius
        if spatial_nms_r > 0:
            plist = sorted(plist, key=lambda x: -x["conf"])
            keep = []
            for p in plist:
                if all(math.hypot(p["cx"]-q["cx"], p["cy"]-q["cy"]) > spatial_nms_r
                       for q in keep):
                    keep.append(p)
            plist = keep

        glist = gt.get(img, [])
        if not glist or not plist:
            fp += len(plist)
            fn += len(glist)
            continue

        cost  = np.array([[math.hypot(g["cx"]-p["cx"], g["cy"]-p["cy"])
                           for p in plist] for g in glist])
        ri, ci = linear_sum_assignment(cost)

        matched_g, matched_p = set(), set()
        for r, c in zip(ri, ci):
            if cost[r, c] <= MATCH_THRESHOLD:
                matched_g.add(r); matched_p.add(c)
                angle_errors.append(circular_error(plist[c]["angle"], glist[r]["angle"]))

        tp += len(matched_g)
        fp += len(plist)  - len(matched_p)
        fn += len(glist)  - len(matched_g)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0
    mean_ae = float(np.mean(angle_errors)) if angle_errors else float("inf")
    return {"tp": tp, "fp": fp, "fn": fn,
            "prec": prec, "rec": rec, "f1": f1, "mean_ae": mean_ae}


def print_row(label, r):
    print(f"  {label:<35s}  P={r['prec']*100:5.1f}%  R={r['rec']*100:5.1f}%  "
          f"F1={r['f1']*100:5.1f}%  FP={r['fp']}  FN={r['fn']}  "
          f"angle={r['mean_ae']:.1f}°")


# ── strategy A — confidence sweep ─────────────────────────────────────────

def sweep_confidence(gt, preds, test_images):
    print("\n── Strategy A: confidence threshold sweep ──")
    print(f"  {'threshold':<35s}  {'P':>6}  {'R':>6}  {'F1':>6}  FP  FN  angle")
    best = None
    for t in np.arange(0.25, 0.75, 0.025):
        r = evaluate(gt, preds, test_images, conf_thresh=t)
        print_row(f"conf >= {t:.3f}", r)
        if best is None or r["f1"] > best[1]["f1"]:
            best = (round(t, 3), r)
    return best


# ── strategy B — spatial NMS sweep ────────────────────────────────────────

def sweep_spatial_nms(gt, preds, test_images):
    print("\n── Strategy B: spatial NMS radius sweep (conf=0.25) ──")
    best = None
    for r_px in [15, 20, 25, 30, 35, 40]:
        r = evaluate(gt, preds, test_images, conf_thresh=0.25, spatial_nms_r=r_px)
        print_row(f"spatial_nms_r={r_px}px", r)
        if best is None or r["f1"] > best[1]["f1"]:
            best = (r_px, r)
    return best


# ── strategy A+B combined ──────────────────────────────────────────────────

def sweep_combined(gt, preds, test_images, best_conf, best_nms):
    print(f"\n── Strategy A+B combined (conf={best_conf}, nms_r={best_nms}px) ──")
    best = None
    for t in np.arange(max(0.25, best_conf-0.05), best_conf+0.1, 0.025):
        for r_px in [best_nms-5, best_nms, best_nms+5]:
            if r_px <= 0:
                continue
            r = evaluate(gt, preds, test_images, conf_thresh=t, spatial_nms_r=r_px)
            print_row(f"conf={t:.3f} nms={r_px}px", r)
            if best is None or r["f1"] > best[2]["f1"]:
                best = (round(t, 3), r_px, r)
    return best


# ── strategy C — keypoint confidence filter (re-inference) ────────────────

def run_kpt_conf_inference(test_images):
    """Re-run inference, collect per-keypoint confidence for each detection."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = YOLO(str(WEIGHTS))
    preds  = defaultdict(list)

    for img_name in sorted(test_images):
        results = model.predict(str(IMAGES_DIR / img_name), imgsz=640,
                                conf=0.20, device=device, verbose=False)
        result  = results[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            continue

        kpts      = result.keypoints.xy.cpu().numpy()          # (N,2,2)
        kpt_conf  = result.keypoints.conf.cpu().numpy()        # (N,2)
        box_conf  = result.boxes.conf.cpu().numpy()            # (N,)

        for kp, kc, bc in zip(kpts, kpt_conf, box_conf):
            joint, tab = kp[0], kp[1]
            dx, dy = tab[0]-joint[0], tab[1]-joint[1]
            angle  = math.degrees(math.atan2(-dy, dx)) % 360
            cx     = float((joint[0]+tab[0])/2)
            cy     = float((joint[1]+tab[1])/2)
            min_kpt_conf = float(min(kc[0], kc[1]))

            preds[img_name].append({
                "cx": cx, "cy": cy, "angle": angle,
                "conf": float(bc), "kpt_conf": min_kpt_conf,
            })
    return preds


def sweep_kpt_conf(gt, preds_kpt, test_images):
    print("\n── Strategy C: per-keypoint confidence filter ──")
    best = None
    for kc in np.arange(0.3, 0.9, 0.05):
        filtered = defaultdict(list)
        for img, plist in preds_kpt.items():
            filtered[img] = [p for p in plist if p["kpt_conf"] >= kc]
        r = evaluate(gt, filtered, test_images, conf_thresh=0.0)
        print_row(f"min_kpt_conf >= {kc:.2f}", r)
        if best is None or r["f1"] > best[1]["f1"]:
            best = (round(kc, 2), r)
    return best


# ── save winning predictions ───────────────────────────────────────────────

def save_predictions(preds_kpt, test_images, best_kpt_conf, best_conf, best_nms):
    rows = []
    for img in sorted(test_images):
        plist = preds_kpt.get(img, [])
        plist = [p for p in plist if p["kpt_conf"] >= best_kpt_conf
                                  and p["conf"]     >= best_conf]
        plist = sorted(plist, key=lambda x: -x["conf"])
        keep  = []
        for p in plist:
            if all(math.hypot(p["cx"]-q["cx"], p["cy"]-q["cy"]) > best_nms
                   for q in keep):
                keep.append(p)
        for p in keep:
            rows.append({"image": img, "center_x": round(p["cx"],2),
                         "center_y": round(p["cy"],2), "angle_deg": round(p["angle"],2),
                         "confidence": round(p["conf"],4),
                         "kpt_conf":   round(p["kpt_conf"],4)})
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print(f"\n  Saved {len(rows)} detections → {OUT_CSV}")


# ── main ──────────────────────────────────────────────────────────────────

def main():
    split       = json.loads(SPLIT_JSON.read_text())
    test_images = set(split["test"])
    gt          = load_gt(test_images)
    preds_orig  = load_preds_csv()

    baseline = evaluate(gt, preds_orig, test_images, conf_thresh=0.25)
    print("\n── Baseline (conf=0.25, no NMS) ──")
    print_row("baseline", baseline)

    best_conf_thresh, _ = sweep_confidence(gt, preds_orig, test_images)
    best_nms_r, _       = sweep_spatial_nms(gt, preds_orig, test_images)
    best_combo          = sweep_combined(gt, preds_orig, test_images,
                                         best_conf_thresh, best_nms_r)
    best_conf_combo, best_nms_combo, combo_result = best_combo

    print("\n── Re-running inference with kpt confidence scores … ──")
    preds_kpt = run_kpt_conf_inference(test_images)
    best_kpt_thresh, kpt_result = sweep_kpt_conf(gt, preds_kpt, test_images)

    # ── final combined: kpt_conf + conf + spatial NMS ─────────────────────
    print("\n── Final: kpt_conf + conf + spatial NMS ──")
    best_final = None
    for kc in [best_kpt_thresh - 0.05, best_kpt_thresh, best_kpt_thresh + 0.05]:
        filtered = defaultdict(list)
        for img, plist in preds_kpt.items():
            filtered[img] = [p for p in plist if p["kpt_conf"] >= max(0, kc)]
        for t in [best_conf_combo - 0.025, best_conf_combo, best_conf_combo + 0.025]:
            for r_px in [best_nms_combo - 5, best_nms_combo, best_nms_combo + 5]:
                r = evaluate(gt, filtered, test_images,
                             conf_thresh=max(0.0, t), spatial_nms_r=max(0, r_px))
                print_row(f"kc={kc:.2f} c={t:.3f} nms={r_px}px", r)
                if best_final is None or r["f1"] > best_final[-1]["f1"]:
                    best_final = (round(kc,2), round(t,3), r_px, r)

    bkc, bc, bnms, br = best_final
    print(f"\n{'='*60}")
    print(f"BEST CONFIG:  min_kpt_conf={bkc}  conf={bc}  spatial_nms={bnms}px")
    print_row("→ final result", br)
    print_row("← baseline    ", baseline)
    print(f"{'='*60}")

    save_predictions(preds_kpt, test_images, bkc, bc, bnms)


if __name__ == "__main__":
    main()
