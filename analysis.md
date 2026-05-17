# Phase 6 Analysis — Microcentrifuge Tube Orientation

## Model
- Architecture: YOLOv8n-pose, COCO-pretrained
- Dataset: 70 images, 371 tubes, split 50/10/10 (train/val/test)
- Keypoints: joint (hinge) and tab (tip), 2 per tube
- Angle recovery: `atan2(-(tab.y - joint.y), tab.x - joint.x) mod 360`

## Detection Results

| Metric | Value |
|--------|-------|
| Precision | 0.8548 (85.5%) |
| Recall | 1.0000 (100.0%) |
| F1 | 0.9217 (92.2%) |
| TP / FP / FN | 53 / 9 / 0 |

Recall is perfect — no tube was missed. The 9 false positives are extra
detections on images where the model hallucinated an additional tube, likely
due to texture patterns on the surface being confused with a tube cap.

## Angle Error Results

| Metric | Value |
|--------|-------|
| Mean error | 4.95° |
| Median error | 3.61° |
| Within 10° | 88.7% |
| Within 20° | 100.0% |
| Within 45° | 100.0% |

## Histogram Interpretation

See `viz/phase6/angle_error_histogram.png`.

The distribution is **tight and unimodal near 0°** — indicating the model
correctly distinguishes joint from tab with no 180° confusion. A bimodal
distribution with a second peak at 180° would have indicated systematic
joint/tab swaps; that is not present here.

## Best Predictions
Images: 9a580d48-color.png, a6f2e215-color.png, 42f1d5fe-color.png
All matched tubes within a few degrees of ground truth with no false positives.

## Worst Predictions
Images: 738b674b-color.png, d8d102e4-color.png, 65e6752e-color.png
Higher angle errors and/or false positives. Red circles mark FP detections.
Green arrows = ground truth, orange arrows = predictions (with Δ error label).

## Key Findings

1. **Angle estimation works well.** Median error of 3.6° and 100% of
   predictions within 20° of ground truth. The 2-keypoint pose approach
   successfully encodes full 360° orientation without wrap-around ambiguity.

2. **False positives are the main limitation.** 9 FPs across 10 test images
   (mean ~0.9 per image). Root cause is likely the small dataset (50 training
   images) making the detector overfire on background textures.

3. **No 180° confusion observed.** The joint/tab keypoint assignment is stable,
   validating the `flip_idx: [0, 1]` design decision.

## Recommended Next Steps

- **Reduce FPs**: add hard-negative mining or increase confidence threshold
  from 0.25 to ~0.40 (trades a small recall hit for cleaner precision).
- **More data**: 50 training images is minimal; doubling to 100+ would likely
  push F1 above 95%.
- **Test on harder surfaces**: current dataset is mostly flat backgrounds;
  cluttered scenes may surface more FPs.
