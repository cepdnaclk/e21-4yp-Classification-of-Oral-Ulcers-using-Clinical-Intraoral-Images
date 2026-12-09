# EXP-M2-A01 — Frozen ImageNet encoders + logistic heads (demo pipeline test)

**Status:** completed 2026-12-04 · **Owner:** Member 2 · **Type:** PIPELINE TEST on the demo dataset, not an ulcer result.

## Hypothesis
Frozen ImageNet features (no fine-tuning) are enough to separate the demo proxy classes, and the
two-level design (Level 1 → Level 2) performs at least as well as a flat 4-class model.

## Setup
- Data: Piyarathne et al. 2024 demo dataset, manifest_v0 (2,999 included images, 714 patients;
  1 excluded: truncated JPEG).
- Split: split_v0_demo_m2 (PROVISIONAL, Member 2), patient-level 70/15/15, stratified by each
  patient's most severe category, seed 42. Train 2,074 images / 499 patients; val 465 / 107; test 460 / 108.
- Proxy task: L1 healthy / benign / suspicious (OPMD+OCA); L2 opmd / oca; flat 4-class.
- Preprocessing: EXIF-upright, letterbox to 224 (pad 0, never crop), ImageNet mean/std, no augmentation.
- Encoders (timm, ImageNet-1k): resnet50.tv2_in1k, efficientnet_b0.ra_in1k, convnext_tiny.fb_in1k; frozen.
- Heads: logistic regression, class_weight=balanced, StandardScaler fitted on train,
  C chosen on validation macro F1 from {0.001 … 1}.
- Metrics: validation set only. Per-class recall, macro F1, patient-bootstrap 95% CI (1,000 resamples).
- Test set: NOT used.

## Results (validation, n = 465 images / 107 patients; OCA n = 13 images)

| Encoder | L1 macro F1 [95% CI] | L2 conditional F1 | Two-level F1 [95% CI] | Flat F1 [95% CI] | OCA recall two-level / flat |
|---|---|---|---|---|---|
| ResNet50 | 0.531 [0.461, 0.604] | 0.577 | 0.394 [0.342, 0.451] | 0.407 [0.341, 0.474] | 0/13 / 2/13 |
| EfficientNet-B0 | 0.552 [0.475, 0.623] | 0.562 | 0.430 [0.361, 0.510] | 0.428 [0.363, 0.498] | 1/13 / 2/13 |
| ConvNeXt-Tiny | 0.557 [0.491, 0.623] | 0.609 | 0.433 [0.373, 0.495] | 0.461 [0.400, 0.523] | 1/13 / 6/13 |

Routing loss (truly suspicious images sent to healthy/benign by Level 1): 98, 97, 108 of 243.

Shortcut check — healthy recall by acquisition:
| Encoder | Samsung SM-A225F (n=36) | Huawei STK-L22 (n=55) | Huawei MGA-LX9 (n=23) |
|---|---|---|---|
| ResNet50 | 1.000 | 0.345 | 0.217 |
| EfficientNet-B0 | 0.972 | 0.436 | 0.261 |
| ConvNeXt-Tiny | 0.972 | 0.455 | 0.261 |

## Interpretation
- The pipeline (manifest → split → features → heads → routing → bootstrap) works end to end.
- Frozen features give weak performance. Confidence intervals overlap almost completely:
  the three encoders cannot be ranked from this experiment.
- **Camera shortcut confirmed:** healthy images from the Samsung phone (C-prefix collection)
  are recognised almost perfectly, other healthy images mostly are not. Overall healthy scores are inflated.
- **Routing loss dominates the two-level result:** ~40% of suspicious images never reach Level 2,
  so two-level OCA recall is near zero. With only 13 OCA validation images (9 patients),
  OCA estimates are very uncertain (e.g. 6/13, CI 0.21–0.88).
- Likely cause of weak performance: whole-mouth photo at 224 px while the median lesion covers
  ~2.6% of the image (Member 1, Step 2).

## Next steps
1. EXP-M2-B01: fine-tune each encoder (l1, l2, flat; seed 0), with sensitive routing
   (Level 1 threshold for ≥90% suspicious recall).
2. Report Level 1 also without C-prefix images (shortcut-free view).
3. Discuss with Member 1: lesion/cavity crops and higher resolution; replace provisional split with the official one.
4. Multiple seeds only for the final configuration.
