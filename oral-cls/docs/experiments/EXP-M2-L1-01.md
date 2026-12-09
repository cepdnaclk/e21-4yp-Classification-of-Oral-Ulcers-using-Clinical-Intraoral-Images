# EXP-M2-L1-01 — Level 1: augmentation × weighted loss, ResNet50, seed 0

**Date:** 2026-12-08 · **Owner:** Member 2 · **Status:** step 1 of PLAN-M2-L1 done (seed 0 only — not yet a conclusion).
Demo data (Piyarathne et al. 2024): pipeline test, not an ulcer result.

## Question
Do training augmentation and a class-weighted loss improve Level 1 (healthy / benign / suspicious)?

## Setup (identical for all four runs except the two switches)
- Split: split_v0_demo_m2 (patient-level, 70/15/15, seed 42). Train 2,074 images / 499 patients;
  validation 465 / 107 (healthy 122, benign 100, suspicious 243). Test set not used.
- Input: whole image, letterboxed to 224×224, ImageNet normalisation.
- Model: ResNet50 (timm resnet50.tv2_in1k), new 3-class layer, dropout 0.2.
- Training: epochs 1–2 new layer only (encoder fully frozen incl. BatchNorm statistics); from epoch 3
  all layers (encoder lr 1e-4, new layer 1e-3), AdamW wd 0.01, cosine schedule, batch 32,
  early stop after 6 epochs without gain in validation macro F1. Seed 0.
- Weighted loss: inverse-frequency weights healthy 1.38, benign 1.29, suspicious 0.67 (from training counts).
- Augmentation: horizontal flip, rotation ±15°, shift 5%, zoom 0.9–1.1, mild brightness/contrast/saturation.

## Results (validation; per-class accuracy = recall)

| Config | Best epoch | Accuracy | Macro F1 [95% CI] | Healthy | Benign | Suspicious |
|---|---|---|---|---|---|---|
| neither | 9 | 0.684 | 0.640 [0.569, 0.706] | 0.582 | 0.490 | 0.815 |
| aug only | 9 | 0.699 | 0.648 [0.577, 0.715] | 0.516 | 0.490 | 0.877 |
| weighted only | 15 | 0.682 | 0.651 [0.581, 0.720] | 0.541 | 0.630 | 0.774 |
| aug + weighted | 4 | 0.649 | 0.619 [0.541, 0.692] | 0.557 | 0.600 | 0.716 |

Training curves: `<derived_root>/cls/figures/curves_l1_resnet50_aug*_w*_s0_224.png`.

## Observations
1. **No configuration is clearly better.** Macro F1 spans 0.619–0.651; every 95% interval overlaps the others.
2. **Run-to-run noise is as large as the differences.** The Stage B run with the same settings
   (aug + weighted, seed 0, before the BatchNorm warm-up fix) reached 0.680; this one reached 0.619.
   Validation macro F1 also moves ±0.03–0.06 between consecutive epochs, so "best epoch" partly picks a lucky epoch.
3. **Fast overfitting.** Without augmentation, training loss falls below 0.03 by epoch 6 while validation
   loss rises from ~0.8 (epoch 3) to 1.5–2.0. With augmentation, training loss falls more slowly
   (≈0.05 at epoch 15) but validation loss still rises after epoch 5. The model memorises 2,074 images within a few epochs.
4. **The weighted loss shifts errors between classes** rather than reducing them: benign accuracy rises
   (0.49 → 0.63) while suspicious falls (0.82 → 0.77).
5. **Healthy accuracy stays at 0.52–0.58** in all four configurations.

## Interpretation (provisional)
With one seed, the effect of augmentation and loss weighting cannot be separated from training noise.
The dominant problem is overfitting, not the choice of these two switches.

## Next steps
1. Step 2: seeds 1 and 2 for the same four configurations → mean ± SD (PLAN-M2-L1 §4).
2. Only after step 2: try one regularisation change at a time (e.g. lower encoder learning rate),
   then the other encoders.
