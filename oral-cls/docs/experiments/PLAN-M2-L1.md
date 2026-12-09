# PLAN-M2-L1 — Improving Level 1 only (healthy / benign / suspicious)

**Owner:** Member 2 · **Status:** planned (not run) · **Dataset:** Piyarathne et al. 2024 demo data — pipeline tests, not ulcer results.

Scope agreed for this step: **Level 1 only.** Level 2 and routing are not changed. One factor changes at a time.

## 1. Pipeline used for every Level 1 run

```mermaid
flowchart LR
    A["Intraoral photo<br/>(phone, ~1280 px)"] --> B["Load upright<br/>(EXIF rotation applied)"]
    B --> C["Letterbox to 224×224<br/>pad with black, never crop"]
    C --> D{"Training image?"}
    D -- yes, aug on --> E["Augment: flip, rotate ±15°,<br/>shift 5%, zoom 0.9–1.1,<br/>mild colour change"]
    D -- no / aug off --> F["No change"]
    E --> G["Normalise<br/>(ImageNet mean/std)"]
    F --> G
    G --> H["Encoder<br/>ResNet50 / EfficientNet-B0 / ConvNeXt-Tiny<br/>ImageNet-pretrained"]
    H --> I["New 3-class layer<br/>healthy / benign / suspicious"]
    I --> J["Cross-entropy loss<br/>weighted or unweighted"]
```

The model sees the **whole image** (no lesion crop) in all runs of this plan.

## 2. Data split

Patient-level split (`split_v0_demo_m2`, provisional until Member 1's official split): every image of a patient is in one set only. Stratified by each patient's most severe category, seed 42.

| Set | Patients | Images | Healthy | Benign | Suspicious (OPMD + OCA) |
|---|---|---|---|---|---|
| Train | 499 | 2,074 | 500 | 535 | 1,039 |
| Validation | 107 | 465 | 122 | 100 | 243 |
| Test (**not used**) | 108 | 460 | 107 | 113 | 240 |

Class weights when `weighted on` (inverse frequency, from training counts): healthy 1.38, benign 1.29, suspicious 0.67.

## 3. What is frozen and what is trained

```mermaid
flowchart LR
    subgraph A["Epochs 1–2: warm-up"]
      A1["Encoder<br/>FROZEN<br/>(weights and BatchNorm statistics)"] --> A2["New 3-class layer<br/>TRAINED, lr 1e-3"]
    end
    subgraph B["Epoch 3 onward: fine-tuning"]
      B1["Encoder<br/>ALL layers TRAINED<br/>lr 1e-4"] --> B2["New 3-class layer<br/>TRAINED, lr 1e-3"]
    end
    A --> B
```

| Setting | Value |
|---|---|
| Starting weights | ImageNet-1k (timm: resnet50.tv2_in1k, efficientnet_b0.ra_in1k, convnext_tiny.fb_in1k) |
| Replaced layer | Final classification layer → 3 outputs; dropout 0.2 before it |
| Optimiser | AdamW, weight decay 0.01, cosine learning-rate schedule |
| Batch / max epochs | 32 / 30 |
| Model selection | Best **validation macro F1**; early stop after 6 epochs without improvement |
| Seeds | 0 first; 1 and 2 added later for mean ± SD |

## 4. Experiment grid

| ID | Augmentation | Weighted loss |
|---|---|---|
| L1-A0W0 | off | off |
| L1-A1W0 | on | off |
| L1-A0W1 | off | on |
| L1-A1W1 | on | on (current setting) |

Run per encoder. Everything else stays identical.

**Steps (one at a time):**
1. ResNet50, 4 configurations, seed 0 → look at curves and results.
2. ResNet50, seeds 1 and 2 → mean ± SD.
3. EfficientNet-B0 and ConvNeXt-Tiny, same grid.
4. Only after this: other imbalance methods (oversampling, focal loss).

## 5. What is reported for every run

- Training curves per epoch: training vs validation **loss**; training accuracy, validation accuracy and validation macro F1.
- Validation: overall accuracy, macro F1 with patient-bootstrap 95% CI, **per-class accuracy** (healthy, benign, suspicious), confusion matrix.
- Shortcut check: healthy accuracy **without** the Samsung / C-prefix images.

Notes for reading the curves:
- Training accuracy is measured on augmented images with dropout on, so it is not directly comparable to validation accuracy.
- With `weighted on`, both losses are weighted, so loss values are comparable **within** a run, not between weighted and unweighted runs. Compare runs with accuracy and macro F1.

## 6. Commands

```bash
bash scripts/run_l1_grid.sh "resnet50" "0"            # step 1
bash scripts/run_l1_grid.sh "resnet50" "1 2"          # step 2
bash scripts/run_l1_grid.sh "efficientnet_b0 convnext_tiny" "0"   # step 3
```
Outputs: `<derived_root>/cls/figures/` (curves, comparison, confusion matrices) and `<derived_root>/cls/results/l1_runs.csv`, `l1_summary.csv`.
