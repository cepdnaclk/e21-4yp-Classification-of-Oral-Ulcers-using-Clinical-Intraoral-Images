# Oral Ulcer AI — Member 1: dataset preparation, annotation, segmentation

Read this at the start of every session. It is the project contract: scope,
decisions already made, rules that must not be broken, and what is still open.

## 1. Project and my role

Final Year Project, Department of Computer Engineering, University of Peradeniya.
Topic: AI-driven deep learning on clinical intraoral images for classification and
diagnosis of oral ulcers.

Full group pipeline:

```
Step 1 Prepare dataset  ─┐
Step 2 Split/preprocess  ├─ MY PART (Member 1)
Step 3 Lesion segmentation ┘
Step 4 Image + metadata features     ─┐
Steps 5-6 Two-level classification    ├─ other members
Steps 7-8 Display and evaluate       ─┘
```

I own Steps 1-3. My outputs feed everyone else:
- a frozen patient-level split
- clinician-reviewed lesion masks
- lesion crops, with the full image always kept as a fallback

Level 1 classes: normal mucosa / ulcer / non-ulcer oral lesion.
Level 2 (ulcers only): malignant / traumatic / skin-disease-associated (definitions
still unconfirmed). Classification is NOT my part — segmentation is binary.

## 2. Current status

- Real ulcer dataset: NOT yet available. Per-class counts unknown.
- No experiments have been run. Nothing below is a result.
- Working now on a DEMO run using Devindi's dataset to build and debug the
  pipeline end to end before the real data arrives.

## 3. Demo dataset (development only)

Piyarathne et al., "A comprehensive dataset of annotated oral cavity images for
diagnosis of oral cancer and oral potentially malignant disorders," Oral Oncology
156 (2024) 106946. Same hospital as our project; permission to use it locally on
this Mac is confirmed.

Verified facts from the paper:
- 3,000 images from 714 patients; mobile phone cameras; natural or dental chair light
- Classes: OCA 129 (4.3%), OPMD 1,394 (46.5%), Benign 748 (24.9%), Healthy 729 (24.3%)
- Histopathology confirmed: 100% of OCA, 56.4% of OPMD, 15.4% of Benign
- Blurred/unfocused images were filtered out by the authors
- Polygon annotations (oral cavity + lesions), COCO JSON, made in the OASIS Annotator
- Multiple lesions: only lesions matching the image's own category were annotated
- Filenames encode patient and image ID (z_xxx_yy.jpg)
- Local copy: annotations are in ONE JSON file for all 3,000 images

Constraints on using it:
- Its classes are NOT our ulcer classes. Any score obtained here is a PIPELINE TEST
  RESULT, never a project result, and must never be reported as ulcer performance.
- Its annotation convention differs from ours (we will annotate ALL lesions).
- Same hospital as our data: check patient overlap before ever using it to pretrain.
- Cite it in any report that uses it.

## 4. Decisions already made

Group / supervisor decisions (do not change without asking me):
- Segmentation baseline: U-Net + ImageNet-pretrained ResNet34 encoder
- Comparison 1: U-Net + EfficientNet-B3 encoder
- Comparison 2: DeepLabV3+ + ResNet34 (supervisor said "version three" — V3 vs V3+
  still to confirm)
- Supervisor prefers lightweight models; also try a classical U-Net with fewer layers
- Supervisor wants classical image enhancement tested as experiments
- Supervisor wants image sizes measured by script
- Supervisor proposed a three-variant experiment: (A) whole oral cavity segmentation
  then lesions found within it, (B) lesion only, (C) both together
- Diagnosis labels live in the manifest, NOT in the annotation tool. The annotation
  export holds geometry + image_id only; the two are joined on image_id.

My design decisions (reasoned, open to challenge):
- Binary semantic segmentation: lesion (1) vs background (0). Ulcers and non-ulcer
  lesions are all just "Lesion"; lesion type comes from the classifier.
- Multiple lesions merged into one mask for training.
- Normal/healthy images included in training with empty masks.
- Loss: BCE + soft Dice. Tversky as an optional comparison for small lesions.
- Letterbox resizing (resize longest side, then pad). Never stretch, never centre-crop.
- Masks: rasterize at original resolution, resize with NEAREST interpolation, pad with 0.
- Normalization: scale to 0-1, then ImageNet mean/std (encoders are ImageNet-pretrained).
- No colour correction by default — colour is diagnostic.
- Keep originals on disk; resize on the fly.
- Patient-level splits with StratifiedGroupKFold(groups=patient_id).
- Start at 512x512 for segmentation; finalize after measuring lesion size distribution.

## 5. Rules that must not be broken

Data handling
- Never commit images, masks, annotation files or patient data to Git.
- Data stays outside the repo; reference it by path from configs/paths.yaml.
- Never upload images or annotation contents to any external service.
- Real project data will use pseudonymous patient_id; the BHT number is never a
  model input and never leaves the restricted linkage key.

Leakage
- Split by PATIENT, never by image. Assert each patient appears in exactly one split.
- Split FIRST, then balance/augment inside training only.
- Fit every transform, imputer, normalization statistic and class weight on TRAINING
  data only.
- Never tune thresholds, epochs or hyperparameters on the test set.
- End-to-end evaluation crops must come from PREDICTED masks, not reference masks.
- Never exclude images after seeing model results; eligibility criteria are written
  before training.

Correctness
- Masks must go through the same geometric transforms as their image, never
  intensity transforms.
- Masks resize with nearest-neighbour only — bilinear creates invalid 0.5 labels.
- Apply EXIF rotation when loading; one shared loading function for the whole group.
- OpenCV loads BGR — convert to RGB before anything else.
- Augmentation on training images only.

Reporting
- Dice/IoU per image, then averaged — never pooled over all pixels.
- Lesion images only for Dice/IoU; report false positives on normal images separately.
- Never report accuracy alone (97% pixel accuracy is achievable by predicting nothing).
- Report by lesion size, and confidence intervals bootstrapped over PATIENTS.
- Never describe a proposed experiment as a completed one.

## 6. Demo plan — 10 steps

Work through these in order. Do not jump ahead; most failures come from mask or
rotation bugs that only surface later as "the model learns nothing."

1. Setup: folder structure, venv, Git with data excluded, configs/paths.yaml
2. Inspect data: JSON structure (keys/counts only), CSV headers, image sizes + EXIF
3. Build manifest_v0.csv (one row per image)
4. Convert JSON polygons -> lesion masks (+ oral cavity masks if present)
5. Overlay visualisations — verify masks line up before any training
6. Patient-level split -> split_v0.csv, with the leakage assertion
7. Dataset + transforms (letterbox, normalize, augmentation), with small tests
8. Train baseline U-Net + ResNet34
9. Evaluation script (Dice, IoU, HD95, detection rate, FP rate, by lesion size, CIs)
10. Post-processing + crop generation (box + margin, square, resize, full-image fallback)

Only after step 10 works: the comparison models, the enhancement experiments, and
the three-variant experiment.

## 7. Manifest schema

One CSV, one row per image, version-controlled. NOT Excel (it silently converts IDs
and dates and keeps no history).

| column | meaning |
|---|---|
| image_id | stable unique ID; also the filename used in the annotation tool |
| patient_id | pseudonymous; drives the split |
| visit_id | same patient, different visits |
| orig_path | path to the untouched original |
| level1_label | normal / ulcer / non_ulcer_lesion |
| level2_label | malignant / traumatic / skin_associated / NA |
| label_source | histopathology / clinical |
| width, height | original pixel dimensions |
| device, capture_date | for confounding checks |
| quality_flag | ok / blur / glare / partial |
| duplicate_group | near-identical burst shots |
| annotation_status | none / draft / reviewed / approved / rejected |
| include, exclude_reason | excluded images keep a row and a reason |
| split | train / val / test (frozen once shared) |

For the demo dataset, map its own fields onto this schema rather than inventing a
different one — the goal is code that works unchanged on the real data.

## 8. Experiments (all proposed; none run)

| ID | Experiment |
|---|---|
| PRE-01 | Measure image sizes and EXIF rotation |
| PRE-02 | CLAHE on the lightness channel vs none |
| PRE-03 | Sharpening / edge enhancement vs none |
| PRE-04 | Denoising (low-pass: Gaussian / median / bilateral) vs none |
| PRE-05 | Noise augmentation during training vs none |
| SEG-01 | Baseline: U-Net + ResNet34 (also three-variant B) |
| SEG-02 | U-Net + EfficientNet-B3 |
| SEG-03 | DeepLabV3 or V3+ (to confirm) |
| SEG-04 | Lightweight: small classical U-Net and/or MobileNetV2/EfficientNet-B0 encoder |
| SEG-05 | Three-variant A: cavity first, then lesion |
| SEG-06 | Three-variant C: cavity + lesion together |
| SEG-07 | Crop context margin 0% / 15% / 30% (joint with classification member) |

Fair-comparison rule: same split, augmentation, input size, loss and training budget.
Only the thing under test changes. Compare mean ± SD over seeds or folds — on a small
dataset the gap between architectures is often smaller than seed-to-seed variation.

Record for every run: ID and date, hypothesis, dataset version and split, architecture,
preprocessing and augmentation, hyperparameters and seeds, metrics, baseline comparison,
results with uncertainty, interpretation, next steps.

Training starting points (conventional, not tuned): 512x512 letterbox, AdamW lr 1e-4
wd 1e-4, batch 8, up to ~100 epochs with early stopping on validation Dice (patience
~15), mixed precision, 3 seeds, model selection on best validation Dice.

## 9. Known traps in this project

- "Noise removal by high-pass filtering" (from the supervisor meeting) is backwards:
  high-pass keeps edges AND noise. Denoising needs low-pass. Clarify before running.
- Histogram equalization on RGB shifts colours. Use CLAHE on the L channel in LAB.
- "Adding noise" is augmentation (training only), not preprocessing (all splits).
- "96-98% accuracy acceptable" (supervisor): confirm whether he meant Dice/IoU or pixel
  accuracy. Pixel accuracy is meaningless here.
- Removing small predicted components can delete real small lesions. Set the minimum
  area from measured lesion sizes, not a guess.
- In the demo JSON, images with no annotation are NOT automatically healthy. Healthy =
  empty mask; unannotated = exclude from segmentation training. Cross-check with the
  category CSV before assuming.
- Three-variant A and C require oral cavity polygons. Confirm they exist in the JSON.
- For variant C use two sigmoid output channels, not softmax — a pixel can be both
  cavity and lesion.

## 10. Still open

1. Supervisor: did "96-98% accuracy" mean Dice/IoU or pixel accuracy?
2. Supervisor: DeepLabV3 or DeepLabV3+?
3. Supervisor: is three-variant A a two-stage pipeline or a single model with attention?
4. Supervisor: "lightweight" for phone deployment, or just smaller models?
5. Clinicians: ulcer mask boundary — floor only, or floor + surrounding halo?
6. Group: annotate oral cavity on our real data or not?
7. Group: multi-lesion crop policy (largest component vs box over all vs one crop each)?
8. Group + classification member: crop handover format, size, naming, fallback flag.
9. Supervisor: approved compute location for real patient data (university GPU vs cloud).
10. Unknown: per-class patient counts — decides single split vs grouped cross-validation
    (rule of thumb: fewer than ~15-20 patients in a class means cross-validation).

## 11. How to work with me

- Tell me what is wrong and what should not be done. Do not just agree.
- Distinguish verified evidence, my interpretation, and proposals.
- Never fabricate papers, citations, numbers, datasets or results. Say "Not Reported"
  when something is absent.
- Explain intuition first, then the maths and implementation.
- Flag leakage, class imbalance, overfitting and evaluation risks as they arise.
- One step at a time; verify each step works before moving on.