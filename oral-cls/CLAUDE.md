# Oral Ulcer AI — Member 2: image feature extraction and two-level classification

Read this and ../oral-seg/CLAUDE.md (shared rules, data facts) at the start of every session.

## Role
I own: image encoder (ResNet50 baseline), Level 1 and Level 2 image-only classifiers,
routing, and classification evaluation. Member 1 owns data, split and segmentation.
Member 3 owns metadata fusion and uses my encoder features.

## Current status
- No experiments run. Nothing in this repo is a result yet.
- Working on a DEMO run with the Piyarathne et al. 2024 dataset (see ../oral-seg/CLAUDE.md §3).
- Demo scores are PIPELINE TESTS, never ulcer results.

## Demo proxy task (demo only; real ulcer labels replace it later)
- Level 1: Healthy / Benign / Suspicious (Suspicious = OPMD + OCA)
- Level 2 (predicted Suspicious only): OPMD vs OCA
- Comparison: flat 4-class model
- Demo category comes from Imagewise_Data.csv joined on image_id; Member 1's manifest
  keeps it NA on purpose. The mapping lives only in my code.

## Models to compare (ImageNet-pretrained, timm)
ResNet50 (baseline), EfficientNet-B0 (lightweight), ConvNeXt-Tiny (modern CNN).
Fair comparison: same split, preprocessing, input size, budget and seeds.

## Rules (in addition to ../oral-seg/CLAUDE.md §5)
- Never open, read or print data files, the manifest or derived outputs. Scripts print aggregates only.
- Use Member 1's split file. Never create a separate split.
- Load images only with oralseg.io.load_image (applies EXIF rotation).
- Letterbox resize (pad, never centre-crop). ImageNet normalization. Augment training only.
- Class weights from training data only. Model selection on validation macro-F1 only.
- Test set used once, at the end.
- Report per-class recall with counts, macro F1, confusion matrices, patient-bootstrap CIs.
- Check for shortcuts: report Healthy results by device and filename prefix
  (both are confounded with class on the demo data).
- All outputs go to <derived_root>/cls/, never inside the repo.
- Keep disk use low: save only the best checkpoint per run.
- Explain every new piece of code in plain language: I am new to deep learning.
