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

- Real dataset: ONLY the clean release v1.0 is on the server (raw deleted 2026-12-29). Annotations
  NOT yet available. Per-class patient counts still unknown.
- NOW: working through §2a (real data, before annotations). Update its status column as
  work happens.
- No experiments have been run. Nothing below is a result.
- The DEMO run (Devindi's dataset) is finished; it built and debugged the pipeline.
- Demo plan progress: Step 1 (setup) done. Step 2 (inspect data) done —
  scripts/inspect_data.py, report in <derived_root>/reports/step02_inspect.txt.
  Step 3 (manifest) done — scripts/build_manifest_demo.py ->
  <derived_root>/manifest/manifest_v0.csv (3,000 rows; 2,999 included, 1 excluded:
  N-260-01.jpg truncated JPEG, bottom 223 rows missing).
  Step 4 (masks) done — scripts/make_masks.py -> <derived_root>/masks_v0/
  {lesion,cavity}/<image_id>.png + mask_stats_v0.csv, lesion_instances_v0.csv,
  flagged_v0.csv (85 images to review in Step 5).
  Step 5 (overlays) done — scripts/make_overlays.py -> <derived_root>/overlays_v0/
  (346 panels: 25 critical, 60 self-intersect, 145 EXIF, 20 smallest, 100 random).
  Reviewed by me 2026-12-07: all masks follow their polygons. N-226-01 EXCLUDED
  (cavity outline labelled as Lesion; rule REJECTED_ANNOTATIONS in build_manifest_demo.py,
  decided before training). Now 2,998 included, 2 excluded; 84 flagged.
  (Derived outputs were rebuilt 2026-12-07 after accidental deletion; counts matched.)
  Step 6 (split) done 2026-12-08 — scripts/make_split.py -> <derived_root>/splits/split_v0.csv
  (FROZEN; script refuses to overwrite). StratifiedGroupKFold(20 folds, seed 42): 3 folds test,
  3 val, 14 train. Patients 498/108/108 (69.7/15.1/15.1%); included images 2092/445/461.
  OCA patients 43/9/9. Leakage assertion passes (every patient in exactly one split).
  Step 7 (dataset + transforms) done 2026-12-08 — src/oralseg/data.py (SegDataset,
  build_transforms, worker_init), scripts/build_cache.py -> <derived_root>/cache_1024_v0/
  (2,998 images, longest side 1024, JPEG q95 + lossless NEAREST masks, 525 MB; regenerable).
  Train aug (conventional, untuned, fixed for all comparisons): hflip 0.5; Affine p0.7
  rot +-15, scale 0.9-1.1, shift +-10%; brightness/contrast +-10% p0.5. No hue/colour shifts.
  Then letterbox 512 (pad 0) + ImageNet normalise. All 2,269 lesion images non-empty at 512
  (min 36 px, p5 1,027 px). Loader ~240 img/s with 4 workers (~9 s per train epoch).
  Step 8 code done 2026-12-08 — scripts/train_seg.py, src/oralseg/{model,metrics}.py.
  Runs -> <derived_root>/runs/<exp>_<arch>-<enc>_s<seed>_<time>/ (config.json, log.csv,
  best.pt, last.pt; --resume <dir>). Test split is never loaded during training.
  Overfit check (8 lesion images, no aug): Dice 0.03 -> 0.98 in 150 epochs. PASSED.
  Demo-Mac speed (M1, 8 GB, MPS, batch 8): fp32 1.74 s/batch, ~8 min/epoch, 5.0 GB.
  AMP on MPS measured 2.4x slower, so --amp auto turns it off on MPS/CPU ONLY; on CUDA
  (the server) it stays on, as §8 specifies. This is a Mac workaround, not a project setting.
  DECIDED 2026-12-08: full SEG-01 training (3 seeds) is DEFERRED to the server with real data.
  The demo trains only a short 5-epoch model (--exp DEMO-short) so Steps 9-10 can be built and
  tested end to end. Its scores are meaningless (pipeline test only). A demo checkpoint is never
  continued on the server (different data; demo permission is Mac-only).
  Demo-Mac encoder speed (MPS): ResNet34 8.8 min/epoch, ResNet18 5.5; MobileNetV2 unusable
  (>2.7 h for 20 batches; depthwise convs on MPS) -> EfficientNet-B0/B3 likely the same. Says
  nothing about the server.
  Step 9 (evaluation) done 2026-12-08 — scripts/evaluate_seg.py, src/oralseg/evaluate.py ->
  <run>/eval_<split>/ (per_image.csv, per_lesion.csv, report.txt, worst/). Scores at ORIGINAL
  resolution (letterbox undone via the same transform); Dice/IoU/HD95 per image on lesion
  images; lesion-level detection = any overlap (instance ids); normal-image FP incl. by device
  and largest false region (input for Step 10 min-area); size groups = TRAINING tertiles;
  95% CI bootstrap over patients (1000). Test split refused without --confirm-test.
  Demo run (5 epochs, val, meaningless as a result): Dice 0.49; small/medium/large 0.23/0.46/0.71;
  lesions detected 92%; normal images with any FP 84%.
  Step 10 done 2026-12-08 — src/oralseg/{postprocess,infer}.py, scripts/make_crops.py ->
  <derived_root>/crops_v0/<run>/m<margin>_s<size>_<mode>/<split>/ + crops_<split>.csv + gallery.
  Cleaning: fill enclosed holes, remove regions < min area. MIN AREA RULE (fixed from TRAINING
  lesion sizes before any cleaned result): 0.5 x 1st percentile of training lesion area = 0.03%
  of image (demo). Crops from PREDICTED masks: one per region, largest first (group decision
  pending, §10 item 7), box + 15% margin (SEG-07 option), square, cut from the ORIGINAL photo,
  zero-padded at edges, 512 px (configurable, §10 item 8); none left -> whole photo letterboxed,
  fallback=1. evaluate_seg.py now reports raw vs cleaned side by side (section 6).
  Demo (5-epoch model, val): cleaning changed almost nothing (FP regions are large, not specks);
  926 crops from 445 images; 92 of 109 normal images got false crops; 8 lesion images fell back.
  CROP MODES (added 2026-12-16, both kept): --crop-mode pad (default, original: centred,
  black outside the photo) and shift (square capped at the photo's short side, slid inside the
  photo; black only if the region is longer than the short side). Reason: with pad, black
  borders follow lesion size, so class (demo val: OCA 58%, OPMD 49%, Benign 33%, Healthy 28%
  of crops padded) -> classifier shortcut risk "black border = cancer". Effect on the
  classifier unknown -> classification members compare both; crops_<split>.csv has pad_pct.
  Demo val: padded crops pad 356/901 (87 >25% black) vs shift 38/901 (1 >25%).
  ALL 10 DEMO STEPS DONE (pipeline end to end). Next: prepare comparison experiments for the
  server; ask supervisor §10 items 1-4; group decisions §10 items 7-8.
- WHERE THINGS RUN: the DEMO runs on my Mac (M1, 8 GB, Apple GPU/MPS) only because the
  demo dataset's permission is local to this Mac. ALL REAL-DATA work (training, evaluation,
  experiments) runs on the SERVER (CUDA GPU). Do NOT shape code, defaults or project
  settings around the Mac: keep §4/§8 settings as written, keep code device-agnostic
  (paths via configs/paths.yaml, device auto-detected, --workers/--batch as CLI options).
  Any Mac-only workaround must be automatic for MPS/CPU or a CLI flag, labelled as such,
  and must not change what the server does. Mac speed numbers say nothing about the server.
- Dataset-specific settings live ONLY in configs/datasets.yaml (tracked; category column,
  split label + severity order, review notes), selected by `dataset:` in paths.yaml. Normal image
  = manifest level1_label == "normal" (oralseg.manifest.is_normal), never a dataset's own label.
  Real data needs: a manifest adapter for release v1.0 (§2a R5), possibly a new annotation
  reader in make_masks.py, a datasets.yaml block, and paths.yaml on the server. Everything else runs unchanged.
- Server real data: /new-home/e21/e21442/fyp-dataprep/release/dataset_v1.0 (READ-ONLY, frozen:
  never edit, rename or delete). The raw folder oral-ulcer-raw was deleted 2026-12-29.
- Demo-Mac paths: raw data in ~/Documents/fyp/ (Images/, Annotation.json, two CSVs);
  derived outputs in ~/oral-seg-derived/. Set in configs/paths.yaml (git-ignored).
- All .csv/.json are git-ignored by default; the demo manifest stays out of Git
  (permission is local-only). Real-data manifest: decide later, add with `git add -f`.

## 2a. Current plan: real data, until the annotations arrive

Source of truth = the group's cleaned release **v1.0**, built by the `fyp_dataprep` repo
(received as `fyp_dataprep.bundle` + SETUP_NEW_MEMBER.md). Do NOT redo its cleaning or
build a second manifest from the raw folders. Duplicates and blurred images were already
handled there by the group. v1.0 was rebuilt on the server on
2026-12-28; the cleaned images do not need uploading.

PLAN CHANGE DONE 2026-12-29 (my decision): use ONLY v1.0; `oral-ulcer-raw` was permanently deleted.
Checked before deletion: 5,733 files = 5,733 images.csv rows, unique image_ids and original-file
hashes, 1,299 patients; 5,733 files still present after it. Consequences: v1.0 cannot be rebuilt here; the
980 unreleased images and the Excel sheets are off the server; fyp-dataprep's `FYP Data Copy` link is
now broken; v1.1 (diagnosis labels) may have to be built by a member who still has the raw data.

| # | Step | Status (2026-12-28) |
|---|---|---|
| R1 | Copy `fyp_dataprep.bundle` to the server, clone it, read its CLAUDE.md + DATASET_LOG.md | DONE 2026-12-28: cloned to /new-home/e21/e21442/fyp-dataprep; both tags present |
| R2 | Rebuild v1.0 from the raw data and verify it (checks below) | DONE 2026-12-28: all counts, the image-ID hash and the Phase 4 flag counts match the group's log. Output: /new-home/e21/e21442/fyp-dataprep/release/dataset_v1.0 (11 GB). My own check found no embedded metadata; the group's official 05b PASS is still PENDING (script missing), so do not share or upload the images yet. `FYP Data Copy` there linked to the originals (now deleted) |
| R3 | Read the log: reused patient IDs, near-duplicates, diagnosis mapping (see below) | DONE 2026-12-28 |
| R4 | Server setup for oral-seg: Linux venv, configs/paths.yaml | DONE 2026-12-29: use `/var/tmp/e21442-oral-seg/venv/bin/python` (local disk; the .venv on /new-home did not load torch within 90 s; rebuild from requirements.txt if lost). paths.yaml -> v1.0, outputs -> /new-home/e21/e21442/oral-seg-derived-real; annotations_json may be null until annotations arrive. check_setup OK (5,733 images, CUDA, 3 GPUs), 58 tests pass, small U-Net AMP step on GPU OK. Open: ask the admin for a group-only /scratch1 folder before R8 |
| R5 | Adapter: v1.0 images.csv -> manifest (§7) + `real_ulcer_v1` block in datasets.yaml | DONE 2026-12-29: scripts/build_manifest_real.py -> <derived_root>/manifest/manifest_v0.csv (5,733 images, 1,299 patients, 27 batches; re-compared with images.csv, 0 differences). Every image is include=False `awaiting_annotation` and level1/level2 = NA until R6/R8. `split_severity: null` blocks make_split until R7. All file names checked, only 100 random images opened: run `--check-all` once before R8 (~30 min on a busy disk; build_cache does not compare sizes). 15 patients appear in more than one batch |
| R5b | PRE-01 data exploration (descriptive, no images selected or excluded) | DONE 2026-12-29: scripts/explore_release.py -> <derived_root>/reports/explore_v1.0.txt. Median 4000x3000, 92% are 4:3 (25% padding at 512); 1 image < 512 px, 28 < 1024 px. Images/patient median 4, max 27; 332 patients have one image. Blur: SL46 9.6% (82 of 172 flagged), SL52 20% low_res. IMPORTANT: image category and histopathology were recorded ONLY in SL40 and SL46, so "SL46 holds most malignant cases" may partly be a recording effect; check once labels exist |
| R5c | Enhancement previews for PRE-02..04 (looking only; nothing adopted) | PREVIEWS DONE 2026-12-29, my visual review pending: src/oralseg/enhance.py (lightness channel only, untuned) + scripts/preview_enhance.py -> <derived_root>/previews/enhance (15 panels, measures.csv; 36 images). Median vs original: sharpen 2.8x sharpness, 1.8x noise; CLAHE 3.5x, 2.2x; all denoisers lose more sharpness than noise. High-pass alone destroys colour: rejected as input. Gamma (brightness) is an EXTRA candidate, not in the group's PRE list. Whether any method helps can only be decided with masks |
| R5d | Comparison experiments built, waiting for data | DONE 2026-12-29: configs/experiments.yaml (baseline + exactly one change, enforced); `train_seg.py --exp <id> --seed <n>`; scripts/compare_runs.py (mean +- SD over seeds, paired difference from SEG-01 with patient bootstrap, refuses unfair comparisons); scripts/bench_models.py. All 15 runnable ids passed train -> evaluate -> compare on SYNTHETIC images (scores meaningless). SEG-05 blocked: supervisor decision (§10 item 3). SEG-06 refuses images without a cavity mask. Small U-Net has no ImageNet weights, so SEG-04a compares size and pretraining together. Fixed: runs are no longer all stamped "DEMO DATASET"; a last training batch of ONE image is skipped (DeepLab crash). Batch 8 at 512: 2.1-5.6 GB GPU. $ORALSEG_PATHS selects another paths file |
| R6 | Class labels approved by a clinician; count PATIENTS per class | not started |
| R7 | Choose single split vs grouped CV (§10 item 10); freeze the patient-level split | not started |
| R8 | Sample annotation export -> write and test the reader; cache images; preview PRE-02..04 | not started |

When the first annotation batch arrives: masks -> overlay review -> overfit check -> SEG-01.
Review the first batch's overlays before the remaining batches are annotated.

R2 checks (from SETUP_NEW_MEMBER.md; stop and report if any differs, never "fix" the data):
- tags `v1.0` and `batch01` exist; inventory 6,713 images, 0 unreadable
- manual corrections used: 134; Phase 5: images 5733, patients 1299, batches 27
- image-ID hash `f8f4f18286a6` (proves the same image IDs, NOT identical image contents)
- 5,733 images built, and 05b_check_deid.py prints PASS
- The manual is for Windows CMD. On the server run the Python commands inside the .bat
  files directly; do not edit that repo's scripts or decision files.
- v1.0 is FROZEN: any change is a new version, agreed with the group and logged. Never
  commit its images, Excel files, reports/, release/ or *_LOCAL_ONLY* files.

R3 findings (source: fyp-dataprep/DATASET_LOG.md):
- Patient numbers restart in each folder. RESOLVED there: patient key = folder + prefix +
  number, merged by hospital number where one exists. SL 20-39 have no hospital numbers, so a
  patient numbered twice there cannot be detected.
- Folders SL 07-15 are excluded (no patient key): 912 images.
- Near-duplicates were reviewed: 32 cross-patient look-alike pairs were judged different
  people. Accepted leakage risk; do a sensitivity check after training.
- Diagnoses are NOT mapped: 285 raw values, 0% mapped. The mapping will arrive as v1.1 (same
  images, new label columns). The class scheme is a supervisor/clinician decision.
- Ulcers are rare: 16 traumatic patients (30 images) in the whole dataset; RAU fits no Level 2 class.
- SL 46 is a batch-effect risk (blurrier, holds most malignant cases): report results per batch.
- Annotation batch 01 = 2,004 images / 464 patients, chosen to over-represent likely ulcers; its
  class mix is NOT the dataset's. Upload was pending supervisor approval on 2026-12-18.
- image_id = first 8 characters of the original file's SHA-256: join annotations on it.
- 05b_check_deid.py is named in the manual but is NOT in the bundle: ask KT for it.
- v1.0 removes EXIF, so device/capture_date (§7) are unavailable from the release; use `batch`.

Existing scripts hard-code `_v0` paths: give the real data its own derived_root so demo and
real outputs never mix.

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
- Local copy: annotations are in ONE JSON file for all 3,000 images

Verified on the local copy (Step 2, scripts/inspect_data.py):
- Filenames are `X-p-i.jpg` (prefix C/K/N/R/S); C images have 4 parts (`C-p-q-i.jpg`).
  patient_id = first two parts (e.g. `R-12`). Confirmed: all 714 patients in
  Patientwise_Data.csv match, and per-patient image counts match `Image Count` 714/714.
- Folder, JSON and Imagewise_Data.csv agree exactly on the 3,000 image names.
- Class counts match the paper exactly (OCA 129, OPMD 1394, Benign 748, Healthy 729).
- JSON categories: 1 = Lesion (3,358 polygons), 2 = Oral Cavity (3,000 polygons).
  Oral cavity polygons EXIST, so three-variant A and C are possible on the demo data.
  One Benign image has no cavity polygon; one OPMD image has two.
- All 729 Healthy images have 0 lesion polygons; every non-Healthy image has >=1.
  On THIS dataset, no lesion polygon = Healthy = empty mask.
- 145 images have EXIF rotation (140 x orientation 6, 3 x 8, 2 x 3). Polygons are in
  the EXIF-UPRIGHT frame, so load with oralseg.io.load_image (applies EXIF).
- 193 of 714 patients have images in more than one Category, so a patient-level
  stratification label must be chosen for the split (see §10).
- Image-name prefix is strongly confounded with class (C = 253/254 Healthy).
  Probably the collection source. Shortcut-learning risk; tell the classification members.
- Lesion size (polygon area): median 2.6% of image, p5 0.2%. At 512 letterbox:
  170 lesions < 300 px, 12 < 50 px.
- One Benign image: CSV says 2 lesions, JSON has 3, AND it has no oral cavity polygon.
  Likely the cavity polygon was labelled as Lesion. Check in Step 5 overlays; if
  confirmed it would put a whole-mouth region into the lesion mask.
- Device (EXIF) is confounded with class: samsung SM-A225F = 218/219 Healthy; 33 images
  have no EXIF device/date. Capture years 2018-2023. Risk: FP rate on normal images may
  look better than it is (model can learn "this camera = empty mask"). Report FP on
  normal images by device in Step 9.
- Demo manifest mapping: level1_label = normal (Healthy) / NA (OCA, OPMD, Benign) —
  demo classes are NOT mapped onto ulcer classes. annotation_status = external.
  quality_flag = unchecked. visit_id and duplicate_group = NA (not available).
- CSV column `'Chewing_Betel_Quid '` has a trailing space.
- N-260-01.jpg is a truncated JPEG (PIL verify() did NOT catch it; only a full decode
  does). Excluded under the pre-written "unreadable" rule. load_image() stays strict —
  never set PIL LOAD_TRUNCATED_IMAGES globally.
- Lesion annotation geometry (Step 4, rules fixed before training):
  * 6 degenerate lesion polygons (<3 distinct points / zero area = accidental clicks)
    in 6 images are DROPPED. Without this, min "lesion" size was 1 px.
  * 79 self-intersecting lesion polygons in 78 images. Even-odd filling dropped up to
    ~70% of a lesion (R-166-02/03/04, R-159-07, R-193-03, N-099-01, N-142-01);
    now filled as everything the outline encloses. Verify those 8 in Step 5.
  * Mask convention: lesion PNG = instance ids 0..N (largest drawn first), cavity 0/1,
    full upright resolution, lossless PNG. Binary target = mask > 0.
- Lesions lie inside the oral cavity polygon almost always (p95 0.02% outside), except
  N-226-01 (no cavity polygon; lesion area 57% of image), which supports the
  "cavity labelled as lesion" hypothesis for that image -> EXCLUDED after Step 5 review.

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
| quality_flag | ok / blur / dark / bright / low_res / glare / partial / unchecked |
| duplicate_group | near-identical burst shots |
| annotation_status | none / draft / reviewed / approved / rejected |
| include, exclude_reason | excluded images keep a row and a reason |
| split | train / val / test (frozen once shared) |

For the demo dataset, map its own fields onto this schema rather than inventing a
different one — the goal is code that works unchanged on the real data.

## 8. Experiments (all proposed; only PRE-01, a measurement, is done)

Exact settings live in configs/experiments.yaml (SEG-03/04 and PRE-04 are split into a/b/c there;
PRE-06 gamma is an extra idea the group has not agreed). SEG-07 is not in it: it needs the classifier.

| ID | Experiment |
|---|---|
| PRE-01 | Measure image sizes (done for v1.0, §2a R5b; EXIF rotation was already applied and removed in the release) |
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
LR schedule (added to the baseline 2026-12-08, BEFORE any full run): ReduceLROnPlateau on
validation Dice, factor 0.5, patience 5, min lr 1e-6. Conventional values, not tuned.
Rule: the baseline recipe holds only standard practice decided BEFORE results; anything
uncertain (PRE-xx, SEG-xx) stays a separate experiment. Recipe is now FROZEN for all
comparisons; changing it means re-running every experiment.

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
- Three-variant A and C require oral cavity polygons. VERIFIED: they exist in the demo
  JSON. Still unknown for our real data (see §10 item 6).
- Demo JSON is non-standard COCO: `segmentation` is a FLAT [x,y,...] list (not a list
  of polygons), and `images` has no width/height. pycocotools may misread it; take
  image sizes from the files after EXIF transposition.
- Demo JSON `area` field is unreliable: it matches neither polygon nor bbox area.
  Never use it; compute polygon area yourself.
- Do not use the COCO `area` field or a guess to set the minimum component size in
  post-processing; use the measured lesion-size distribution (Step 2 report §6b).
- DataLoader workers get identical COPIES of the augmentation RNG: without
  worker_init_fn=oralseg.data.worker_init every worker (and every epoch) repeats the same
  'random' augmentations. Verified on this setup; regression test in tests/test_data.py.
- (Demo Mac only) On macOS, DataLoader workers need code in a .py file with an `if __name__ == "__main__":`
  guard (spawn start method); piped/stdin code crashes the workers.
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
8. Group + classification member: crop handover format, size, naming, fallback flag,
   crop mode pad vs shift (compare on the classifier; see Step 10 record).
9. DECIDED 2026-12-28: this server is APPROVED for patient data (confirmed by me). Still to
   do: set up its configs/paths.yaml (§2a R4). GPUs are shared; check they are free first.
10. Unknown: per-class patient counts — decides single split vs grouped cross-validation
    (rule of thumb: fewer than ~15-20 patients in a class means cross-validation).
11. DECIDED 2026-12-08: most severe (OCA > OPMD > Benign > Healthy). Was: patient-level stratification label for the demo split — 193 patients span
    more than one Category (e.g. most severe: OCA > OPMD > Benign > Healthy?).

## 11. How to work with me

- Tell me what is wrong and what should not be done. Do not just agree.
- Distinguish verified evidence, my interpretation, and proposals.
- Never fabricate papers, citations, numbers, datasets or results. Say "Not Reported"
  when something is absent.
- Explain intuition first, then the maths and implementation.
- Flag leakage, class imbalance, overfitting and evaluation risks as they arise.
- One step at a time; verify each step works before moving on.
- ALWAYS keep this file current: whenever work starts, finishes or a decision is made, update
  §2/§2a (status, date, outcome) in the same session, without being asked.
