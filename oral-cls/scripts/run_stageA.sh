#!/usr/bin/env bash
# Stage A for all three encoders: frozen features -> logistic heads -> comparison (validation set).
set -euo pipefail
cd "$(dirname "$0")/.."
for m in resnet50 efficientnet_b0 convnext_tiny; do
  echo "=== $m: extracting features"
  python scripts/extract_features.py --model "$m"
  echo "=== $m: evaluating on validation"
  python scripts/eval_frozen.py --model "$m" | tee "/tmp/stageA_${m}_val.txt"
done
python scripts/compare_stageA.py
