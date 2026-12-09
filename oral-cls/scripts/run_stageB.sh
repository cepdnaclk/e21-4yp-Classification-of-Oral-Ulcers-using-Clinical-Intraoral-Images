#!/usr/bin/env bash
# Stage B: fine-tune each encoder for l1, l2 and flat (seed 0), then evaluate routing.
# Usage: bash scripts/run_stageB.sh [models...]   default: resnet50 convnext_tiny efficientnet_b0
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=${*:-"resnet50 convnext_tiny efficientnet_b0"}
python scripts/cache_images.py --size 224 || true          # skips if the cache exists
for m in $MODELS; do
  for task in l1 l2 flat; do
    echo "=== $m / $task"
    python scripts/train.py --model "$m" --task "$task" --seed 0
  done
  python scripts/eval_stageB.py --model "$m" --seed 0
done
