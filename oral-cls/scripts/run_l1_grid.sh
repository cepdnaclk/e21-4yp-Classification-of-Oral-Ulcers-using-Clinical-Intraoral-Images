#!/usr/bin/env bash
# Level 1 ablation: augmentation (on/off) x weighted loss (on/off).
# Finished runs are skipped, so after a crash just run the same command again.
# Usage: bash scripts/run_l1_grid.sh "<models>" "<seeds>"
#   e.g. bash scripts/run_l1_grid.sh "resnet50" "0"          (step 1: 4 runs)
#        bash scripts/run_l1_grid.sh "resnet50" "1 2"        (step 2: add seeds)
#        bash scripts/run_l1_grid.sh "efficientnet_b0 convnext_tiny" "0"
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS=${1:-resnet50}
SEEDS=${2:-0}
for m in $MODELS; do
  for s in $SEEDS; do
    for aug in off on; do
      for w in off on; do
        id="l1_${m}_aug$([ $aug = on ] && echo 1 || echo 0)_w$([ $w = on ] && echo 1 || echo 0)_s${s}_224"
        echo "=== $id"
        python scripts/train.py --model "$m" --task l1 --aug "$aug" --weighted "$w" --seed "$s" --workers 2
      done
    done
  done
done
python scripts/plot_curves.py --pattern "l1_*"
python scripts/compare_l1.py
