#!/usr/bin/env bash
# Full experiment sweep on Kaggle. Every run logs to W&B (project tiny-vlm).
#   !bash scripts/run_kaggle.sh                  # all experiments, 3 seeds
#   !EXPERIMENTS="baseline blind" SEEDS="0" bash scripts/run_kaggle.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENTS=${EXPERIMENTS:-"baseline blind causal_mask no_rope"}
SEEDS=${SEEDS:-"0 1 2"}
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
LAUNCH="python -m"
[ "$NGPU" -gt 1 ] && LAUNCH="accelerate launch --multi_gpu --num_processes $NGPU --mixed_precision fp16 -m"

for exp in $EXPERIMENTS; do
  for seed in $SEEDS; do
    run="kaggle-${exp}-s${seed}"
    ckpt="/kaggle/working/checkpoints/${exp}/s${seed}"
    $LAUNCH tinyvlm.cli.train "configs/kaggle/${exp}.yaml" \
      train.seed="$seed" train.run_name="$run" train.checkpoint_dir="$ckpt"
    tinyvlm-eval --checkpoint "$ckpt/best.pt" --splits test test_heldout \
      --loggers console wandb --run-name "eval-${run}" --output "$ckpt/eval.json"
  done
done

# CPU vs GPU, naive vs cached, with trained weights (realistic lengths)
tinyvlm-bench --config configs/kaggle/baseline.yaml \
  --checkpoint /kaggle/working/checkpoints/baseline/s0/best.pt \
  --devices cpu cuda --batch-sizes 1 32 256 --loggers console wandb
