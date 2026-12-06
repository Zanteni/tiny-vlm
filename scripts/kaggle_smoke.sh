#!/usr/bin/env bash
# ~2-minute GPU pre-flight: run BEFORE the full sweep to catch GPU-only
# issues (fp16, CUDA timers, multi-GPU) without burning quota.
#   !bash scripts/kaggle_smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python -c "import torch, tinyvlm; print('tinyvlm', tinyvlm.__version__, '| torch', torch.__version__, \
'| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
LAUNCH="python -m"
[ "$NGPU" -gt 1 ] && LAUNCH="accelerate launch --multi_gpu --num_processes $NGPU --mixed_precision fp16 -m"
CKPT=/kaggle/working/checkpoints/smoke

$LAUNCH tinyvlm.cli.train configs/kaggle/baseline.yaml \
  train.run_name=smoke train.checkpoint_dir=$CKPT train.loggers=[console] \
  train.total_steps=300 train.warmup_steps=50 train.log_every=50 \
  train.eval_every=150 train.checkpoint_every=150 train.sample_every=300

python -m tinyvlm.cli.evaluate --checkpoint $CKPT/best.pt --splits test --n-errors 3

python -m tinyvlm.cli.benchmark --config configs/kaggle/baseline.yaml --checkpoint $CKPT/best.pt \
  --devices cuda --batch-sizes 32 --warmup 1 --iters 3

echo "SMOKE OK -- safe to run scripts/run_kaggle.sh"
