#!/bin/bash
# 评估学生 VAE
# 用法: bash scripts/run_eval.sh <checkpoint_path>

# 🔧 强制使用本地模型（设置环境变量）
export TORCH_HOME="./models_cache"

if [ -z "$1" ]; then
    echo "Usage: bash scripts/run_eval.sh <checkpoint_path>"
    echo "Example: bash scripts/run_eval.sh outputs/xxx/checkpoints/step_050000.pt"
    exit 1
fi

CHECKPOINT=$1
DATA_ROOT="Dataset/distill_cache"
SPLIT="val"
NUM_SAMPLES=200

echo "================================"
echo "Evaluating VAE Distillation"
echo "================================"
echo "Checkpoint: $CHECKPOINT"
echo "Split: $SPLIT"
echo "================================"

python eval.py \
    --checkpoint $CHECKPOINT \
    --data_root $DATA_ROOT \
    --split $SPLIT \
    --num_samples $NUM_SAMPLES \
    --use_ema

echo ""
echo "================================"
echo "Evaluation complete!"
echo "================================"



