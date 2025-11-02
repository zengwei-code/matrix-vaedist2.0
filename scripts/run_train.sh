#!/bin/bash
# 训练学生 VAE
# 用法: bash scripts/run_train.sh

# 🔧 强制使用本地模型（设置环境变量）
export TORCH_HOME="./models_cache"
export HF_HOME="./models_cache"
export HF_HUB_OFFLINE=1  # 强制离线模式

# 解决显存碎片化问题
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "================================"
echo "Training VAE Distillation"
echo "================================"

# 配置
CACHE_ROOT="Dataset/distill_cache"
OUTPUT_DIR="outputs/$(date +%Y%m%d_%H%M%S)"
BATCH_SIZE=4
NUM_WORKERS=4
LR=1e-4
MAX_STEPS=50000

# 检查缓存目录
if [ ! -d "$CACHE_ROOT/train" ]; then
    echo "Error: Cache directory not found: $CACHE_ROOT/train"
    echo "Please run scripts/run_cache.sh first"
    exit 1
fi

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 训练
accelerate launch --num_processes=8 --mixed_precision fp16 train.py \
    --cache_root $CACHE_ROOT \
    --output_dir $OUTPUT_DIR \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --lr $LR \
    --max_steps $MAX_STEPS \
    --reconstruction_weight 1.0 \
    --perceptual_weight 1.0 \
    --kl_weight 1e-6 \
    --latent_weight 0.5 \
    --proj_coef 0.5 \
    --discriminator_weight 0.1 \
    --discriminator_start 5000 \
    --log_interval 50 \
    --save_interval 5000 \
    --mixed_precision fp16

echo ""
echo "================================"
echo "Training complete!"
echo "Output saved to: $OUTPUT_DIR"
echo "================================"



