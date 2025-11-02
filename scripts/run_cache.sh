#!/bin/bash
# 缓存教师 VAE 潜向量
# 用法: bash scripts/run_cache.sh

# 🔧 强制使用本地模型（设置环境变量）
export TORCH_HOME="./models_cache"
export HF_HOME="./models_cache"
export HF_HUB_OFFLINE=1  # 强制离线模式

# 解决显存碎片化问题
export PYTORCH_ALLOC_CONF=expandable_segments:True

echo "================================"
echo "Caching Teacher VAE Latents"
echo "================================"

# 配置
DATA_ROOT="../DistDataSet"  # 视频文件目录（3000个视频）
OUTPUT_ROOT="Dataset/distill_cache"
TEACHER_MODEL="./models_cache/CogVideoX-2b"  # 使用本地模型
NUM_SAMPLES=2700  # 训练集：2700个视频
VAL_SAMPLES=300   # 验证集：300个视频（总计3000）
BATCH_SIZE=1      # 降低以适应A800-40GB显存限制
NUM_WORKERS=4

# 检查数据目录
if [ ! -d "$DATA_ROOT" ]; then
    echo "Error: Data root not found: $DATA_ROOT"
    echo "Please update DATA_ROOT in scripts/run_cache.sh"
    exit 1
fi

# 运行缓存脚本
# 注意：--num_processes 应该等于你的 GPU 数量
# 如果只有 1 个 GPU，改为 --num_processes=1
# 如果有 4 个 GPU，改为 --num_processes=4
accelerate launch --num_processes=8 tools/cache_teacher_latents.py \
    --data_root $DATA_ROOT \
    --output_root $OUTPUT_ROOT \
    --teacher_model $TEACHER_MODEL \
    --num_samples $NUM_SAMPLES \
    --val_samples $VAL_SAMPLES \
    --batch_size $BATCH_SIZE \
    --num_workers $NUM_WORKERS \
    --height 480 \
    --width 854 \
    --frames 16

echo ""
echo "================================"
echo "Caching complete!"
echo "Output saved to: $OUTPUT_ROOT"
echo "================================"


