#!/bin/bash
# 环境变量配置 - 用于离线部署

# PyTorch 模型缓存（LPIPS 等）
export TORCH_HOME="/data/matrix-project/zengwei-work/tiny-vae-train/models_cache"

# HuggingFace 模型缓存
export HF_HOME="/data/matrix-project/zengwei-work/tiny-vae-train/models_cache"
export TRANSFORMERS_CACHE="${HF_HOME}"
export HF_DATASETS_CACHE="${HF_HOME}"

# 离线模式（可选，取消注释以强制离线）
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

echo "✅ Environment configured for offline deployment"
echo "   TORCH_HOME: $TORCH_HOME"
echo "   HF_HOME: $HF_HOME"



