#!/bin/bash
# 下载所有需要的模型文件

echo "===================================================="
echo "Downloading Required Model Files"
echo "===================================================="

EXIT_CODE=0

# 创建目录
mkdir -p ~/.cache/torch/hub/checkpoints/

# 下载 AlexNet（LPIPS）
echo ""
echo "1. Downloading LPIPS AlexNet (233 MB)..."
ALEXNET_PATH="$HOME/.cache/torch/hub/checkpoints/alexnet-owt-4df8aa71.pth"

if [ -f "$ALEXNET_PATH" ]; then
    echo "   ✅ AlexNet already exists, skipping"
else
    echo "   Trying Tsinghua mirror first..."
    wget -c https://mirrors.tuna.tsinghua.edu.cn/pytorch-models/alexnet-owt-4df8aa71.pth \
         -O "$ALEXNET_PATH" 2>/dev/null
    
    if [ $? -ne 0 ]; then
        echo "   Tsinghua mirror failed, trying official PyTorch..."
        wget -c https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth \
             -O "$ALEXNET_PATH"
    fi
    
    if [ $? -eq 0 ]; then
        echo "   ✅ AlexNet downloaded successfully"
    else
        echo "   ❌ Failed to download AlexNet"
        echo ""
        echo "   Manual download options:"
        echo "   1. wget https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth"
        echo "   2. wget https://mirrors.tuna.tsinghua.edu.cn/pytorch-models/alexnet-owt-4df8aa71.pth"
        echo "   3. Use a download manager or browser to download, then:"
        echo "      mv alexnet-owt-4df8aa71.pth ~/.cache/torch/hub/checkpoints/"
        EXIT_CODE=1
    fi
fi

# 检查 CogVideoX-2b VAE
echo ""
echo "2. Checking CogVideoX-2b VAE..."
VAE_PATH="../models_cache/CogVideoX-2b/vae/diffusion_pytorch_model.safetensors"

if [ -f "$VAE_PATH" ]; then
    SIZE=$(ls -lh "$VAE_PATH" | awk '{print $5}')
    echo "   ✅ CogVideoX-2b VAE exists ($SIZE)"
else
    echo "   ⚠️  CogVideoX-2b VAE not found"
    echo "   This should already be in models_cache/"
    echo "   If missing, download manually:"
    echo "   huggingface-cli download THUDM/CogVideoX-2b --local-dir ../models_cache/CogVideoX-2b"
fi

# 最终检查
echo ""
echo "===================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ All required models are ready!"
    echo ""
    echo "Next steps:"
    echo "  1. Run: bash scripts/check_models.sh"
    echo "  2. If check passes, run: bash scripts/run_cache.sh"
else
    echo "⚠️  Some downloads failed or models missing"
    echo "   Please complete manual downloads above"
fi
echo "===================================================="

exit $EXIT_CODE



