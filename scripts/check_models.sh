#!/bin/bash
# 检查所有模型文件是否就绪

echo "===================================================="
echo "Checking Model Files for Offline Deployment"
echo "===================================================="

EXIT_CODE=0

# 检查 CogVideoX-2b VAE
echo ""
echo "1. Checking CogVideoX-2b VAE..."
VAE_PATH="../models_cache/CogVideoX-2b/vae/diffusion_pytorch_model.safetensors"
if [ -f "$VAE_PATH" ]; then
    SIZE=$(ls -lh "$VAE_PATH" | awk '{print $5}')
    echo "   ✅ Found: $VAE_PATH ($SIZE)"
    if [ "$SIZE" != "823M" ]; then
        echo "   ⚠️  Warning: Expected size ~823M, got $SIZE"
    fi
else
    echo "   ❌ Missing: $VAE_PATH"
    echo "      Download from: https://huggingface.co/THUDM/CogVideoX-2b"
    EXIT_CODE=1
fi

# 检查 LPIPS AlexNet
echo ""
echo "2. Checking LPIPS AlexNet..."
LPIPS_PATH="$HOME/.cache/torch/hub/checkpoints/alexnet-owt-4df8aa71.pth"
if [ -f "$LPIPS_PATH" ]; then
    SIZE=$(ls -lh "$LPIPS_PATH" | awk '{print $5}')
    echo "   ✅ Found: $LPIPS_PATH ($SIZE)"
    if [ "$SIZE" != "233M" ]; then
        echo "   ⚠️  Warning: Expected size ~233M, got $SIZE"
    fi
else
    echo "   ❌ Missing: $LPIPS_PATH"
    echo "      Download command:"
    echo "      mkdir -p ~/.cache/torch/hub/checkpoints/"
    echo "      cd ~/.cache/torch/hub/checkpoints/"
    echo "      wget -c https://mirrors.tuna.tsinghua.edu.cn/pytorch-models/alexnet-owt-4df8aa71.pth"
    echo "      Or: wget -c https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth"
    EXIT_CODE=1
fi

# 检查环境变量
echo ""
echo "3. Checking Environment Variables..."
if [ -z "$TORCH_HOME" ]; then
    echo "   ℹ️  TORCH_HOME not set (using default ~/.cache/torch)"
else
    echo "   ✅ TORCH_HOME: $TORCH_HOME"
fi

if [ -z "$HF_HOME" ]; then
    echo "   ℹ️  HF_HOME not set (using default ~/.cache/huggingface)"
else
    echo "   ✅ HF_HOME: $HF_HOME"
fi

# 检查 Python 环境
echo ""
echo "4. Checking Python Environment..."
if command -v python &> /dev/null; then
    echo "   ✅ Python found: $(python --version)"
    
    # 检查关键库
    python << 'EOF'
import sys
try:
    import torch
    print(f"   ✅ PyTorch: {torch.__version__}")
except ImportError:
    print("   ❌ PyTorch not found")
    sys.exit(1)

try:
    from diffusers import AutoencoderKLCogVideoX
    print("   ✅ diffusers installed")
except ImportError:
    print("   ❌ diffusers not found")
    sys.exit(1)

try:
    from lpips import LPIPS
    print("   ✅ lpips installed")
except ImportError:
    print("   ⚠️  lpips not installed (run: pip install lpips)")
    
sys.exit(0)
EOF
    
    if [ $? -ne 0 ]; then
        EXIT_CODE=1
    fi
else
    echo "   ❌ Python not found"
    EXIT_CODE=1
fi

# 总结
echo ""
echo "===================================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ All model files ready!"
    echo "   You can start training in offline mode."
else
    echo "❌ Some model files or dependencies are missing!"
    echo "   Please fix the issues above before training."
fi
echo "===================================================="

exit $EXIT_CODE



