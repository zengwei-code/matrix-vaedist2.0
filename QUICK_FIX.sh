#!/bin/bash
# 快速修复脚本 - 安装依赖并下载模型

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║            Matrix VAE 蒸馏 - 离线部署快速修复                  ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# 检查是否在 vaedist 环境中
if [ "$CONDA_DEFAULT_ENV" != "vaedist" ]; then
    echo "❌ 错误：请先激活 conda 环境"
    echo "   conda activate vaedist"
    exit 1
fi

echo "✅ Conda 环境已激活: $CONDA_DEFAULT_ENV"
echo ""

# Step 1: 安装 diffusers
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 1/4: 检查并安装 diffusers"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python -c "import diffusers" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "✅ diffusers 已安装"
else
    echo "⏳ 正在安装 diffusers..."
    pip install diffusers
    if [ $? -eq 0 ]; then
        echo "✅ diffusers 安装成功"
    else
        echo "❌ diffusers 安装失败"
        exit 1
    fi
fi

# Step 2: 安装其他依赖
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 2/4: 安装其他依赖"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

pip install -r requirements.txt
if [ $? -eq 0 ]; then
    echo "✅ 依赖安装完成"
else
    echo "⚠️  部分依赖安装失败，继续执行..."
fi

# Step 3: 下载 LPIPS AlexNet
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 3/4: 下载 LPIPS AlexNet 权重"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 确定下载路径
if [ -n "$TORCH_HOME" ]; then
    CHECKPOINTS_DIR="$TORCH_HOME/hub/checkpoints"
else
    CHECKPOINTS_DIR="$HOME/.cache/torch/hub/checkpoints"
fi

mkdir -p "$CHECKPOINTS_DIR"
ALEXNET_PATH="$CHECKPOINTS_DIR/alexnet-owt-4df8aa71.pth"

if [ -f "$ALEXNET_PATH" ]; then
    echo "✅ AlexNet 已存在，跳过下载"
else
    echo "⏳ 正在下载 AlexNet (233 MB)..."
    echo "   位置: $ALEXNET_PATH"
    echo "   来源: 清华镜像"
    
    cd "$CHECKPOINTS_DIR"
    wget -c https://mirrors.tuna.tsinghua.edu.cn/pytorch-models/alexnet-owt-4df8aa71.pth 2>/dev/null
    
    if [ $? -ne 0 ]; then
        echo "   清华镜像失败，尝试官方源..."
        wget -c https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth
    fi
    
    if [ -f "$ALEXNET_PATH" ]; then
        SIZE=$(ls -lh "$ALEXNET_PATH" | awk '{print $5}')
        echo "✅ AlexNet 下载成功 ($SIZE)"
    else
        echo "❌ AlexNet 下载失败"
        echo ""
        echo "请手动下载："
        echo "  wget https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth"
        echo "  mv alexnet-owt-4df8aa71.pth $ALEXNET_PATH"
        exit 1
    fi
fi

# Step 4: 验证
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Step 4/4: 验证配置"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/check_models.sh

if [ $? -eq 0 ]; then
    echo ""
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║                    ✅ 修复完成！                               ║"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "下一步："
    echo "  cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0"
    echo "  bash scripts/run_cache.sh"
else
    echo ""
    echo "╔════════════════════════════════════════════════════════════════╗"
    echo "║                ⚠️  部分问题未解决                             ║"
    echo "╚════════════════════════════════════════════════════════════════╝"
    echo ""
    echo "请检查上面的错误信息并手动修复"
fi



