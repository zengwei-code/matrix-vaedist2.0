# 离线部署快速指南

> 本文档提供服务器网络不好情况下的模型下载和配置指南

---

## 🚨 问题

运行 `bash scripts/run_cache.sh` 时，脚本会尝试从网络下载模型，但服务器网络很慢。

---

## ✅ 解决方案

### Step 1：下载 LPIPS AlexNet 权重（必须）

**大小**：233 MB  
**用途**：感知损失计算

```bash
# 创建目录
mkdir -p ~/.cache/torch/hub/checkpoints/

# 下载（使用清华镜像，更快）
cd ~/.cache/torch/hub/checkpoints/
wget -c https://mirrors.tuna.tsinghua.edu.cn/pytorch-models/alexnet-owt-4df8aa71.pth

# 如果清华镜像不可用，使用官方源
wget -c https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth

# 验证下载
ls -lh alexnet-owt-4df8aa71.pth
# 应显示 233M
```

**或者使用自动下载脚本**：
```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/download_models.sh
```

---

### Step 2：检查所有模型是否就绪

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/check_models.sh
```

**预期输出**：
```
====================================================
Checking Model Files for Offline Deployment
====================================================

1. Checking CogVideoX-2b VAE...
   ✅ Found: ../models_cache/CogVideoX-2b/vae/diffusion_pytorch_model.safetensors (823M)

2. Checking LPIPS AlexNet...
   ✅ Found: ~/.cache/torch/hub/checkpoints/alexnet-owt-4df8aa71.pth (233M)

3. Checking Environment Variables...
   ℹ️  TORCH_HOME not set (using default ~/.cache/torch)
   ℹ️  HF_HOME not set (using default ~/.cache/huggingface)

4. Checking Python Environment...
   ✅ Python found: Python 3.10.x
   ✅ PyTorch: x.x.x
   ✅ diffusers installed
   ✅ lpips installed

====================================================
✅ All model files ready!
   You can start training in offline mode.
====================================================
```

---

### Step 3：重新运行缓存脚本

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0

# 如果之前运行失败，先停止：Ctrl+C

# 重新运行（现在会使用本地模型）
bash scripts/run_cache.sh
```

---

## 📋 需要的所有模型文件

| 模型 | 大小 | 位置 | 状态 | 必须 |
|------|------|------|------|------|
| CogVideoX-2b VAE | 823MB | `models_cache/CogVideoX-2b/vae/` | ✅ 已有 | ✅ |
| LPIPS AlexNet | 233MB | `~/.cache/torch/hub/checkpoints/` | ❌ 需下载 | ✅ |

---

## 🔧 已修改的文件

1. **`scripts/run_cache.sh`**
   - 修改 `TEACHER_MODEL` 为本地路径：`../models_cache/CogVideoX-2b`

2. **`tools/cache_teacher_latents.py`**
   - 添加 `local_files_only=True`，强制使用本地文件

---

## 📝 新增的工具脚本

1. **`scripts/check_models.sh`** - 检查所有模型文件是否就绪
2. **`scripts/download_models.sh`** - 自动下载缺失的模型
3. **`scripts/setup_env.sh`** - 环境变量配置（高级用法）

---

## 🚀 完整流程（从头开始）

```bash
# 1. 下载 AlexNet
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/download_models.sh

# 2. 检查模型
bash scripts/check_models.sh

# 3. 如果检查通过，开始缓存
bash scripts/run_cache.sh

# 4. 监控进度（另开终端）
watch -n 10 'ls -lh Dataset/distill_cache/train/ | wc -l'
```

---

## ❓ 常见问题

### Q1: AlexNet 下载失败怎么办？

**方法 1：使用浏览器下载**
- 访问：https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth
- 下载完成后：
  ```bash
  mv ~/Downloads/alexnet-owt-4df8aa71.pth ~/.cache/torch/hub/checkpoints/
  ```

**方法 2：使用其他机器下载后传输**
```bash
# 在有网络的机器上
wget https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth

# 传输到服务器
scp alexnet-owt-4df8aa71.pth user@server:~/.cache/torch/hub/checkpoints/
```

---

### Q2: 还有其他模型会下载吗？

**回答**：不会了。只需要：
1. ✅ CogVideoX-2b VAE（已有）
2. ✅ LPIPS AlexNet（按上述步骤下载）

训练和评估都只需要这两个模型。

---

### Q3: 如何验证模型加载成功？

**运行测试**：
```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
python << 'EOF'
# 测试加载 VAE
from diffusers import AutoencoderKLCogVideoX
vae = AutoencoderKLCogVideoX.from_pretrained(
    "../models_cache/CogVideoX-2b",
    subfolder="vae",
    local_files_only=True
)
print("✅ CogVideoX VAE loaded successfully")

# 测试加载 LPIPS
from lpips import LPIPS
lpips = LPIPS(net='alex')
print("✅ LPIPS AlexNet loaded successfully")

print("\n🎉 All models loaded! You're ready to train!")
EOF
```

---

## 📚 详细文档

完整的离线部署文档：`docs/8.离线部署与模型文件管理.md`

---

**最后更新**: 2025-10-29



