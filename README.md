# Matrix VAE Distillation 2.0

> 基于 **taehv** + **REPA-E** 的视频 VAE 蒸馏方案，实现 1.5-2× 推理加速

---

## 🎯 项目目标

将 Matrix 项目中的 `AutoencoderKLCogVideoX`（120M 参数）蒸馏为轻量级学生模型（40M 参数）：

- 🚀 **推理加速**: 1.5-2× FPS 提升
- 💾 **显存优化**: 减少 40-50% 显存占用
- 🎨 **质量保持**: PSNR > 28 dB, LPIPS < 0.15
- ⏱️ **开发时间**: 5-6 周（单阶段方案）

---

## 🌟 核心创新

### v2.0 方案的三大支柱

1. **基于 taehv 的轻量架构**
   - ✅ MemBlock: 时间记忆机制（每帧访问前一帧）
   - ✅ TPool/TGrow: 智能时间压缩/扩展
   - ✅ 已在 Hunyuan Video/CogVideoX 上验证有效

2. **REPA-E 的完整损失系统**
   - ✅ 6 个损失函数（vs v1.0 的 3 个）
   - ✅ 投影对齐损失（ICCV 2025，FID 1.12）
   - ✅ LPIPS 感知损失（weight=1.0，而非 0.1）

3. **单阶段直达方案**
   - ✅ 不分 Phase 1（2D）→ Phase 2（3D）
   - ✅ 从一开始就用最佳架构
   - ✅ 避免推倒重来的弯路

---

## 📚 文档体系

### 📖 [1. VAE蒸馏最佳实施方案](./docs/1.VAE蒸馏最佳实施方案.md) ⭐ **核心文档**
- 技术决策与理由（为什么用 taehv + REPA-E）
- 完整的代码实现（可直接复制使用）
- 详细的执行计划（Week 1-6）
- 60 分钟精读，包含 600+ 行可运行代码

### 📋 [CHECKLIST.md](./CHECKLIST.md) ⭐ **执行指南**
- 按周次组织的任务清单
- 每个阶段的验收标准
- 进度跟踪表格
- 随时查看，确保不遗漏任何步骤

### 📖 [0. 方案总览与导航](./docs/0.方案总览与导航.md)
- 项目概述与快速导航
- 常见问题 FAQ
- 10 分钟快速上手

### 📖 [3. 风险管理与问题诊断指南](./docs/3.风险管理与问题诊断指南.md)
- 问题诊断流程
- 应急预案
- 按需查阅

---

## 🚀 快速开始

### Step 1: 阅读文档（2-3 小时）

```
1️⃣ README.md (本文件)                  (10 min)  - 了解项目
2️⃣ docs/1.VAE蒸馏最佳实施方案.md      (60 min)  - 核心方案
3️⃣ CHECKLIST.md                       (20 min)  - 执行计划
```

### Step 2: 环境准备（1 天）

```bash
# 创建环境（注意：vaedist，不是 vaedist2）
conda create -n vaedist python=3.10 -y
conda activate vaedist

# 安装依赖
pip install torch==2.1.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate tensorboard
pip install lpips timm einops omegaconf wandb
pip install opencv-python pillow tqdm pyyaml torchmetrics

# 验证
python -c "import torch; print(f'GPUs: {torch.cuda.device_count()}')"
python -c "import lpips; print('LPIPS OK')"
```

### Step 3: 开始执行（5-6 周）

按照 `CHECKLIST.md` 逐步执行：
- Week 1: 数据准备
- Week 2: 模型实现（基于 taehv）
- Week 3: 损失函数（REPA-E）
- Week 4-5: 完整训练
- Week 6: 评估与集成

---

## 📊 技术方案概览

### 架构设计

```
学生模型（VAETaehvLight）
  ├─ 编码器
  │   ├─ Stage 1: TPool(2) + conv↓ + MemBlock×2
  │   ├─ Stage 2: TPool(2) + conv↓ + MemBlock×2
  │   └─ Stage 3: TPool(1) + conv↓ + MemBlock×2
  │
  └─ 解码器
      ├─ Stage 1: MemBlock×2 + Upsample↑ + TGrow(1)
      ├─ Stage 2: MemBlock×2 + Upsample↑ + TGrow(2)
      └─ Stage 3: MemBlock×2 + Upsample↑ + TGrow(2)

关键组件：
- MemBlock: 时间记忆（每帧 + 前一帧）
- TPool: 智能时间下采样（4:1）
- TGrow: 智能时间上采样（1:4）
```

### 损失函数配置

```python
L_total = (
    1.0 * L_pixel +      # 像素重建（L1）
    1.0 * L_lpips +      # LPIPS 感知损失
    1e-6 * L_kl +        # KL 正则化
    0.5 * L_latent +     # 潜向量 MSE
    0.5 * L_proj +       # 投影对齐（REPA 核心）
    0.1 * L_gan          # GAN（5000 步后启用）
)
```

---

## 📁 项目结构

```
matrix-vaedist2.0/
├── README.md                       # 本文件
├── CHECKLIST.md                    # ⭐ 执行清单
├── docs/                           # 📚 文档
│   ├── 0.方案总览与导航.md
│   ├── 1.VAE蒸馏最佳实施方案.md    # ⭐ 核心
│   └── 3.风险管理与问题诊断指南.md
│
├── models/                         # 🧠 模型（待实现）
│   ├── taehv_modules/             # 从 taehv 复制
│   └── vae_taehv_light.py         # 学生模型
│
├── losses/                         # 📉 损失（待实现）
│   ├── repa_modules/              # 从 REPA-E 复制
│   └── distill_loss.py            # 蒸馏损失
│
├── data/                          # 📦 数据（待实现）
│   └── dataset.py                 # 数据集类
│
├── tools/                         # 🛠️ 工具（待实现）
│   ├── cache_teacher_latents.py  # 数据缓存
│   └── eval.py                    # 评估脚本
│
├── configs/                       # ⚙️ 配置（待实现）
│   └── loss_config.yaml
│
└── train.py                       # 🚂 训练脚本（待实现）
```

---

## 🎯 预期效果

### 性能对比（基于合理预估）

| 指标 | 教师 VAE | 学生 VAE | 改善 |
|------|---------|---------|------|
| 参数量 | 120M | 40M | ↓ 67% |
| 推理速度 (单卡) | 10 FPS | 16 FPS | ↑ 60% |
| 显存占用 (单卡) | 8 GB | 4.5 GB | ↓ 44% |
| PSNR | 32 dB | 28-29 dB | -3 dB |
| LPIPS | 0.08 | 0.12-0.15 | +0.05 |
| 时间连贯性 | 38 dB | 36 dB | -2 dB |

---

## ⚠️ 重要提醒

### ✅ 必做事项
- **精读文档 1**: 不要跳过，包含所有关键实现细节
- **研究源码**: 花 1 天时间研究 taehv 和 REPA-E 的代码
- **按 CHECKLIST 执行**: 不要跳步骤

### ✅ 资源需求
- **GPU**: 最低 4×H100，推荐 8×H100
- **存储**: 1TB（用于数据缓存）
- **时间**: 5-6 周（包含风险缓冲）

### ✅ 技能要求
- 熟悉 PyTorch 基础
- 了解 VAE 原理
- **不需要**: GAN、Transformer 经验

---

## 🔍 v2.0 vs v1.0 的关键改进

| 维度 | v1.0（旧方案） | v2.0（新方案） | 改进 |
|------|--------------|--------------|------|
| 架构来源 | 从头设计 2D | 基于 taehv | ✅ 站在巨人肩膀上 |
| 时间建模 | Phase 2 才加 | 从一开始就有 | ✅ 避免推倒重来 |
| 损失函数 | 3 个基础损失 | 6 个完整损失 | ✅ 包含投影对齐 |
| LPIPS 权重 | 0.1（可选） | 1.0（必须） | ✅ 更重视感知质量 |
| 开发时间 | 7 周（两阶段） | 5-6 周（单阶段） | ✅ 更快交付 |
| 技术风险 | 中（需迭代） | 低（已验证） | ✅ 更稳定 |
| 预期 PSNR | 26-28 dB | 28-30 dB | ✅ 质量更好 |

**总结**: v2.0 是基于深度分析 taehv 和 REPA-E 后的**最佳实践方案**。

---

## 🆘 获取帮助

### 遇到问题？

1. **首先**: 查看 [文档 3 - 问题诊断指南](./docs/3.风险管理与问题诊断指南.md)
2. **然后**: 检查 CHECKLIST 对应阶段的"决策点"
3. **接着**: 在 Issue 中搜索类似问题
4. **最后**: 提交详细的问题报告

---

## 📝 项目状态

### 当前阶段
- [x] 方案设计完成
- [x] 文档编写完成（v2.0）
- [ ] 代码实现（待开始）
- [ ] 训练与评估
- [ ] 集成测试

### 版本信息
- **当前版本**: v2.0-planning
- **创建日期**: 2025-10-28
- **最后更新**: 2025-10-28
- **关键改进**: 基于 taehv + REPA-E 的单阶段方案

---

## 🙏 致谢

本方案基于以下开源项目：
- [**taehv**](https://github.com/madebyollin/taehv): 轻量 VAE 架构（MemBlock, TPool/TGrow）
- [**REPA-E**](https://github.com/End2End-Diffusion/REPA-E): SOTA 损失系统（投影对齐，ICCV 2025）
- [**Matrix**](https://github.com/THUDM/CogVideoX): 教师模型来源

---

## 🚀 下一步

**准备好开始了吗？**

1. 精读 [docs/1.VAE蒸馏最佳实施方案.md](./docs/1.VAE蒸馏最佳实施方案.md)
2. 按照 [CHECKLIST.md](./CHECKLIST.md) 逐步执行
3. 准备环境并开始 Week 1 的数据缓存

**祝你成功！** 🎉

---

<div align="center">
  
**Matrix VAE Distillation 2.0**
  
*站在巨人的肩膀上，让视频生成更快、更轻、更实用*

</div>
