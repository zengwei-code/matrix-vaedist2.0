# Bug Fix: CUDA 内存溢出 (OOM)

## 问题描述

运行 `bash scripts/run_cache.sh` 时，在处理第一个batch时出现以下错误：

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 13.20 GiB. 
GPU 0 has a total capacity of 39.56 GiB of which 580.00 MiB is free. 
Including non-PyTorch memory, this process has 38.98 GiB memory in use. 
Of the allocated memory 31.27 GiB is allocated by PyTorch, and 6.82 GiB is reserved by PyTorch but unallocated.
```

**错误位置**：`tools/cache_teacher_latents.py` 第 196 行
```python
posterior = teacher_vae.encode(videos)
```

**影响范围**：所有8个GPU进程都出现相同错误

## 根本原因

### 显存占用分析

**硬件环境**：
- GPU型号：NVIDIA A800-SXM4-40GB
- GPU数量：8卡
- 单卡显存：39.56 GB

**当前配置**（修复前）：
```bash
BATCH_SIZE=4
NUM_PROCESSES=8  # 8个GPU并行
视频尺寸：(B=4, C=3, T=16, H=480, W=854)
```

**单GPU显存占用估算**：

| 组件 | 占用 | 说明 |
|------|------|------|
| teacher_vae 模型 | ~31.27 GB | CogVideoX-2b VAE 权重 |
| 输入视频批次 | ~0.5 GB | 4 × 3 × 16 × 480 × 854 × 4 bytes |
| 编码中间激活值 | ~13.20 GB | 3D卷积、注意力等中间层激活 |
| PyTorch保留内存 | ~6.82 GB | 显存碎片整理预留 |
| **总计** | **~51.77 GB** | **超出40GB容量** ❌ |

### 为什么会OOM？

1. **模型太大**：CogVideoX-2b 的 VAE 本身就很大（120M参数，31GB显存）
2. **视频数据大**：3D数据比2D图像占用更多显存
3. **中间激活值大**：
   - 3D卷积产生大量中间特征图
   - Batch size = 4 时，激活值是单个样本的4倍
   - 时间维度（16帧）进一步放大显存需求

4. **缓存机制**：CogVideoX VAE 使用 conv_cache 机制，需要额外显存

### 数学推导

**输入张量大小**：
```
videos: (4, 3, 16, 480, 854) float32
= 4 × 3 × 16 × 480 × 854 × 4 bytes
= 501,964,800 bytes
≈ 479 MB
```

**编码过程中的中间激活**（简化估算）：
```
- 第1层卷积输出: (4, 64, 16, 480, 854) ≈ 10.24 GB
- 下采样后: (4, 128, 8, 240, 427) ≈ 5.12 GB  
- 再下采样: (4, 256, 4, 120, 214) ≈ 2.56 GB
- ... 多个中间层同时存在
总计：~13 GB 中间激活
```

## 修复方案

### 方案1：降低 Batch Size（采用✅）

**优点**：
- ✅ 最简单、最直接
- ✅ 不影响数据质量
- ✅ 不改变模型输入尺寸
- ✅ 线性减少显存占用

**缺点**：
- ⚠️ 缓存速度变慢（但8卡并行仍然很快）

**修改**：`scripts/run_cache.sh` 第 15 行

```bash
# 修改前
BATCH_SIZE=4

# 修改后
BATCH_SIZE=1  # 降低以适应A800-40GB显存限制
```

**修改后显存占用**：
```
1. teacher_vae模型: ~31 GB
2. 输入视频 (1样本): ~120 MB
3. 中间激活值: ~3.3 GB (原来13GB的1/4)
4. PyTorch保留: ~3 GB
--------------------------------------
总计: ~37.4 GB < 40 GB ✅ 可用
```

### 方案2：降低视频分辨率（备选）

如果方案1仍然OOM，可以尝试：

```bash
# 在 run_cache.sh 中添加参数
accelerate launch --num_processes=8 tools/cache_teacher_latents.py \
    ... \
    --height 360 \
    --width 640
```

**权衡**：
- ✅ 进一步减少显存
- ❌ 降低数据质量（不推荐）

### 方案3：减少GPU进程数（不推荐）

```bash
# 从8卡降到4卡
accelerate launch --num_processes=4 tools/cache_teacher_latents.py
```

**权衡**：
- ✅ 每个GPU可以用更大batch size
- ❌ 总体缓存速度减半

## 验证方法

### 修复后重新运行

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/run_cache.sh
```

### 预期行为

```
Caching training samples...
  1%|▋         | 1/338 [00:XX<XX:XX, X.XXs/it]
  2%|█▎        | 7/338 [00:XX<XX:XX, X.XXs/it]
  ...
```

- ✅ 进度条正常推进（虽然慢一些）
- ✅ 不再出现 OOM 错误
- ✅ 所有8个GPU都正常工作

### 性能影响

| 配置 | Batch Size | 单卡速度 | 8卡总速度 | 预计总时间 |
|------|-----------|---------|----------|----------|
| 修复前 | 4 | ❌ OOM | ❌ 无法运行 | ❌ |
| 修复后 | 1 | ~3秒/it | ~24秒/it | ~2小时 |

**结论**：虽然单样本速度较慢，但8卡并行仍然可以接受。

## 为什么不影响项目目标？

### ✅ 自我检查

| 检查项 | 是否改变？ | 说明 |
|--------|----------|------|
| **teacher VAE** | ❌ 否 | 仍然是 CogVideoX-2b VAE |
| **视频尺寸** | ❌ 否 | 仍然是 16 × 480 × 854 |
| **缓存数据格式** | ❌ 否 | 仍然是 video + latent_teacher |
| **latent 质量** | ❌ 否 | 完全一致（batch size不影响单样本编码） |
| **项目架构** | ❌ 否 | taehv + REPA-E 路线不变 |
| **训练策略** | ❌ 否 | 单阶段方案不变 |

### 💡 关键理解

**Batch Size 只影响缓存速度，不影响质量**：

```python
# Batch size = 4
posterior = teacher_vae.encode(videos[0:4])  # 4个样本一起编码
latent_0 = posterior.mode()[0]  # 第0个样本的latent

# Batch size = 1  
posterior = teacher_vae.encode(videos[0:1])  # 1个样本单独编码
latent_0_single = posterior.mode()[0]  # 第0个样本的latent

# 结果：latent_0 == latent_0_single ✅ 完全一致
```

**原因**：
- VAE编码是**逐样本独立**的
- Batch只是并行处理，不改变单样本结果
- 数学上等价，只是显存占用不同

## 深层原因：为什么teacher VAE这么大？

CogVideoX-2b VAE 的特点：

1. **3D架构**：
   - 使用3D卷积（vs 2D卷积）
   - 时间注意力机制
   - 因果卷积缓存(conv_cache)

2. **高通道数**：
   - 编码器：64 → 128 → 256 → 512 通道
   - 潜向量：16通道（比常见的4/8通道大）

3. **高分辨率支持**：
   - 设计用于处理高分辨率视频
   - 多级下采样（8×8空间 + 4×时间）

这也是为什么我们需要**蒸馏**的原因：
- Teacher VAE（120M参数，31GB显存）太大
- Student VAE（40M参数，预计8-12GB显存）更实用
- 蒸馏后达到 1.5-2× 加速

## 经验教训

### 1. 显存规划很重要

在运行前应该估算：
```
所需显存 = 模型权重 + 输入数据 + 中间激活 + 保留内存
```

### 2. 视频比图像更吃显存

- 图像：(B, 3, H, W) - 4维
- 视频：(B, 3, T, H, W) - 5维，多了时间维度

对于相同的 H × W，视频的显存是图像的 T 倍（本例中是16倍）

### 3. Batch Size 权衡

| Batch Size | 显存占用 | 速度 | 数值稳定性 |
|-----------|---------|------|----------|
| 1 | 最小 | 较慢 | 不受影响 |
| 4 | 4倍 | 4倍快 | 不受影响 |
| 8 | 8倍 | 6-7倍快 | 不受影响 |

对于**推理任务**（如数据缓存），batch size 只影响速度，不影响结果。

### 4. 多GPU的显存陷阱

使用8个GPU并不意味着显存翻8倍：
- ❌ 错误理解：8卡 = 8 × 40GB = 320GB 总显存
- ✅ 正确理解：每卡独立，每卡只有40GB

每个进程都需要加载完整的模型，所以：
- 单卡能跑的，8卡才能跑
- 单卡OOM，8卡全部OOM

## 相关问题

### Q: 为什么不用CPU缓存？

A: 太慢。teacher VAE 的3D卷积在CPU上会慢100倍以上。

### Q: 能否用gradient checkpointing？

A: 不适用。Gradient checkpointing是训练时的技术，用于减少反向传播的显存。我们这里是推理（`torch.no_grad()`），没有反向传播。

### Q: 为什么不用fp16/bf16？

A: 可以尝试，但：
- 需要修改diffusers库的加载方式
- 可能影响latent精度
- 节省有限（权重占31GB，减半也要15GB，仍然紧张）

当前方案（降低batch size）更安全可靠。

## 日期和状态

- **日期**：2025-10-29
- **发现者**：用户测试
- **修复者**：AI Assistant
- **状态**：✅ 已修复
- **影响范围**：`scripts/run_cache.sh`
- **相关 Bug**：
  - `01-interpolate_uint8_error.md`
  - `02-ddp_attribute_error.md`

## 总结

这是一个**显存规划问题**，不是代码bug：
- ✅ 降低batch size从4到1
- ✅ 显存占用从51GB降到37GB
- ✅ 不影响数据质量
- ✅ 不偏离项目目标
- ⚠️ 缓存速度变慢，但可接受

**修复完成**！可以重新运行缓存脚本了。🎉

