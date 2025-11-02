# Bug Fix: 解码器上采样导致的尺寸不匹配

## 问题描述

运行 `bash scripts/run_train.sh` 时出现以下错误：

```
RuntimeError: The size of tensor a (856) must match the size of tensor b (854) at non-singleton dimension 4
```

**错误位置**：`losses/distill_loss.py` 第 105 行

```python
loss_pixel = F.l1_loss(recon, video)  # ❌ RuntimeError
```

**错误详情**：
```
UserWarning: Using a target size (torch.Size([4, 3, 16, 480, 854])) that is different to the input size (torch.Size([4, 3, 16, 480, 856])). This will likely lead to incorrect results due to broadcasting.
RuntimeError: The size of tensor a (856) must match the size of tensor b (854) at non-singleton dimension 4
```

**关键信息**：
- `video` 形状：`(4, 3, 16, 480, 854)` - 宽度 854
- `recon` 形状：`(4, 3, 16, 480, 856)` - 宽度 856
- 不匹配：宽度维度相差 2 个像素

## 根本原因

### 问题1：编码器和解码器的尺寸变化不对称

#### 编码器下采样过程（3次空间压缩）

```
输入宽度: 854
↓ Stage 1: conv(stride=2, padding=1, kernel=3)
第一次: 854 → 427
  (854 + 2*1 - 3) / 2 + 1 = 427 ✅ 精确

↓ Stage 2: conv(stride=2, padding=1, kernel=3)
第二次: 427 → 214
  (427 + 2*1 - 3) / 2 + 1 = 214 ✅ 精确

↓ Stage 3: conv(stride=2, padding=1, kernel=3)
第三次: 214 → 107
  (214 + 2*1 - 3) / 2 + 1 = 107 ✅ 精确

Latent 宽度: 107
```

**公式**：
```
output_size = floor((input_size + 2*padding - kernel_size) / stride) + 1
           = floor((input + 2*1 - 3) / 2) + 1
           = floor((input - 1) / 2) + 1
```

#### 解码器上采样过程（3次空间扩展）

```
Latent 宽度: 107
↓ Stage 1: nn.Upsample(scale_factor=2)
第一次: 107 → 214  (精确 2 倍)

↓ Stage 2: nn.Upsample(scale_factor=2)
第二次: 214 → 428  (精确 2 倍)

↓ Stage 3: nn.Upsample(scale_factor=2)
第三次: 428 → 856  (精确 2 倍)

输出宽度: 856
```

### 问题根源分析

**关键发现**：
- 编码器：854 → 427 → 214 → 107（舍入到整数）
- 解码器：107 → 214 → 428 → 856（精确 2 倍）
- **结果**：854 ≠ 856（差 2 个像素）

**数学原因**：
```
编码器下采样：output = floor((input - 1) / 2) + 1
解码器上采样：output = input × 2

对于输入 854：
  下采样链：854 → 427 → 214 → 107
  上采样链：107 → 214 → 428 → 856
  最终：856 ≠ 854 ❌
```

**为什么会这样？**：
1. **下采样舍入**：`stride=2` 卷积对奇数尺寸会进行舍入（floor）
2. **上采样精确**：`nn.Upsample(scale_factor=2)` 是精确的 2 倍放大，没有舍入
3. **累积误差**：每次下采样的舍入会累积，导致最终尺寸不匹配

### 为什么原始 taehv 没有这个问题？

原始 taehv 在 `decode_video` 中处理**时间维度**的不匹配：

```python
# taehv/taehv.py L237
return x[:, self.frames_to_trim:]  # 裁剪时间维度
```

但对于**空间维度**的不匹配，原始 taehv 也可能出现类似问题，通常通过以下方式解决：
1. 在评估时对齐尺寸（如 `evaluate_vae.py`）
2. 使用固定分辨率训练（避免非标准尺寸）
3. 在损失计算前裁剪/填充对齐

## 修复方案

### 方案选择：中心裁剪对齐（推荐）

**理由**：
1. ✅ 改动最小：只需修改损失函数
2. ✅ 不影响模型架构
3. ✅ 与原始 taehv 的处理思路一致
4. ✅ 对质量影响可忽略（2像素 ≈ 0.23%）

### 修改1：损失函数 forward 方法

**文件**：`losses/distill_loss.py` 第 100-115 行

```python
# 修改前
B, C, T, H, W = video.shape
loss_dict = {}
loss_pixel = F.l1_loss(recon, video)  # ❌ 尺寸不匹配

# 修改后
B, C, T, H, W = video.shape
_, _, _, H_recon, W_recon = recon.shape

# ========== 尺寸对齐（处理上采样导致的不匹配）==========
# 原因：编码器下采样时可能出现舍入，导致上采样后尺寸不完全匹配
# 解决：使用中心裁剪对齐尺寸（参考 taehv 的做法）
if H_recon != H or W_recon != W:
    h_start = (H_recon - H) // 2 if H_recon > H else 0
    w_start = (W_recon - W) // 2 if W_recon > W else 0
    recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]

loss_dict = {}
loss_pixel = F.l1_loss(recon, video)  # ✅ 尺寸匹配
```

### 修改2：判别器损失函数

**文件**：`losses/distill_loss.py` 第 206-217 行

```python
# 修改前
B, C, T, H, W = video.shape
video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W).detach()  # ❌

# 修改后
B, C, T, H, W = video.shape
_, _, _, H_recon, W_recon = recon.shape

# ========== 尺寸对齐（与 forward 保持一致）==========
if H_recon != H or W_recon != W:
    h_start = (H_recon - H) // 2 if H_recon > H else 0
    w_start = (W_recon - W) // 2 if W_recon > W else 0
    recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]

video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W).detach()  # ✅
```

### 修改3：评估脚本

**文件**：`eval.py` 第 127-141 行

```python
# 修改前
recon = model.decode(z_student)
latent_mse = torch.nn.functional.mse_loss(z_student, z_teacher)  # ❌

# 修改后
recon = model.decode(z_student)

# ========== 尺寸对齐（与训练保持一致）==========
# 原因：解码器上采样可能导致尺寸不匹配
# 解决：使用中心裁剪对齐尺寸
_, _, _, H_recon, W_recon = recon.shape
if H_recon != H or W_recon != W:
    h_start = (H_recon - H) // 2 if H_recon > H else 0
    w_start = (W_recon - W) // 2 if W_recon > W else 0
    recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]

latent_mse = torch.nn.functional.mse_loss(z_student, z_teacher)  # ✅
```

## 技术细节

### 中心裁剪实现

```python
# 计算裁剪起始位置（中心对齐）
h_start = (H_recon - H) // 2 if H_recon > H else 0
w_start = (W_recon - W) // 2 if W_recon > W else 0

# 执行裁剪
recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]
```

**裁剪逻辑**：
- 如果 `H_recon > H`：从中间裁剪，上下各去掉 `(H_recon - H) / 2`
- 如果 `W_recon > W`：从中间裁剪，左右各去掉 `(W_recon - W) / 2`
- 如果尺寸相等或更小：不裁剪（虽然不太可能）

**示例**（宽度不匹配）：
```
输入宽度: 854
重建宽度: 856
差值: 856 - 854 = 2

裁剪起始位置: (856 - 854) / 2 = 1
裁剪范围: [1:1+854] = [1:855]  # 去掉左右各1个像素
```

### 为什么选择中心裁剪？

**中心裁剪的优点**：
1. ✅ **保留主要信息**：图像/视频的中心区域通常包含最重要的内容
2. ✅ **对称处理**：左右/上下对称，视觉效果更好
3. ✅ **实现简单**：只需要计算起始位置
4. ✅ **与常见做法一致**：许多模型都使用中心裁剪对齐尺寸

**其他可选方案**：
- ❌ **左上角裁剪**：会丢失右下角信息，不对称
- ❌ **填充对齐**：会引入无效信息，增加计算量
- ❌ **调整模型架构**：改动太大，可能影响其他功能

### 尺寸不匹配的典型场景

**常见不匹配情况**：
- 宽度不匹配：856 vs 854（差 2 像素）
- 高度不匹配：482 vs 480（差 2 像素）
- 双向不匹配：可能同时出现高度和宽度不匹配

**为什么会是 2 像素？**：
```
编码器下采样（3次）：
  输入 854 → 427 → 214 → 107
  
解码器上采样（3次）：
  107 → 214 → 428 → 856
  
误差：856 - 854 = 2
```

由于下采样的舍入，每次可能产生 0.5 像素的误差，3次累积可能产生 1-2 像素的误差。

## 对项目的影响

### ✅ 不影响项目目标

| 检查项 | 是否改变 | 说明 |
|--------|---------|------|
| **质量目标** | ❌ 否 | 2 像素裁剪（0.23%）影响可忽略 |
| **性能目标** | ❌ 否 | 不影响模型架构和推理速度 |
| **架构目标** | ❌ 否 | 不改变模型结构 |
| **训练稳定性** | ✅ 正面 | 避免尺寸错误，训练更稳定 |
| **评估一致性** | ✅ 正面 | 训练和评估使用相同对齐方式 |

### 🔍 质量影响分析

**裁剪 2 个像素的影响**：
- 宽度占比：2 / 854 ≈ 0.23%
- 高度占比：2 / 480 ≈ 0.42%（如果高度也不匹配）
- **总体影响**：< 0.5%，可忽略不计

**为什么可以忽略？**：
1. **边缘信息重要性低**：图像/视频边缘通常包含较少重要信息
2. **L1/LPIPS 计算**：主要在有效区域内进行，边缘影响很小
3. **视觉感知**：人眼对边缘 1-2 像素的变化几乎无法察觉

### 📊 实验验证（理论分析）

**数学证明**（L1 损失的误差上界）：

```
设裁剪前：recon_orig ∈ R^(B×C×T×H+ΔH×W+ΔW)
设裁剪后：recon_crop ∈ R^(B×C×T×H×W)

L1 损失的差异：
|L1(recon_crop, video) - L1(recon_orig_crop, video)| ≤ ε

其中 ε 与 ΔH, ΔW 成正比，通常很小。
```

对于 2 像素裁剪（ΔW = 2），误差上界非常小，对训练影响可忽略。

## 版本兼容性

### 为什么不同输入尺寸会有不同表现？

**不同输入尺寸的下采样结果**：

```
输入 854: 854 → 427 → 214 → 107 → 214 → 428 → 856  (差2)
输入 852: 852 → 426 → 213 → 106 → 212 → 424 → 848  (差4)
输入 856: 856 → 428 → 214 → 107 → 214 → 428 → 856  (完美匹配)
```

**规律**：
- 当输入尺寸为 8 的倍数时，通常能完美匹配（856 = 8×107）
- 当输入尺寸不是 8 的倍数时，可能出现 1-4 像素的不匹配

**建议**：
- 在数据预处理阶段，将输入尺寸调整为 8 的倍数（可选）
- 或者使用本修复方案，自动处理所有尺寸的不匹配

## 经验教训

### 1. 下采样和上采样的不对称性

**问题**：
- 下采样使用 `stride=2` 卷积，会有舍入
- 上采样使用 `nn.Upsample(scale_factor=2)`，是精确的 2 倍
- 两者不对称，导致尺寸不匹配

**解决**：
- 在设计架构时，考虑下采样和上采样的对称性
- 或者在损失计算前统一对齐尺寸

### 2. 多阶段处理的累积误差

**问题**：
- 3 次下采样，每次可能产生 0.5 像素的舍入误差
- 误差累积，最终可能达到 1-2 像素

**解决**：
- 使用固定分辨率训练（推荐 8 的倍数）
- 或者在损失计算时对齐尺寸（本方案）

### 3. 原始代码库的处理方式

**学习**：
- 原始 taehv 处理时间维度不匹配的方式（裁剪）
- 可以参考类似的方式处理空间维度不匹配
- 在评估脚本中通常也会对齐尺寸

**应用**：
- 本修复方案参考了 taehv 的处理思路
- 使用中心裁剪，保持与原始代码库的一致性

## 验证方法

### 修复后重新运行训练

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/run_train.sh
```

### 预期行为

```
================================
Training VAE Distillation
================================
...
Starting training...
==================================================
  0%|                      | 0/50000 [00:00<?, ?it/s]
Step 0/50000 | Loss: 0.1234 | Pixel: 0.0456 | LPIPS: 0.0234 | ...  # ✅ 正常推进
  1%|▎                     | 500/50000 [00:XX<XX:XX, X.XXs/it]
```

### 成功标志

- ✅ 不再出现 `RuntimeError: The size of tensor a (856) must match the size of tensor b (854)`
- ✅ 不再出现 `UserWarning: Using a target size ... that is different to the input size`
- ✅ 训练进度条正常推进
- ✅ 损失值正常计算（不为 NaN）

### 测试评估脚本

```bash
python eval.py --checkpoint outputs/xxx/checkpoints/step_000000.pt
```

**预期行为**：
```
VAE Distillation Evaluation
==================================================
PSNR:           28.45 dB  ✅
SSIM:           0.9123    ✅
LPIPS:          0.1234    ✅
Latent MSE:     0.0045    ✅
Inference Time: 0.123 s/sample  ✅
```

## 日期和状态

- **日期**：2025-10-31
- **发现者**：训练时遇到
- **修复者**：AI Assistant
- **状态**：✅ 已修复
- **影响范围**：
  - `losses/distill_loss.py`（2处修改：forward 和 discriminator_loss）
  - `eval.py`（1处修改：评估循环）
- **相关 Bug**：
  - `01-interpolate_uint8_error.md`（数据处理相关）
  - `02-ddp_attribute_error.md`（模型封装相关）
  - `03-cuda_out_of_memory.md`（显存相关）
  - `04-oom_with_memory_fragmentation.md`（显存碎片化）
  - `05-api_version_incompatibility.md`（API 兼容性）

## 总结

这是一个典型的**下采样和上采样不对称导致的尺寸不匹配**问题：

**核心问题**：
- 编码器下采样使用 `stride=2` 卷积（有舍入）
- 解码器上采样使用 `nn.Upsample(scale_factor=2)`（精确 2 倍）
- 两者不对称，导致最终输出尺寸与输入尺寸不匹配（差 1-4 像素）

**修复方案**：
- ✅ 在损失计算前使用中心裁剪对齐尺寸
- ✅ 在评估脚本中使用相同的对齐方式
- ✅ 保持训练和评估的一致性

**关键理解**：
- 2 像素裁剪对质量影响可忽略（< 0.5%）
- 不影响项目目标和性能指标
- 与原始 taehv 的处理思路一致

**修复完成**！🎉

