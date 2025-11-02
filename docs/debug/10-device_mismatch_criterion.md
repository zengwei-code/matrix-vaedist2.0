# Bug Fix: Criterion 设备不匹配导致的 RuntimeError

## 问题描述

在修复 Bug #09 后（从 `accelerate.prepare()` 中移除 `criterion`），运行 `bash scripts/run_train.sh` 进行多 GPU 训练（8×H100）时，在训练开始阶段立即出现以下错误：

```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:1 and cpu!
```

**错误位置**：`losses/distill_loss.py` 第 125 行

```python
loss_lpips = self.lpips(video_2d.float(), recon_2d.float()).mean()
# ❌ RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:1 and cpu!
```

**错误详情**：
```
[rank0]: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
[rank1]: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:1 and cpu!
[rank2]: RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:2 and cpu!
... (所有 8 个 GPU 进程都报错)
```

**关键信息**：
- **训练环境**：8×H100 80G（单机多卡）
- **触发时机**：训练开始后的第一个 batch，计算 LPIPS 损失时
- **错误类型**：`RuntimeError`，设备不匹配（GPU vs CPU）
- **影响**：训练无法开始，立即崩溃

**错误堆栈**：
```
File "losses/distill_loss.py", line 125, in forward
    loss_lpips = self.lpips(video_2d.float(), recon_2d.float()).mean()
File "lpips/lpips.py", line 154, in forward
    return (inp - self.shift) / self.scale
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:1 and cpu!
```

**与 Bug #09 的关系**：
- Bug #09：修复了 DDP 包装问题，从 `accelerate.prepare()` 中移除了 `criterion`
- Bug #10：移除包装后，`criterion` 及其子模块（`lpips`、`discriminator`）没有被移动到 GPU，导致设备不匹配

## 根本原因

### 问题1：移除 prepare() 后缺少设备移动

#### 修复 Bug #09 后的代码（train.py 第 169-177 行）

```python
# ========== Prepare ==========
# 不包装 criterion，因为：
# 1. 损失函数不需要分布式包装（损失计算在每个GPU上独立进行，梯度在 backward() 时聚合）
# 2. criterion 包含自定义方法 discriminator_loss，DDP 包装后无法访问
# 3. criterion.discriminator 需要直接访问，不能通过 DDP 包装
student_model, ema_model, optimizer_g, optimizer_d, train_loader = accelerator.prepare(
    student_model, ema_model, optimizer_g, optimizer_d, train_loader
)
# criterion 保持原样，直接使用原始对象（不包装）
# ❌ 问题：criterion 没有被移动到 GPU
```

#### 设备状态分析

修复 Bug #09 后的设备状态：
- ✅ `student_model`：在 GPU（通过 `accelerator.prepare()` 自动移动）
- ✅ `ema_model`：在 GPU（通过 `accelerator.prepare()` 自动移动）
- ✅ `video`、`recon`：在 GPU（从 `train_loader` 加载，通过 `accelerator.prepare()` 自动移动）
- ❌ `criterion`：在 **CPU**（没有经过 `prepare()`，保持初始化时的设备）
- ❌ `criterion.lpips`：在 **CPU**（`LPIPS` 模型在初始化时默认在 CPU）
- ❌ `criterion.discriminator`：在 **CPU**（`NLayerDiscriminator` 在初始化时默认在 CPU）

#### 设备不匹配的根本原因

1. **LPIPS 计算时设备不匹配**：
   ```python
   # video_2d, recon_2d 在 GPU (cuda:0, cuda:1, ...)
   video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)  # ✅ GPU
   recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)  # ✅ GPU
   
   # self.lpips 在 CPU
   loss_lpips = self.lpips(video_2d.float(), recon_2d.float()).mean()
   # ❌ RuntimeError: cuda:X (输入) vs cpu (lpips 模型参数)
   ```

2. **判别器计算时也会设备不匹配**（虽然错误发生在 LPIPS，但判别器也有同样问题）：
   ```python
   # 如果继续训练，判别器也会有同样问题
   loss_gan = self.discriminator(recon, video)  # ❌ 也会设备不匹配
   ```

### 问题2：accelerate.prepare() 的设备管理机制

#### prepare() 的自动设备移动

`accelerator.prepare()` 会自动将 `nn.Module` 对象移动到对应的 GPU：
- 在**多 GPU 训练**时，每个进程的模型会被移动到对应的 GPU（`cuda:0`, `cuda:1`, ...）
- `accelerator.device` 返回当前进程对应的 GPU 设备

#### 为什么移除 prepare() 会导致问题？

1. **之前（Bug #09 修复前）**：
   - `criterion` 被 `prepare()` 包装，自动移动到 GPU ✅
   - 但被 DDP 包装，无法访问自定义方法 ❌

2. **之后（Bug #09 修复后）**：
   - `criterion` 不被 `prepare()` 包装，可以访问自定义方法 ✅
   - 但没有被移动到 GPU，导致设备不匹配 ❌

### 问题3：为什么在单 GPU 时可能不会出错？

- **单 GPU 模式**：如果 `criterion` 初始化时在 CPU，但训练数据也在 CPU，可能不会出错（但性能差）
- **多 GPU 模式**：训练数据在 GPU（通过 `prepare()` 自动移动），但 `criterion` 在 CPU，导致设备不匹配

## 修复方案

### 方案：手动将 criterion 移动到对应的 GPU

**原理**：
- `criterion` 不参与 `prepare()`，需要手动管理设备
- 使用 `accelerator.device` 获取当前进程对应的 GPU
- 使用 `.to(accelerator.device)` 将整个 `criterion` 移动到对应 GPU

### 修复代码

**修改文件**：`train.py`

**修改位置**：第 177-179 行（在 `prepare()` 之后）

```python
# ========== Prepare ==========
# 不包装 criterion，因为：
# 1. 损失函数不需要分布式包装（损失计算在每个GPU上独立进行，梯度在 backward() 时聚合）
# 2. criterion 包含自定义方法 discriminator_loss，DDP 包装后无法访问
# 3. criterion.discriminator 需要直接访问，不能通过 DDP 包装
student_model, ema_model, optimizer_g, optimizer_d, train_loader = accelerator.prepare(
    student_model, ema_model, optimizer_g, optimizer_d, train_loader
)
# criterion 保持原样，直接使用原始对象（不包装）
# 但需要手动移动到对应的 GPU（每个进程的 GPU），否则会出现设备不匹配错误
criterion = criterion.to(accelerator.device)
```

**修改对比**：

```diff
  student_model, ema_model, optimizer_g, optimizer_d, train_loader = accelerator.prepare(
      student_model, ema_model, optimizer_g, optimizer_d, train_loader
  )
  # criterion 保持原样，直接使用原始对象（不包装）
+ # 但需要手动移动到对应的 GPU（每个进程的 GPU），否则会出现设备不匹配错误
+ criterion = criterion.to(accelerator.device)
```

### 额外修复：更新已弃用的 API

**修改文件**：`losses/distill_loss.py`

**修改位置**：第 124 行

```python
# 修改前（已弃用）
with torch.cuda.amp.autocast(enabled=False):

# 修改后（新 API）
with torch.amp.autocast('cuda', enabled=False):
```

**原因**：消除 `FutureWarning`，使用新的 PyTorch API（不影响功能，只是 API 更新）

### 为什么这样修复是正确的？

1. **符合 PyTorch 最佳实践**：
   - `.to(device)` 会递归移动所有子模块（`lpips`、`discriminator`）
   - 一次性解决所有设备不匹配问题

2. **符合 Accelerate 最佳实践**：
   - 参考 `tools/cache_teacher_latents.py:143`：`teacher_vae = teacher_vae.to(accelerator.device)`
   - 参考 `TAECVX/training/taehv_train.py:446`：`vae_ref = vae_ref.to(accelerator.device)`
   - 项目中已有先例：不参与 `prepare()` 的模型需要手动移动到设备

3. **不影响功能**：
   - `criterion(...)` 正常调用，所有计算在正确的 GPU 上进行
   - `criterion.discriminator_loss(...)` 正常调用
   - `criterion.lpips` 在正确的 GPU 上计算
   - `criterion.discriminator` 在正确的 GPU 上计算

4. **正确处理分布式训练**：
   - 每个进程的 `criterion` 移动到对应的 GPU（`cuda:0`, `cuda:1`, ...）
   - `accelerator.device` 自动返回当前进程对应的设备

## 验证方法

### 1. 修复后的训练流程

运行训练脚本：
```bash
bash scripts/run_train.sh
```

**验证点**：
1. ✅ 训练可以正常启动（无错误）
2. ✅ 训练可以正常计算 LPIPS 损失（无设备不匹配错误）
3. ✅ 训练可以正常计算判别器损失（无设备不匹配错误）
4. ✅ 所有损失函数正常工作：
   - `loss_pixel`：✅
   - `loss_lpips`：✅
   - `loss_latent`：✅
   - `loss_proj`：✅
   - `loss_gan`（通过 `discriminator_loss` 计算）：✅

### 2. 多 GPU 训练验证

在 8×H100 环境下：
```bash
bash scripts/run_train.sh
```

**验证点**：
1. ✅ 所有 8 个 GPU 进程正常运行
2. ✅ 训练可以持续进行，不会在开始阶段崩溃
3. ✅ 损失计算正常（所有损失值合理）
4. ✅ 无 `FutureWarning`（`torch.cuda.amp.autocast` 已更新）

### 3. 设备验证

可以在训练代码中添加设备检查（调试用）：
```python
# 验证设备状态
print(f"Student model device: {next(student_model.parameters()).device}")
print(f"Criterion device: {next(criterion.parameters()).device}")
print(f"LPIPS device: {next(criterion.lpips.parameters()).device}")
print(f"Discriminator device: {next(criterion.discriminator.parameters()).device}")
print(f"Video device: {video.device}")
```

**期望输出**：
```
Student model device: cuda:0  # rank 0
Criterion device: cuda:0  # rank 0
LPIPS device: cuda:0  # rank 0
Discriminator device: cuda:0  # rank 0
Video device: cuda:0  # rank 0
```

### 4. 日志验证

训练日志应显示：
```
Step 50/50000 | Loss: 1.0xxx | Pixel: 0.1xxx | LPIPS: 0.5xxx | Latent: 0.4xxx | Proj: -0.0000 |
Step 100/50000 | Loss: 0.9xxx | Pixel: 0.1xxx | LPIPS: 0.5xxx | Latent: 0.4xxx | Proj: -0.0000 |
...
```

**关键**：
- ✅ 训练可以正常开始（无 RuntimeError）
- ✅ 所有损失值正常（LPIPS 损失正常计算）
- ✅ 无 `FutureWarning`（API 已更新）

## 影响评估

### ✅ 对项目最终目标的影响

| 评估维度 | 影响 | 详细说明 |
|---------|------|---------|
| **推理加速** | ❌ 无影响 | 模型结构不变，只修复训练代码 |
| **显存优化** | ❌ 无影响 | 模型结构不变，只修复训练代码 |
| **质量保持** | ✅ 改善 | 修复后所有损失函数正常工作，LPIPS 和 GAN 损失可以正常训练 |
| **模型压缩** | ❌ 无影响 | 模型结构不变，只修复训练代码 |
| **训练稳定性** | ✅ 改善 | 修复设备不匹配导致的训练崩溃问题，训练可以正常开始和完成 |

**结论**：修复不会破坏项目最终目标，反而**改善训练稳定性**，确保训练可以正常开始和完成。

### 技术细节验证

#### 设备移动流程（修复后）

```python
# 初始化（CPU）
criterion = VAEDistillLoss(loss_config)  # lpips 和 discriminator 在 CPU

# prepare()（只移动训练模型和数据）
student_model, ema_model, optimizer_g, optimizer_d, train_loader = accelerator.prepare(...)

# 手动移动 criterion（移动到对应 GPU）
criterion = criterion.to(accelerator.device)  # ✅ 现在 lpips 和 discriminator 在 GPU

# 训练时设备匹配
loss_dict = criterion(video, recon, ...)  # ✅ 所有张量在相同 GPU
```

#### 分布式训练验证

- ✅ **设备匹配**：每个进程的 `criterion` 在对应的 GPU（`cuda:0`, `cuda:1`, ...）
- ✅ **损失计算**：所有损失在正确的 GPU 上计算，无设备不匹配错误
- ✅ **梯度聚合**：`accelerator.backward()` 正常聚合梯度
- ✅ **参数同步**：模型参数通过 `accelerator.prepare(student_model)` 同步

## 相关文件

- `train.py`：主要的训练脚本，包含修复代码（第 169-179 行）
- `losses/distill_loss.py`：损失函数定义，包含 LPIPS 和判别器，API 更新（第 124 行）

## 日期和状态

- **日期**：2025-10-31
- **状态**：✅ 已修复并验证
- **影响**：✅ 修复设备不匹配导致的训练崩溃问题，改善训练稳定性
- **兼容性**：✅ 不影响单 GPU 和多 GPU 训练，完全兼容

## 参考

- PyTorch `.to()` 文档：https://pytorch.org/docs/stable/torch.html#torch.Tensor.to
- Accelerate 设备管理：https://huggingface.co/docs/accelerate/concept_guides/performance
- Bug #09：DDP 包装问题（本次修复的前置修复）
- TAECVX 项目参考：`tools/cache_teacher_latents.py:143`，类似的手动设备移动处理

