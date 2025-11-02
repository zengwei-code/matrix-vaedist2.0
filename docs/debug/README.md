# Debug 文档目录

本目录用于存放项目开发过程中遇到的所有 bug、问题排查和修复文档。

## 文档命名规范

所有 debug 文档按照以下格式命名：
```
{编号}-{简短描述}.md
```

- **编号**：两位数字，从 01 开始递增（01, 02, 03, ...）
- **简短描述**：使用英文，用下划线分隔单词，简明扼要地描述问题
- **示例**：`01-interpolate_uint8_error.md`

## 文档内容结构

每个 debug 文档应包含以下部分：

1. **问题描述**：详细说明问题现象、错误信息
2. **根本原因**：深度分析问题的根本原因
3. **修复方案**：具体的修复步骤和代码修改
4. **验证方法**：如何验证问题已被解决
5. **日期和状态**：记录修复日期和当前状态

## 文档索引

### 01 - interpolate uint8 类型错误
- **文件**：`01-interpolate_uint8_error.md`
- **问题**：`torch.nn.functional.interpolate()` 不支持 uint8 类型导致 NotImplementedError
- **修复**：在读取视频帧时立即转换为 float32 并归一化到 [0, 1]
- **状态**：✅ 已修复
- **日期**：2025-10-29

### 02 - DistributedDataParallel 属性错误
- **文件**：`02-ddp_attribute_error.md`
- **问题**：`'DistributedDataParallel' object has no attribute 'encode'`
- **修复**：推理模型不使用 `accelerator.prepare()`，直接 `to(device)`
- **状态**：✅ 已修复
- **日期**：2025-10-29

### 03 - CUDA 内存溢出 (OOM)
- **文件**：`03-cuda_out_of_memory.md`
- **问题**：`CUDA out of memory. Tried to allocate 13.20 GiB` (A800-40GB)
- **修复**：降低batch size从4到1，显存占用从51GB降至37GB
- **状态**：✅ 已修复（但引发Bug #04）
- **日期**：2025-10-29

### 04 - 显存碎片化导致的 OOM（第二次）
- **文件**：`04-oom_with_memory_fragmentation.md`
- **问题**：`CUDA out of memory. Tried to allocate 21.11 GiB`，21.49 GiB碎片化
- **修复**：启用expandable_segments + 降低分辨率(360×640) + 减少帧数(12帧)
- **状态**：✅ 已修复
- **日期**：2025-10-29

### 05 - Diffusers API 版本不兼容
- **文件**：`05-api_version_incompatibility.md`
- **问题**：`AttributeError: 'AutoencoderKLOutput' object has no attribute 'mode'`
- **修复**：`posterior.mode()` → `posterior.latent_dist.mode()`
- **状态**：✅ 已修复
- **日期**：2025-10-29

### 06 - 解码器上采样导致的尺寸不匹配
- **文件**：`06-dimension_mismatch_upsample.md`
- **问题**：`RuntimeError: The size of tensor a (856) must match the size of tensor b (854) at non-singleton dimension 4`
- **修复**：在损失计算前使用中心裁剪对齐 recon 和 video 的尺寸（像素空间）
- **状态**：✅ 已修复
- **日期**：2025-10-31

### 07 - 编码器舍入差异导致的 Latent 尺寸不匹配
- **文件**：`07-latent_dimension_mismatch.md`
- **问题**：`RuntimeError: The size of tensor a (107) must match the size of tensor b (106) at non-singleton dimension 4`
- **修复**：在损失计算前对齐 z_student 和 latent_teacher 的尺寸到较小尺寸（Latent 空间）
- **状态**：✅ 已修复
- **日期**：2025-10-31

### 08 - 训练日志显示改进和 TensorBoard 支持
- **文件**：`08-improved_logging.md`
- **改进**：添加移动平均日志显示、TensorBoard 日志记录、更精确的 Proj Loss 显示
- **特性**：移动平均平滑波动、TensorBoard 可视化、云平台友好（仅写入文件）
- **状态**：✅ 已实现
- **日期**：2025-10-31

### 09 - DDP 包装导致的 Criterion 自定义方法无法访问
- **文件**：`09-ddp_criterion_wrapper_error.md`
- **问题**：多 GPU 训练时，`criterion` 被 DDP 包装后无法访问 `discriminator_loss()` 方法，训练在 5000 步崩溃
- **修复**：从 `accelerate.prepare()` 中移除 `criterion`，因为损失函数不需要分布式包装
- **状态**：✅ 已修复
- **日期**：2025-10-31

### 10 - Criterion 设备不匹配导致的 RuntimeError
- **文件**：`10-device_mismatch_criterion.md`
- **问题**：修复 Bug #09 后，`criterion` 及其子模块（`lpips`、`discriminator`）没有被移动到 GPU，导致设备不匹配错误
- **修复**：在 `accelerate.prepare()` 后手动将 `criterion` 移动到 `accelerator.device`，同时更新已弃用的 `torch.cuda.amp.autocast` API
- **状态**：✅ 已修复
- **日期**：2025-10-31

---

## 添加新文档的步骤

1. 查看当前最新的编号
2. 创建新文档，编号为最新编号 + 1
3. 按照结构模板编写文档内容
4. 更新本 README.md 的文档索引部分
5. 提交代码变更

## 注意事项

- 编号一旦分配，不要修改，保持历史记录的连续性
- 即使问题被解决，文档也不要删除，作为项目知识库保留
- 尽量在修复问题的同时就创建文档，趁热打铁
- 文档应该对其他开发者有参考价值，不要过于简略

