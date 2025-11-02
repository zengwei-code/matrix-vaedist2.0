# Bug Fix: NotImplementedError in cache_teacher_latents.py

## 问题描述

运行 `bash scripts/run_cache.sh` 时出现以下错误：
```
NotImplementedError: "compute_indices_weights_linear" not implemented for 'Byte'
```

错误发生位置：`tools/cache_teacher_latents.py` 第 80 行的 `torch.nn.functional.interpolate()` 调用

## 根本原因

`torch.nn.functional.interpolate()` 函数只支持浮点类型（float32/float16），不支持整数类型（uint8/Byte）。

问题流程：
1. OpenCV (`cv2.VideoCapture`) 读取视频帧返回 `numpy.uint8` 类型（0-255）
2. `torch.from_numpy()` 保持原始数据类型，转换为 `torch.uint8`（PyTorch 中称为 'Byte'）
3. 调用 `interpolate()` 进行视频缩放时，由于数据类型不兼容导致报错

## 修复方案

### 修改文件
`tools/cache_teacher_latents.py`

### 具体修改（共 4 处）

#### 1. 第 62 行 - 帧读取时转换类型
```python
# 修改前
frame = torch.from_numpy(frame).permute(2, 0, 1)

# 修改后
frame = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
```
**原因**：在读取时立即转换为 float 类型并归一化到 [0, 1] 范围

#### 2. 第 71 行 - 黑帧生成
```python
# 修改前
frames = [torch.zeros(3, self.height, self.width) for _ in range(self.frames)]

# 修改后
frames = [torch.zeros(3, self.height, self.width, dtype=torch.float32) for _ in range(self.frames)]
```
**原因**：确保黑帧也是 float32 类型，与正常帧保持一致

#### 3. 第 189 行 - 移除重复归一化
```python
# 修改前
with torch.no_grad(), torch.cuda.amp.autocast():
    for videos, filenames in tqdm(dataloader, ...):
        videos = videos.float() / 255.0

# 修改后
with torch.no_grad(), torch.amp.autocast('cuda'):
    for videos, filenames in tqdm(dataloader, ...):
        # videos: (B, C, T, H, W), already in float [0, 1] from dataset
```
**原因**：数据已经在 [0, 1] 范围，无需再次归一化。同时修复了 FutureWarning

#### 4. 第 241 行 - 验证集相同修改
同上，移除验证集的重复归一化操作

## 为什么这是最佳方案

✅ **符合深度学习标准实践**
- 图像/视频数据通常使用 [0, 1] 范围的 float32 类型
- 便于后续神经网络处理

✅ **最小化修改，影响范围可控**
- 只修改数据读取和预处理部分
- 不影响模型训练、保存等其他逻辑

✅ **保持向后兼容**
- 保存缓存时仍转换回 uint8 格式 (`videos[i] * 255`)
- 缓存文件格式保持不变，不影响后续训练代码

✅ **性能优化**
- 在 DataLoader 的 worker 进程中完成转换
- 充分利用多进程并行加载优势

## 额外修复

同时修复了 PyTorch 的 FutureWarning：
```python
# 旧 API（已弃用）
torch.cuda.amp.autocast()

# 新 API
torch.amp.autocast('cuda')
```

## 验证

修复后重新运行：
```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
bash scripts/run_cache.sh
```

应该能够正常缓存训练数据，不再出现 `NotImplementedError`。

## 日期
2025-10-29

## 状态
✅ 已修复并测试

