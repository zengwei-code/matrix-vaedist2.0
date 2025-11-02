# TensorBoard 使用指南

## 📊 概述

TensorBoard 是训练日志的可视化工具，可以帮助你：
- 监控训练损失的变化趋势
- 分析各个损失分量的贡献
- 诊断训练过程中的问题
- 评估模型性能

## 🔍 查看 TensorBoard 日志的三种方法

### 方法 1：通过 SSH 端口转发（推荐）

如果你可以从本地电脑 SSH 到服务器，这是最简单的方法。

#### 步骤 1: SSH 端口转发

在你的**本地电脑**上运行：

```bash
# 假设服务器地址是 server.example.com
# 将服务器的 6006 端口转发到本地
ssh -L 6006:localhost:6006 user@server.example.com
```

或者如果你需要通过跳板机：

```bash
# 通过跳板机转发
ssh -L 6006:server.example.com:6006 user@jumphost.example.com
```

#### 步骤 2: 在服务器上启动 TensorBoard

SSH 连接到服务器后，在服务器上运行：

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
tensorboard --logdir=outputs/20251031_174623/tensorboard --port=6006
```

#### 步骤 3: 在本地浏览器查看

在**本地浏览器**中打开：

```
http://localhost:6006
```

**优点**：
- ✅ 不需要下载文件
- ✅ 实时查看最新日志
- ✅ 交互式操作，可以缩放、筛选等

---

### 方法 2：下载日志文件到本地

如果你想在本地分析，可以下载 TensorBoard 日志文件。

#### 步骤 1: 下载日志文件

从服务器下载 TensorBoard 日志目录：

```bash
# 在本地电脑上运行
# 方法 1: 使用 scp
scp -r user@server:/data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0/outputs/20251031_174623/tensorboard ./tensorboard_logs/

# 方法 2: 使用 rsync（推荐，支持断点续传）
rsync -avz --progress user@server:/data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0/outputs/20251031_174623/tensorboard ./tensorboard_logs/
```

#### 步骤 2: 在本地启动 TensorBoard

```bash
# 在本地电脑上运行
tensorboard --logdir=./tensorboard_logs --port=6006
```

#### 步骤 3: 打开浏览器

在本地浏览器中打开：

```
http://localhost:6006
```

**优点**：
- ✅ 不需要保持 SSH 连接
- ✅ 可以在本地离线分析
- ✅ 可以保存历史记录

---

### 方法 3：直接在服务器上查看（如果服务器有 GUI）

如果你的服务器有图形界面或者支持 X11 转发：

#### 步骤 1: SSH 连接时启用 X11 转发

```bash
ssh -X user@server.example.com
```

#### 步骤 2: 启动 TensorBoard

```bash
cd /data/matrix-project/zengwei-work/tiny-vae-train/matrix-vaedist2.0
tensorboard --logdir=outputs/20251031_174623/tensorboard --port=6006
```

#### 步骤 3: 在服务器浏览器中打开

```bash
# 如果服务器有浏览器，直接打开
# 或者在 SSH 会话中运行
firefox http://localhost:6006
```

---

## 📈 TensorBoard 主要功能

### 1. Scalars（标量）标签页

查看所有训练损失的变化趋势：

**关键指标**：
- `Loss/Total`: 总损失（最重要的指标）
- `Loss/Pixel`: 像素重建损失（L1）
- `Loss/LPIPS`: 感知损失
- `Loss/Latent`: 潜向量 MSE 损失
- `Loss/Proj`: 投影对齐损失
- `Loss/KL`: KL 散度损失
- `Loss/GAN`: GAN 损失（如果启用）
- `Loss/D`: 判别器损失

**如何分析**：
1. **总损失应该下降**：如果总损失不下降或上升，说明训练有问题
2. **各损失分量**：
   - `Pixel` 应该在 0.01-0.1 范围内
   - `LPIPS` 应该在 0.1-0.5 范围内（训练初期可能更高）
   - `Latent` 应该在 0.01-0.1 范围内
3. **检查损失波动**：正常训练时，损失会有波动，但整体趋势应该是下降的

### 2. 如何判断训练是否正常

#### ✅ 正常训练的指标：

```
Total Loss: 从 1.0-2.0 逐渐下降到 0.5-0.8
Pixel Loss: 从 0.2-0.3 逐渐下降到 0.05-0.1
LPIPS Loss: 从 0.8-1.0 逐渐下降到 0.2-0.4
Latent Loss: 从 0.5-1.0 逐渐下降到 0.1-0.3
```

#### ❌ 异常训练的指标：

```
Total Loss: 一直不下降或上升
Pixel Loss: > 0.3（太高）
LPIPS Loss: > 0.8（太高）
Latent Loss: > 1.0（太高）
```

### 3. 筛选和缩放

- **时间范围**：在右上角选择时间范围，查看特定阶段的训练
- **平滑曲线**：使用 `smoothing` 滑块平滑波动，看清趋势
- **缩放**：使用鼠标滚轮或缩放工具查看细节

---

## 🔧 常见问题

### Q1: 无法连接到 TensorBoard

**解决方案**：
1. 检查端口是否被占用：
   ```bash
   lsof -i :6006
   ```
2. 尝试使用其他端口：
   ```bash
   tensorboard --logdir=outputs/20251031_174623/tensorboard --port=6007
   ```

### Q2: SSH 端口转发失败

**解决方案**：
1. 检查 SSH 配置是否允许端口转发：
   ```bash
   # 在服务器的 /etc/ssh/sshd_config 中
   AllowTcpForwarding yes
   ```
2. 使用不同的端口转发：
   ```bash
   ssh -L 6007:localhost:6006 user@server
   ```

### Q3: 看不到任何数据

**解决方案**：
1. 检查日志目录是否正确：
   ```bash
   ls -la outputs/20251031_174623/tensorboard/
   ```
2. 确认日志文件存在：
   ```bash
   find outputs/20251031_174623/tensorboard -name "*.tfevents*"
   ```
3. 检查 TensorBoard 版本：
   ```bash
   tensorboard --version
   ```

### Q4: 日志文件太大，下载慢

**解决方案**：
1. 只下载特定时间段的日志
2. 使用压缩：
   ```bash
   tar -czf tensorboard.tar.gz outputs/20251031_174623/tensorboard/
   ```
3. 使用 rsync 的压缩选项（已自动启用）

---

## 💡 高级技巧

### 1. 对比多个训练实验

如果你想对比不同的训练配置：

```bash
tensorboard --logdir=outputs --port=6006
```

这会显示所有子目录的训练日志，可以对比不同配置的效果。

### 2. 导出数据

TensorBoard 可以导出数据为 CSV：

1. 在 TensorBoard 界面中，点击数据点
2. 选择 "Download CSV"

### 3. 使用 TensorBoard API 分析

如果你想用 Python 分析日志数据：

```python
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# 加载日志
event_acc = EventAccumulator('outputs/20251031_174623/tensorboard')
event_acc.Reload()

# 获取标量数据
scalars = event_acc.Scalars('Loss/Total')

# 分析数据
for scalar in scalars:
    print(f"Step {scalar.step}: {scalar.value}")
```

---

## 📝 针对当前训练日志的分析建议

对于你的训练日志 `outputs/20251031_174623/tensorboard`：

1. **首先查看总损失趋势**：
   - 打开 `Loss/Total`
   - 检查是否从初始值下降
   - 如果一直很高（>1.0），说明训练有问题

2. **分析各损失分量**：
   - `Loss/Pixel`：如果 >0.2，重建质量差
   - `Loss/LPIPS`：如果 >0.6，感知质量差
   - `Loss/Latent`：如果 >0.5，潜向量对齐差

3. **检查训练稳定性**：
   - 损失应该整体下降，但有合理波动
   - 如果损失突然上升，可能有梯度爆炸

4. **对比不同阶段**：
   - 训练前 10K 步 vs 后 10K 步
   - 检查是否有明显改善

---

## 🎯 下一步行动

根据 TensorBoard 分析结果：

1. **如果损失正常下降**：可能需要：
   - 增加训练步数
   - 调整损失权重
   - 检查模型容量

2. **如果损失不下降或异常**：需要：
   - 检查学习率
   - 检查数据预处理
   - 检查损失函数配置

3. **结合评估结果**：
   - 查看评估脚本的诊断输出
   - 对比 TensorBoard 损失和评估指标
   - 找出问题根源

---

## 📚 参考资源

- [TensorBoard 官方文档](https://www.tensorflow.org/tensorboard)
- [PyTorch TensorBoard 集成](https://pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)

---

**最后更新**: 2025-10-31


