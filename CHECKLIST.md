# Matrix VAE 蒸馏项目 - 执行检查清单 v2.0

> **版本说明**: 基于 taehv + REPA-E 的单阶段最佳方案  
> **总时长**: 5-6 周  
> **按顺序完成每个检查项，确保项目稳步推进**

---

## 📖 Week 0: 准备阶段（开始前）

### 文档阅读 ✅ 必读
- [ ] 已读 `docs/0.方案总览与导航.md`（10 分钟）
- [ ] 已读 `docs/1.VAE蒸馏最佳实施方案.md`（60 分钟） ⭐ **核心**
- [ ] 理解了为什么使用 taehv + REPA-E（而非从头设计）
- [ ] 理解了 6 个损失函数的作用
- [ ] 明确了不分 Phase 1/2，直接用最佳架构

### 代码研究 ✅ 必做
- [ ] 阅读 `taehv/taehv.py`（重点：MemBlock, TPool, TGrow）
- [ ] 阅读 `REPA-E/loss/losses.py`（重点：ReconstructionLoss_Single_Stage）
- [ ] 理解了 MemBlock 的时间记忆机制
- [ ] 理解了投影对齐损失的实现

### 环境准备
- [ ] 创建 Conda 环境 `vaedist`（注意不是 vaedist2）
- [ ] 安装 PyTorch 2.1.0 + CUDA 12.1
- [ ] 安装 diffusers, lpips, timm, einops 等依赖
- [ ] 验证 GPU 可用（`torch.cuda.device_count()` 输出 8）
- [ ] 验证 LPIPS 可用（`import lpips; print('OK')`）

### 资源确认
- [ ] 确认有 8×H100 访问权限
- [ ] 确认存储空间充足（至少 1TB）
- [ ] 确认 Matrix 数据集可访问
- [ ] 确认教师模型可加载（`AutoencoderKLCogVideoX`）

**Week 0 决策点**: 如果环境或资源有问题，先解决再继续

---

## 🗂️ Week 1: 数据准备与模块整合

### 模块整合
- [ ] 创建项目目录结构
  ```
  matrix-vaedist2.0/
  ├── models/
  │   └── taehv_modules/  # 从 taehv 复制
  ├── losses/
  │   └── repa_modules/   # 从 REPA-E 复制
  ├── data/
  ├── tools/
  └── configs/
  ```
- [ ] 复制 taehv 核心代码（MemBlock, TPool, TGrow）
- [ ] 复制 REPA-E 损失函数（losses.py, perceptual_loss.py, lpips.py, discriminator.py）
- [ ] 添加适当的 license 声明

### 数据缓存脚本
- [ ] 实现 `tools/cache_teacher_latents.py`
  - [ ] 加载教师 VAE（`AutoencoderKLCogVideoX`）
  - [ ] 多 GPU 并行缓存（使用 accelerate）
  - [ ] 保存格式：`{'video': uint8, 'latent_teacher': float16}`
- [ ] 运行缓存脚本（目标 2000 样本）
  ```bash
  accelerate launch --num_processes=8 tools/cache_teacher_latents.py
  ```
- [ ] 验证缓存文件
  - [ ] 文件数量正确（2000 个 .pt 文件）
  - [ ] 文件大小合理（每个约 50MB）
  - [ ] 随机验证 10 个文件的形状

### Week 1 验收 ✅
- [ ] 成功缓存 2000 个样本
- [ ] 所有样本格式正确
- [ ] taehv 和 REPA-E 模块可导入

**Week 1 决策点**: 如果数据缓存失败，查看文档 1 的"Week 1"部分排查

---

## 🧠 Week 2: 学生模型实现

### 模型代码
- [ ] 实现 `models/vae_taehv_light.py`
  - [ ] 导入 MemBlock, TPool, TGrow
  - [ ] 实现 `VAETaehvLight` 类
  - [ ] 实现 `encode()` 方法（使用 apply_model_with_memblocks）
  - [ ] 实现 `decode()` 方法
  - [ ] 实现 `DiagonalGaussianDistribution` 类

### 单元测试
- [ ] 测试前向传播
  ```python
  model = VAETaehvLight().cuda()
  x = torch.randn(1, 3, 16, 480, 720).cuda()
  recon, posterior = model(x)
  print(f"Input: {x.shape}, Recon: {recon.shape}")
  ```
- [ ] 验证输入输出形状
  - [ ] Latent: (1, 16, 4, 60, 90) ✅
  - [ ] Recon: (1, 3, 16, 480, 720) ✅
- [ ] 验证梯度流动
  ```python
  recon.mean().backward()
  print("Gradient OK" if model.encoder[0].weight.grad is not None else "ERROR")
  ```

### 参数量统计
- [ ] 计算学生模型参数量
  ```python
  params = sum(p.numel() for p in model.parameters())
  print(f"Student params: {params/1e6:.1f}M")  # 应约 40M
  ```
- [ ] 与教师对比（教师约 120M）

### Week 2 验收 ✅
- [ ] 模型可以前向传播（无错误）
- [ ] 输入输出形状正确
- [ ] 参数量约 40M（教师的 1/3）
- [ ] 梯度正常流动

**Week 2 决策点**: 如果模型实现有问题，参考文档 1 的完整代码

---

## 📉 Week 3: 损失函数集成

### 损失函数实现
- [ ] 实现 `losses/distill_loss.py`
  - [ ] 导入 REPA-E 的 PerceptualLoss 和 Discriminator
  - [ ] 实现 `VAEDistillLoss` 类
  - [ ] 实现 `_forward_generator()` 方法（6 个损失）
  - [ ] 实现 `_forward_discriminator()` 方法

### 损失函数测试
- [ ] 测试生成器损失
  ```python
  criterion = VAEDistillLoss(config)
  loss_g, loss_dict = criterion(
      x_input=video, x_recon=recon, z_student=z_s, 
      z_teacher=z_t, posterior_student=post, 
      global_step=0, mode='generator'
  )
  print(loss_dict)
  ```
- [ ] 验证所有 6 个损失都有值
  - [ ] loss_pixel ✅
  - [ ] loss_lpips ✅
  - [ ] loss_kl ✅
  - [ ] loss_latent ✅
  - [ ] loss_proj ✅
  - [ ] loss_gan ✅（初期为 0）

### 配置文件
- [ ] 创建 `configs/loss_config.yaml`
  ```yaml
  reconstruction_weight: 1.0
  perceptual_weight: 1.0
  kl_weight: 1e-6
  latent_weight: 0.5
  proj_coef: 0.5
  discriminator_weight: 0.1
  discriminator_start: 5000
  ```

### Week 3 验收 ✅
- [ ] 损失函数可以计算（无错误）
- [ ] 所有 6 个损失项都有合理数值
- [ ] 投影对齐损失在 [-1, 0] 范围内

**Week 3 决策点**: 如果损失计算异常，检查 LPIPS 输入值域和归一化

---

## 🚂 Week 4-5: 完整训练

### 数据集类
- [ ] 实现 `data/dataset.py`
  ```python
  class DistillDataset(Dataset):
      def __getitem__(self, idx):
          data = torch.load(self.samples[idx])
          video = data['video'].float() / 255.0  # [0, 1]
          latent = data['latent_teacher'].float()
          return {'video': video, 'latent_teacher': latent}
  ```
- [ ] 测试数据加载器
  ```python
  dataset = DistillDataset('Dataset/distill_cache', 'train')
  loader = DataLoader(dataset, batch_size=4)
  batch = next(iter(loader))
  print(batch['video'].shape, batch['latent_teacher'].shape)
  ```

### 训练脚本
- [ ] 实现 `train.py`（参考文档 1 的完整代码）
  - [ ] Accelerator 初始化
  - [ ] 模型、EMA、损失、优化器设置
  - [ ] 训练循环（生成器 + 判别器）
  - [ ] EMA 更新
  - [ ] 日志记录
  - [ ] Checkpoint 保存

### 训练执行
- [ ] 启动训练
  ```bash
  accelerate launch --num_processes=8 train.py
  ```
- [ ] 监控训练进度（每天检查）
  - [ ] loss_total 平稳下降
  - [ ] loss_pixel < 0.1（目标）
  - [ ] loss_lpips < 0.2（目标）
  - [ ] loss_latent < 0.05（目标）
  - [ ] loss_proj 接近 -1.0（完美对齐）
  - [ ] 无 NaN / Inf

### 中期检查（Step 5000）
- [ ] 判别器已启用（loss_gan > 0）
- [ ] 损失曲线稳定（TensorBoard）
- [ ] GPU 利用率高（> 80%）
- [ ] 显存占用合理（< 60 GB per GPU）
- [ ] Checkpoint 保存成功

### 中期评估（Step 10000）
- [ ] 在验证集上运行初步评估
  - [ ] PSNR: ______ dB（目标 > 26）
  - [ ] SSIM: ______（目标 > 0.85）
  - [ ] LPIPS: ______（目标 < 0.20）
- [ ] 如果指标偏低，调整损失权重

### 训练完成（Step 50000）
- [ ] 训练正常结束
- [ ] 保存最终 checkpoint
- [ ] 训练日志完整

**Week 4-5 决策点**: 如果训练不稳定，参考文档 3 的问题诊断

---

## 📊 Week 6: 评估与集成

### 评估脚本
- [ ] 实现 `eval.py`
  - [ ] PSNR 计算（torchmetrics）
  - [ ] SSIM 计算
  - [ ] LPIPS 计算
  - [ ] Latent MSE 计算
  - [ ] 推理速度测试
  - [ ] 显存占用测试

### 完整评估
- [ ] 在验证集上评估（200 个样本）
- [ ] 记录所有指标：
  - [ ] PSNR: ______ dB（目标 > 28）
  - [ ] SSIM: ______（目标 > 0.90）
  - [ ] LPIPS: ______（目标 < 0.15）
  - [ ] Latent MSE: ______（目标 < 0.05）
  - [ ] 推理速度: ______ FPS (教师) → ______ FPS (学生) = ______× 加速
  - [ ] 显存占用: ______ GB (教师) → ______ GB (学生)

### 最终决策点 ⚠️

**如果所有指标达标**：
- [ ] ✅ 项目成功，进入集成阶段

**如果部分指标未达标**：
- [ ] 分析哪些指标不达标
- [ ] 参考文档 3 的风险管理部分
- [ ] 决定是继续训练还是调整超参数

### 集成到 Matrix
- [ ] 导出模型为 Matrix 兼容格式
- [ ] 实现 `from_pretrained()` 加载接口
- [ ] 修改 Matrix pipeline（添加 `--vae_type light`）
- [ ] 端到端测试：生成 10 个测试视频
- [ ] 人工检查视频质量

### 可视化与对比
- [ ] 生成教师 vs 学生的对比视频
- [ ] 可视化 latent 分布对比
- [ ] 生成训练曲线图

---

## ✅ 最终交付清单

### 代码
- [ ] 所有源代码（models/, losses/, data/, tools/）
- [ ] 训练脚本（train.py）
- [ ] 评估脚本（eval.py）
- [ ] 配置文件（configs/）
- [ ] README 与使用说明

### 模型
- [ ] 最佳 checkpoint（step_50000.pt）
- [ ] EMA 模型（用于推理）
- [ ] 模型配置文件
- [ ] 权重文件大小 < 500 MB

### 文档
- [ ] 训练日志（markdown 格式）
- [ ] 评估报告（完整指标对比表）
- [ ] 使用说明（如何加载和使用）
- [ ] 已知限制与改进方向

### 演示材料
- [ ] 10 个测试视频（教师 vs 学生对比）
- [ ] 训练曲线图（TensorBoard 导出）
- [ ] Latent 分布可视化
- [ ] 性能基准测试结果表格

---

## 🎯 质量验收标准

### 必须满足（核心指标）
- [ ] PSNR > 28 dB
- [ ] SSIM > 0.90
- [ ] LPIPS < 0.15
- [ ] Latent MSE < 0.05
- [ ] 推理加速 > 1.5×
- [ ] 显存占用 < 教师的 60%
- [ ] 代码可运行（无错误）
- [ ] 文档完整

### 推荐满足（额外指标）
- [ ] 时间连贯性良好（连续帧 PSNR > 35 dB）
- [ ] 支持不同分辨率
- [ ] 集成到 Matrix 成功

---

## 📝 进度跟踪

### 当前阶段
- [ ] Week 0: 准备阶段
- [ ] Week 1: 数据准备与模块整合
- [ ] Week 2: 学生模型实现
- [ ] Week 3: 损失函数集成
- [ ] Week 4-5: 完整训练
- [ ] Week 6: 评估与集成

### 项目状态
- 开始日期: ___________
- 当前周次: ___________
- 下一个里程碑: ___________
- 预计完成日期: ___________

### 遇到的问题
```
1. 
2. 
3. 
```

---

## 💡 使用建议

1. **每周五**: 回顾本周检查清单，标记完成项
2. **遇到卡点**: 查看对应周次的"决策点"指引
3. **每个阶段结束**: 完成"验收"部分，确认无误后进入下一阶段
4. **定期备份**: 代码、模型、日志（避免意外丢失）

---

## 🔑 关键差异（vs v1.0）

| 项目 | v1.0（旧方案） | v2.0（新方案） |
|------|--------------|--------------|
| 架构 | 从头设计 2D → 添加时间建模 | 直接用 taehv MemBlock |
| 损失 | 3 个基础损失 | 6 个完整损失（含投影对齐） |
| 时间表 | 7 周（两阶段） | 5-6 周（单阶段） |
| 风险 | 中（需迭代） | 低（已验证） |

**v2.0 的优势**: 更快、更稳定、质量更好

---

**准备好了吗？** 开始 Week 0 的准备工作！🚀
