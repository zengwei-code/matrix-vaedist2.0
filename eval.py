"""
评估脚本 - VAE 蒸馏
评估学生模型的质量指标
"""
import os
import warnings
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
except ImportError:
    PeakSignalNoiseRatio = None
    StructuralSimilarityIndexMeasure = None
    print("Warning: torchmetrics not installed. PSNR/SSIM will not work.")

try:
    from lpips import LPIPS
except ImportError:
    LPIPS = None
    print("Warning: lpips not installed. LPIPS will not work.")

from models.vae_taehv_light import VAETaehvLight
from data.dataset import DistillDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAE distillation")
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_root', type=str, default='Dataset/distill_cache',
                        help='Path to cached data')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'],
                        help='Dataset split to evaluate')
    parser.add_argument('--num_samples', type=int, default=200,
                        help='Number of samples to evaluate')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size')
    parser.add_argument('--use_ema', action='store_true', default=True,
                        help='Use EMA model for evaluation')
    return parser.parse_args()


def main():
    args = parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*50)
    print("VAE Distillation Evaluation")
    print("="*50)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Split: {args.split}")
    print("="*50)
    
    # 加载学生模型
    print("\nLoading model...")
    model = VAETaehvLight().to(device)
    
    # 加载 checkpoint（checkpoint 是自己训练保存的，可信的）
    # PyTorch 2.6 默认 weights_only=True，但 checkpoint 包含 argparse.Namespace（训练参数）
    # 需要显式设置 weights_only=False 来加载完整的 checkpoint
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=".*weights_only.*")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    if args.use_ema and 'ema_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['ema_state_dict'])
        print("Loaded EMA model")
    else:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Loaded standard model")
    
    model.eval()
    
    # 参数量
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params/1e6:.2f}M")
    
    # 数据集
    print(f"\nLoading {args.split} dataset...")
    dataset = DistillDataset(args.data_root, split=args.split)
    
    # 限制样本数
    if len(dataset) > args.num_samples:
        dataset.samples = dataset.samples[:args.num_samples]
        print(f"Limited to {args.num_samples} samples")
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    print(f"Evaluating on {len(dataset)} samples...")
    
    # 诊断标志（仅第一个batch进行详细诊断）
    diagnostic_done = False
    
    # 评估指标
    metrics = {}
    
    if PeakSignalNoiseRatio is not None:
        # data_range=1.0 因为数据已经归一化到 [0, 1]
        # 新版本的 torchmetrics 要求显式指定 data_range 参数
        psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
        metrics['psnr'] = []
    
    if StructuralSimilarityIndexMeasure is not None:
        # data_range=1.0 因为数据已经归一化到 [0, 1]
        # 新版本的 torchmetrics 要求显式指定 data_range 参数
        ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        metrics['ssim'] = []
    
    if LPIPS is not None:
        lpips_metric = LPIPS(net='alex').to(device).eval()
        metrics['lpips'] = []
    
    metrics['latent_mse'] = []
    metrics['inference_time'] = []
    
    # 评估循环
    print("\nEvaluating...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader):
            video = batch['video'].to(device)
            z_teacher = batch['latent_teacher'].to(device)
            
            B, C, T, H, W = video.shape
            
            # 学生编码 + 解码
            import time
            start_time = time.time()
            
            posterior = model.encode(video)
            z_student = posterior.mode()
            
            # ========== 解码器输出范围诊断（仅第一个batch）==========
            # 检查解码器输出的实际范围，这是诊断重建质量差的关键
            if not diagnostic_done:
                # 获取解码器内部输出（在 clamp 之前）
                # 注意：这里我们无法直接获取 clamp 前的值，因为 decode() 已经 clamp 了
                # 但我们可以检查 clamp 后的值，以及 latent 的范围
                z_student_stats = {
                    'min': z_student.min().item(),
                    'max': z_student.max().item(),
                    'mean': z_student.mean().item(),
                    'std': z_student.std().item()
                }
                
                video_stats = {
                    'min': video.min().item(),
                    'max': video.max().item(),
                    'mean': video.mean().item(),
                    'std': video.std().item()
                }
                
                print("\n" + "="*50)
                print("🔍 解码器输出范围诊断（第一个batch）")
                print("="*50)
                print(f"Input Video 范围: [{video_stats['min']:.4f}, {video_stats['max']:.4f}]")
                print(f"Input Video 均值: {video_stats['mean']:.4f}, 标准差: {video_stats['std']:.4f}")
                print(f"Latent z_student 范围: [{z_student_stats['min']:.4f}, {z_student_stats['max']:.4f}]")
                print(f"Latent z_student 均值: {z_student_stats['mean']:.4f}, 标准差: {z_student_stats['std']:.4f}")
            
            recon = model.decode(z_student)
            
            # ========== 解码器输出范围诊断（继续）==========
            if not diagnostic_done:
                recon_stats = {
                    'min': recon.min().item(),
                    'max': recon.max().item(),
                    'mean': recon.mean().item(),
                    'std': recon.std().item()
                }
                
                # 检查 recon 是否被 clamp 到边界（说明解码器输出超出范围）
                recon_at_clamp_boundary = (
                    (recon == 0.0).sum().item() + (recon == 1.0).sum().item()
                ) / recon.numel() * 100
                
                # 计算 MSE（在尺寸对齐前）
                # 注意：此时 H_recon 还未定义，需要先获取 recon 的尺寸
                _, _, _, H_recon_temp, W_recon_temp = recon.shape
                if H_recon_temp != H or W_recon_temp != W:
                    # 尺寸不匹配，需要裁剪对齐
                    H_target = min(H_recon_temp, H)
                    W_target = min(W_recon_temp, W)
                    h_start_recon = (H_recon_temp - H_target) // 2
                    w_start_recon = (W_recon_temp - W_target) // 2
                    h_start_video = (H - H_target) // 2
                    w_start_video = (W - W_target) // 2
                    recon_crop = recon[:, :, :, h_start_recon:h_start_recon+H_target, w_start_recon:w_start_recon+W_target]
                    video_crop = video[:, :, :, h_start_video:h_start_video+H_target, w_start_video:w_start_video+W_target]
                    mse_before_align = torch.nn.functional.mse_loss(recon_crop, video_crop).item()
                else:
                    mse_before_align = torch.nn.functional.mse_loss(recon, video).item()
                
                print(f"Recon 范围: [{recon_stats['min']:.4f}, {recon_stats['max']:.4f}]")
                print(f"Recon 均值: {recon_stats['mean']:.4f}, 标准差: {recon_stats['std']:.4f}")
                print(f"Recon 在边界 [0,1] 的像素占比: {recon_at_clamp_boundary:.2f}%")
                if recon_at_clamp_boundary > 5.0:
                    print("⚠️  警告: 大量像素被 clamp 到边界，解码器输出可能超出 [0,1] 范围！")
                print(f"MSE (对齐前): {mse_before_align:.6f}")
                # 获取 recon 的原始尺寸（在尺寸对齐前）
                _, _, _, H_recon_diag, W_recon_diag = recon.shape
                print(f"Recon 原始尺寸: (H={H_recon_diag}, W={W_recon_diag})")
                print(f"Video 原始尺寸: (H={H}, W={W})")
                if H_recon_diag != H or W_recon_diag != W:
                    print(f"⚠️  尺寸不匹配！需要裁剪对齐")
                print("="*50 + "\n")
                
                diagnostic_done = True
            
            inference_time = time.time() - start_time
            metrics['inference_time'].append(inference_time)
            
            # ========== 尺寸对齐（与训练保持一致）==========
            # 原因：解码器上采样可能导致尺寸不匹配
            # 解决：使用中心裁剪对齐尺寸
            _, _, _, H_recon, W_recon = recon.shape
            if H_recon != H or W_recon != W:
                h_start = (H_recon - H) // 2 if H_recon > H else 0
                w_start = (W_recon - W) // 2 if W_recon > W else 0
                recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]
            
            # ========== Latent 尺寸对齐（与训练保持一致）==========
            # 原因：教师 VAE 和学生模型的编码器实现不同，导致 latent 尺寸不匹配
            # 解决：对齐到较小尺寸
            _, _, _, H_latent_s, W_latent_s = z_student.shape
            _, _, _, H_latent_t, W_latent_t = z_teacher.shape
            
            if H_latent_s != H_latent_t or W_latent_s != W_latent_t:
                H_target = min(H_latent_s, H_latent_t)
                W_target = min(W_latent_s, W_latent_t)
                
                h_start_s = (H_latent_s - H_target) // 2
                w_start_s = (W_latent_s - W_target) // 2
                z_student = z_student[:, :, :, h_start_s:h_start_s+H_target, w_start_s:w_start_s+W_target]
                
                h_start_t = (H_latent_t - H_target) // 2
                w_start_t = (W_latent_t - W_target) // 2
                z_teacher = z_teacher[:, :, :, h_start_t:h_start_t+H_target, w_start_t:w_start_t+W_target]
            
            # Latent MSE
            latent_mse = torch.nn.functional.mse_loss(z_student, z_teacher)
            metrics['latent_mse'].append(latent_mse.item())
            
            # 逐帧计算 PSNR / SSIM
            if 'psnr' in metrics:
                for t in range(T):
                    psnr = psnr_metric(recon[:, :, t], video[:, :, t])
                    metrics['psnr'].append(psnr.item())
            
            if 'ssim' in metrics:
                for t in range(T):
                    ssim = ssim_metric(recon[:, :, t], video[:, :, t])
                    metrics['ssim'].append(ssim.item())
            
            # LPIPS（需要 4D 输入）
            if 'lpips' in metrics:
                video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
                
                lpips = lpips_metric(video_2d, recon_2d).mean()
                metrics['lpips'].append(lpips.item())
    
    # 汇总结果
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    
    if 'psnr' in metrics:
        psnr_avg = sum(metrics['psnr']) / len(metrics['psnr'])
        print(f"PSNR:           {psnr_avg:.2f} dB")
    
    if 'ssim' in metrics:
        ssim_avg = sum(metrics['ssim']) / len(metrics['ssim'])
        print(f"SSIM:           {ssim_avg:.4f}")
    
    if 'lpips' in metrics:
        lpips_avg = sum(metrics['lpips']) / len(metrics['lpips'])
        print(f"LPIPS:          {lpips_avg:.4f}")
    
    latent_mse_avg = sum(metrics['latent_mse']) / len(metrics['latent_mse'])
    print(f"Latent MSE:     {latent_mse_avg:.6f}")
    
    inference_time_avg = sum(metrics['inference_time']) / len(metrics['inference_time'])
    print(f"Inference Time: {inference_time_avg:.3f} s/sample")
    
    print("="*50)
    
    # 保存结果
    results = {
        'checkpoint': args.checkpoint,
        'split': args.split,
        'num_samples': len(dataset),
        'metrics': {}
    }
    
    if 'psnr' in metrics:
        results['metrics']['psnr'] = psnr_avg
    if 'ssim' in metrics:
        results['metrics']['ssim'] = ssim_avg
    if 'lpips' in metrics:
        results['metrics']['lpips'] = lpips_avg
    results['metrics']['latent_mse'] = latent_mse_avg
    results['metrics']['inference_time'] = inference_time_avg
    
    output_path = args.checkpoint.replace('.pt', '_eval.txt')
    with open(output_path, 'w') as f:
        f.write("VAE Distillation Evaluation Results\n")
        f.write("="*50 + "\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Split: {args.split}\n")
        f.write(f"Samples: {len(dataset)}\n")
        f.write("="*50 + "\n")
        for k, v in results['metrics'].items():
            f.write(f"{k}: {v}\n")
    
    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()



