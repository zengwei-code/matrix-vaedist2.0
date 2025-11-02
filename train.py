"""
训练脚本 - VAE 蒸馏
基于 REPA-E 的训练框架
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from tqdm import tqdm
import copy

from models.vae_taehv_light import VAETaehvLight
from losses.distill_loss import VAEDistillLoss
from data.dataset import DistillDataset
from utils import update_ema

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, 
                        message=".*torch.load.*weights_only.*")

# TensorBoard 日志记录（可选，仅写入文件，不启动服务器）
try:
    from torch.utils.tensorboard import SummaryWriter
    USE_TENSORBOARD = True
except ImportError:
    USE_TENSORBOARD = False
    print("Warning: tensorboard not installed, skipping TensorBoard logging")

def parse_args():
    parser = argparse.ArgumentParser(description="Train VAE distillation")
    
    # 数据
    parser.add_argument('--cache_root', type=str, default='Dataset/distill_cache',
                        help='Path to cached teacher latents')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size per GPU')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # 训练
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--max_steps', type=int, default=50000,
                        help='Maximum training steps')
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--ema_decay', type=float, default=0.9999,
                        help='EMA decay rate')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # 损失权重
    parser.add_argument('--reconstruction_weight', type=float, default=1.0)
    parser.add_argument('--perceptual_weight', type=float, default=1.0)
    parser.add_argument('--perceptual_loss', type=str, default='lpips')
    parser.add_argument('--kl_weight', type=float, default=1e-6)
    parser.add_argument('--latent_weight', type=float, default=0.5)
    parser.add_argument('--proj_coef', type=float, default=0.5)
    parser.add_argument('--discriminator_weight', type=float, default=0.1)
    parser.add_argument('--discriminator_start', type=int, default=5000)
    parser.add_argument('--discriminator_factor', type=float, default=1.0)
    
    # 日志和保存
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory')
    parser.add_argument('--log_interval', type=int, default=50,
                        help='Log interval')
    parser.add_argument('--save_interval', type=int, default=5000,
                        help='Checkpoint save interval')
    
    # Accelerate
    parser.add_argument('--mixed_precision', type=str, default='fp16',
                        choices=['no', 'fp16', 'bf16'],
                        help='Mixed precision training')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    
    # Accelerator
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=1,
    )
    
    if accelerator.is_main_process:
        print("="*50)
        print("Matrix VAE Distillation Training")
        print("="*50)
        print(f"Output dir: {args.output_dir}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Number of GPUs: {accelerator.num_processes}")
        print(f"Total batch size: {args.batch_size * accelerator.num_processes}")
        print(f"Max steps: {args.max_steps}")
        print("="*50)
    
    set_seed(args.seed)
    
    # ========== 数据集 ==========
    if accelerator.is_main_process:
        print("\nLoading dataset...")
    
    train_dataset = DistillDataset(
        cache_root=args.cache_root,
        split='train'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    if accelerator.is_main_process:
        print(f"Train samples: {len(train_dataset)}")
    
    # ========== 模型 ==========
    if accelerator.is_main_process:
        print("\nInitializing models...")
    
    student_model = VAETaehvLight()
    ema_model = copy.deepcopy(student_model)
    ema_model.eval()
    
    if accelerator.is_main_process:
        params = sum(p.numel() for p in student_model.parameters())
        print(f"Student model parameters: {params/1e6:.2f}M")
    
    # ========== 损失函数 ==========
    loss_config = {
        'reconstruction_weight': args.reconstruction_weight,
        'perceptual_weight': args.perceptual_weight,
        'perceptual_loss': args.perceptual_loss,
        'kl_weight': args.kl_weight,
        'latent_weight': args.latent_weight,
        'proj_coef': args.proj_coef,
        'discriminator_weight': args.discriminator_weight,
        'discriminator_start': args.discriminator_start,
        'discriminator_factor': args.discriminator_factor,
    }
    
    criterion = VAEDistillLoss(loss_config)
    
    # ========== 优化器 ==========
    optimizer_g = torch.optim.AdamW(
        student_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4
    )
    
    optimizer_d = torch.optim.AdamW(
        criterion.discriminator.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-4
    )
    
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
    
    # ========== TensorBoard Writer（仅写入日志，不启动服务器）==========
    writer = None
    if USE_TENSORBOARD and accelerator.is_main_process:
        tb_log_dir = os.path.join(args.output_dir, 'tensorboard')
        writer = SummaryWriter(log_dir=tb_log_dir)
        print(f"TensorBoard logs will be saved to: {tb_log_dir}")
        print("Note: Only logging to files, not starting TensorBoard server")
    
    # ========== 训练循环 ==========
    if accelerator.is_main_process:
        print("\nStarting training...")
        print("="*50)
    
    global_step = 0
    student_model.train()
    
    # 用于计算移动平均的历史记录（仅主进程）
    loss_history = {
        'total': [],
        'lpips': [],
        'latent': []
    } if accelerator.is_main_process else None
    
    pbar = tqdm(total=args.max_steps, disable=not accelerator.is_main_process)
    
    while global_step < args.max_steps:
        for batch in train_loader:
            video = batch['video']
            latent_teacher = batch['latent_teacher']
            
            # ========== 训练生成器（学生 VAE）==========
            optimizer_g.zero_grad()
            
            with accelerator.autocast():
                # 前向传播
                recon, posterior_student = student_model(video)
                
                # 获取最后一层权重（用于自适应权重）
                try:
                    last_layer = accelerator.unwrap_model(student_model).decoder[-1].weight
                except:
                    last_layer = None
                
                # 计算损失
                loss_dict = criterion(
                    video=video,
                    recon=recon,
                    posterior_student=posterior_student,
                    latent_teacher=latent_teacher,
                    global_step=global_step,
                    last_layer=last_layer,
                    split='train'
                )
                
                loss_g = loss_dict['loss_total']
            
            # 反向传播
            accelerator.backward(loss_g)
            
            # 梯度裁剪
            if args.gradient_clip > 0:
                accelerator.clip_grad_norm_(student_model.parameters(), args.gradient_clip)
            
            optimizer_g.step()
            
            # ========== 训练判别器 ==========
            if global_step >= args.discriminator_start:
                optimizer_d.zero_grad()
                
                with accelerator.autocast():
                    loss_d = criterion.discriminator_loss(
                        video=video,
                        recon=recon.detach(),
                        global_step=global_step
                    )
                
                accelerator.backward(loss_d)
                optimizer_d.step()
            else:
                loss_d = torch.tensor(0.0)
            
            # ========== 更新 EMA ==========
            if accelerator.is_main_process:
                update_ema(
                    accelerator.unwrap_model(ema_model),
                    accelerator.unwrap_model(student_model),
                    decay=args.ema_decay
                )
            
            # ========== 日志 ==========
            if global_step % args.log_interval == 0 and accelerator.is_main_process:
                # 更新历史记录（用于移动平均）
                loss_history['total'].append(loss_g.item())
                loss_history['lpips'].append(loss_dict['loss_lpips'].item())
                loss_history['latent'].append(loss_dict['loss_latent'].item())
                
                # 只保留最近100个值（节省内存）
                for k in loss_history:
                    if len(loss_history[k]) > 100:
                        loss_history[k] = loss_history[k][-100:]
                
                # 计算移动平均（最近10个值的平均）
                window = 10
                avg_total = sum(loss_history['total'][-window:]) / min(window, len(loss_history['total']))
                avg_lpips = sum(loss_history['lpips'][-window:]) / min(window, len(loss_history['lpips']))
                
                # 改进的日志显示（包含移动平均和更精确的 Proj 值）
                log_str = f"Step {global_step}/{args.max_steps} | "
                log_str += f"Loss: {loss_g.item():.4f} (avg: {avg_total:.4f}) | "
                log_str += f"Pixel: {loss_dict['loss_pixel'].item():.4f} | "
                log_str += f"LPIPS: {loss_dict['loss_lpips'].item():.4f} (avg: {avg_lpips:.4f}) | "
                log_str += f"Latent: {loss_dict['loss_latent'].item():.4f} | "
                log_str += f"Proj: {loss_dict['loss_proj'].item():.6f} | "
                if global_step >= args.discriminator_start:
                    log_str += f"D: {loss_d.item():.4f}"
                
                pbar.set_description(log_str)
                
                # ========== TensorBoard 记录（仅写入文件，不影响训练）==========
                if writer is not None:
                    writer.add_scalar('Loss/Total', loss_g.item(), global_step)
                    writer.add_scalar('Loss/Pixel', loss_dict['loss_pixel'].item(), global_step)
                    writer.add_scalar('Loss/LPIPS', loss_dict['loss_lpips'].item(), global_step)
                    writer.add_scalar('Loss/Latent', loss_dict['loss_latent'].item(), global_step)
                    writer.add_scalar('Loss/Proj', loss_dict['loss_proj'].item(), global_step)
                    writer.add_scalar('Loss/KL', loss_dict['loss_kl'].item(), global_step)
                    if global_step >= args.discriminator_start:
                        writer.add_scalar('Loss/Discriminator', loss_d.item(), global_step)
            
            # ========== 保存 checkpoint ==========
            if (global_step % args.save_interval == 0 and global_step > 0) or \
               (global_step == args.max_steps - 1):
                if accelerator.is_main_process:
                    save_path = os.path.join(
                        args.output_dir, 'checkpoints', 
                        f'step_{global_step:06d}.pt'
                    )
                    torch.save({
                        'global_step': global_step,
                        'model_state_dict': accelerator.unwrap_model(student_model).state_dict(),
                        'ema_state_dict': accelerator.unwrap_model(ema_model).state_dict(),
                        'optimizer_g_state_dict': optimizer_g.state_dict(),
                        'optimizer_d_state_dict': optimizer_d.state_dict(),
                        'args': args,
                    }, save_path)
                    print(f"\nSaved checkpoint to {save_path}")
            
            global_step += 1
            pbar.update(1)
            
            if global_step >= args.max_steps:
                break
    
    pbar.close()
    
    # 关闭 TensorBoard writer
    if writer is not None:
        writer.close()
    
    if accelerator.is_main_process:
        print("\n" + "="*50)
        print("Training complete!")
        if writer is not None:
            print(f"TensorBoard logs saved to: {os.path.join(args.output_dir, 'tensorboard')}")
        print("="*50)


if __name__ == '__main__':
    main()



