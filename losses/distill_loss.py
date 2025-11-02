"""
VAE Distillation Loss
基于 REPA-E 的完整损失系统
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from lpips import LPIPS
except ImportError:
    LPIPS = None
    print("Warning: lpips not installed. Perceptual loss will not work.")

from .repa_modules.discriminator import NLayerDiscriminator


def mean_flat(x):
    """对除 batch 外的所有维度求平均"""
    return x.mean(dim=list(range(1, len(x.shape))))


class VAEDistillLoss(nn.Module):
    """
    VAE 蒸馏损失
    
    包含 6 个损失项：
    1. L_pixel: 像素重建损失（L1）
    2. L_lpips: 感知损失（LPIPS）
    3. L_kl: KL 散度损失
    4. L_latent: 潜向量 MSE 损失
    5. L_proj: 投影对齐损失（REPA-E 核心）
    6. L_gan: GAN 损失（可选）
    """
    
    def __init__(self, config):
        super().__init__()
        
        # 配置
        self.reconstruction_weight = config.get('reconstruction_weight', 1.0)
        self.perceptual_weight = config.get('perceptual_weight', 1.0)
        self.perceptual_loss = config.get('perceptual_loss', 'lpips')
        self.kl_weight = config.get('kl_weight', 1e-6)
        self.latent_weight = config.get('latent_weight', 0.5)
        self.proj_coef = config.get('proj_coef', 0.5)
        self.discriminator_weight = config.get('discriminator_weight', 0.1)
        self.discriminator_start = config.get('discriminator_start', 5000)
        self.discriminator_factor = config.get('discriminator_factor', 1.0)
        
        # LPIPS 感知损失
        if LPIPS is not None and self.perceptual_loss == 'lpips':
            self.lpips = LPIPS(net='alex').eval()
            for param in self.lpips.parameters():
                param.requires_grad = False
        else:
            self.lpips = None
        
        # 判别器
        self.discriminator = NLayerDiscriminator(input_nc=3, ndf=64, n_layers=3)
    
    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer):
        """
        自适应权重（REPA-E）
        平衡重建损失和 GAN 损失
        """
        if last_layer is None:
            return torch.tensor(1.0)
        
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        
        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def forward(self, 
                video, 
                recon, 
                posterior_student, 
                latent_teacher, 
                global_step,
                last_layer=None,
                split='train'):
        """
        计算损失
        
        Args:
            video: (B, 3, T, H, W) 原始视频 [0, 1]
            recon: (B, 3, T, H, W) 重建视频 [0, 1]
            posterior_student: DiagonalGaussianDistribution 学生的潜向量分布
            latent_teacher: (B, 16, T/4, H/8, W/8) 教师的潜向量
            global_step: 当前训练步数
            last_layer: 最后一层的权重（用于自适应权重）
            split: 'train' 或 'val'
        
        Returns:
            loss_dict: 包含所有损失项的字典
        """
        B, C, T, H, W = video.shape
        _, _, _, H_recon, W_recon = recon.shape
        
        # ========== 尺寸对齐（处理上采样导致的不匹配）==========
        # 原因：编码器下采样时可能出现舍入，导致上采样后尺寸不完全匹配
        # 解决：使用中心裁剪对齐尺寸（参考 taehv 的做法）
        if H_recon != H or W_recon != W:
            # 使用中心裁剪对齐尺寸
            h_start = (H_recon - H) // 2 if H_recon > H else 0
            w_start = (W_recon - W) // 2 if W_recon > W else 0
            recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]
        
        loss_dict = {}
        
        # ========== 1. 像素重建损失（L1）==========
        loss_pixel = F.l1_loss(recon, video)
        loss_dict['loss_pixel'] = loss_pixel
        
        # ========== 2. 感知损失（LPIPS）==========
        if self.lpips is not None:
            # LPIPS 需要 4D 输入，逐帧计算
            video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
            recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
            
            with torch.amp.autocast('cuda', enabled=False):
                loss_lpips = self.lpips(video_2d.float(), recon_2d.float()).mean()
            
            loss_dict['loss_lpips'] = loss_lpips
        else:
            loss_lpips = torch.tensor(0.0, device=video.device)
            loss_dict['loss_lpips'] = loss_lpips
        
        # ========== 3. KL 散度损失 ==========
        loss_kl = posterior_student.kl().mean()
        loss_dict['loss_kl'] = loss_kl
        
        # ========== 4. 潜向量 MSE 损失 ==========
        z_student = posterior_student.mode()
        
        # ========== Latent 尺寸对齐（处理编码器舍入差异）==========
        # 原因：教师 VAE 和学生模型的编码器实现不同，导致相同输入产生不同的 latent 尺寸
        # 解决：对齐到较小尺寸（确保两个 latent 都能对齐到有效区域）
        _, _, _, H_latent_s, W_latent_s = z_student.shape
        _, _, _, H_latent_t, W_latent_t = latent_teacher.shape
        
        if H_latent_s != H_latent_t or W_latent_s != W_latent_t:
            # 计算目标尺寸（取两者中较小的）
            H_target = min(H_latent_s, H_latent_t)
            W_target = min(W_latent_s, W_latent_t)
            
            # 中心裁剪 z_student
            h_start_s = (H_latent_s - H_target) // 2
            w_start_s = (W_latent_s - W_target) // 2
            z_student = z_student[:, :, :, h_start_s:h_start_s+H_target, w_start_s:w_start_s+W_target]
            
            # 中心裁剪 latent_teacher
            h_start_t = (H_latent_t - H_target) // 2
            w_start_t = (W_latent_t - W_target) // 2
            latent_teacher_aligned = latent_teacher[:, :, :, h_start_t:h_start_t+H_target, w_start_t:w_start_t+W_target]
        else:
            latent_teacher_aligned = latent_teacher
        
        loss_latent = F.mse_loss(z_student, latent_teacher_aligned)
        loss_dict['loss_latent'] = loss_latent
        
        # ========== 5. 投影对齐损失（REPA-E 核心）==========
        # 归一化潜向量到单位球面（使用对齐后的 latent）
        z_student_flat = z_student.reshape(B, -1)
        z_teacher_flat = latent_teacher_aligned.reshape(B, -1)
        
        z_student_norm = F.normalize(z_student_flat, dim=1)
        z_teacher_norm = F.normalize(z_teacher_flat, dim=1)
        
        # 余弦相似度（最大化）
        cosine_sim = torch.mean(z_student_norm * z_teacher_norm)
        loss_proj = -cosine_sim  # 最小化负余弦 = 最大化余弦
        loss_dict['loss_proj'] = loss_proj
        
        # ========== 6. GAN 损失（可选）==========
        if global_step >= self.discriminator_start and split == 'train':
            # 逐帧计算 GAN 损失
            recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
            
            # 生成器损失：让判别器认为重建是真的
            logits_fake = self.discriminator(recon_2d)
            loss_g = -torch.mean(logits_fake)
            
            # 自适应权重
            if last_layer is not None:
                nll_loss = loss_pixel + self.perceptual_weight * loss_lpips
                d_weight = self.calculate_adaptive_weight(nll_loss, loss_g, last_layer)
            else:
                d_weight = torch.tensor(self.discriminator_weight)
            
            loss_gan = d_weight * self.discriminator_factor * loss_g
            loss_dict['loss_gan'] = loss_gan
            loss_dict['d_weight'] = d_weight
        else:
            loss_gan = torch.tensor(0.0, device=video.device)
            loss_dict['loss_gan'] = loss_gan
        
        # ========== 总损失 ==========
        loss_total = (
            self.reconstruction_weight * loss_pixel +
            self.perceptual_weight * loss_lpips +
            self.kl_weight * loss_kl +
            self.latent_weight * loss_latent +
            self.proj_coef * loss_proj +
            loss_gan
        )
        
        loss_dict['loss_total'] = loss_total
        
        return loss_dict
    
    def discriminator_loss(self, video, recon, global_step):
        """
        判别器损失（单独训练）
        
        Args:
            video: (B, 3, T, H, W) 真实视频
            recon: (B, 3, T, H, W) 重建视频（detach）
            global_step: 当前步数
        
        Returns:
            loss_d: 判别器损失
        """
        if global_step < self.discriminator_start:
            return torch.tensor(0.0, device=video.device)
        
        B, C, T, H, W = video.shape
        _, _, _, H_recon, W_recon = recon.shape
        
        # ========== 尺寸对齐（与 forward 保持一致）==========
        if H_recon != H or W_recon != W:
            h_start = (H_recon - H) // 2 if H_recon > H else 0
            w_start = (W_recon - W) // 2 if W_recon > W else 0
            recon = recon[:, :, :, h_start:h_start+H, w_start:w_start+W]
        
        # 转换为 2D
        video_2d = video.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
        recon_2d = recon.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W).detach()
        
        # 真实样本
        logits_real = self.discriminator(video_2d)
        # 假样本
        logits_fake = self.discriminator(recon_2d)
        
        # Hinge loss
        loss_d_real = torch.mean(F.relu(1.0 - logits_real))
        loss_d_fake = torch.mean(F.relu(1.0 + logits_fake))
        
        loss_d = 0.5 * (loss_d_real + loss_d_fake) * self.discriminator_factor
        
        return loss_d


if __name__ == '__main__':
    # 测试
    print("Testing VAEDistillLoss...")
    
    config = {
        'reconstruction_weight': 1.0,
        'perceptual_weight': 1.0,
        'perceptual_loss': 'lpips',
        'kl_weight': 1e-6,
        'latent_weight': 0.5,
        'proj_coef': 0.5,
        'discriminator_weight': 0.1,
        'discriminator_start': 5000,
        'discriminator_factor': 1.0,
    }
    
    criterion = VAEDistillLoss(config)
    
    # 模拟数据
    video = torch.randn(1, 3, 16, 480, 720)
    recon = torch.randn(1, 3, 16, 480, 720)
    
    from models.vae_taehv_light import DiagonalGaussianDistribution
    mean = torch.randn(1, 16, 4, 60, 90)
    logvar = torch.randn(1, 16, 4, 60, 90)
    posterior = DiagonalGaussianDistribution(mean, logvar)
    
    latent_teacher = torch.randn(1, 16, 4, 60, 90)
    
    # 测试损失计算
    loss_dict = criterion(video, recon, posterior, latent_teacher, global_step=0)
    
    print("Loss dict:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v.item():.6f}")
    
    print("\nTest passed!")



