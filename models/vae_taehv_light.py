"""
Lightweight VAE based on taehv architecture
基于 taehv 的 MemBlock 架构的轻量级 VAE
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .taehv_modules.taehv_core import (
    conv, Clamp, MemBlock, TPool, TGrow, 
    apply_model_with_memblocks
)


class DiagonalGaussianDistribution:
    """高斯分布（与 CogVideoX VAE 保持一致）"""
    
    def __init__(self, mean, logvar):
        self.mean = mean
        self.logvar = logvar
        self.std = torch.exp(0.5 * logvar)
    
    def sample(self):
        return self.mean + self.std * torch.randn_like(self.mean)
    
    def mode(self):
        return self.mean
    
    def kl(self):
        """KL 散度 KL(q||N(0,1))"""
        return 0.5 * torch.sum(
            torch.pow(self.mean, 2) + self.std.pow(2) - 1.0 - self.logvar,
            dim=[1, 2, 3, 4]
        )


class VAETaehvLight(nn.Module):
    """
    轻量级 VAE，基于 taehv 的 MemBlock 架构
    
    关键改进：
    1. 使用 MemBlock 实现时间记忆
    2. 使用 TPool/TGrow 实现智能时间处理
    3. 通道数减少到 64-128（原 taehv 是 64-256）
    4. 与 CogVideoX VAE 兼容（16 通道 latent）
    """
    
    def __init__(self, latent_channels=16):
        super().__init__()
        self.latent_channels = latent_channels
        self.scaling_factor = 0.13025  # 与 CogVideoX 保持一致
        
        # 编码器（输入: RGB 视频）
        self.encoder = nn.Sequential(
            conv(3, 64), nn.ReLU(inplace=True),
            
            # Stage 1: 时间压缩 2×, 空间压缩 2×
            TPool(64, 2),  # T → T/2
            conv(64, 64, stride=2, bias=False),  # H → H/2
            MemBlock(64, 64),
            MemBlock(64, 64),
            
            # Stage 2: 时间压缩 2×, 空间压缩 2×
            TPool(64, 2),  # T/2 → T/4
            conv(64, 128, stride=2, bias=False),  # H/2 → H/4
            MemBlock(128, 128),
            MemBlock(128, 128),
            
            # Stage 3: 空间压缩 2×（时间不再压缩）
            TPool(128, 1),  # 保持 T/4
            conv(128, 128, stride=2, bias=False),  # H/4 → H/8
            MemBlock(128, 128),
            MemBlock(128, 128),
            
            # 输出层（均值和方差）
            conv(128, latent_channels * 2),  # 16*2 = 32 通道
        )
        
        # 解码器（输入: Latent）
        self.decoder = nn.Sequential(
            Clamp(),
            conv(latent_channels, 128), nn.ReLU(inplace=True),
            
            # Stage 1: 空间上采样 2×
            MemBlock(128, 128),
            MemBlock(128, 128),
            nn.Upsample(scale_factor=2, mode='nearest'),
            TGrow(128, 1),  # 保持 T/4
            conv(128, 128, bias=False),
            
            # Stage 2: 空间上采样 2×, 时间上采样 2×
            MemBlock(128, 128),
            MemBlock(128, 128),
            nn.Upsample(scale_factor=2, mode='nearest'),
            TGrow(128, 2),  # T/4 → T/2
            conv(128, 64, bias=False),
            
            # Stage 3: 空间上采样 2×, 时间上采样 2×
            MemBlock(64, 64),
            MemBlock(64, 64),
            nn.Upsample(scale_factor=2, mode='nearest'),
            TGrow(64, 2),  # T/2 → T
            conv(64, 64, bias=False),
            
            # 输出层
            nn.ReLU(inplace=True),
            conv(64, 3),
        )
    
    def encode(self, x):
        """
        编码视频
        
        Args:
            x: (B, C, T, H, W) RGB 视频，值域 [0, 1]
        Returns:
            posterior: DiagonalGaussianDistribution
        """
        B, C, T, H, W = x.shape
        
        # 转换为 taehv 格式: (B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)
        
        # 应用编码器（使用 MemBlock）
        moments = apply_model_with_memblocks(
            self.encoder, x, 
            parallel=True,  # 并行处理所有帧（快但用内存）
            show_progress_bar=False
        )
        
        # moments: (B, T/4, 32, H/8, W/8)
        # 转回标准格式: (B, 32, T/4, H/8, W/8)
        moments = moments.permute(0, 2, 1, 3, 4)
        
        # 拆分均值和方差
        mean, logvar = moments.chunk(2, dim=1)
        # mean, logvar: (B, 16, T/4, H/8, W/8)
        
        # 应用 scaling factor
        mean = mean * self.scaling_factor
        
        return DiagonalGaussianDistribution(mean, logvar)
    
    def decode(self, z):
        """
        解码潜向量
        
        Args:
            z: (B, 16, T/4, H/8, W/8) 潜向量
        Returns:
            recon: (B, 3, T, H, W) 重建视频，值域 [0, 1]
        """
        B, C, T_latent, H_latent, W_latent = z.shape
        
        # 反 scaling
        z = z / self.scaling_factor
        
        # 转换为 taehv 格式: (B, T/4, 16, H/8, W/8)
        z = z.permute(0, 2, 1, 3, 4)
        
        # 应用解码器（使用 MemBlock）
        recon = apply_model_with_memblocks(
            self.decoder, z,
            parallel=True,
            show_progress_bar=False
        )
        
        # recon: (B, T, 3, H, W)
        # 转回标准格式: (B, 3, T, H, W)
        recon = recon.permute(0, 2, 1, 3, 4)
        
        # 限制值域
        recon = torch.clamp(recon, 0.0, 1.0)
        
        return recon
    
    def forward(self, x):
        """前向传播（编码 + 解码）"""
        posterior = self.encode(x)
        z = posterior.sample()
        recon = self.decode(z)
        return recon, posterior


if __name__ == '__main__':
    # 简单测试
    print("Testing VAETaehvLight...")
    model = VAETaehvLight()
    x = torch.randn(1, 3, 16, 480, 720)
    
    print(f"Input shape: {x.shape}")
    
    # 测试编码
    posterior = model.encode(x)
    print(f"Latent mean shape: {posterior.mean.shape}")
    
    # 测试解码
    z = posterior.mode()
    recon = model.decode(z)
    print(f"Reconstruction shape: {recon.shape}")
    
    # 测试前向
    recon, posterior = model(x)
    print(f"Forward pass OK: {recon.shape}")
    
    # 参数量统计
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params/1e6:.2f}M")



