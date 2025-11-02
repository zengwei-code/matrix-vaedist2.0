"""
Discriminator from REPA-E
简化版本，用于 GAN 损失
"""
import torch
import torch.nn as nn


class NLayerDiscriminator(nn.Module):
    """
    PatchGAN 判别器
    来自 REPA-E，简化版本
    """
    
    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super().__init__()
        
        layers = []
        
        # 第一层
        layers.append(nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, True))
        
        # 中间层
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers.append(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 
                                    kernel_size=4, stride=2, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(ndf * nf_mult))
            layers.append(nn.LeakyReLU(0.2, True))
        
        # 倒数第二层
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers.append(nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                                kernel_size=4, stride=1, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(ndf * nf_mult))
        layers.append(nn.LeakyReLU(0.2, True))
        
        # 最后一层
        layers.append(nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 图像
        Returns:
            (B, 1, H', W') PatchGAN 输出
        """
        return self.model(x)


if __name__ == '__main__':
    # 测试
    disc = NLayerDiscriminator()
    x = torch.randn(2, 3, 480, 720)
    out = disc(x)
    print(f"Discriminator output shape: {out.shape}")
    
    params = sum(p.numel() for p in disc.parameters())
    print(f"Discriminator parameters: {params/1e6:.2f}M")



