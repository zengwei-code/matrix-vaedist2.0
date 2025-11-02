"""
Dataset for VAE Distillation
加载缓存的教师 VAE 潜向量
"""
import os
import torch
from torch.utils.data import Dataset


class DistillDataset(Dataset):
    """蒸馏数据集"""
    
    def __init__(self, cache_root, split='train'):
        """
        Args:
            cache_root: 缓存目录（如 Dataset/distill_cache）
            split: 'train' 或 'val'
        """
        self.cache_root = cache_root
        self.split = split
        self.samples = []
        
        # 扫描所有 .pt 文件
        cache_dir = os.path.join(cache_root, split)
        if not os.path.exists(cache_dir):
            raise ValueError(f"Cache directory not found: {cache_dir}")
        
        for fname in sorted(os.listdir(cache_dir)):
            if fname.endswith('.pt'):
                self.samples.append(os.path.join(cache_dir, fname))
        
        if len(self.samples) == 0:
            raise ValueError(f"No .pt files found in {cache_dir}")
        
        print(f"[{split}] Found {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # 加载缓存文件
        data = torch.load(self.samples[idx], map_location='cpu')
        
        # video: (3, T, H, W), uint8
        # latent_teacher: (16, T/4, H/8, W/8), float16
        video = data['video'].float() / 255.0  # 归一化到 [0, 1]
        latent_teacher = data['latent_teacher'].float()
        
        # 数据增强（仅训练集）
        if self.split == 'train' and torch.rand(1).item() > 0.5:
            # 水平翻转
            video = torch.flip(video, dims=[-1])
            latent_teacher = torch.flip(latent_teacher, dims=[-1])
        
        return {
            'video': video,
            'latent_teacher': latent_teacher
        }


if __name__ == '__main__':
    # 测试
    print("Testing DistillDataset...")
    
    # 需要先运行 cache_teacher_latents.py 生成缓存
    try:
        dataset = DistillDataset('Dataset/distill_cache', split='train')
        print(f"Dataset length: {len(dataset)}")
        
        sample = dataset[0]
        print(f"Video shape: {sample['video'].shape}")
        print(f"Latent teacher shape: {sample['latent_teacher'].shape}")
        print(f"Video range: [{sample['video'].min():.3f}, {sample['video'].max():.3f}]")
    except Exception as e:
        print(f"Dataset test failed (expected if cache not generated): {e}")



