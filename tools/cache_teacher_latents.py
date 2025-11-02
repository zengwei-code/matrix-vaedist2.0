"""
缓存教师 VAE 的潜向量
从原始视频数据生成训练用的缓存文件
"""
import os
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from diffusers import AutoencoderKLCogVideoX
from accelerate import Accelerator
from tqdm import tqdm
import cv2


class VideoDataset(Dataset):
    """原始视频数据集"""
    
    def __init__(self, data_root, frames=16, height=480, width=720):
        self.data_root = data_root
        self.frames = frames
        self.height = height
        self.width = width
        self.videos = []
        
        # 扫描所有视频文件
        if not os.path.exists(data_root):
            raise ValueError(f"Data root not found: {data_root}")
        
        for fname in sorted(os.listdir(data_root)):
            if fname.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                self.videos.append(os.path.join(data_root, fname))
        
        if len(self.videos) == 0:
            raise ValueError(f"No video files found in {data_root}")
        
        print(f"Found {len(self.videos)} videos in {data_root}")
        
        # 数据量检查
        if len(self.videos) < 500:
            print(f"⚠️  Warning: Only {len(self.videos)} videos found.")
            print(f"    Recommended: 2000+ videos for good results")
        elif len(self.videos) < 2000:
            print(f"ℹ️  Info: {len(self.videos)} videos found.")
            print(f"    Good for testing. Recommended: 2000+ for best results")
    
    def __len__(self):
        return len(self.videos)
    
    def __getitem__(self, idx):
        video_path = self.videos[idx]
        
        # 读取视频
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        for _ in range(self.frames):
            ret, frame = cap.read()
            if not ret:
                break
            # BGR -> RGB, HWC -> CHW, uint8 -> float [0, 1]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            frames.append(frame)
        
        cap.release()
        
        if len(frames) < self.frames:
            # 不足帧数，重复最后一帧
            if len(frames) == 0:
                # 视频读取失败，返回黑帧（float 类型，值为 0.0）
                frames = [torch.zeros(3, self.height, self.width, dtype=torch.float32) for _ in range(self.frames)]
            else:
                frames += [frames[-1]] * (self.frames - len(frames))
        
        # (T, C, H, W) -> (C, T, H, W)
        video = torch.stack(frames, dim=0).permute(1, 0, 2, 3)
        
        # Resize 到目标尺寸
        if video.shape[2] != self.height or video.shape[3] != self.width:
            video = torch.nn.functional.interpolate(
                video.unsqueeze(0),  # (1, C, T, H, W)
                size=(self.frames, self.height, self.width),
                mode='trilinear',
                align_corners=False
            ).squeeze(0)
        
        return video, os.path.basename(video_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Cache teacher VAE latents")
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to raw video files')
    parser.add_argument('--output_root', type=str, required=True,
                        help='Path to save cached latents')
    parser.add_argument('--teacher_model', type=str, default='THUDM/CogVideoX-2b',
                        help='Teacher VAE model name')
    parser.add_argument('--num_samples', type=int, default=2000,
                        help='Number of samples to cache (for train split)')
    parser.add_argument('--val_samples', type=int, default=200,
                        help='Number of validation samples')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers')
    parser.add_argument('--frames', type=int, default=16,
                        help='Number of frames per video')
    parser.add_argument('--height', type=int, default=480,
                        help='Video height')
    parser.add_argument('--width', type=int, default=854,
                        help='Video width (854 for 16:9 aspect ratio)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 初始化 Accelerator
    accelerator = Accelerator()
    
    if accelerator.is_main_process:
        print("="*50)
        print("Caching Teacher VAE Latents")
        print("="*50)
        print(f"Data root: {args.data_root}")
        print(f"Output root: {args.output_root}")
        print(f"Teacher model: {args.teacher_model}")
        print(f"Samples: {args.num_samples} train + {args.val_samples} val")
        print("="*50)
    
    # 加载教师 VAE
    if accelerator.is_main_process:
        print("\nLoading teacher VAE...")
    
    teacher_vae = AutoencoderKLCogVideoX.from_pretrained(
        args.teacher_model,
        subfolder="vae",
        local_files_only=True  # 强制使用本地文件，避免联网下载
    )
    teacher_vae.eval()
    # 注意：teacher_vae 只用于推理，不需要 accelerator.prepare()
    # 直接移动到设备即可
    teacher_vae = teacher_vae.to(accelerator.device)
    
    if accelerator.is_main_process:
        print("Teacher VAE loaded.")
    
    # 数据加载器
    dataset = VideoDataset(
        args.data_root,
        frames=args.frames,
        height=args.height,
        width=args.width
    )
    
    # 分割训练集和验证集
    total_samples = len(dataset)
    train_samples = min(args.num_samples, total_samples - args.val_samples)
    val_samples = min(args.val_samples, total_samples - train_samples)
    
    if accelerator.is_main_process:
        print(f"\nTotal videos: {total_samples}")
        print(f"Train samples: {train_samples}")
        print(f"Val samples: {val_samples}")
    
    # 创建输出目录
    if accelerator.is_main_process:
        os.makedirs(os.path.join(args.output_root, 'train'), exist_ok=True)
        os.makedirs(os.path.join(args.output_root, 'val'), exist_ok=True)
    
    accelerator.wait_for_everyone()
    
    # 缓存训练集
    if accelerator.is_main_process:
        print("\nCaching training samples...")
    
    train_indices = list(range(train_samples))
    dataset.videos = [dataset.videos[i] for i in train_indices]
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=False
    )
    
    dataloader = accelerator.prepare(dataloader)
    
    sample_idx = 0
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for videos, filenames in tqdm(dataloader, disable=not accelerator.is_main_process):
            # videos: (B, C, T, H, W), already in float [0, 1] from dataset
            
            # 编码
            posterior = teacher_vae.encode(videos)
            latents = posterior.latent_dist.mode()  # (B, 16, T/4, H/8, W/8)
            
            # 保存
            for i in range(videos.size(0)):
                save_path = os.path.join(
                    args.output_root, 'train',
                    f'sample_{sample_idx:06d}.pt'
                )
                if accelerator.is_main_process:
                    torch.save({
                        'video': (videos[i] * 255).cpu().to(torch.uint8),
                        'latent_teacher': latents[i].cpu().to(torch.float16),
                        'filename': filenames[i] if i < len(filenames) else ''
                    }, save_path)
                sample_idx += 1
    
    if accelerator.is_main_process:
        print(f"Cached {sample_idx} training samples.")
    
    # 缓存验证集
    if val_samples > 0:
        if accelerator.is_main_process:
            print("\nCaching validation samples...")
        
        val_indices = list(range(train_samples, train_samples + val_samples))
        
        # 重新加载数据集
        dataset = VideoDataset(
            args.data_root,
            frames=args.frames,
            height=args.height,
            width=args.width
        )
        dataset.videos = [dataset.videos[i] for i in val_indices]
        
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            shuffle=False
        )
        
        dataloader = accelerator.prepare(dataloader)
        
        sample_idx = 0
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for videos, filenames in tqdm(dataloader, disable=not accelerator.is_main_process):
                # videos: (B, C, T, H, W), already in float [0, 1] from dataset
                
                posterior = teacher_vae.encode(videos)
                latents = posterior.latent_dist.mode()
                
                for i in range(videos.size(0)):
                    save_path = os.path.join(
                        args.output_root, 'val',
                        f'sample_{sample_idx:06d}.pt'
                    )
                    if accelerator.is_main_process:
                        torch.save({
                            'video': (videos[i] * 255).cpu().to(torch.uint8),
                            'latent_teacher': latents[i].cpu().to(torch.float16),
                            'filename': filenames[i] if i < len(filenames) else ''
                        }, save_path)
                    sample_idx += 1
        
        if accelerator.is_main_process:
            print(f"Cached {sample_idx} validation samples.")
    
    if accelerator.is_main_process:
        print("\n" + "="*50)
        print("Caching complete!")
        print(f"Output saved to: {args.output_root}")
        print("="*50)


if __name__ == '__main__':
    main()


