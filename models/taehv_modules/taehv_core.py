"""
Core components from taehv
Extracted from: https://github.com/madebyollin/taehv

License: Apache 2.0 (from original taehv project)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

def conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)

class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3

class MemBlock(nn.Module):
    """
    Memory Block - 时间记忆机制
    每帧都能访问前一帧的特征
    """
    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(
            conv(n_in * 2, n_out), 
            nn.ReLU(inplace=True), 
            conv(n_out, n_out), 
            nn.ReLU(inplace=True), 
            conv(n_out, n_out)
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x, past):
        """
        Args:
            x: 当前帧特征 (B, C, H, W)
            past: 前一帧特征 (B, C, H, W)
        """
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))

class TPool(nn.Module):
    """
    Temporal Pooling - 时间维下采样
    将连续的 stride 帧压缩为 1 帧
    """
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f * stride, n_f, 1, bias=False)
    
    def forward(self, x):
        """
        Args:
            x: (NT, C, H, W) where NT = N * T
        Returns:
            (N*(T//stride), C, H, W)
        """
        _NT, C, H, W = x.shape
        return self.conv(x.reshape(-1, self.stride * C, H, W))

class TGrow(nn.Module):
    """
    Temporal Growth - 时间维上采样
    将 1 帧扩展为 stride 帧
    """
    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)
    
    def forward(self, x):
        """
        Args:
            x: (NT, C, H, W)
        Returns:
            (NT*stride, C, H, W)
        """
        _NT, C, H, W = x.shape
        x = self.conv(x)
        return x.reshape(-1, C, H, W)

def apply_model_with_memblocks(model, x, parallel=True, show_progress_bar=False):
    """
    Apply a sequential model with memblocks to the given input.
    
    Args:
        model: nn.Sequential of blocks to apply
        x: input data, of dimensions NTCHW
        parallel: if True, parallelize over timesteps (fast but uses O(T) memory)
                  if False, each timestep will be processed sequentially (slow but uses O(1) memory)
        show_progress_bar: if True, enables tqdm progressbar display
    
    Returns: NTCHW tensor of output data
    """
    assert x.ndim == 5, f"TAEHV operates on NTCHW tensors, but got {x.ndim}-dim tensor"
    N, T, C, H, W = x.shape
    
    if parallel:
        x = x.reshape(N*T, C, H, W)
        # parallel over input timesteps, iterate over blocks
        for b in tqdm(model, disable=not show_progress_bar):
            if isinstance(b, MemBlock):
                NT, C, H, W = x.shape
                T_curr = NT // N
                _x = x.reshape(N, T_curr, C, H, W)
                # Create memory by padding at the start with zeros
                mem = F.pad(_x, (0,0,0,0,0,0,1,0), value=0)[:,:T_curr].reshape(x.shape)
                x = b(x, mem)
            else:
                x = b(x)
        NT, C, H, W = x.shape
        T_out = NT // N
        x = x.view(N, T_out, C, H, W)
    else:
        # Sequential processing (not implemented for simplicity)
        # For training, we'll always use parallel=True
        raise NotImplementedError("Sequential processing not implemented. Use parallel=True")
    
    return x



