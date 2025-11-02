"""
Utility functions
"""
import torch
from collections import OrderedDict


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    更新 EMA 模型
    
    Args:
        ema_model: EMA 模型
        model: 训练模型
        decay: EMA 衰减率
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    
    for name, param in model_params.items():
        # 去除 DDP 的 "module." 前缀
        name = name.replace("module.", "")
        if name in ema_params:
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
    
    # 同时更新 buffers（如 BatchNorm 的 running_mean）
    ema_buffers = OrderedDict(ema_model.named_buffers())
    model_buffers = OrderedDict(model.named_buffers())
    
    for name, buffer in model_buffers.items():
        name = name.replace("module.", "")
        if name in ema_buffers:
            if buffer.dtype in (torch.float16, torch.float32, torch.float64):
                ema_buffers[name].mul_(decay).add_(buffer.data, alpha=1 - decay)
            else:
                ema_buffers[name].copy_(buffer)


if __name__ == '__main__':
    print("Testing EMA update...")
    
    import torch.nn as nn
    
    # 创建简单模型
    model = nn.Linear(10, 10)
    ema_model = nn.Linear(10, 10)
    ema_model.load_state_dict(model.state_dict())
    
    # 更新模型权重
    with torch.no_grad():
        model.weight.fill_(1.0)
    
    # 更新 EMA
    update_ema(ema_model, model, decay=0.9)
    
    print(f"Model weight mean: {model.weight.mean().item():.4f}")
    print(f"EMA weight mean: {ema_model.weight.mean().item():.4f}")
    print("Test passed!")



