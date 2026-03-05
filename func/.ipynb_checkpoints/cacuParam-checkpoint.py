# model_params_calculator.py
import torch
from torch import nn
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import os

from configs.config_setting import setting_config
from models.egeunet import EGEUNet
from utils import myNormalize, myToTensor, myResize

# def count_parameters(model, unit='M', verbose=False):
#     """
#     计算模型参数量
#     Args:
#         model: PyTorch模型
#         unit: 显示单位 (M: 百万, B: 十亿, 默认M)
#         verbose: 是否显示层级统计
#     Returns:
#         total_params (float): 总参数量
#         trainable_params (float): 可训练参数量
#     """
#     # 初始化统计变量
#     total_params = 0
#     trainable_params = 0
    
#     # 遍历所有参数
#     for name, param in model.named_parameters():
#         params = param.numel()
#         total_params += params
#         if param.requires_grad:
#             trainable_params += params
        
#         if verbose:  # 详细模式打印层信息
#             print(f"Layer: {name}")
#             print(f"Shape: {tuple(param.shape)}")
#             print(f"Parameters: {params/1e6:.4f}M {'(Trainable)' if param.requires_grad else '(Frozen)'}\n")

#     # 单位换算
#     divisor = 1e6 if unit == 'M' else 1e9
    
#     return total_params/divisor, trainable_params/divisor

# if __name__ == "__main__":
#     # ------------------ 使用示例 ------------------
#     # 加载配置
#     config = setting_config
    
#     # 初始化模型
#     model = EGEUNet(
#         num_classes=config.model_config['num_classes'],
#         input_channels=config.model_config['input_channels'],
#         c_list=config.model_config['c_list'],
#         bridge=config.model_config['bridge'],
#         gt_ds=config.model_config['gt_ds']
#     ).cuda().eval()
    
    
#     # 3. 计算参数量
#     total, trainable = count_parameters(model, unit='M', verbose=True)
    
#     # 4. 打印结果
#     print("\n" + "="*50)
#     print(f"Total parameters: {total:.2f}M")
#     print(f"Trainable parameters: {trainable:.2f}M")
#     print(f"Frozen parameters: {total - trainable:.2f}M")
#     print("="*50)

# model_fps_calculator.py
import time
import torch
from tqdm import tqdm

def calculate_fps(model, 
                 input_size=(1, 3, 3072, 3072),
                 device='cuda',
                 num_warmup=10,
                 num_steps=100,
                 verbose=True):
    """
    计算模型推理速度（FPS）
    
    参数：
        model (nn.Module): 待测试的PyTorch模型
        input_size (tuple): 输入张量尺寸 (batch, channels, H, W)
        device (str): 计算设备 ('cuda' 或 'cpu')
        num_warmup (int): 预热迭代次数（排除初始化开销）
        num_steps (int): 正式测量迭代次数
        verbose (bool): 是否显示进度条
    
    返回：
        fps (float): 每秒帧数（Frames Per Second）
        avg_time (float): 单次推理平均时间（毫秒）
    """
    # 设备检查
    if device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU instead")
        device = 'cpu'
    
    # 转移模型到目标设备
    model = model.to(device)
    model.eval()
    
    # 生成随机输入（保持与真实输入相同的数据类型）
    inputs = torch.randn(input_size, dtype=torch.float32).to(device)
    
    # 预热阶段（排除初始化开销）
    print(f"\nWarming up ({num_warmup} runs)...") if verbose else None
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(inputs)
            if device == 'cuda':
                torch.cuda.synchronize()  # 确保CUDA操作完成
    
    # 正式测量
    print(f"Measuring FPS ({num_steps} runs)...") if verbose else None
    time_buffer = []
    
    try:
        with torch.no_grad():
            progress = tqdm(range(num_steps), disable=not verbose)
            for _ in progress:
                start_time = time.perf_counter()
                
                _ = model(inputs)
                
                if device == 'cuda':
                    torch.cuda.synchronize()  # 同步CUDA操作
                
                elapsed = time.perf_counter() - start_time
                time_buffer.append(elapsed)
                
                # 实时更新进度条
                progress.set_postfix({
                    'curr_fps': 1/elapsed,
                    'avg_fps': len(time_buffer)/sum(time_buffer)
                })
    except RuntimeError as e:  # 处理显存不足的情况
        if 'CUDA out of memory' in str(e):
            raise RuntimeError(
                f"Out of memory with batch_size={input_size[0]} and input_size={input_size[2:]}."
                "Try reducing batch size or input dimensions."
            )
        else:
            raise e
    
    # 计算结果
    total_time = sum(time_buffer)
    avg_time = total_time / num_steps * 1000  # 转换为毫秒
    fps = num_steps / total_time
    
    print("\n" + "="*50)
    print(f"Input shape: {tuple(input_size)}")
    print(f"Device: {device.upper()}")
    print(f"Warmup runs: {num_warmup}")
    print(f"Test runs: {num_steps}")
    print("-"*50)
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"FPS: {fps:.2f} frames/sec")
    print("="*50)
    
    return fps, avg_time

if __name__ == "__main__":
    # ------------------ 使用示例 ------------------
    # 加载配置
    config = setting_config
    
    # 初始化模型
    model = EGEUNet(
        num_classes=config.model_config['num_classes'],
        input_channels=config.model_config['input_channels'],
        c_list=config.model_config['c_list'],
        bridge=config.model_config['bridge'],
        gt_ds=config.model_config['gt_ds']
    ).cuda().eval()
    
    # 3. 计算FPS（自动检测CUDA）
    calculate_fps(
        model,
        input_size=(1, 3, 3072, 3072),  # 测试小尺寸避免OOM
        num_steps=50,
        verbose=True
    )