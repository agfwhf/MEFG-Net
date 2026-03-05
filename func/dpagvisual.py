import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import numpy as np
from models.egeunet import EGEUNet
from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from PIL import Image
from torchvision import transforms

class DPAGVisualizer:
    def __init__(self, model):
        self.model = model
        self.edge_features = []
        self.attn_maps = []
        
        # ===== 动态修补DPAG前向传播 =====
        def patched_dpag_forward(dpag_self, f_main, f_edge):
            # 原始前向计算
            if f_edge.shape[2:] != f_main.shape[2:]:
                f_edge = F.interpolate(f_edge, f_main.shape[2:], 
                                     mode='bilinear', align_corners=True)
            
            f_edge = dpag_self.edge_conv(f_edge)
            
            # 通道注意力
            ch_attn = dpag_self.ch_attn(torch.cat([f_main, f_edge], dim=1))
            
            # 空间注意力
            avg_out = torch.mean(f_main, dim=1, keepdim=True)
            max_out, _ = torch.max(f_main, dim=1, keepdim=True)
            sp_attn = dpag_self.sp_attn(torch.cat([avg_out, max_out], dim=1))
            
            # 生成注意力图
            attn = ch_attn * sp_attn
            dpag_self.attn_map = attn.detach().clone()  # 动态存储
            
            return f_main * (1 - attn) + f_edge * attn

        # 应用补丁
        for dpag_layer in model.dpag_layers:
            dpag_layer.forward = patched_dpag_forward.__get__(dpag_layer, type(dpag_layer))
            dpag_layer.register_forward_hook(
                lambda m, inp, out: self.attn_maps.append(m.attn_map.cpu())
            )

        # ===== 注册边缘特征钩子 =====
        edge_encoder = model.edge_encoder
        for layer in edge_encoder.layers:
            layer.register_forward_hook(
                lambda m, inp, out: self.edge_features.append(out.detach().cpu())
            )

    def visualize(self, img_tensor, save_dir):
        self.edge_features.clear()
        self.attn_maps.clear()
        
        with torch.no_grad():
            _ = self.model(img_tensor.cuda())
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 可视化边缘特征
        self._plot_edge_features(os.path.join(save_dir, 'edge_features.png'))
        # 可视化注意力
        self._plot_attention(os.path.join(save_dir, 'dpag_attention.png'))
        # 可视化特征融合
        self._plot_fusion(img_tensor, os.path.join(save_dir, 'feature_fusion.png'))

    def _plot_edge_features(self, save_path):
        plt.figure(figsize=(15, 10), dpi=150)
        for i, feat in enumerate(self.edge_features):
            plt.subplot(2, 3, i+1)
            plt.imshow(feat[0].mean(0).numpy(), cmap='gray')  # 通道平均
            plt.title(f'Edge Level {i+1}')
            plt.axis('off')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

    def _plot_attention(self, save_path):
        plt.figure(figsize=(20, 4), dpi=150)
        for i, attn in enumerate(self.attn_maps[:5]):
            plt.subplot(1, 5, i+1)
            plt.imshow(attn[0,0], cmap='jet', vmin=0, vmax=1)
            plt.title(f'Layer {i+1} Attention')
            plt.colorbar()
            plt.axis('off')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

    def _plot_fusion(self, img_tensor, save_path):
        with torch.no_grad():
            main_feat = self.model.encoder1(img_tensor.cuda())
            edge_feat = self.edge_features[0].cuda()
        
        plt.figure(figsize=(12, 6), dpi=300)
        plt.subplot(121)
        plt.imshow(main_feat[0,0].cpu().numpy(), cmap='cool', alpha=0.7)
        plt.title('Main Path')
        plt.axis('off')
        
        plt.subplot(122)
        plt.imshow(edge_feat[0,0].cpu().numpy(), cmap='hot', alpha=0.7)
        plt.title('Edge Path')
        plt.axis('off')
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

if __name__ == '__main__':
    # ===== 安全加载模型 =====
    model = EGEUNet(**setting_config.model_config).cuda()
    ckpt = torch.load(
        './results/0.5enhanceDPAG+ADP/checkpoints/best-epoch283-loss0.1528.pth',
        map_location='cpu',
        weights_only=False  # 关闭安全模式
    )
    model.load_state_dict(ckpt)
    
    # ===== 图像预处理 =====
    transform = transforms.Compose([
        transforms.Resize((3072, 3072)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # ===== 加载图像 =====
    sample_img = Image.open('./test/2912.jpg').convert('RGB')
    img_tensor = transform(sample_img).unsqueeze(0).cuda()
    
    # ===== 执行可视化 =====
    visualizer = DPAGVisualizer(model)
    visualizer.visualize(img_tensor, 'results/dpag_visualization/')