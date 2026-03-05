import torch
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.colors import Normalize
from models.egeunet import EGEUNet
from configs.config_setting import setting_config
from datasets.dataset import NPY_datasets
from PIL import Image
from torchvision import transforms

class ADPVisualizer:
    def __init__(self, model, layer_names):
        self.model = model
        self.features = {}
        self.handles = []
        
        # 注册hook
        for name in layer_names:
            layer = dict([*self.model.named_modules()])[name]
            self.handles.append(
                layer.register_forward_hook(
                    self.save_outputs_hook(name)
                )
            )

    def save_outputs_hook(self, name):
        def hook(module, input, output):
            self.features[name] = output.detach()
        return hook

    def visualize(self, img_tensor, save_dir):
        with torch.no_grad():
            _ = self.model(img_tensor.cuda())
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 遍历所有ADP层
        for i in range(1, 6):
            pre_name = f'encoder{i}'
            post_name = f'adp_modules.{i-1}'
            
            pre_feat = self.features[pre_name].cpu()
            post_feat = self.features[post_name].cpu()
            
            # 可视化处理
            self._plot_comparison(
                pre_feat, post_feat, 
                layer_idx=i,
                save_path=os.path.join(save_dir, f'adp_layer{i}.png')
            )

    def _plot_comparison(self, pre_feat, post_feat, layer_idx, save_path):
        # 选择中间通道
        channel = pre_feat.shape[1] // 2
        pre_map = pre_feat[0, channel].numpy()
        post_map = post_feat[0, channel].numpy()
        
        # 统一归一化
        vmin = min(pre_map.min(), post_map.min())
        vmax = max(pre_map.max(), post_map.max())
        norm = Normalize(vmin, vmax)
        
        plt.figure(figsize=(12, 6), dpi=300)
        plt.suptitle(f"ADP Module Comparison @ Layer {layer_idx}", fontsize=14)
        
        plt.subplot(121)
        plt.imshow(pre_map, cmap='viridis', norm=norm)
        plt.title('Before ADP')
        plt.axis('off')
        
        plt.subplot(122)
        plt.imshow(post_map, cmap='viridis', norm=norm)
        plt.title('After ADP')
        plt.axis('off')
        
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
if __name__ == '__main__':
    # ===== 安全加载模型 =====
    model = EGEUNet(**setting_config.model_config).cuda()
    ckpt = torch.load(
        './results/改DOAG+ADP/checkpoints/best.pth',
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
    visualizer = ADPVisualizer(model)
    visualizer.visualize(img_tensor, 'results/dpag_visualization/')