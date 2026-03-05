import torch
import numpy as np
import os
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
import torch.nn.functional as F
from models.egeunet import *

def preprocess_image(image_path, img_size=1024):
    """图像预处理"""
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0)

def visualize_features(feature, save_path, upsample_size=256):
    """特征可视化"""
    # 通道均值
    vis_feature = feature.mean(0)
    
    # 转换为Tensor并放大
    vis_tensor = torch.tensor(vis_feature).unsqueeze(0).unsqueeze(0).float()
    vis_tensor = F.interpolate(vis_tensor, size=upsample_size, 
                             mode='bilinear', align_corners=False)
    
    # 归一化
    vis_tensor = (vis_tensor - vis_tensor.min()) / (vis_tensor.max() - vis_tensor.min() + 1e-8)
    
    # 保存
    save_image(vis_tensor, save_path)

def main():
    # 设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化模型
    model = EGEUNet(
        num_classes=3,
        input_channels=3,
        use_dpag=True,
        use_edge_supervision=True
    ).to(device)

    # 加载权重
    checkpoint_path = "./results/改DOAG+ADP/checkpoints/best.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    
    # 创建保存目录
    save_dir = "./noADPfusion_features"
    os.makedirs(save_dir, exist_ok=True)

    # 加载图像
    real_image_path = "./test/2836.jpg"
    input_tensor = preprocess_image(real_image_path).to(device)

    # 特征存储字典
    features_dict = {
        'main': [],
        'edge': [],
        'fusion': []
    }

    # 注册钩子的辅助函数
    def get_hook(layer_type, layer_idx):
        def hook(module, input, output):
            # 保存主路径特征
            if layer_type == 'main':
                features_dict['main'][layer_idx] = output.detach().cpu().numpy()
            # 保存融合特征
            elif layer_type == 'fusion':
                features_dict['fusion'][layer_idx] = output.detach().cpu().numpy()
        return hook

    # 注册边缘特征钩子
    edge_features = []
    def edge_hook(module, input, output):
        edge_features.append(output.detach().cpu().numpy())

    # 遍历模型注册钩子
    hooks = []
    
    # 注册主路径编码器钩子
    for i in range(1, 7):
        encoder = getattr(model, f'encoder{i}')
        hook = encoder.register_forward_hook(get_hook('main', i-1))
        hooks.append(hook)
        features_dict['main'].append(None)  # 占位

    # 注册DPAG融合层钩子
    for idx, dpag in enumerate(model.dpag_layers):
        hook = dpag.register_forward_hook(get_hook('fusion', idx))
        hooks.append(hook)
        features_dict['fusion'].append(None)
        
    # 注册边缘编码器钩子
    for layer in model.edge_encoder.layers:
        hook = layer.register_forward_hook(edge_hook)
        hooks.append(hook)

    # 前向传播
    with torch.no_grad():
        outputs = model(input_tensor)
        # 保存边缘特征
        features_dict['edge'] = edge_features

    # 验证特征数量
    assert len(features_dict['main']) == 6, "主路径特征层数错误"
    assert len(features_dict['edge']) == 6, "边缘路径特征层数错误"
    assert len(features_dict['fusion']) == 6, "融合特征层数错误"

    # 保存特征
    for layer_idx in range(6):
        try:
            # 创建层级目录
            layer_dir = os.path.join(save_dir, f"layer_{layer_idx}")
            os.makedirs(layer_dir, exist_ok=True)
            
            # 保存主路径特征
            if layer_idx < 6:
                main_feat = features_dict['main'][layer_idx][0]  # 取第一个样本
                np.save(os.path.join(layer_dir, "main_feature.npy"), main_feat)
                visualize_features(main_feat, 
                                 os.path.join(layer_dir, "main_vis.png"),
                                 input_tensor.shape[-1])
            
            # 保存边缘特征
            if layer_idx < len(features_dict['edge']):
                edge_feat = features_dict['edge'][layer_idx][0]
                np.save(os.path.join(layer_dir, "edge_feature.npy"), edge_feat)
                visualize_features(edge_feat,
                                 os.path.join(layer_dir, "edge_vis.png"),
                                 input_tensor.shape[-1])
            
            # 保存融合特征
            if layer_idx < 5:
                fusion_feat = features_dict['fusion'][layer_idx][0]
                np.save(os.path.join(layer_dir, "fusion_feature.npy"), fusion_feat)
                visualize_features(fusion_feat,
                                 os.path.join(layer_dir, "fusion_vis.png"),
                                 input_tensor.shape[-1])
            
            print(f"成功保存第{layer_idx}层特征")
            
        except Exception as e:
            print(f"第{layer_idx}层保存失败: {str(e)}")

    # 移除钩子
    for hook in hooks:
        hook.remove()

    print("\n特征提取完成!")

if __name__ == "__main__":
    main()