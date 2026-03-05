import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast as autocast
from sklearn.metrics import confusion_matrix
from utils import save_imgs
import torch
from torch.utils.data import DataLoader
import timm
from datasets.dataset import NPY_datasets
from tensorboardX import SummaryWriter
from models.egeunet import EGEUNet

from engine import *
import os
import sys

from utils import *
from configs.config_setting import setting_config
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from models.egeunet import EGEUNet
from datasets.dataset import NPY_datasets
from utils import get_logger
import logging
from datetime import datetime
from torchvision import transforms


import warnings
warnings.filterwarnings("ignore")

def test_one_epoch(test_loader, model, criterion, logger, config, test_data_name=None):
    model.eval()
    all_preds = []
    all_targets = []
    loss_list = []
    
    with torch.no_grad():
        for i, (img, mask,_) in enumerate(tqdm(test_loader)):
            img = img.cuda().float()
            mask = mask.cuda().long()
            
            # 模型推理
            outputs = model(img)
            seg_output = outputs['segmentation']  # 关键修正点
            
            # 计算损失
            loss = criterion(seg_output, mask)
            
            # 获取预测结果
            pred = torch.softmax(seg_output, dim=1)
            class_pred = pred.argmax(dim=1)
            
            # 收集数据
            all_preds.append(class_pred.cpu().numpy())
            all_targets.append(mask.cpu().numpy())
            loss_list.append(loss.item())
    
    # 合并结果
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # 计算多分类指标
    confusion = confusion_matrix(targets.flatten(), preds.flatten(), labels=[0,1,2])
    
    metrics = {}
    for idx in range(3):
        TP = confusion[idx, idx]
        FP = confusion[:, idx].sum() - TP
        FN = confusion[idx, :].sum() - TP
        
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        dice = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0
        
        metrics[f'cls{idx}'] = {
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'dice': round(dice, 4),
            'iou': round(iou, 4)
        }
    
    # 日志输出
    log_info = f'test of best model, loss: {np.mean(loss_list):.4f}\n' \
               f'-> 平均IoU: {np.mean([v["iou"] for v in metrics.values()]):.4f}, ' \
               f'平均Dice: {np.mean([v["dice"] for v in metrics.values()]):.4f}\n' \
               f'-> 各类别指标:\n' + \
               '\n'.join([f'类别{idx}: Precision={v["precision"]}, Recall={v["recall"]}, Dice={v["dice"]}, IoU={v["iou"]}' 
                          for idx, v in metrics.items()]) + \
               f'\n混淆矩阵:\n{confusion}'
    
    print(log_info)
    logger.info(log_info)
    
    return np.mean(loss_list)



# ---------- 初始化日志 ----------
def init_logger(config):
    log_dir = os.path.join(config.work_dir, 'test_log')
    os.makedirs(log_dir, exist_ok=True)
    logger = get_logger('test', log_dir)
    return logger

# ---------- 主流程 ----------
if __name__ == '__main__':
    # 初始化配置
    config = setting_config()
    
    # 初始化日志
    logger = init_logger(config)
    logger.info("开始测试流程")
    
    try:
        # ========== 1. 准备模型 ==========
        logger.info("初始化模型...")
        model = EGEUNet(num_classes=config.model_config['num_classes'], 
                        input_channels=config.model_config['input_channels'], 
                        c_list=config.model_config['c_list'], 
                        bridge=config.model_config['bridge'],
                        gt_ds=config.model_config['gt_ds'],
                        adp_dilations=config.model_config['adp_dilations'],  # 新增
                        adp_reduction=config.model_config['adp_reduction']         # 新增
                        ).cuda()
        
        # ========== 2. 加载权重 ==========
        checkpoint_path = os.path.join(config.work_dir, './改DOAG+ADP/checkpoints/best.pth')
        logger.info(f"加载权重: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint, strict=False)
        model.eval()
        
        # ========== 3. 准备数据 ==========
        logger.info("准备测试数据集...")
        test_dataset = NPY_datasets(config.data_path, config, train=True)
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            shuffle=False
        )
        
        # ========== 4. 定义损失函数 ==========
        # 需与训练时使用的损失函数一致
        class_weights = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
        if torch.cuda.is_available():
            class_weights = class_weights.cuda()

        criterion = MultiClassDiceCE(
            weight_ce=1.0,
            weight_dice=1.0,
            num_classes=3,
            class_weights=class_weights
        )
        
        # ========== 5. 运行测试 ==========
        logger.info("开始测试推理...")
        test_loss = test_one_epoch(
            test_loader=test_loader,
            model=model,
            criterion=criterion,
            logger=logger,
            config=config,
            test_data_name=config.datasets
        )
        
        logger.info(f"测试完成! 平均损失: {test_loss:.4f}")
        
    except Exception as e:
        logger.error(f"测试过程出错: {str(e)}", exc_info=True)
        raise