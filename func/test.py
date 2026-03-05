import re
import numpy as np

log_file = "./results/改DOAG+ADP/log/train.info.log"
with open(log_file, 'r') as f:
    logs = f.read()

# 提取每个epoch的信息
epoch_pattern = r"val epoch: (\d+).*?混淆矩阵:\n\[\[(.*?)\]\n \[(.*?)\]\n \[(.*?)\]\]"
matches = re.findall(epoch_pattern, logs, re.DOTALL)

best_epoch = None
best_mean_iou = 0.0

for match in matches:
    epoch = int(match[0])
    # 提取混淆矩阵
    row0 = list(map(int, match[1].split()))
    row1 = list(map(int, match[2].split()))
    row2 = list(map(int, match[3].split()))
    confusion = np.array([row0, row1, row2])
    
    # 计算各类别IoU
    ious = []
    for cls in range(3):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        iou = tp / (tp + fp + fn)
        ious.append(iou)
    
    mean_iou = np.mean(ious)
    if mean_iou > best_mean_iou:
        best_mean_iou = mean_iou
        best_epoch = (epoch, confusion, ious)

print(f"Best Epoch: {best_epoch[0]}, Mean IoU: {best_mean_iou:.4f}")
print("Confusion Matrix:\n", best_epoch[1])
print("Class IoUs:", best_epoch[2])