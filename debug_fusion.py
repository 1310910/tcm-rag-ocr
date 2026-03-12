import numpy as np
import json
import cv2
from PIL import Image
import os

# 检查107.png的分割结果
img_path = "目诊标注数据/丘分割/107.png"
json_path = "目诊标注数据/丘分割/107.json"
pred_mask_path = "test_output/Eye_丘分割/imgs/107_pred_mask.npy"
gt_mask_path = "test_output/Eye_丘分割/gts/107_gt_mask.npy"

# 加载预测掩码
pred_mask = np.load(pred_mask_path)
print(f"预测掩码形状: {pred_mask.shape}")
print(f"预测掩码非零像素数: {np.sum(pred_mask)}")

# 加载ground truth掩码
gt_mask = np.load(gt_mask_path)
print(f"GT掩码形状: {gt_mask.shape}")
print(f"GT掩码非零像素数: {np.sum(gt_mask)}")

# 计算IoU和Dice
intersection = np.logical_and(pred_mask, gt_mask).sum()
union = np.logical_or(pred_mask, gt_mask).sum()
iou = intersection / union if union > 0 else 0

dice = 2 * intersection / (pred_mask.sum() + gt_mask.sum()) if (pred_mask.sum() + gt_mask.sum()) > 0 else 0

print(f"IoU: {iou:.4f}")
print(f"Dice: {dice:.4f}")

# 检查图像大小
img = Image.open(img_path)
print(f"图像大小: {img.size}")

# 检查JSON中的标注
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"JSON中的形状数量: {len(data['shapes'])}")
for i, shape in enumerate(data['shapes']):
    print(f"  形状{i}: 标签='{shape['label']}', 点数={len(shape['points'])}")
    points = np.array(shape['points'])
    print(f"    点范围: x=[{points[:,0].min():.1f}, {points[:,0].max():.1f}], y=[{points[:,1].min():.1f}, {points[:,1].max():.1f}]")

# 检查YOLO检测框（从之前的输出中）
# 之前输出显示: Keeping '丘' object: confidence=0.391, box=[1618.8 749.09 1756.0 898.48]
yolo_box = [1618.8, 749.09, 1756.0, 898.48]
print(f"\nYOLO检测框: {yolo_box}")
print(f"框大小: 宽度={yolo_box[2]-yolo_box[0]:.1f}, 高度={yolo_box[3]-yolo_box[1]:.1f}")

# 检查框坐标转换到1024x1024
img_width, img_height = img.size
box_1024 = np.array(yolo_box) / np.array([img_width, img_height, img_width, img_height]) * 1024
print(f"转换到1024x1024的框: {box_1024}")

# 检查预测掩码的边界框
if pred_mask.sum() > 0:
    rows = np.any(pred_mask, axis=1)
    cols = np.any(pred_mask, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    print(f"\n预测掩码的边界框: [{x_min}, {y_min}, {x_max}, {y_max}]")
    print(f"预测框大小: 宽度={x_max-x_min}, 高度={y_max-y_min}")
    
    # 与YOLO框比较
    print(f"YOLO框 vs 预测掩码框:")
    print(f"  YOLO: x=[{yolo_box[0]:.1f}, {yolo_box[2]:.1f}], y=[{yolo_box[1]:.1f}, {yolo_box[3]:.1f}]")
    print(f"  预测: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
