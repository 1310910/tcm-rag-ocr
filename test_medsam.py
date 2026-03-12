import numpy as np
import torch
from skimage import io, transform
from torch.nn import functional as F
from segment_anything import sam_model_registry
from PIL import Image
import matplotlib.pyplot as plt

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 加载MedSAM模型
SAM_MODEL_TYPE = "vit_b"
MedSAM_CKPT_PATH = "work_dir/MedSAM/medsam_vit_b.pth"
print(f"加载MedSAM模型从: {MedSAM_CKPT_PATH}")

medsam_model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=MedSAM_CKPT_PATH).to(device)
medsam_model.eval()
print("MedSAM模型加载完成")

# 加载测试图像
img_path = "目诊标注数据/丘分割/107.png"
img = io.imread(img_path)
print(f"图像形状: {img.shape}")

# 获取embedding
@torch.no_grad()
def get_medsam_embeddings(img, model):
    if len(img.shape) == 2:
        img = np.repeat(img[:, :, None], 3, axis=-1)
    img_1024 = transform.resize(
        img, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip((img_1024.max() - img_1024.min()), a_min=1e-8, a_max=None)
    img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
    embedding = model.image_encoder(img_1024_tensor)
    return embedding

print("计算embedding...")
embedding = get_medsam_embeddings(img, medsam_model)
print(f"embedding形状: {embedding.shape}")

# MedSAM推理函数
@torch.no_grad()
def medsam_inference(model, img_embed, box_1024, height, width, threshold=0.5):
    if len(box_1024.shape) == 1:
        box_1024 = box_1024[None, :]
    if len(box_1024.shape) == 2:
        box_1024 = box_1024[None, :, :]

    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=device)

    sparse_embeddings, dense_embeddings = model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )

    low_res_logits, _ = model.mask_decoder(
        image_embeddings=img_embed.to(device),
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)
    low_res_pred = F.interpolate(
        low_res_pred,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    low_res_pred = low_res_pred.squeeze().cpu().numpy()
    print(f"low_res_pred范围: [{low_res_pred.min():.4f}, {low_res_pred.max():.4f}]")
    print(f"low_res_pred均值: {low_res_pred.mean():.4f}")
    
    # 尝试不同的阈值
    for thresh in [0.1, 0.3, 0.5, 0.7, 0.9]:
        medsam_seg = (low_res_pred > thresh).astype(np.uint8)
        print(f"阈值 {thresh}: 分割像素数 = {medsam_seg.sum()}")
    
    medsam_seg = (low_res_pred > threshold).astype(np.uint8)
    return medsam_seg, low_res_pred

# 测试不同的框
h, w, _ = img.shape
print(f"\n图像尺寸: {h}x{w}")

# YOLO检测的框
yolo_box = np.array([1618.8, 749.09, 1756.0, 898.48])
print(f"YOLO框: {yolo_box}")

# 转换到1024x1024
box_1024 = yolo_box / np.array([w, h, w, h]) * 1024
print(f"转换到1024x1024的框: {box_1024}")

# 测试1: 使用YOLO框
print("\n=== 测试1: 使用YOLO框 ===")
mask1, pred1 = medsam_inference(medsam_model, embedding, box_1024, h, w, threshold=0.5)
print(f"分割掩码像素数: {mask1.sum()}")

# 测试2: 使用ground truth的边界框（从JSON中）
# 从之前的调试输出中，ground truth的点范围: x=[1597.6, 1790.0], y=[690.3, 931.2]
gt_box = np.array([1597.6, 690.3, 1790.0, 931.2])
print(f"\n=== 测试2: 使用ground truth框 ===")
print(f"GT框: {gt_box}")
gt_box_1024 = gt_box / np.array([w, h, w, h]) * 1024
print(f"转换到1024x1024的GT框: {gt_box_1024}")
mask2, pred2 = medsam_inference(medsam_model, embedding, gt_box_1024, h, w, threshold=0.5)
print(f"分割掩码像素数: {mask2.sum()}")

# 测试3: 使用一个非常小的中心框（测试模型是否工作）
center_box = np.array([w/2-50, h/2-50, w/2+50, h/2+50])
print(f"\n=== 测试3: 使用中心小框 ===")
print(f"中心框: {center_box}")
center_box_1024 = center_box / np.array([w, h, w, h]) * 1024
print(f"转换到1024x1024的中心框: {center_box_1024}")
mask3, pred3 = medsam_inference(medsam_model, embedding, center_box_1024, h, w, threshold=0.5)
print(f"分割掩码像素数: {mask3.sum()}")

# 保存结果供查看
print("\n保存结果...")
output_dir = "test_output/debug"
import os
os.makedirs(output_dir, exist_ok=True)

# 保存原始图像
Image.fromarray(img).save(f"{output_dir}/original.png")

# 保存预测的热力图
for i, (pred, name) in enumerate([(pred1, "yolo"), (pred2, "gt"), (pred3, "center")]):
    # 归一化到0-255
    pred_normalized = ((pred - pred.min()) / (pred.max() - pred.min()) * 255).astype(np.uint8)
    Image.fromarray(pred_normalized).save(f"{output_dir}/heatmap_{name}.png")
    
    # 保存二值掩码
    mask = (pred > 0.5).astype(np.uint8) * 255
    Image.fromarray(mask).save(f"{output_dir}/mask_{name}.png")
    
print(f"结果保存到: {output_dir}")
