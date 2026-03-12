import numpy as np
import torch
from skimage import io, transform
from torch.nn import functional as F
from segment_anything import sam_model_registry
from PIL import Image
import matplotlib.pyplot as plt
import os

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
img_np = io.imread(img_path)
print(f"图像形状: {img_np.shape}")

if len(img_np.shape) == 2:
    img_3c = np.repeat(img_np[:, :, None], 3, axis=-1)
else:
    img_3c = img_np

H, W, _ = img_3c.shape
print(f"图像尺寸: {H}x{W}")

# 图像预处理（与MedSAM_Inference.py完全相同）
img_1024 = transform.resize(
    img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
).astype(np.uint8)
img_1024 = (img_1024 - img_1024.min()) / np.clip(
    img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
)  # normalize to [0, 1], (H, W, 3)

# convert the shape to (3, H, W)
img_1024_tensor = (
    torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)
)

# 计算embedding
print("计算embedding...")
with torch.no_grad():
    image_embedding = medsam_model.image_encoder(img_1024_tensor)  # (1, 256, 64, 64)
print(f"embedding形状: {image_embedding.shape}")

# MedSAM推理函数（直接从MedSAM_Inference.py复制）
@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, H, W):
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,  # (B, 256, 64, 64)
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),  # (1, 256, 64, 64)
        sparse_prompt_embeddings=sparse_embeddings,  # (B, 2, 256)
        dense_prompt_embeddings=dense_embeddings,  # (B, 256, 64, 64)
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)  # (1, 1, 256, 256)

    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )  # (1, 1, gt.shape)
    low_res_pred = low_res_pred.squeeze().cpu().numpy()  # (256, 256)
    
    print(f"low_res_pred范围: [{low_res_pred.min():.4f}, {low_res_pred.max():.4f}]")
    print(f"low_res_pred均值: {low_res_pred.mean():.4f}")
    
    # 尝试不同的阈值
    for thresh in [0.1, 0.3, 0.5, 0.7, 0.9]:
        medsam_seg = (low_res_pred > thresh).astype(np.uint8)
        print(f"阈值 {thresh}: 分割像素数 = {medsam_seg.sum()}")
    
    medsam_seg = (low_res_pred > 0.5).astype(np.uint8)
    return medsam_seg, low_res_pred

# 测试不同的框
print("\n" + "="*50)

# 测试1: 使用YOLO框
yolo_box = np.array([[1618.8, 749.09, 1756.0, 898.48]])  # 注意：需要是2D数组 [[x1, y1, x2, y2]]
print(f"测试1 - YOLO框: {yolo_box[0]}")
box_1024 = yolo_box / np.array([W, H, W, H]) * 1024
print(f"转换到1024x1024: {box_1024[0]}")
mask1, pred1 = medsam_inference(medsam_model, image_embedding, box_1024, H, W)
print(f"YOLO框分割像素数: {mask1.sum()}")

print("\n" + "="*50)

# 测试2: 使用ground truth框（从JSON中）
gt_box = np.array([[1597.6, 690.3, 1790.0, 931.2]])  # 2D数组
print(f"测试2 - GT框: {gt_box[0]}")
gt_box_1024 = gt_box / np.array([W, H, W, H]) * 1024
print(f"转换到1024x1024: {gt_box_1024[0]}")
mask2, pred2 = medsam_inference(medsam_model, image_embedding, gt_box_1024, H, W)
print(f"GT框分割像素数: {mask2.sum()}")

print("\n" + "="*50)

# 测试3: 使用一个非常小的中心框
center_box = np.array([[W/2-50, H/2-50, W/2+50, H/2+50]])  # 2D数组
print(f"测试3 - 中心小框: {center_box[0]}")
center_box_1024 = center_box / np.array([W, H, W, H]) * 1024
print(f"转换到1024x1024: {center_box_1024[0]}")
mask3, pred3 = medsam_inference(medsam_model, image_embedding, center_box_1024, H, W)
print(f"中心框分割像素数: {mask3.sum()}")

# 保存结果
output_dir = "test_output/medsam_direct"
os.makedirs(output_dir, exist_ok=True)

# 保存原始图像
Image.fromarray(img_3c.astype("uint8")).save(f"{output_dir}/original.png")

# 保存分割结果
for i, (mask, pred, name) in enumerate([(mask1, pred1, "yolo"), 
                                         (mask2, pred2, "gt"), 
                                         (mask3, pred3, "center")]):
    # 保存二值掩码
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img.save(f"{output_dir}/mask_{name}.png")
    
    # 保存热力图
    pred_normalized = ((pred - pred.min()) / (pred.max() - pred.min()) * 255).astype(np.uint8)
    pred_img = Image.fromarray(pred_normalized)
    pred_img.save(f"{output_dir}/heatmap_{name}.png")
    
    # 创建可视化图像（原始图像+掩码）
    vis_img = img_3c.copy()
    vis_img[mask > 0] = [255, 0, 0]  # 红色表示分割区域
    vis_img = Image.fromarray(vis_img.astype("uint8"))
    vis_img.save(f"{output_dir}/visualization_{name}.png")

print(f"\n结果保存到: {output_dir}")

# 检查ground truth区域大小
import json
json_path = "目诊标注数据/丘分割/107.json"
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

gt_pixels = 0
for shape in data.get('shapes', []):
    if shape.get('label') == '丘':
        import cv2
        points = np.array(shape['points'], dtype=np.int32)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 1)
        gt_pixels = mask.sum()
        print(f"\nGround truth '丘'区域像素数: {gt_pixels}")
        break
