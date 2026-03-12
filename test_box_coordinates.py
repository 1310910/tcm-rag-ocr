import numpy as np
import torch
from PIL import Image
import cv2
import json
from segment_anything import sam_model_registry
from skimage import io, transform
from torch.nn import functional as F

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
print(f"图像尺寸: 高度={H}, 宽度={W}")

# 测试不同的框坐标格式
print("\n" + "="*60)
print("测试不同的框坐标格式")
print("="*60)

# 1. YOLO框（从之前的输出）
yolo_box = np.array([1618.8, 749.09, 1756.0, 898.48])
print(f"\n1. YOLO框: {yolo_box}")
print(f"   格式: [x1={yolo_box[0]:.1f}, y1={yolo_box[1]:.1f}, x2={yolo_box[2]:.1f}, y2={yolo_box[3]:.1f}]")
print(f"   框大小: 宽度={yolo_box[2]-yolo_box[0]:.1f}, 高度={yolo_box[3]-yolo_box[1]:.1f}")

# 2. Ground truth框（从JSON计算）
json_path = "目诊标注数据/丘分割/107.json"
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

gt_points = None
for shape in data.get('shapes', []):
    if shape.get('label') == '丘':
        gt_points = np.array(shape['points'], dtype=np.float32)
        break

if gt_points is not None:
    x_min, y_min = gt_points.min(axis=0)
    x_max, y_max = gt_points.max(axis=0)
    gt_box = np.array([x_min, y_min, x_max, y_max])
    print(f"\n2. Ground truth框: {gt_box}")
    print(f"   格式: [x1={gt_box[0]:.1f}, y1={gt_box[1]:.1f}, x2={gt_box[2]:.1f}, y2={gt_box[3]:.1f}]")
    print(f"   框大小: 宽度={gt_box[2]-gt_box[0]:.1f}, 高度={gt_box[3]-gt_box[1]:.1f}")
else:
    gt_box = np.array([1597.6, 690.3, 1790.0, 931.2])  # 使用之前的值
    print(f"\n2. Ground truth框（使用之前的值）: {gt_box}")

# 测试图像预处理
print("\n" + "="*60)
print("测试图像预处理")
print("="*60)

# 方法1: 使用skimage.transform.resize（与MedSAM_Inference.py相同）
img_1024_skimage = transform.resize(
    img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
).astype(np.uint8)
img_1024_skimage_norm = (img_1024_skimage - img_1024_skimage.min()) / np.clip(
    img_1024_skimage.max() - img_1024_skimage.min(), a_min=1e-8, a_max=None
)

print(f"skimage预处理:")
print(f"  原始图像范围: [{img_3c.min()}, {img_3c.max()}]")
print(f"  resize后范围: [{img_1024_skimage.min()}, {img_1024_skimage.max()}]")
print(f"  归一化后范围: [{img_1024_skimage_norm.min():.4f}, {img_1024_skimage_norm.max():.4f}]")

# 方法2: 使用PIL resize（可能不同）
img_pil = Image.fromarray(img_3c.astype("uint8"))
img_1024_pil = img_pil.resize((1024, 1024), Image.BICUBIC)
img_1024_pil_np = np.array(img_1024_pil).astype(np.uint8)
img_1024_pil_norm = (img_1024_pil_np - img_1024_pil_np.min()) / np.clip(
    img_1024_pil_np.max() - img_1024_pil_np.min(), a_min=1e-8, a_max=None
)

print(f"\nPIL预处理:")
print(f"  原始图像范围: [{img_3c.min()}, {img_3c.max()}]")
print(f"  resize后范围: [{img_1024_pil_np.min()}, {img_1024_pil_np.max()}]")
print(f"  归一化后范围: [{img_1024_pil_norm.min():.4f}, {img_1024_pil_norm.max():.4f}]")

# 测试框坐标转换
print("\n" + "="*60)
print("测试框坐标转换")
print("="*60)

# 测试YOLO框转换
print(f"\nYOLO框转换测试:")
print(f"  原始框: {yolo_box}")
print(f"  图像尺寸: W={W}, H={H}")

# 方法1: 使用与MedSAM_Inference.py相同的方法
box_np = np.array([[int(yolo_box[0]), int(yolo_box[1]), int(yolo_box[2]), int(yolo_box[3])]])
box_1024_method1 = box_np / np.array([W, H, W, H]) * 1024
print(f"  方法1 (MedSAM_Inference.py方法):")
print(f"    box_np形状: {box_np.shape}")
print(f"    转换后: {box_1024_method1[0]}")

# 方法2: 使用fusion.py中的方法
box_1024_method2 = yolo_box / np.array([W, H, W, H]) * 1024
print(f"\n  方法2 (fusion.py方法):")
print(f"    yolo_box形状: {yolo_box.shape}")
print(f"    转换后: {box_1024_method2}")

# 检查差异
print(f"\n  差异: {np.abs(box_1024_method1[0] - box_1024_method2)}")

# 测试MedSAM推理
print("\n" + "="*60)
print("测试MedSAM推理")
print("="*60)

# 使用skimage预处理方法（与MedSAM_Inference.py相同）
img_1024_tensor = (
    torch.tensor(img_1024_skimage_norm).float().permute(2, 0, 1).unsqueeze(0).to(device)
)

print("计算embedding...")
with torch.no_grad():
    image_embedding = medsam_model.image_encoder(img_1024_tensor)
print(f"embedding形状: {image_embedding.shape}")

# MedSAM推理函数
@torch.no_grad()
def medsam_inference_test(medsam_model, img_embed, box_1024, H, W, box_name="测试框"):
    print(f"\n{box_name}:")
    print(f"  输入box_1024形状: {box_1024.shape}")
    print(f"  输入box_1024值: {box_1024}")
    
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=img_embed.device)
    print(f"  box_torch形状: {box_torch.shape}")
    
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)
        print(f"  调整后box_torch形状: {box_torch.shape}")
    
    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    
    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    low_res_pred = torch.sigmoid(low_res_logits)
    low_res_pred = F.interpolate(
        low_res_pred,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )
    low_res_pred = low_res_pred.squeeze().cpu().numpy()
    
    print(f"  low_res_pred范围: [{low_res_pred.min():.4f}, {low_res_pred.max():.4f}]")
    print(f"  low_res_pred均值: {low_res_pred.mean():.4f}")
    
    # 尝试不同的阈值
    for thresh in [0.1, 0.3, 0.5, 0.7, 0.9]:
        medsam_seg = (low_res_pred > thresh).astype(np.uint8)
        print(f"  阈值 {thresh}: 分割像素数 = {medsam_seg.sum()}")
    
    medsam_seg = (low_res_pred > 0.5).astype(np.uint8)
    return medsam_seg

# 测试1: 使用MedSAM_Inference.py方法（2D数组）
print("\n测试1: 使用MedSAM_Inference.py方法（2D数组）")
mask1 = medsam_inference_test(medsam_model, image_embedding, box_1024_method1, H, W, "YOLO框（方法1）")

# 测试2: 使用fusion.py方法（1D数组，在函数内转换）
print("\n测试2: 使用fusion.py方法（1D数组）")
mask2 = medsam_inference_test(medsam_model, image_embedding, box_1024_method2, H, W, "YOLO框（方法2）")

# 测试3: 使用ground truth框
print("\n测试3: 使用ground truth框")
gt_box_1024 = gt_box / np.array([W, H, W, H]) * 1024
gt_box_1024_2d = np.array([[gt_box_1024[0], gt_box_1024[1], gt_box_1024[2], gt_box_1024[3]]])
mask3 = medsam_inference_test(medsam_model, image_embedding, gt_box_1024_2d, H, W, "GT框")

# 测试4: 使用一个非常小的框（测试模型是否工作）
print("\n测试4: 使用非常小的框")
small_box = np.array([[W/2-10, H/2-10, W/2+10, H/2+10]])
small_box_1024 = small_box / np.array([W, H, W, H]) * 1024
mask4 = medsam_inference_test(medsam_model, image_embedding, small_box_1024, H, W, "非常小的框")

# 保存结果
output_dir = "test_output/box_test"
import os
os.makedirs(output_dir, exist_ok=True)

# 保存原始图像
Image.fromarray(img_3c.astype("uint8")).save(f"{output_dir}/original.png")

# 在图像上绘制框
img_with_boxes = img_3c.copy()
for i, (box, name, color) in enumerate([(yolo_box, "yolo", (0, 255, 0)), 
                                        (gt_box, "gt", (255, 0, 0)),
                                        ([W/2-10, H/2-10, W/2+10, H/2+10], "small", (0, 0, 255))]):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), color, 3)
    cv2.putText(img_with_boxes, name, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

Image.fromarray(img_with_boxes.astype("uint8")).save(f"{output_dir}/boxes.png")

print(f"\n结果保存到: {output_dir}")
print("="*60)
print("测试完成")
