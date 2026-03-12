from ultralytics import YOLO
from segment_anything import sam_model_registry
import torch
import numpy as np
from skimage import io, transform
from torch.nn import functional as F
import os
import cv2
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed

# Define devices
device_gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_cpu = torch.device("cpu")

# Load YOLO model on GPU
yolo_model = YOLO(model='eyedetect.pt').to(device_gpu)

# Load MedSAM model on CPU
SAM_MODEL_TYPE = "vit_b"
MedSAM_CKPT_PATH = "work_dir/MedSAM/medsam_vit_b.pth"
medsam_model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=MedSAM_CKPT_PATH).to(device_cpu)
medsam_model.eval()

# Input directory - 新的数据集路径
input_dir = "/media/liumai/homee/论文数据/0"

# Output base directory - 新的输出路径
output_base_dir = "/home/liumai/Downloads/MedSAM-main/test_output/结果"
os.makedirs(output_base_dir, exist_ok=True)

# YOLO类别名称
class_names = {
    0: "月晕",
    1: "巩膜", 
    2: "雾漫",
    3: "斑",
    4: "丘",
    5: "点"
}

# 为每个类别创建输出目录
class_dirs = {}
for class_id, class_name in class_names.items():
    class_dir = os.path.join(output_base_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    class_dirs[class_id] = class_dir

# 统计各类别检测数量
class_counts = {class_id: 0 for class_id in class_names.keys()}

print(f"YOLO模型类别: {class_names}")
print(f"输入目录: {input_dir}")
print(f"输出目录: {output_base_dir}")
print(f"为每个类别创建的目录:")
for class_id, class_dir in class_dirs.items():
    print(f"  类别 {class_id} ({class_names[class_id]}): {class_dir}")


# Function to get embeddings from MedSAM
@torch.no_grad()
def get_medsam_embeddings(img):
    if len(img.shape) == 2:
        img = np.repeat(img[:, :, None], 3, axis=-1)
    img_1024 = transform.resize(
        img, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True
    ).astype(np.uint8)
    img_1024 = (img_1024 - img_1024.min()) / np.clip((img_1024.max() - img_1024.min()), a_min=1e-8, a_max=None)
    img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device_cpu)
    embedding = medsam_model.image_encoder(img_1024_tensor)
    return embedding


# Function to compute MedSAM segmentation mask
@torch.no_grad()
def medsam_inference(medsam_model, img_embed, box_1024, height, width):
    """
    box_1024 should be 2D array with shape (1, 4) or (B, 4)
    """
    # 确保box_1024是2D数组
    if len(box_1024.shape) == 1:
        box_1024 = box_1024[None, :]  # (1, 4)
    
    # 转换为torch tensor
    box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=device_cpu)
    
    # 根据MedSAM_Inference.py，如果box_torch是2D，需要添加一个维度
    if len(box_torch.shape) == 2:
        box_torch = box_torch[:, None, :]  # (B, 1, 4)

    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )

    low_res_logits, _ = medsam_model.mask_decoder(
        image_embeddings=img_embed.to(device_cpu),
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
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
    
    # 使用自适应阈值
    threshold = 0.1  # 基础阈值
    
    # 如果预测值范围很小，调整阈值
    pred_range = low_res_pred.max() - low_res_pred.min()
    if pred_range < 0.3:
        threshold = 0.05  # 更低的阈值
    
    medsam_seg = (low_res_pred > threshold).astype(np.uint8)
    
    return medsam_seg


def process_single_detection(args):
    """
    处理单个检测框的辅助函数，用于并行处理
    """
    img, img_name, class_id, class_name, detection_idx, box, conf, h, w, embeddings = args
    
    try:
        # 转换框到1024x1024
        box_1024 = box / np.array([w, h, w, h]) * 1024
        box_1024 = np.expand_dims(box_1024, axis=0)
        
        # MedSAM分割
        sam_mask = medsam_inference(medsam_model, embeddings, box_1024, h, w)
        mask_pixels = sam_mask.sum()
        
        # 保存分割结果
        save_segmentation_result(img, sam_mask, img_name, class_id, class_name, detection_idx, conf, box)
        
        return True, f"检测 {detection_idx} 完成: {mask_pixels} 像素"
    except Exception as e:
        return False, f"检测 {detection_idx} 失败: {e}"


def process_image(img_path):
    """
    处理单张图像，为每个检测到的类别生成分割结果
    保存原图到对应类别的目录
    """
    img_name = os.path.basename(img_path)
    print(f"\n处理图像: {img_name}")
    
    # 读取图像
    try:
        img = io.imread(img_path)
    except Exception as e:
        print(f"  错误: 无法读取图像 {img_path}: {e}")
        return
    
    h, w = img.shape[:2]
    print(f"  图像尺寸: {w}x{h}")
    
    # 1. YOLO预测
    print("  运行YOLO预测...")
    results = yolo_model.predict(source=img_path, save=False, show=False, verbose=False)
    
    # 获取检测结果，按类别分组
    detections_by_class = {class_id: [] for class_id in class_names.keys()}
    
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        labels = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        print(f"  检测到 {len(boxes)} 个对象:")
        for i, (box, label, conf) in enumerate(zip(boxes, labels, confidences)):
            class_id = int(label)
            class_name = class_names.get(class_id, f"未知类别{class_id}")
            detections_by_class[class_id].append((box, conf, i+1))
            print(f"    对象 {i+1}: {class_name} (置信度: {conf:.3f}), 框: {box}")
    
    # 2. 为每个有检测结果的类别进行MedSAM分割（并行处理）
    all_detection_args = []
    
    # 获取MedSAM embedding（每张图像只需要一次）
    embeddings = None
    if any(detections for detections in detections_by_class.values()):
        embeddings = get_medsam_embeddings(img)
    
    for class_id, detections in detections_by_class.items():
        if not detections:
            continue
            
        class_name = class_names[class_id]
        print(f"  处理类别: {class_name} ({len(detections)} 个检测)")
        
        # 准备并行处理参数
        for i, (box, conf, detection_idx) in enumerate(detections):
            args = (img.copy(), img_name, class_id, class_name, detection_idx, box, conf, h, w, embeddings)
            all_detection_args.append(args)
    
    # 并行处理所有检测
    if all_detection_args:
        print(f"  开始并行处理 {len(all_detection_args)} 个检测...")
        
        # 使用线程池并行处理（避免CUDA多进程问题）
        num_workers = min(8, len(all_detection_args))  # 限制最大线程数
        print(f"  使用 {num_workers} 个线程并行处理")
        
        successful = 0
        failed = 0
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # 提交所有任务
            future_to_args = {executor.submit(process_single_detection, args): args for args in all_detection_args}
            
            # 收集结果
            for future in as_completed(future_to_args):
                args = future_to_args[future]
                class_id, class_name, detection_idx = args[2], args[3], args[4]
                
                try:
                    success, message = future.result()
                    if success:
                        successful += 1
                        print(f"    ✓ {class_name} 检测 {detection_idx}: {message}")
                    else:
                        failed += 1
                        print(f"    ✗ {class_name} 检测 {detection_idx}: {message}")
                except Exception as e:
                    failed += 1
                    print(f"    ✗ 处理异常: {e}")
        
        print(f"  处理完成: {successful} 成功, {failed} 失败")
    else:
        print("  未检测到任何对象，跳过处理")
    
    print(f"  完成图像处理: {img_name}")


def save_segmentation_result(original_img, mask, img_name, class_id, class_name, detection_idx, confidence, box):
    """
    保存分割结果到对应类别的目录
    只保存mask_only图像和目标检测结果
    """
    try:
        # 获取类别目录
        class_dir = class_dirs[class_id]
        
        # 基础文件名（不含扩展名）
        base_name = os.path.splitext(img_name)[0]
        
        # 更新类别计数
        class_counts[class_id] += 1
        
        # 1. 保存掩码区域图像（黑色背景，分割区域保持原始颜色）
        mask_only_filename = f"{base_name}_det{detection_idx}_{class_name}_mask_only.png"
        mask_only_path = os.path.join(class_dir, mask_only_filename)
        
        mask_only = np.zeros_like(original_img, dtype=np.uint8)
        mask_only[mask > 0] = original_img[mask > 0]
        
        if len(original_img.shape) == 2:
            mask_only_pil = Image.fromarray(mask_only).convert("RGB")
        else:
            mask_only_pil = Image.fromarray(mask_only.astype("uint8"), "RGB")
        mask_only_pil.save(mask_only_path)
        
        # 2. 保存目标检测结果（带框的可视化图像）
        detection_filename = f"{base_name}_det{detection_idx}_{class_name}_detection.png"
        detection_path = os.path.join(class_dir, detection_filename)
        
        # 创建可视化图像
        if len(original_img.shape) == 2:
            vis_img = np.stack([original_img] * 3, axis=-1)
        else:
            vis_img = original_img.copy()
        
        # 为不同类别使用不同颜色
        colors = {
            0: [255, 0, 0],    # 月晕 - 红色
            1: [0, 255, 0],    # 巩膜 - 绿色
            2: [0, 0, 255],    # 雾漫 - 蓝色
            3: [255, 255, 0],  # 斑 - 黄色
            4: [255, 0, 255],  # 丘 - 紫色
            5: [0, 255, 255]   # 点 - 青色
        }
        
        color = colors.get(class_id, [255, 255, 255])  # 默认白色
        
        # 绘制检测框
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 3)
        
        # 添加标签文本
        label_text = f"{class_name} ({confidence:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        
        # 获取文本大小
        (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        
        # 绘制文本背景
        cv2.rectangle(vis_img, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)
        
        # 绘制文本
        cv2.putText(vis_img, label_text, (x1 + 5, y1 - 5), font, font_scale, (0, 0, 0), thickness)
        
        # 保存可视化图像
        Image.fromarray(vis_img).save(detection_path)
        
        print(f"      保存结果到: {class_dir}/")
        print(f"        - 掩码区域: {mask_only_filename}")
        print(f"        - 目标检测: {detection_filename}")
        
    except Exception as e:
        print(f"      错误: 保存结果失败: {e}")
        raise


def main():
    print("开始处理数据集...")
    print("=" * 60)
    
    # 收集所有图像文件
    image_files = []
    for img_file in sorted(os.listdir(input_dir)):
        if img_file.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff')):
            img_path = os.path.join(input_dir, img_file)
            image_files.append(img_path)
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 批量处理图像以提高速度
    print(f"批量处理图像以提高速度...")
    
    successful_images = 0
    failed_images = 0
    
    # 批量处理图像，每批处理20张以提高速度
    batch_size = 20
    total_batches = (len(image_files) + batch_size - 1) // batch_size
    
    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(image_files))
        batch_images = image_files[start_idx:end_idx]
        
        print(f"\n批次 {batch_idx+1}/{total_batches}: 处理 {len(batch_images)} 张图像")
        
        # 处理批次中的每张图像
        for i, img_path in enumerate(batch_images):
            img_name = os.path.basename(img_path)
            global_idx = start_idx + i + 1
            
            try:
                process_image(img_path)
                successful_images += 1
                # 减少打印频率，每10张图像打印一次进度
                if (global_idx % 10 == 0) or (global_idx == len(image_files)):
                    print(f"[{global_idx}/{len(image_files)}] ✓ 已处理 {global_idx} 张图像")
            except Exception as e:
                failed_images += 1
                print(f"[{global_idx}/{len(image_files)}] ✗ 处理失败 {img_name}: {e}")
    
    print("\n" + "=" * 60)
    print("处理完成!")
    print(f"图像处理统计: {successful_images} 成功, {failed_images} 失败")
    
    # 打印各类别检测数量统计
    print("\n" + "=" * 60)
    print("各类别检测数量统计:")
    print("-" * 40)
    
    total_detections = 0
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        class_name = class_names[class_id]
        total_detections += count
        print(f"  {class_name}: {count} 个检测")
    
    print("-" * 40)
    print(f"  总计: {total_detections} 个检测")
    
    print("\n" + "=" * 60)
    print(f"所有结果已保存到: {output_base_dir}")
    print("每个类别的结果保存在对应的子目录中:")
    for class_id, class_dir in class_dirs.items():
        class_name = class_names[class_id]
        count = class_counts[class_id]
    main()
