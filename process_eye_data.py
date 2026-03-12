#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Process eye diagnosis annotation data for MedSAM training - FIXED VERSION

FIX: Resize masks to 1024x1024 (not 256x256) to match prediction size during training
"""

import os
import json
import numpy as np
from PIL import Image, ImageDraw
from skimage import transform
import glob
from tqdm import tqdm
import argparse
import shutil
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')

def create_mask_from_polygons(image_size, polygons):
    """
    Create a binary mask from polygon annotations.
    
    Args:
        image_size: (width, height) of the original image
        polygons: list of polygons, each polygon is a list of [x, y] points
    
    Returns:
        Binary mask as numpy array
    """
    mask = Image.new('L', image_size, 0)
    draw = ImageDraw.Draw(mask)
    
    for polygon in polygons:
        # Flatten the polygon points
        flat_polygon = []
        for point in polygon:
            flat_polygon.extend(point)
        
        draw.polygon(flat_polygon, outline=1, fill=1)
    
    return np.array(mask, dtype=np.uint8)

def process_single_image(img_path, json_path, output_img_dir, output_gt_dir):
    """
    Process a single image and its annotation.
    
    Args:
        img_path: path to PNG image
        json_path: path to JSON annotation file
        output_img_dir: directory to save processed image npy files
        output_gt_dir: directory to save processed mask npy files
    
    Returns:
        (success, base_name, error_message)
    """
    try:
        # Load image
        img = Image.open(img_path).convert('RGB')
        img_array = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
        
        # Load annotation
        with open(json_path, 'r', encoding='utf-8') as f:
            annotation = json.load(f)
        
        # Get image size from annotation
        img_width = annotation['imageWidth']
        img_height = annotation['imageHeight']
        
        # Extract polygons from annotation
        polygons = []
        for shape in annotation['shapes']:
            if shape['shape_type'] == 'polygon':
                polygons.append(shape['points'])
        
        if not polygons:
            return False, os.path.splitext(os.path.basename(img_path))[0], "No polygons found"
        
        # Create mask
        mask = create_mask_from_polygons((img_width, img_height), polygons)
        
        # Resize image to 1024x1024
        img_resized = transform.resize(
            img_array, 
            (1024, 1024), 
            order=3,  # cubic interpolation for images
            preserve_range=True,
            anti_aliasing=True
        )
        
        # FIX: Resize mask to 1024x1024 (not 256x256) to match prediction size
        mask_resized = transform.resize(
            mask,
            (1024, 1024),  # CHANGED FROM 256 TO 1024
            order=0,  # nearest neighbor for masks
            preserve_range=True,
            anti_aliasing=False
        )
        
        # Convert mask to binary (0 or 1)
        mask_binary = (mask_resized > 0.5).astype(np.uint8)
        
        # Generate output filename (use base name without extension)
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        
        # Save image as npy
        img_output_path = os.path.join(output_img_dir, f"{base_name}.npy")
        np.save(img_output_path, img_resized)
        
        # Save mask as npy
        mask_output_path = os.path.join(output_gt_dir, f"{base_name}.npy")
        np.save(mask_output_path, mask_binary)
        
        return True, base_name, None
        
    except Exception as e:
        base_name = os.path.splitext(os.path.basename(img_path))[0] if img_path else "unknown"
        return False, base_name, str(e)

def process_image_wrapper(args, output_img_dir, output_gt_dir):
    """Wrapper function for multiprocessing"""
    img_path, json_path = args
    return process_single_image(img_path, json_path, output_img_dir, output_gt_dir)

def process_folder(input_folder, output_base_dir, modality='Eye', anatomy='Diagnosis', num_workers=None):
    """
    Process all images and annotations in a folder using multiprocessing.
    
    Args:
        input_folder: folder containing PNG and JSON files
        output_base_dir: base directory for output npy files
        modality: modality name (e.g., 'Eye')
        anatomy: anatomy name (e.g., 'Diagnosis')
        num_workers: number of worker processes (default: cpu_count)
    
    Returns:
        npy_path: path to the created npy directory
    """
    # Create output directories
    prefix = f"{modality}_{anatomy}_"
    npy_path = os.path.join(output_base_dir, prefix[:-1])  # Remove trailing underscore
    img_output_dir = os.path.join(npy_path, "imgs")
    gt_output_dir = os.path.join(npy_path, "gts")
    
    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(gt_output_dir, exist_ok=True)
    
    # Find all image files
    img_extensions = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG', '.bmp', '.BMP', '.tiff', '.TIFF']
    img_files = []
    for ext in img_extensions:
        img_files.extend(glob.glob(os.path.join(input_folder, f"*{ext}")))
    
    print(f"Found {len(img_files)} image files in {input_folder}")
    
    if len(img_files) == 0:
        print("No image files found. Please check the input directory and file extensions.")
        return npy_path
    
    # Prepare image-annotation pairs for processing
    processing_pairs = []
    skipped_no_annotation = 0
    
    for img_path in img_files:
        # Get corresponding JSON file
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        
        # Try to find the JSON file
        json_path = None
        json_candidates = [
            os.path.join(input_folder, base_name + '.json'),
            os.path.join(input_folder, base_name + '.JSON'),
            # Try to find JSON with different naming patterns
            os.path.join(input_folder, base_name.replace('_mask', '') + '.json'),
            os.path.join(input_folder, base_name.replace('_labeled', '') + '.json'),
        ]
        
        for candidate in json_candidates:
            if os.path.exists(candidate):
                json_path = candidate
                break
        
        if json_path is None:
            # Skip images without annotations
            skipped_no_annotation += 1
            continue
        
        processing_pairs.append((img_path, json_path))
    
    print(f"Images with annotations: {len(processing_pairs)}")
    print(f"Images without annotations (skipped): {skipped_no_annotation}")
    
    if len(processing_pairs) == 0:
        print("No images with annotations found. Please check if JSON files exist.")
        return npy_path
    
    # Set up multiprocessing
    if num_workers is None:
        num_workers = min(cpu_count(), len(processing_pairs))
    
    print(f"Using {num_workers} workers for processing...")
    
    # Create partial function with output directories
    process_func = partial(process_image_wrapper, 
                          output_img_dir=img_output_dir, 
                          output_gt_dir=gt_output_dir)
    
    # Process images in parallel
    success_count = 0
    failed_count = 0
    
    with Pool(processes=num_workers) as pool:
        # Use tqdm for progress bar
        results = list(tqdm(
            pool.imap(process_func, processing_pairs),
            total=len(processing_pairs),
            desc=f"Processing {os.path.basename(input_folder)}"
        ))
    
    # Collect results
    failed_files = []
    for success, base_name, error_msg in results:
        if success:
            success_count += 1
        else:
            failed_count += 1
            failed_files.append((base_name, error_msg))
    
    # Print summary
    print(f"\nProcessing summary for {os.path.basename(input_folder)}:")
    print(f"  Successfully processed: {success_count}")
    print(f"  Failed: {failed_count}")
    print(f"  Skipped (no annotation): {skipped_no_annotation}")
    
    if failed_files:
        print(f"\nFailed files (first 10):")
        for i, (base_name, error_msg) in enumerate(failed_files[:10]):
            print(f"  {i+1}. {base_name}: {error_msg}")
        if len(failed_files) > 10:
            print(f"  ... and {len(failed_files) - 10} more")
    
    print(f"Output saved to: {npy_path}")
    
    # Print shape information
    if success_count > 0:
        try:
            sample_img = np.load(os.path.join(img_output_dir, os.listdir(img_output_dir)[0]))
            sample_gt = np.load(os.path.join(gt_output_dir, os.listdir(gt_output_dir)[0]))
            print(f"Sample image shape: {sample_img.shape}")
            print(f"Sample mask shape: {sample_gt.shape}")
            print("✓ Both images and masks are 1024x1024")
        except:
            pass
    
    return npy_path

def main():
    parser = argparse.ArgumentParser(description='Process eye diagnosis data for MedSAM training - FIXED VERSION')
    parser.add_argument('--input_dir', type=str, default='/home/zhangxiaoqing/LM/data/巩膜标注',
                       help='Directory containing annotation data folders')
    parser.add_argument('--output_dir', type=str, default='/home/zhangxiaoqing/LM/MedSAM-main/data/npy',
                       help='Output directory for npy files')
    parser.add_argument('--modality', type=str, default='Eye',
                       help='Modality name (e.g., Eye, CT, MR)')
    parser.add_argument('--anatomy', type=str, default='Sclera',
                       help='Anatomy name (e.g., Diagnosis, Sclera)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of worker processes (default: CPU count)')
    parser.add_argument('--single_folder', action='store_true',
                       help='Treat input_dir as a single folder instead of looking for subfolders')
    parser.add_argument('--force', action='store_true',
                       help='Force reprocessing even if output exists')
    
    args = parser.parse_args()
    
    # 打印参数信息
    print("=" * 70)
    print("MedSAM Data Preprocessing Script - FIXED VERSION")
    print("IMPORTANT: Masks are resized to 1024x1024 to match prediction size")
    print("=" * 70)
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Modality: {args.modality}")
    print(f"Anatomy: {args.anatomy}")
    print(f"Workers: {args.workers if args.workers else 'auto (CPU count)'}")
    print("=" * 70)
    
    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"错误：输入目录不存在: {args.input_dir}")
        print(f"请检查路径是否正确，或者使用 --input_dir 参数指定正确的路径")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if output already exists
    output_dataset_dir = os.path.join(args.output_dir, f"{args.modality}_{args.anatomy}")
    if os.path.exists(output_dataset_dir) and not args.force:
        print(f"\n输出目录已存在: {output_dataset_dir}")
        print("使用 --force 参数强制重新处理")
        
        # Check existing data
        img_dir = os.path.join(output_dataset_dir, "imgs")
        gt_dir = os.path.join(output_dataset_dir, "gts")
        
        if os.path.exists(img_dir) and os.path.exists(gt_dir):
            img_files = [f for f in os.listdir(img_dir) if f.endswith('.npy')]
            gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.npy')]
            
            print(f"已有图像文件: {len(img_files)}")
            print(f"已有掩码文件: {len(gt_files)}")
            
            if img_files:
                try:
                    sample_img = np.load(os.path.join(img_dir, img_files[0]))
                    sample_gt = np.load(os.path.join(gt_dir, gt_files[0]))
                    print(f"\n现有样本图像形状: {sample_img.shape}")
                    print(f"现有样本掩码形状: {sample_gt.shape}")
                    
                    if sample_img.shape == (1024, 1024, 3) and sample_gt.shape == (1024, 1024):
                        print("✓ 现有数据格式正确（1024x1024）")
                    else:
                        print("⚠ 现有数据格式不正确，建议使用 --force 重新处理")
                except:
                    pass
            
            return
    
    if args.single_folder:
        # Process as a single folder
        print(f"\nProcessing single folder: {args.input_dir}")
        
        output_path = process_folder(
            args.input_dir, 
            args.output_dir,
            modality=args.modality,
            anatomy=args.anatomy,
            num_workers=args.workers
        )
        all_output_paths = [output_path]
    else:
        # List all subdirectories in the input directory
        annotation_folders = []
        for item in os.listdir(args.input_dir):
            item_path = os.path.join(args.input_dir, item)
            if os.path.isdir(item_path):
                # Check if the folder contains JSON files
                json_files = glob.glob(os.path.join(item_path, "*.json"))
                if len(json_files) > 0:
                    annotation_folders.append(item_path)
        
        if not annotation_folders:
            print(f"\n在 {args.input_dir} 中没有找到包含JSON文件的子文件夹")
            print("尝试将输入目录作为单个文件夹处理...")
            
            # Check if the input directory itself contains JSON files
            json_files = glob.glob(os.path.join(args.input_dir, "*.json"))
            if len(json_files) > 0:
                print(f"在输入目录中找到 {len(json_files)} 个JSON文件")
                output_path = process_folder(
                    args.input_dir, 
                    args.output_dir,
                    modality=args.modality,
                    anatomy=args.anatomy,
                    num_workers=args.workers
                )
                all_output_paths = [output_path]
            else:
                print(f"在 {args.input_dir} 中没有找到JSON文件")
                print("请检查：")
                print("1. 路径是否正确")
                print("2. 数据格式是否为LabelMe的PNG+JSON格式")
                print("3. 或者使用 --single_folder 参数")
                return
        else:
            print(f"\n找到 {len(annotation_folders)} 个标注文件夹:")
            for folder in annotation_folders:
                folder_name = os.path.basename(folder)
                json_files = glob.glob(os.path.join(folder, "*.json"))
                print(f"  - {folder_name} ({len(json_files)} 个JSON文件)")
            
            # Process each folder
            all_output_paths = []
            for folder in annotation_folders:
                folder_name = os.path.basename(folder)
                print(f"\n处理文件夹: {folder_name}")
                
                # Use folder name as anatomy for better organization
                anatomy_name = folder_name.replace(' ', '_').replace('/', '_')
                
                output_path = process_folder(
                    folder, 
                    args.output_dir,
                    modality=args.modality,
                    anatomy=anatomy_name,
                    num_workers=args.workers
                )
                all_output_paths.append(output_path)
    
    # Create a combined dataset if there are multiple folders
    if len(all_output_paths) > 1:
        print("\n创建合并的数据集...")
        combined_name = f"{args.modality}_Combined"
        combined_path = os.path.join(args.output_dir, combined_name)
        combined_img_dir = os.path.join(combined_path, "imgs")
        combined_gt_dir = os.path.join(combined_path, "gts")
        
        os.makedirs(combined_img_dir, exist_ok=True)
        os.makedirs(combined_gt_dir, exist_ok=True)
        
        total_images = 0
        # Copy all files from individual datasets to combined dataset
        for dataset_path in all_output_paths:
            dataset_img_dir = os.path.join(dataset_path, "imgs")
            dataset_gt_dir = os.path.join(dataset_path, "gts")
            
            if os.path.exists(dataset_img_dir):
                img_files = [f for f in os.listdir(dataset_img_dir) if f.endswith('.npy')]
                total_images += len(img_files)
                for img_file in img_files:
                    src = os.path.join(dataset_img_dir, img_file)
                    dst = os.path.join(combined_img_dir, img_file)
                    
                    # Handle duplicate filenames by adding prefix
                    if os.path.exists(dst):
                        dataset_prefix = os.path.basename(dataset_path).split('_')[-1]
                        new_filename = f"{dataset_prefix}_{img_file}"
                        dst = os.path.join(combined_img_dir, new_filename)
                    
                    shutil.copy2(src, dst)
            
            if os.path.exists(dataset_gt_dir):
                gt_files = [f for f in os.listdir(dataset_gt_dir) if f.endswith('.npy')]
                for gt_file in gt_files:
                    src = os.path.join(dataset_gt_dir, gt_file)
                    dst = os.path.join(combined_gt_dir, gt_file)
                    
                    # Handle duplicate filenames by adding prefix
                    if os.path.exists(dst):
                        dataset_prefix = os.path.basename(dataset_path).split('_')[-1]
                        new_filename = f"{dataset_prefix}_{gt_file}"
                        dst = os.path.join(combined_gt_dir, new_filename)
                    
                    shutil.copy2(src, dst)
        
        print(f"合并的数据集已创建: {combined_path}")
        print(f"总图像数: {total_images}")
        print(f"总掩码数: {len(os.listdir(combined_gt_dir))}")
        
        # Verify combined dataset
        if total_images > 0:
            try:
                sample_img = np.load(os.path.join(combined_img_dir, os.listdir(combined_img_dir)[0]))
                sample_gt = np.load(os.path.join(combined_gt_dir, os.listdir(combined_gt_dir)[0]))
                print(f"\n合并数据集样本:")
                print(f"图像形状: {sample_img.shape}")
                print(f"掩码形状: {sample_gt.shape}")
            except:
                pass
    
    print("\n" + "=" * 70)
    print("处理完成!")
    print("✓ 图像: 1024x1024 RGB")
    print("✓ 掩码: 1024x1024 二进制 (与MedSAM预测尺寸一致)")
    print("=" * 70)
    
    # Print usage instructions for MedSAM
    if len(all_output_paths) == 1:
        npy_path = all_output_paths[0]
        print(f"\nMedSAM训练数据已准备好:")
        print(f"图像路径: {os.path.join(npy_path, 'imgs')}")
        print(f"掩码路径: {os.path.join(npy_path, 'gts')}")
        print(f"\n你可以在MedSAM训练配置中使用:")
        print(f"npy_path: '{npy_path}'")

if __name__ == "__main__":
    main()