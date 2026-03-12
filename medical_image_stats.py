#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医学图像分割结果统计分析脚本
用于处理冠心病患者目诊图像分割结果，生成SPSS分析所需的统计表格

功能：
1. 遍历指定目录结构，读取分割结果图像
2. 提取每个特征的指标：出现情况、数量、面积、颜色
3. 生成两个Excel表格：
   - 气虚血瘀证_亚型分析.xlsx
   - 冠心病证型_综合分析.xlsx

作者：自动生成脚本
日期：2026-04-03
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import re
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 定义常量
FEATURES = ['斑', '点', '丘', '雾漫', '月晕']  # 需要分析的特征
SYNDROME_TYPES = {
    '气虚血瘀证': ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚'],
    '痰瘀互结证': ['痰瘀互结证'],
    '气滞血瘀证': ['气滞血瘀证'],
    '气阴两虚证': ['气阴两虚证'],
    '阳虚证': ['阳虚证']
}

# 映射目录名到标准名称
DIRECTORY_MAPPING = {
    '匹配结果心气虚': '心气虚',
    '匹配结果心气虚 + 脾气虚': '心气虚+脾气虚',
    '匹配结果心气虚 + 肾气虚': '心气虚+肾气虚',
    '匹配结果心气虚 + 脾气虚 + 肾气虚': '心气虚+脾气虚+肾气虚',
    '气滞血瘀证匹配结果': '气滞血瘀证',
    '气阴两虚证': '气阴两虚证',
    '痰瘀互结证匹配结果': '痰瘀互结证',
    '阳虚证': '阳虚证'
}

def extract_patient_id(filename: str) -> str:
    """
    从文件名中提取患者ID
    
    文件名格式示例：20240419.08.04.20.700_LUp_det3_斑_mask_only.png
    提取日期部分作为患者ID：20240419
    """
    # 匹配日期格式：YYYYMMDD
    match = re.search(r'(\d{8})\.', filename)
    if match:
        return match.group(1)
    
    # 如果没有匹配到，尝试其他格式
    match = re.search(r'(\d{4}\d{2}\d{2})', filename)
    if match:
        return match.group(1)
    
    # 如果还是没找到，返回文件名前缀
    return filename.split('_')[0]

def extract_feature_type(filename: str) -> Optional[str]:
    """
    从文件名中提取特征类型
    
    文件名格式示例：20240419.08.04.20.700_LUp_det3_斑_mask_only.png
    提取特征：斑
    """
    for feature in FEATURES:
        if feature in filename:
            return feature
    return None

def is_black_image(image: np.ndarray, threshold: int = 10) -> bool:
    """
    判断图像是否全黑（即没有特征）
    
    参数:
        image: 输入图像
        threshold: 像素值阈值，低于此值认为是黑色
    
    返回:
        bool: 如果图像全黑返回True，否则返回False
    """
    if len(image.shape) == 3:
        # 如果是彩色图像，转换为灰度
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # 计算非零像素的数量
    non_zero_pixels = np.count_nonzero(gray > threshold)
    
    # 如果非零像素数量为0，则认为是全黑图像
    return non_zero_pixels == 0

def analyze_connected_components(binary_mask: np.ndarray) -> Tuple[int, float, float]:
    """
    分析连通区域
    
    参数:
        binary_mask: 二值化掩码图像
    
    返回:
        tuple: (连通区域数量, 总面积, 平均面积)
    """
    # 确保是二值图像
    if len(binary_mask.shape) == 3:
        gray = cv2.cvtColor(binary_mask, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(binary_mask, 1, 255, cv2.THRESH_BINARY)
    
    # 使用连通组件分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    # 减去背景（标签0）
    if num_labels > 1:
        # 计算总面积（排除背景）
        total_area = np.sum(stats[1:, cv2.CC_STAT_AREA])
        avg_area = total_area / (num_labels - 1) if (num_labels - 1) > 0 else 0
        return num_labels - 1, total_area, avg_area
    else:
        return 0, 0, 0

def calculate_lab_color(image: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float]:
    """
    计算特征区域在LAB颜色空间中的平均值
    
    参数:
        image: 原始彩色图像（BGR格式）
        mask: 特征区域的掩码
    
    返回:
        tuple: (L平均值, A平均值, B平均值)
    """
    if len(image.shape) != 3:
        # 如果不是彩色图像，返回默认值
        return 0.0, 0.0, 0.0
    
    # 确保掩码是二值的
    if len(mask.shape) == 3:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask
    
    _, binary_mask = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
    
    # 找到掩码区域
    mask_indices = np.where(binary_mask > 0)
    
    if len(mask_indices[0]) == 0:
        return 0.0, 0.0, 0.0
    
    # 提取掩码区域的像素
    masked_pixels = image[mask_indices]
    
    # 转换为LAB颜色空间
    lab_image = cv2.cvtColor(np.array([masked_pixels]), cv2.COLOR_BGR2LAB)
    
    # 计算平均值
    l_mean = np.mean(lab_image[:, :, 0])
    a_mean = np.mean(lab_image[:, :, 1])
    b_mean = np.mean(lab_image[:, :, 2])
    
    return l_mean, a_mean, b_mean

def process_image(image_path: str) -> Dict:
    """
    处理单个图像文件，提取所有指标
    
    参数:
        image_path: 图像文件路径
    
    返回:
        dict: 包含所有提取指标的字典
    """
    try:
        # 读取图像
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"警告: 无法读取图像 {image_path}")
            return None
        
        # 提取基本信息
        filename = os.path.basename(image_path)
        patient_id = extract_patient_id(filename)
        feature_type = extract_feature_type(filename)
        
        if feature_type is None:
            print(f"警告: 无法从文件名识别特征类型: {filename}")
            return None
        
        # 判断是否全黑（是否有特征）
        has_feature = 0 if is_black_image(image) else 1
        
        # 初始化结果
        result = {
            'patient_id': patient_id,
            'feature': feature_type,
            'has_feature': has_feature,
            'num_components': 0,
            'total_area': 0.0,
            'avg_area': 0.0,
            'L_mean': 0.0,
            'A_mean': 0.0,
            'B_mean': 0.0
        }
        
        # 如果有特征，进行详细分析
        if has_feature == 1:
            # 分析连通区域
            num_components, total_area, avg_area = analyze_connected_components(image)
            result['num_components'] = num_components
            result['total_area'] = total_area
            result['avg_area'] = avg_area
            
            # 计算LAB颜色
            # 注意：这里需要原始彩色图像，但我们的分割结果是二值图像
            # 在实际应用中，可能需要原始彩色图像
            # 这里我们假设分割图像本身就是我们要分析的区域
            l_mean, a_mean, b_mean = calculate_lab_color(image, image)
            result['L_mean'] = l_mean
            result['A_mean'] = a_mean
            result['B_mean'] = b_mean
        
        return result
        
    except Exception as e:
        print(f"处理图像时出错 {image_path}: {e}")
        return None

def traverse_directory(base_path: str) -> List[Dict]:
    """
    遍历目录结构，处理所有图像文件
    
    参数:
        base_path: 基础目录路径
    
    返回:
        list: 包含所有处理结果的字典列表
    """
    all_results = []
    base_path = Path(base_path)
    
    if not base_path.exists():
        print(f"错误: 目录不存在 {base_path}")
        return all_results
    
    # 遍历所有证型目录
    for syndrome_dir in base_path.iterdir():
        if not syndrome_dir.is_dir():
            continue
        
        syndrome_name = syndrome_dir.name
        
        # 映射到标准名称
        standardized_name = DIRECTORY_MAPPING.get(syndrome_name, syndrome_name)
        
        print(f"正在处理证型: {standardized_name} ({syndrome_name})")
        
        # 遍历特征目录
        for feature in FEATURES:
            feature_path = syndrome_dir / feature
            
            if not feature_path.exists() or not feature_path.is_dir():
                continue
            
            # 处理该特征目录下的所有图像
            for image_file in feature_path.glob('*.png'):
                result = process_image(str(image_file))
                
                if result is not None:
                    # 添加证型信息
                    result['syndrome_type'] = standardized_name
                    
                    # 对于气虚血瘀证，需要确定亚型
                    if '气虚血瘀证' in standardized_name:
                        # 从目录名提取亚型
                        for subtype in SYNDROME_TYPES['气虚血瘀证']:
                            if subtype in syndrome_name:
                                result['subtype'] = subtype
                                break
                        else:
                            result['subtype'] = '未知亚型'
                    else:
                        result['subtype'] = standardized_name
                    
                    all_results.append(result)
    
    return all_results

def create_dataframe(results: List[Dict]) -> pd.DataFrame:
    """
    将处理结果转换为DataFrame
    
    参数:
        results: 处理结果列表
    
    返回:
        pd.DataFrame: 整理后的数据框
    """
    if not results:
        return pd.DataFrame()
    
    # 转换为DataFrame
    df = pd.DataFrame(results)
    
    # 重新排列列顺序
    column_order = ['patient_id', 'syndrome_type', 'subtype', 'feature']
    
    # 添加特征相关列
    for feature in FEATURES:
        column_order.extend([
            f'{feature}_YN',
            f'{feature}_Count',
            f'{feature}_TotalArea',
            f'{feature}_AvgArea',
            f'{feature}_L',
            f'{feature}_A',
            f'{feature}_B'
        ])
    
    # 创建宽格式数据
    wide_data = []
    
    # 按患者分组
    for (patient_id, syndrome_type, subtype), group in df.groupby(['patient_id', 'syndrome_type', 'subtype']):
        patient_row = {
            'Patient_ID': patient_id,
            'Syndrome_Type': syndrome_type,
            'Subtype': subtype
        }
        
        # 初始化所有特征列为0或NaN
        for feature in FEATURES:
            patient_row[f'{feature}_YN'] = 0
            patient_row[f'{feature}_Count'] = 0
            patient_row[f'{feature}_TotalArea'] = 0.0
            patient_row[f'{feature}_AvgArea'] = 0.0
            patient_row[f'{feature}_L'] = 0.0
            patient_row[f'{feature}_A'] = 0.0
            patient_row[f'{feature}_B'] = 0.0
        
        # 填充实际数据
        for _, row in group.iterrows():
            feature = row['feature']
            prefix = f'{feature}_'
            
            patient_row[f'{feature}_YN'] = row['has_feature']
            patient_row[f'{feature}_Count'] = row['num_components']
            patient_row[f'{feature}_TotalArea'] = row['total_area']
            patient_row[f'{feature}_AvgArea'] = row['avg_area']
            patient_row[f'{feature}_L'] = row['L_mean']
            patient_row[f'{feature}_A'] = row['A_mean']
            patient_row[f'{feature}_B'] = row['B_mean']
        
        wide_data.append(patient_row)
    
    wide_df = pd.DataFrame(wide_data)
    
    # 重命名列以符合要求
    column_mapping = {
        'Patient_ID': 'Patient_ID',
        'Syndrome_Type': 'Syndrome_Type',
        'Subtype': 'Subtype'
    }
    
    # 保持其他列名不变
    return wide_df

def generate_excel_files(df: pd.DataFrame, output_dir: str = '.'):
    """
    生成Excel文件
    
    参数:
        df: 包含所有数据的DataFrame
        output_dir: 输出目录
    """
    if df.empty:
        print("警告: 没有数据可输出")
        return
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 表1：气虚血瘀证_亚型分析.xlsx
    # 只包含气虚血瘀证的数据
    qi_xu_df = df[df['Syndrome_Type'].str.contains('气虚血瘀证', na=False)].copy()
    
    if not qi_xu_df.empty:
        # 重新排列列，将Patient_ID, Subtype放在前面
        columns = ['Patient_ID', 'Subtype'] + [col for col in qi_xu_df.columns 
                                              if col not in ['Patient_ID', 'Syndrome_Type', 'Subtype']]
        qi_xu_df = qi_xu_df[columns]
        
        output_path1 = output_dir / '气虚血瘀证_亚型分析.xlsx'
        qi_xu_df.to_excel(output_path1, index=False)
        print(f"已生成文件: {output_path1}")
    else:
        print("警告: 没有气虚血瘀证的数据")
    
    # 表2：冠心病证型_综合分析.xlsx
    # 包含所有证型的数据
    # 重新排列列，将Patient_ID, Syndrome_Type放在前面
    columns = ['Patient_ID', 'Syndrome_Type'] + [col for col in df.columns 
                                                if col not in ['Patient_ID', 'Syndrome_Type', 'Subtype']]
    all_df = df[columns].copy()
    
    output_path2 = output_dir / '冠心病证型_综合分析.xlsx'
    all_df.to_excel(output_path2, index=False)
    print(f"已生成文件: {output_path2}")

def main():
    """
    主函数
    """
    # 设置路径
    base_path = "/media/liumai/homee/论文数据/匹配结果"
    output_dir = "./output"
    
    print("开始处理医学图像分割结果...")
    print(f"数据目录: {base_path}")
    print(f"输出目录: {output_dir}")
    
    # 检查目录是否存在
    if not os.path.exists(base_path):
        print(f"错误: 数据目录不存在: {base_path}")
        print("请检查路径是否正确")
        return
    
    # 遍历目录并处理图像
    print("正在遍历目录结构...")
    results = traverse_directory(base_path)
    
    if not results:
        print("警告: 没有找到任何图像文件或处理失败")
        return
    
    print(f"成功处理了 {len(results)} 个图像文件")
    
    # 创建DataFrame
    print("正在整理数据...")
    df = create_dataframe(results)
    
    if df.empty:
        print("错误: 数据整理失败")
        return
    
    print(f"共整理出 {len(df)} 个患者的数据")
    
    # 生成Excel文件
    print("正在生成Excel文件...")
    generate_excel_files(df, output_dir)
    
    print("处理完成！")

if __name__ == "__main__":
    main()
