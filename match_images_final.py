#!/usr/bin/env python3
"""
图像匹配脚本
从ODS文件中读取路径，在结果目录中查找匹配的mask_only图像文件
"""

import pandas as pd
import os
import shutil
import re
from pathlib import Path

def read_paths_from_ods(ods_path):
    """
    从ODS文件中读取路径列
    """
    try:
        df = pd.read_excel(ods_path, engine='odf')
        print(f"✓ 读取ODS文件: {ods_path}")
        print(f"  列名: {df.columns.tolist()}")
        print(f"  数据行数: {len(df)}")
        
        # 查找路径列
        path_col = None
        for col in df.columns:
            if '路径' in str(col):
                path_col = col
                break
        
        if path_col is None:
            print(f"✗ 错误: 未找到包含'路径'的列")
            print(f"  可用列: {df.columns.tolist()}")
            return []
        
        paths = df[path_col].dropna().tolist()
        print(f"✓ 找到 {len(paths)} 个路径")
        return paths
        
    except Exception as e:
        print(f"✗ 读取ODS文件时出错: {e}")
        return []

def extract_timestamp(path_str):
    """
    从路径字符串中提取时间戳
    例如: 'py\\20240613.13.34.12.185' -> '20240613.13.34.12.185'
    """
    path_str = str(path_str)
    path_str = path_str.replace('\\', '/')
    
    # 匹配时间戳模式: YYYYMMDD.HH.MM.SS.mmm
    timestamp_pattern = r'(\d{8}\.\d{2}\.\d{2}\.\d{2}\.\d{3,})'
    match = re.search(timestamp_pattern, path_str)
    
    if match:
        return match.group(1)
    else:
        # 如果没有匹配到完整的时间戳，返回最后一部分
        return os.path.basename(path_str)

def find_matching_mask_files(result_dir, timestamps):
    """
    在结果目录中查找匹配的mask_only文件
    """
    matches = {}
    
    print(f"\n搜索结果目录: {result_dir}")
    
    # 遍历所有类别目录
    for category in os.listdir(result_dir):
        category_path = os.path.join(result_dir, category)
        
        if not os.path.isdir(category_path):
            continue
            
        print(f"\n  检查类别: {category}")
        file_count = 0
        
        # 遍历该类别下的所有文件
        for filename in os.listdir(category_path):
            filepath = os.path.join(category_path, filename)
            
            # 检查是否为图像文件且包含mask_only
            if (os.path.isfile(filepath) and 
                filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')) and
                'mask_only' in filename.lower() and
                'detection' not in filename.lower()):
                
                # 检查是否匹配任何时间戳
                for ts in timestamps:
                    if ts in filename:
                        if ts not in matches:
                            matches[ts] = []
                        
                        matches[ts].append({
                            'category': category,
                            'filename': filename,
                            'filepath': filepath
                        })
                        file_count += 1
                        break
        
        if file_count > 0:
            print(f"    找到 {file_count} 个匹配文件")
    
    return matches

def copy_matched_files(matches, output_dir):
    """
    复制匹配的文件到输出目录
    """
    total_copied = 0
    category_counts = {}
    
