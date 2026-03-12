import pandas as pd
import os
import shutil
from pathlib import Path

def read_ods_file(ods_path):
    """
    读取ODS文件，提取第二列（名为'路径'）的数据
    """
    try:
        # 读取ODS文件
        df = pd.read_excel(ods_path, engine='odf')
        print(f"成功读取ODS文件: {ods_path}")
        print(f"列名: {df.columns.tolist()}")
        print(f"数据形状: {df.shape}")
        
        # 查找名为'路径'的列
        if '路径' in df.columns:
            paths = df['路径'].dropna().tolist()
            print(f"找到 {len(paths)} 个路径")
            return paths
        else:
            # 尝试查找包含'路径'的列
            path_columns = [col for col in df.columns if '路径' in str(col)]
            if path_columns:
                paths = df[path_columns[0]].dropna().tolist()
                print(f"找到列 '{path_columns[0]}'，包含 {len(paths)} 个路径")
                return paths
            else:
                print("错误: 未找到名为'路径'的列")
                print(f"可用列: {df.columns.tolist()}")
                return []
                
    except Exception as e:
        print(f"读取ODS文件时出错: {e}")
        return []

def extract_base_name(path_str):
    """
    从路径字符串中提取基础名称（时间戳部分）
    例如: 'py\\20240613.13.34.12.185' -> '20240613.13.34.12.185'
    """
    path_str = str(path_str)
    
    # 处理Windows路径分隔符
    path_str = path_str.replace('\\', '/')
    
    # 获取最后一部分
    last_part = os.path.basename(path_str)
    
    # 时间戳格式: YYYYMMDD.HH.MM.SS.mmm
    # 我们需要提取时间戳部分，可能后面还有额外的数字
    import re
    
    # 匹配时间戳模式: 数字.数字.数字.数字
    timestamp_pattern = r'(\d{8}\.\d{2}\.\d{2}\.\d{2}\.\d{3,})'
    match = re.search(timestamp_pattern, last_part)
    
    if match:
        return match.group(1)
    else:
        # 如果没有匹配到完整的时间戳，返回最后一部分
        return last_part

def find_matching_images(result_dir, base_names):
    """
    在结果目录中查找匹配的图像文件
    过滤掉带有'detection'的文件，只保留'mask_only'文件
    """
    matches = {}
    
    # 遍历结果目录下的所有文件夹
    for category_dir in os.listdir(result_dir):
        category_path = os.path.join(result_dir, category_dir)
        
        if os.path.isdir(category_path):
            print(f"\n检查类别目录: {category_dir}")
            
            # 遍历该类别目录下的所有文件
            for filename in os.listdir(category_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    # 过滤掉带有'detection'的文件
                    if 'detection' in filename.lower():
                        continue
                    
                    # 只保留带有'mask_only'的文件
                    if 'mask_only' not in filename.lower():
                        continue
                    
                    # 检查文件名是否包含任何基础名称
                    for base_name in base_names:
                        if base_name in filename:
                            if base_name not in matches:
                                matches[base_name] = []
                            
                            file_path = os.path.join(category_path, filename)
                            matches[base_name].append({
                                'category': category_dir,
                                'filename': filename,
                                'filepath': file_path
                            })
                            print(f"  找到匹配: {base_name} -> {filename}")
    
    return matches

def copy_matched_images(matches, output_base_dir):
    """
    将匹配的图像复制到新的目录结构中
    """
    total_copied = 0
    
    for base_name, file_list in matches.items():
        for file_info in file_list:
            category = file_info['category']
            filename = file_info['filename']
            source_path = file_info['filepath']
            
            # 创建目标目录
            target_dir = os.path.join(output_base_dir, category)
            os.makedirs(target_dir, exist_ok=True)
            
            # 构建目标路径
            target_path = os.path.join(target_dir, filename)
            
            try:
                # 复制文件
                shutil.copy2(source_path, target_path)
                total_copied += 1
                print(f"复制: {source_path} -> {target_path}")
            except Exception as e:
                print(f"复制文件时出错 {source_path}: {e}")
    
    return total_copied

def main():
    # 配置路径
    ods_file_path = "/media/liumai/homee/论文数据/心气虚 + 肾气虚.ods"
    result_dir = "/media/liumai/homee/结果"
    output_base_dir = "/media/liumai/homee/论文数据/心气虚 + 肾气虚匹配结果"
    
    print("=" * 60)
    print("开始匹配图像文件")
    print("=" * 60)
    
    # 1. 读取ODS文件
    print("\n1. 读取ODS文件...")
    paths = read_ods_file(ods_file_path)
    
    if not paths:
        print("错误: 未找到路径数据，程序退出")
        return
    
    # 2. 提取基础名称
    print("\n2. 提取基础名称...")
    base_names = [extract_base_name(path) for path in paths]
    print(f"提取到 {len(base_names)} 个基础名称:")
    for i, name in enumerate(base_names[:10]):  # 只显示前10个
        print(f"  {i+1}. {name}")
    if len(base_names) > 10:
        print(f"  ... 还有 {len(base_names) - 10} 个")
    
    # 3. 查找匹配的图像
    print("\n3. 在结果目录中查找匹配的图像...")
    matches = find_matching_images(result_dir, base_names)
    
    print(f"\n找到 {len(matches)} 个基础名称的匹配图像")
    total_files = sum(len(file_list) for file_list in matches.values())
    print(f"总共找到 {total_files} 个匹配文件")
    
    # 4. 复制匹配的图像
    print("\n4. 复制匹配的图像到新目录...")
    os.makedirs(output_base_dir, exist_ok=True)
    
    total_copied = copy_matched_images(matches, output_base_dir)
    
    # 5. 打印统计信息
    print("\n" + "=" * 60)
    print("匹配完成!")
    print("=" * 60)
    print(f"ODS文件中的路径数量: {len(paths)}")
    print(f"提取的基础名称数量: {len(base_names)}")
    print(f"找到匹配的基础名称数量: {len(matches)}")
    print(f"找到的匹配文件总数: {total_files}")
    print(f"成功复制的文件数量: {total_copied}")
    print(f"输出目录: {output_base_dir}")
    
    # 显示每个类别的文件数量
    print("\n按类别统计:")
    category_counts = {}
    for base_name, file_list in matches.items():
        for file_info in file_list:
            category = file_info['category']
            category_counts[category] = category_counts.get(category, 0) + 1
    
    for category, count in sorted(category_counts.items()):
        print(f"  {category}: {count} 个文件")

if __name__ == "__main__":
    main()
