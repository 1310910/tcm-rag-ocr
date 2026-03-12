#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气虚血瘀证亚型详细统计分析脚本
专门分析心气虚、心气虚+脾气虚、心气虚+肾气虚、心气虚+脾气虚+肾气虚四个亚型

功能：
1. 频数分析：特征出现率比较
2. 面积分析：特征总面积、平均面积比较
3. 颜色分析：LAB颜色指标比较
4. 相关性分析：特征指标间关系
5. 生成专业统计图表和三线表格

统计方法：
1. 卡方检验或Fisher精确检验（频数分析）
2. Kruskal-Wallis检验（面积、颜色比较）
3. 方差分析（如满足条件）
4. Spearman相关性分析

作者：自动生成脚本
日期：2026-04-03
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, kruskal, f_oneway, spearmanr, shapiro, levene, fisher_exact
import matplotlib.font_manager as fm
import warnings
warnings.filterwarnings('ignore')

# ==================== 强制使用中文字体 ====================
# 直接指定字体文件路径
font_path = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

if os.path.exists(font_path):
    # 添加字体文件
    fm.fontManager.addfont(font_path)
    # 创建字体属性
    prop = fm.FontProperties(fname=font_path)
    # 设置全局字体
    plt.rcParams['font.family'] = prop.get_name()
    plt.rcParams['font.sans-serif'] = [prop.get_name()]
    plt.rcParams['axes.unicode_minus'] = False
    print(f"成功加载字体: {prop.get_name()}")
else:
    print(f"字体文件不存在: {font_path}")
    # 备选字体路径
    alt_paths = [
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
    ]
    for path in alt_paths:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            prop = fm.FontProperties(fname=path)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['font.sans-serif'] = [prop.get_name()]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"使用备选字体: {prop.get_name()}")
            break
    else:
        # 如果都没有找到，使用默认设置
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        print("使用默认字体设置")

# 定义常量
FEATURES = ['斑', '点', '丘', '雾漫', '月晕']
QI_XU_SUBTYPES = ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚']

def load_qi_xu_data():
    """
    加载气虚血瘀证亚型数据
    """
    data_path = "enhanced_output/冠心病证型_综合统计.xlsx"
    
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在 {data_path}")
        print("请先运行 enhanced_medical_stats.py 生成数据")
        return None
    
    df = pd.read_excel(data_path)
    
    # 筛选气虚血瘀证亚型
    qi_xu_df = df[df['Syndrome_Type'].isin(QI_XU_SUBTYPES)].copy()
    
    print(f"成功加载气虚血瘀证亚型数据，共 {len(qi_xu_df)} 行")
    print(f"亚型分布:")
    print(qi_xu_df['Syndrome_Type'].value_counts())
    
    return qi_xu_df

def create_detailed_summary(qi_xu_df):
    """
    创建详细的描述性统计表格
    """
    print("\n" + "="*60)
    print("气虚血瘀证亚型详细描述性统计")
    print("="*60)
    
    summary_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
        
        if len(group) == 0:
            continue
            
        row = {
            '亚型': subtype,
            '样本量': len(group)
        }
        
        # 计算每个特征的详细统计
        for feature in FEATURES:
            # 出现率
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence = group[yn_col].sum()
                rate = group[yn_col].mean() * 100
                row[f'{feature}_出现数'] = occurrence
                row[f'{feature}_出现率(%)'] = f"{rate:.1f}"
            
            # 数量统计
            count_col = f'{feature}_Count'
            if count_col in group.columns:
                count_data = group[count_col].dropna()
                if len(count_data) > 0:
                    row[f'{feature}_平均数量'] = f"{count_data.mean():.2f}"
                    row[f'{feature}_数量范围'] = f"[{count_data.min()}, {count_data.max()}]"
            
            # 面积统计
            area_col = f'{feature}_TotalArea'
            if area_col in group.columns:
                area_data = group[area_col].dropna()
                if len(area_data) > 0:
                    row[f'{feature}_面积均值'] = f"{area_data.mean():.1f}"
                    row[f'{feature}_面积中位数'] = f"{area_data.median():.1f}"
                    row[f'{feature}_面积标准差'] = f"{area_data.std():.1f}"
            
            # 颜色统计（L分量）
            l_col = f'{feature}_L'
            if l_col in group.columns:
                l_data = group[l_col].dropna()
                if len(l_data) > 0 and l_data.mean() > 0:
                    row[f'{feature}_L均值'] = f"{l_data.mean():.1f}"
        
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    
    print("详细描述性统计表格:")
    print(summary_df.to_string(index=False))
    
    # 保存为Excel
    output_dir = 'qi_xu_analysis_output'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, '气虚血瘀证亚型详细统计.xlsx')
    summary_df.to_excel(output_path, index=False)
    print(f"\n已保存详细统计表格: {output_path}")
    
    return summary_df

def analyze_feature_frequency(qi_xu_df):
    """
    分析特征出现频率
    """
    print("\n" + "="*60)
    print("特征出现频率分析（卡方检验/Fisher精确检验）")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        print(f"\n分析{feature}出现频率:")
        print("-"*40)
        
        # 准备列联表
        contingency_data = []
        
        for subtype in QI_XU_SUBTYPES:
            group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
            yn_col = f'{feature}_YN'
            
            if yn_col in group.columns and len(group) > 0:
                present = group[yn_col].sum()
                absent = len(group) - present
                contingency_data.append([present, absent])
            else:
                contingency_data.append([0, 0])
        
        contingency_table = np.array(contingency_data)
        
        # 检查是否适合卡方检验
        expected_min = 5  # 期望频数最小值
        total_samples = contingency_table.sum()
        
        # 计算期望频数
        row_totals = contingency_table.sum(axis=1)
        col_totals = contingency_table.sum(axis=0)
        expected = np.outer(row_totals, col_totals) / total_samples
        
        # 判断使用哪种检验
        if (expected < expected_min).any():
            print("  期望频数小于5，使用Fisher精确检验")
            # Fisher精确检验（2x2表）
            if contingency_table.shape == (2, 2):
                odds_ratio, p_value = fisher_exact(contingency_table)
                print(f"  OR值: {odds_ratio:.4f}")
                print(f"  P值: {p_value:.6f}")
            else:
                print("  表格不是2x2，使用卡方检验（有警告）")
                chi2, p_value, dof, expected = chi2_contingency(contingency_table)
                print(f"  卡方值: {chi2:.4f}")
                print(f"  P值: {p_value:.6f}")
                print(f"  自由度: {dof}")
        else:
            print("  使用卡方检验")
            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
            print(f"  卡方值: {chi2:.4f}")
            print(f"  P值: {p_value:.6f}")
            print(f"  自由度: {dof}")
        
        # 判断显著性
        alpha = 0.05
        if p_value < alpha:
            print(f"  结果: 不同亚型间{feature}出现率有显著差异 (p < {alpha})")
            
            # 计算各亚型的出现率
            print("  各亚型出现率:")
            for i, subtype in enumerate(QI_XU_SUBTYPES):
                total = contingency_table[i].sum()
                if total > 0:
                    rate = contingency_table[i, 0] / total * 100
                    print(f"    {subtype}: {contingency_table[i, 0]}/{total} ({rate:.1f}%)")
        else:
            print(f"  结果: 不同亚型间{feature}出现率无显著差异 (p = {p_value:.4f})")
        
        results[feature] = {
            'p_value': p_value,
            'significant': p_value < alpha,
            'contingency_table': contingency_table
        }
    
    return results

def analyze_area_comparison(qi_xu_df):
    """
    分析特征面积比较
    """
    print("\n" + "="*60)
    print("特征面积比较分析（Kruskal-Wallis检验）")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        area_col = f'{feature}_TotalArea'
        
        if area_col not in qi_xu_df.columns:
            continue
            
        print(f"\n分析{feature}总面积:")
        print("-"*40)
        
        # 准备数据
        groups = []
        group_labels = []
        
        for subtype in QI_XU_SUBTYPES:
            group_data = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype][area_col]
            group_data = group_data.dropna()
            
            if len(group_data) > 0:
                # 只保留有特征的数据（面积>0）
                group_data = group_data[group_data > 0]
                
                if len(group_data) > 0:
                    groups.append(group_data)
                    group_labels.append(subtype)
        
        if len(groups) < 2:
            print(f"  警告: {feature}有效数据不足，无法进行检验")
            continue
        
        # 执行Kruskal-Wallis检验
        try:
            h_stat, p_value = kruskal(*groups)
            
            print(f"  H统计量: {h_stat:.4f}")
            print(f"  P值: {p_value:.6f}")
            
            # 判断显著性
            alpha = 0.05
            if p_value < alpha:
                print(f"  结果: 不同亚型间{feature}面积有显著差异 (p < {alpha})")
                
                # 计算描述性统计
                print("  各亚型面积描述性统计:")
                for i, label in enumerate(group_labels):
                    data = groups[i]
                    print(f"    {label}: n={len(data)}, "
                          f"中位数={data.median():.1f}, "
                          f"均值±标准差={data.mean():.1f}±{data.std():.1f}, "
                          f"范围=[{data.min():.1f}, {data.max():.1f}]")
            else:
                print(f"  结果: 不同亚型间{feature}面积无显著差异 (p = {p_value:.4f})")
            
            results[feature] = {
                'h_stat': h_stat,
                'p_value': p_value,
                'significant': p_value < alpha,
                'groups': groups,
                'labels': group_labels
            }
            
        except Exception as e:
            print(f"  Kruskal-Wallis检验出错: {e}")
    
    return results

def analyze_color_comparison(qi_xu_df):
    """
    分析LAB颜色指标比较
    """
    print("\n" + "="*60)
    print("LAB颜色指标比较分析")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        for color_component in ['L', 'A', 'B']:
            color_col = f'{feature}_{color_component}'
            
            if color_col not in qi_xu_df.columns:
                continue
                
            print(f"\n分析{feature}_{color_component}:")
            print("-"*40)
            
            # 准备数据（只分析有特征的数据）
            groups = []
            group_labels = []
            
            for subtype in QI_XU_SUBTYPES:
                # 获取有该特征的数据
                group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
                yn_col = f'{feature}_YN'
                
                if yn_col in group.columns:
                    # 只选择有特征的行
                    has_feature = group[group[yn_col] == 1]
                    color_data = has_feature[color_col].dropna()
                    
                    if len(color_data) > 0 and color_data.mean() > 0:
                        groups.append(color_data)
                        group_labels.append(subtype)
            
            if len(groups) < 2:
                print(f"  警告: {feature}_{color_component}有效数据不足，无法进行检验")
                continue
            
            # 执行Kruskal-Wallis检验
            try:
                h_stat, p_value = kruskal(*groups)
                
                print(f"  H统计量: {h_stat:.4f}")
                print(f"  P值: {p_value:.6f}")
                
                # 判断显著性
                alpha = 0.05
                if p_value < alpha:
                    print(f"  结果: 不同亚型间{feature}_{color_component}有显著差异 (p < {alpha})")
                    
                    # 计算描述性统计
                    print("  各亚型描述性统计:")
                    for i, label in enumerate(group_labels):
                        data = groups[i]
                        print(f"    {label}: n={len(data)}, "
                              f"均值={data.mean():.2f}±{data.std():.2f}, "
                              f"范围=[{data.min():.2f}, {data.max():.2f}]")
                else:
                    print(f"  结果: 不同亚型间{feature}_{color_component}无显著差异 (p = {p_value:.4f})")
                
                results[f'{feature}_{color_component}'] = {
                    'h_stat': h_stat,
                    'p_value': p_value,
                    'significant': p_value < alpha
                }
                
            except Exception as e:
                print(f"  Kruskal-Wallis检验出错: {e}")
    
    return results

def create_comparison_plots(qi_xu_df, output_dir='qi_xu_analysis_output'):
    """
    创建比较图表
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成比较图表")
    print("="*60)
    
    # 1. 特征出现率雷达图
    print("生成特征出现率雷达图...")
    create_radar_chart(qi_xu_df, output_dir)
    
    # 2. 面积比较箱线图
    print("生成面积比较箱线图...")
    create_area_boxplots(qi_xu_df, output_dir)
    
    # 3. 颜色比较热图
    print("生成颜色比较热图...")
    create_color_heatmap(qi_xu_df, output_dir)
    
    # 4. 亚型特征分布图
    print("生成亚型特征分布图...")
    create_subtype_distribution_plot(qi_xu_df, output_dir)

def create_radar_chart(qi_xu_df, output_dir):
    """
    创建特征出现率雷达图
    """
    # 计算每个亚型每个特征的出现率
    radar_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
        
        if len(group) == 0:
            continue
            
        subtype_data = {'亚型': subtype}
        
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence_rate = group[yn_col].mean() * 100
                subtype_data[feature] = occurrence_rate
        
        radar_data.append(subtype_data)
    
    if not radar_data:
        return
    
    radar_df = pd.DataFrame(radar_data)
    
    # 设置雷达图
    features = FEATURES
    num_vars = len(features)
    
    # 计算每个角度的位置
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # 设置颜色
    colors = plt.cm.Set2(np.linspace(0, 1, len(radar_df)))
    
    # 绘制每个亚型的雷达图
    for idx, (_, row) in enumerate(radar_df.iterrows()):
        values = [row[feature] for feature in features]
        values += values[:1]  # 闭合图形
        
        ax.plot(angles, values, 'o-', linewidth=2, label=row['亚型'], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    # 设置标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=12)
    ax.set_ylim(0, 100)
    
    # 添加图例
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    
    plt.title('气虚血瘀证亚型特征出现率雷达图', fontsize=16, fontweight='bold', pad=20)
    
    # 保存图形
    output_path = os.path.join(output_dir, '特征出现率雷达图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存雷达图: {output_path}")
    
    plt.show()

def create_area_boxplots(qi_xu_df, output_dir):
    """
    创建面积比较箱线图
    """
    # 为每个特征创建箱线图
    for feature in FEATURES:
        area_col = f'{feature}_TotalArea'
        
        if area_col not in qi_xu_df.columns:
            continue
        
        # 准备数据
        plot_data = []
        for subtype in QI_XU_SUBTYPES:
            group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
            values = group[area_col].dropna()
            
            # 只保留有特征的数据（面积>0）
            values = values[values > 0]
            
            if len(values) > 0:
                for value in values:
                    plot_data.append({'亚型': subtype, '面积': value})
        
        if not plot_data:
            continue
        
        plot_df = pd.DataFrame(plot_data)
        
        # 创建图形
        plt.figure(figsize=(10, 6))
        
        # 按中位数排序
        median_order = plot_df.groupby('亚型')['面积'].median().sort_values(ascending=False).index
        
        # 创建箱线图
        ax = sns.boxplot(x='亚型', y='面积', data=plot_df, order=median_order,
                        palette='Set2', width=0.6)
        
        # 添加散点显示数据分布
        sns.stripplot(x='亚型', y='面积', data=plot_df, order=median_order,
                     color='black', alpha=0.5, size=3, jitter=True)
        
        plt.title(f'{feature}面积比较（气虚血瘀证亚型）', fontsize=14, fontweight='bold')
        plt.xlabel('亚型', fontsize=12)
        plt.ylabel('面积（像素）', fontsize=12)
        plt.xticks(rotation=45, ha='right', fontsize=11)
        plt.yticks(fontsize=11)
        
        # 添加网格
        plt.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        plt.tight_layout()
        
        # 保存图形
        output_path = os.path.join(output_dir, f'{feature}_面积箱线图.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  已保存{feature}面积箱线图: {output_path}")
        
        plt.show()

def create_color_heatmap(qi_xu_df, output_dir):
    """
    创建颜色比较热图
    """
    # 准备数据：每个亚型每个特征的平均L值
    heatmap_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
        
        if len(group) == 0:
            continue
        
        row_data = {'亚型': subtype}
        
        for feature in FEATURES:
            l_col = f'{feature}_L'
            if l_col in group.columns:
                # 只计算有特征的数据
                yn_col = f'{feature}_YN'
                has_feature = group[group[yn_col] == 1]
                l_values = has_feature[l_col].dropna()
                
                if len(l_values) > 0:
                    row_data[feature] = l_values.mean()
                else:
                    row_data[feature] = np.nan
            else:
                row_data[feature] = np.nan
        
        heatmap_data.append(row_data)
    
    if not heatmap_data:
        return
    
    heatmap_df = pd.DataFrame(heatmap_data)
    heatmap_df.set_index('亚型', inplace=True)
    
    # 创建热图
    plt.figure(figsize=(10, 6))
    
    # 使用seaborn绘制热图
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=0.5, linecolor='gray', cbar_kws={'label': '平均L值'})
    
    plt.title('气虚血瘀证亚型特征平均L值热图', fontsize=14, fontweight='bold')
    plt.xlabel('特征', fontsize=12)
    plt.ylabel('亚型', fontsize=12)
    
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, '特征平均L值热图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存颜色热图: {output_path}")
    
    plt.show()

def create_subtype_distribution_plot(qi_xu_df, output_dir):
    """
    创建亚型特征分布图
    """
    # 准备数据：每个亚型每个特征的出现数量
    distribution_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
        
        if len(group) == 0:
            continue
        
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                count = group[yn_col].sum()
                distribution_data.append({
                    '亚型': subtype,
                    '特征': feature,
                    '数量': count,
                    '出现率': count / len(group) * 100
                })
    
    if not distribution_data:
        return
    
    dist_df = pd.DataFrame(distribution_data)
    
    # 创建分组条形图
    plt.figure(figsize=(12, 8))
    
    # 设置位置
    x = np.arange(len(QI_XU_SUBTYPES))
    width = 0.15  # 每个条形的宽度
    
    # 为每个特征绘制条形
    for i, feature in enumerate(FEATURES):
        feature_data = dist_df[dist_df['特征'] == feature]
        values = []
        for subtype in QI_XU_SUBTYPES:
            subtype_data = feature_data[feature_data['亚型'] == subtype]
            if len(subtype_data) > 0:
                values.append(subtype_data['出现率'].values[0])
            else:
                values.append(0)
        
        plt.bar(x + i*width - width*2, values, width, label=feature)
    
    plt.xlabel('亚型', fontsize=12)
    plt.ylabel('出现率(%)', fontsize=12)
    plt.title('气虚血瘀证亚型特征分布', fontsize=14, fontweight='bold')
    plt.xticks(x, QI_XU_SUBTYPES, rotation=45, ha='right', fontsize=11)
    plt.legend(title='特征', fontsize=10, title_fontsize=11)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, '亚型特征分布图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存分布图: {output_path}")
    
    plt.show()

def create_three_line_table_for_publication(qi_xu_df, output_dir='qi_xu_analysis_output'):
    """
    创建论文用的三线表格
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成论文三线表格")
    print("="*60)
    
    # 创建三线表格数据
    three_line_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group = qi_xu_df[qi_xu_df['Syndrome_Type'] == subtype]
        
        if len(group) == 0:
            continue
        
        row = {
            '亚型': subtype,
            'n': len(group)
        }
        
        # 对于每个特征
        for feature in FEATURES:
            # 出现率
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence = group[yn_col].sum()
                rate = group[yn_col].mean() * 100
                row[f'{feature}_n(%)'] = f"{occurrence}({rate:.1f})"
            
            # 面积（中位数和IQR）
            area_col = f'{feature}_TotalArea'
            if area_col in group.columns:
                area_data = group[area_col].dropna()
                # 只保留有特征的数据
                area_data = area_data[area_data > 0]
                
                if len(area_data) > 0:
                    median_area = area_data.median()
                    q1 = area_data.quantile(0.25)
                    q3 = area_data.quantile(0.75)
                    iqr_area = q3 - q1
                    row[f'{feature}_面积'] = f"{median_area:.1f}({iqr_area:.1f})"
                else:
                    row[f'{feature}_面积'] = "-"
            
            # 颜色（L值，均值和标准差）
            l_col = f'{feature}_L'
            if l_col in group.columns:
                # 只计算有特征的数据
                has_feature = group[group[yn_col] == 1]
                l_data = has_feature[l_col].dropna()
                
                if len(l_data) > 0:
                    mean_l = l_data.mean()
                    std_l = l_data.std()
                    row[f'{feature}_L'] = f"{mean_l:.1f}±{std_l:.1f}"
                else:
                    row[f'{feature}_L'] = "-"
        
        three_line_data.append(row)
    
    three_line_df = pd.DataFrame(three_line_data)
    
    # 重新排列列顺序
    cols = ['亚型', 'n']
    for feature in FEATURES:
        cols.extend([f'{feature}_n(%)', f'{feature}_面积', f'{feature}_L'])
    
    three_line_df = three_line_df[cols]
    
    # 保存为Excel
    output_path = os.path.join(output_dir, '气虚血瘀证亚型三线表格.xlsx')
    three_line_df.to_excel(output_path, index=False)
    print(f"已保存三线表格: {output_path}")
    
    # 打印表格
    print("\n三线表格预览（可直接用于论文）:")
    print(three_line_df.to_string(index=False))
    
    return three_line_df

def perform_correlation_analysis(qi_xu_df):
    """
    执行相关性分析
    """
    print("\n" + "="*60)
    print("特征指标相关性分析")
    print("="*60)
    
    # 选择连续变量
    continuous_vars = []
    for feature in FEATURES:
        for suffix in ['TotalArea', 'L', 'A', 'B']:
            col_name = f'{feature}_{suffix}'
            if col_name in qi_xu_df.columns:
                continuous_vars.append(col_name)
    
    if not continuous_vars:
        print("警告: 未找到连续变量")
        return None
    
    # 提取数据
    corr_data = qi_xu_df[continuous_vars].dropna()
    
    if len(corr_data) < 3:
        print("警告: 数据量不足进行相关性分析")
        return None
    
    # 计算Spearman相关系数
    corr_matrix = corr_data.corr(method='spearman')
    
    print("Spearman相关系数矩阵:")
    print(corr_matrix.round(3))
    
    # 找出显著的相关性
    print("\n显著相关性 (|r| > 0.5):")
    significant_corrs = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_value = corr_matrix.iloc[i, j]
            if abs(corr_value) > 0.5:
                significant_corrs.append({
                    '变量1': corr_matrix.columns[i],
                    '变量2': corr_matrix.columns[j],
                    '相关系数': corr_value
                })
    
    if significant_corrs:
        for corr in significant_corrs:
            print(f"  {corr['变量1']} 与 {corr['变量2']}: r = {corr['相关系数']:.3f}")
    else:
        print("  未发现强相关性 (|r| > 0.5)")
    
    return corr_matrix

def main():
    """
    主函数
    """
    print("="*60)
    print("气虚血瘀证亚型详细统计分析系统")
    print("="*60)
    
    # 加载数据
    qi_xu_df = load_qi_xu_data()
    
    if qi_xu_df is None:
        return
    
    # 创建输出目录
    output_dir = 'qi_xu_analysis_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 详细描述性统计
    summary_df = create_detailed_summary(qi_xu_df)
    
    # 2. 特征出现频率分析
    freq_results = analyze_feature_frequency(qi_xu_df)
    
    # 3. 面积比较分析
    area_results = analyze_area_comparison(qi_xu_df)
    
    # 4. 颜色比较分析
    color_results = analyze_color_comparison(qi_xu_df)
    
    # 5. 相关性分析
    corr_matrix = perform_correlation_analysis(qi_xu_df)
    
    # 6. 创建比较图表
    create_comparison_plots(qi_xu_df, output_dir)
    
    # 7. 创建论文三线表格
    three_line_df = create_three_line_table_for_publication(qi_xu_df, output_dir)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"所有结果已保存到目录: {output_dir}")
    print("包含文件:")
    print("  1. 气虚血瘀证亚型详细统计.xlsx - 详细描述性统计")
    print("  2. 气虚血瘀证亚型三线表格.xlsx - 论文格式三线表")
    print("  3. 特征出现率雷达图.png - 雷达图")
    print("  4. 各特征面积箱线图.png - 面积比较")
    print("  5. 特征平均L值热图.png - 颜色比较")
    print("  6. 亚型特征分布图.png - 分布图")
    
    print("\n统计分析总结:")
    
    # 统计显著结果
    significant_features = []
    for feature, result in freq_results.items():
        if result['significant']:
            significant_features.append(feature)
    
    if significant_features:
        print(f"  1. 出现率有显著差异的特征: {', '.join(significant_features)}")
    else:
        print("  1. 所有特征出现率均无显著差异")
    
    significant_areas = []
    for feature, result in area_results.items():
        if result['significant']:
            significant_areas.append(feature)
    
    if significant_areas:
        print(f"  2. 面积有显著差异的特征: {', '.join(significant_areas)}")
    else:
        print("  2. 所有特征面积均无显著差异")
    
    print("\n研究建议:")
    print("  1. 频数分析: 使用卡方检验或Fisher精确检验")
    print("  2. 面积/颜色分析: 使用Kruskal-Wallis检验（非参数）")
    print("  3. 样本量差异: 某些亚型样本量较小，解释结果需谨慎")
    print("  4. 临床意义: 结合中医理论解释统计结果")
    print("  5. 进一步研究: 可考虑多因素分析或机器学习方法")

if __name__ == "__main__":
    main()
