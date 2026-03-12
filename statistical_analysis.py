#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
冠心病目诊特征统计分析脚本
模拟SPSS进行统计分析，生成结果图和三线表格

功能：
1. 读取之前生成的统计分析数据
2. 进行多组比较统计分析
3. 生成统计图表
4. 输出可复制的三线表格

统计方法：
1. 卡方检验 - 特征出现率比较
2. Kruskal-Wallis检验 - 特征数量、面积、颜色比较
3. 方差分析 - 连续变量比较（如满足条件）
4. 相关性分析 - 特征指标间关系

作者：自动生成脚本
日期：2026-04-03
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, kruskal, f_oneway, spearmanr, shapiro, levene
from statsmodels.stats.multicomp import pairwise_tukeyhsd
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
SYNDROME_GROUPS = {
    '气虚血瘀证亚型': ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚'],
    '其他证型': ['痰瘀互结证', '气滞血瘀证', '气阴两虚证', '阳虚证']
}

def load_data():
    """
    加载分析数据
    """
    data_path = "enhanced_output/冠心病证型_综合统计.xlsx"
    
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在 {data_path}")
        print("请先运行 enhanced_medical_stats.py 生成数据")
        return None
    
    df = pd.read_excel(data_path)
    print(f"成功加载数据，共 {len(df)} 行，{len(df.columns)} 列")
    print(f"证型分布:")
    print(df['Syndrome_Type'].value_counts())
    
    return df

def create_summary_statistics(df):
    """
    创建描述性统计表格
    """
    print("\n" + "="*60)
    print("描述性统计分析")
    print("="*60)
    
    summary_data = []
    
    # 按证型分组
    for syndrome_type, group in df.groupby('Syndrome_Type'):
        row = {'证型': syndrome_type, '样本量': len(group)}
        
        # 计算每个特征的出现率
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence_rate = group[yn_col].mean() * 100  # 转换为百分比
                row[f'{feature}_出现率(%)'] = f"{occurrence_rate:.1f}"
        
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    
    # 重新排列列顺序
    cols = ['证型', '样本量'] + [f'{f}_出现率(%)' for f in FEATURES]
    summary_df = summary_df[cols]
    
    print("各证型特征出现率统计:")
    print(summary_df.to_string(index=False))
    
    return summary_df

def chi_square_test_for_features(df, feature_name):
    """
    对特定特征进行卡方检验
    """
    print(f"\n卡方检验 - {feature_name}出现率比较")
    print("-"*40)
    
    # 准备列联表
    contingency_data = []
    syndrome_types = df['Syndrome_Type'].unique()
    
    for syndrome in syndrome_types:
        group = df[df['Syndrome_Type'] == syndrome]
        yn_col = f'{feature_name}_YN'
        
        if yn_col in group.columns:
            present = group[yn_col].sum()
            absent = len(group) - present
            contingency_data.append([present, absent])
        else:
            print(f"警告: {yn_col} 列不存在于数据中")
            return None
    
    # 创建列联表
    contingency_table = np.array(contingency_data)
    
    # 执行卡方检验
    chi2, p, dof, expected = chi2_contingency(contingency_table)
    
    print(f"卡方值: {chi2:.4f}")
    print(f"P值: {p:.6f}")
    print(f"自由度: {dof}")
    
    # 判断显著性
    alpha = 0.05
    if p < alpha:
        print(f"结果: 不同证型间{feature_name}出现率有显著差异 (p < {alpha})")
        
        # 计算各组的出现率
        print("\n各证型出现率:")
        for i, syndrome in enumerate(syndrome_types):
            total = contingency_table[i].sum()
            rate = contingency_table[i, 0] / total * 100
            print(f"  {syndrome}: {contingency_table[i, 0]}/{total} ({rate:.1f}%)")
    else:
        print(f"结果: 不同证型间{feature_name}出现率无显著差异 (p = {p:.4f})")
    
    return chi2, p, dof

def kruskal_wallis_test_for_continuous(df, variable_name, group_col='Syndrome_Type'):
    """
    对连续变量进行Kruskal-Wallis检验
    """
    print(f"\nKruskal-Wallis检验 - {variable_name}比较")
    print("-"*40)
    
    # 准备数据
    groups = []
    group_labels = []
    
    for syndrome in df[group_col].unique():
        group_data = df[df[group_col] == syndrome][variable_name]
        # 移除NaN值
        group_data = group_data.dropna()
        if len(group_data) > 0:
            groups.append(group_data)
            group_labels.append(syndrome)
    
    if len(groups) < 2:
        print(f"警告: 分组数量不足，无法进行检验")
        return None
    
    # 执行Kruskal-Wallis检验
    try:
        h_stat, p_value = kruskal(*groups)
        
        print(f"H统计量: {h_stat:.4f}")
        print(f"P值: {p_value:.6f}")
        
        # 判断显著性
        alpha = 0.05
        if p_value < alpha:
            print(f"结果: 不同证型间{variable_name}有显著差异 (p < {alpha})")
            
            # 计算描述性统计
            print("\n各证型描述性统计:")
            for i, label in enumerate(group_labels):
                data = groups[i]
                print(f"  {label}: n={len(data)}, 中位数={data.median():.2f}, "
                      f"均值±标准差={data.mean():.2f}±{data.std():.2f}, "
                      f"范围=[{data.min():.2f}, {data.max():.2f}]")
        else:
            print(f"结果: 不同证型间{variable_name}无显著差异 (p = {p_value:.4f})")
        
        return h_stat, p_value, group_labels, groups
        
    except Exception as e:
        print(f"Kruskal-Wallis检验出错: {e}")
        return None

def anova_test_for_continuous(df, variable_name, group_col='Syndrome_Type'):
    """
    对连续变量进行方差分析
    """
    print(f"\n方差分析(ANOVA) - {variable_name}比较")
    print("-"*40)
    
    # 准备数据
    groups = []
    group_labels = []
    
    for syndrome in df[group_col].unique():
        group_data = df[df[group_col] == syndrome][variable_name]
        # 移除NaN值
        group_data = group_data.dropna()
        if len(group_data) > 0:
            groups.append(group_data.values)
            group_labels.append(syndrome)
    
    if len(groups) < 2:
        print(f"警告: 分组数量不足，无法进行检验")
        return None
    
    # 检查正态性
    print("正态性检验(Shapiro-Wilk):")
    all_normal = True
    for i, data in enumerate(groups):
        if len(data) >= 3 and len(data) <= 5000:  # Shapiro检验的样本量限制
            w_stat, p_norm = shapiro(data)
            is_normal = p_norm > 0.05
            print(f"  {group_labels[i]}: W={w_stat:.4f}, p={p_norm:.4f}, "
                  f"{'正态' if is_normal else '非正态'}")
            if not is_normal:
                all_normal = False
    
    # 检查方差齐性
    print("\n方差齐性检验(Levene):")
    levene_stat, p_levene = levene(*groups)
    equal_var = p_levene > 0.05
    print(f"  Levene统计量: {levene_stat:.4f}, p={p_levene:.4f}, "
          f"{'方差齐' if equal_var else '方差不齐'}")
    
    # 执行方差分析
    try:
        f_stat, p_value = f_oneway(*groups)
        
        print(f"\nF统计量: {f_stat:.4f}")
        print(f"P值: {p_value:.6f}")
        
        # 判断显著性
        alpha = 0.05
        if p_value < alpha:
            print(f"结果: 不同证型间{variable_name}有显著差异 (p < {alpha})")
            
            # 如果满足条件，进行Tukey事后检验
            if all_normal and equal_var and len(groups) > 2:
                print("\nTukey HSD事后检验:")
                # 准备数据
                all_data = []
                all_labels = []
                for i, data in enumerate(groups):
                    all_data.extend(data)
                    all_labels.extend([group_labels[i]] * len(data))
                
                tukey_result = pairwise_tukeyhsd(all_data, all_labels, alpha=0.05)
                print(tukey_result)
        else:
            print(f"结果: 不同证型间{variable_name}无显著差异 (p = {p_value:.4f})")
        
        return f_stat, p_value, group_labels, groups
        
    except Exception as e:
        print(f"方差分析出错: {e}")
        return None

def create_feature_occurrence_plot(df, output_dir='statistical_output'):
    """
    创建特征出现率条形图
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算每个证型每个特征的出现率
    occurrence_data = []
    
    for syndrome_type, group in df.groupby('Syndrome_Type'):
        row = {'证型': syndrome_type, '样本量': len(group)}
        
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence_rate = group[yn_col].mean() * 100
                row[feature] = occurrence_rate
        
        occurrence_data.append(row)
    
    occurrence_df = pd.DataFrame(occurrence_data)
    
    # 创建图形
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, feature in enumerate(FEATURES):
        if i < len(axes):
            ax = axes[i]
            
            # 按出现率排序
            sorted_df = occurrence_df.sort_values(by=feature, ascending=False)
            
            # 创建条形图
            bars = ax.bar(range(len(sorted_df)), sorted_df[feature], 
                         color=plt.cm.Set3(np.arange(len(sorted_df))/len(sorted_df)))
            
            ax.set_title(f'{feature}出现率比较', fontsize=14, fontweight='bold')
            ax.set_xlabel('证型', fontsize=12)
            ax.set_ylabel('出现率(%)', fontsize=12)
            ax.set_xticks(range(len(sorted_df)))
            ax.set_xticklabels(sorted_df['证型'], rotation=45, ha='right', fontsize=10)
            
            # 在条形上添加数值
            for j, (idx, row) in enumerate(sorted_df.iterrows()):
                ax.text(j, row[feature] + 0.5, f'{row[feature]:.1f}%', 
                       ha='center', va='bottom', fontsize=9)
    
    # 最后一个子图显示样本量
    if len(FEATURES) < len(axes):
        ax = axes[len(FEATURES)]
        sorted_df = occurrence_df.sort_values(by='样本量', ascending=False)
        bars = ax.bar(range(len(sorted_df)), sorted_df['样本量'],
                     color=plt.cm.Set3(np.arange(len(sorted_df))/len(sorted_df)))
        ax.set_title('各证型样本量', fontsize=14, fontweight='bold')
        ax.set_xlabel('证型', fontsize=12)
        ax.set_ylabel('样本量', fontsize=12)
        ax.set_xticks(range(len(sorted_df)))
        ax.set_xticklabels(sorted_df['证型'], rotation=45, ha='right', fontsize=10)
        
        # 在条形上添加数值
        for j, (idx, row) in enumerate(sorted_df.iterrows()):
            ax.text(j, row['样本量'] + 0.5, f'{row["样本量"]}', 
                   ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('冠心病各证型目诊特征出现率比较', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, '特征出现率比较图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n已保存特征出现率比较图: {output_path}")
    
    plt.show()
    
    return occurrence_df

def create_boxplot_for_continuous_variables(df, variable_name, output_dir='statistical_output'):
    """
    创建连续变量的箱线图
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 准备数据
    plot_data = []
    for syndrome_type, group in df.groupby('Syndrome_Type'):
        values = group[variable_name].dropna()
        if len(values) > 0:
            for value in values:
                plot_data.append({'证型': syndrome_type, '值': value})
    
    plot_df = pd.DataFrame(plot_data)
    
    if plot_df.empty:
        print(f"警告: {variable_name} 无有效数据")
        return None
    
    # 创建图形
    plt.figure(figsize=(14, 8))
    
    # 按中位数排序
    median_order = plot_df.groupby('证型')['值'].median().sort_values(ascending=False).index
    
    # 创建箱线图
    ax = sns.boxplot(x='证型', y='值', data=plot_df, order=median_order,
                    palette='Set3', width=0.7)
    
    # 添加散点显示数据分布
    sns.stripplot(x='证型', y='值', data=plot_df, order=median_order,
                 color='black', alpha=0.5, size=3, jitter=True)
    
    plt.title(f'不同证型间{variable_name}比较', fontsize=16, fontweight='bold')
    plt.xlabel('证型', fontsize=14)
    plt.ylabel(variable_name, fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, f'{variable_name}_箱线图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"已保存箱线图: {output_path}")
    
    plt.show()
    
    return plot_df

def create_correlation_heatmap(df, output_dir='statistical_output'):
    """
    创建特征指标相关性热图
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 选择连续变量
    continuous_vars = []
    for feature in FEATURES:
        for suffix in ['TotalArea', 'AvgArea', 'L', 'A', 'B']:
            col_name = f'{feature}_{suffix}'
            if col_name in df.columns:
                continuous_vars.append(col_name)
    
    if not continuous_vars:
        print("警告: 未找到连续变量")
        return None
    
    # 提取数据
    corr_data = df[continuous_vars].dropna()
    
    if len(corr_data) < 3:
        print("警告: 数据量不足进行相关性分析")
        return None
    
    # 计算Spearman相关系数
    corr_matrix = corr_data.corr(method='spearman')
    
    # 创建热图
    plt.figure(figsize=(16, 12))
    
    # 创建掩码以隐藏上三角
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # 绘制热图
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    
    plt.title('目诊特征指标Spearman相关系数矩阵', fontsize=18, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    
    plt.tight_layout()
    
    # 保存图形
    output_path = os.path.join(output_dir, '特征指标相关性热图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"已保存相关性热图: {output_path}")
    
    plt.show()
    
    return corr_matrix

def create_three_line_table(df, output_dir='statistical_output'):
    """
    创建三线表格（论文常用格式）
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成三线表格")
    print("="*60)
    
    # 创建描述性统计三线表
    three_line_data = []
    
    for syndrome_type, group in df.groupby('Syndrome_Type'):
        row = {'证型': syndrome_type, 'n': len(group)}
        
        # 对于每个特征，计算出现率和描述性统计
        for feature in FEATURES:
            # 出现率
            yn_col = f'{feature}_YN'
            if yn_col in group.columns:
                occurrence = group[yn_col].sum()
                rate = group[yn_col].mean() * 100
                row[f'{feature}_出现数'] = occurrence
                row[f'{feature}_出现率(%)'] = f"{rate:.1f}"
            
            # 面积统计（如果存在）
            area_col = f'{feature}_TotalArea'
            if area_col in group.columns:
                area_data = group[area_col].dropna()
                if len(area_data) > 0:
                    median_area = area_data.median()
                    iqr_area = area_data.quantile(0.75) - area_data.quantile(0.25)
                    row[f'{feature}_面积中位数'] = f"{median_area:.1f}"
                    row[f'{feature}_面积IQR'] = f"{iqr_area:.1f}"
        
        three_line_data.append(row)
    
    three_line_df = pd.DataFrame(three_line_data)
    
    # 保存为Excel
    output_path = os.path.join(output_dir, '三线统计表格.xlsx')
    three_line_df.to_excel(output_path, index=False)
    print(f"已保存三线表格: {output_path}")
    
    # 打印表格
    print("\n三线表格预览:")
    print(three_line_df.to_string(index=False))
    
    return three_line_df

def perform_comprehensive_analysis(df):
    """
    执行全面的统计分析
    """
    print("\n" + "="*60)
    print("开始全面统计分析")
    print("="*60)
    
    # 1. 描述性统计
    summary_df = create_summary_statistics(df)
    
    # 2. 特征出现率卡方检验
    print("\n" + "="*60)
    print("特征出现率卡方检验")
    print("="*60)
    
    chi_results = {}
    for feature in FEATURES:
        result = chi_square_test_for_features(df, feature)
        if result:
            chi_results[feature] = result
    
    # 3. 连续变量分析
    print("\n" + "="*60)
    print("连续变量统计分析")
    print("="*60)
    
    # 分析每个特征的总面积
    for feature in FEATURES:
        area_col = f'{feature}_TotalArea'
        if area_col in df.columns:
            # 首先尝试Kruskal-Wallis检验（非参数）
            print(f"\n分析{feature}总面积:")
            kw_result = kruskal_wallis_test_for_continuous(df, area_col)
            
            # 如果数据量足够，也尝试ANOVA
            if kw_result and kw_result[1] < 0.05:  # 如果Kruskal-Wallis显著
                print(f"\n{feature}总面积方差分析:")
                anova_result = anova_test_for_continuous(df, area_col)
    
    # 4. 颜色指标分析
    print("\n" + "="*60)
    print("颜色指标(LAB)统计分析")
    print("="*60)
    
    for feature in FEATURES:
        for color_component in ['L', 'A', 'B']:
            color_col = f'{feature}_{color_component}'
            if color_col in df.columns:
                # 检查是否有非零数据
                color_data = df[color_col].dropna()
                if len(color_data) > 0 and color_data.mean() > 0:
                    print(f"\n分析{feature}_{color_component}:")
                    kw_result = kruskal_wallis_test_for_continuous(df, color_col)
    
    return summary_df, chi_results

def generate_final_report(df, output_dir='statistical_output'):
    """
    生成最终分析报告
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成最终分析报告")
    print("="*60)
    
    # 执行全面分析
    summary_df, chi_results = perform_comprehensive_analysis(df)
    
    # 生成图表
    print("\n" + "="*60)
    print("生成统计图表")
    print("="*60)
    
    # 1. 特征出现率图
    occurrence_df = create_feature_occurrence_plot(df, output_dir)
    
    # 2. 面积箱线图（示例：斑的总面积）
    if '斑_TotalArea' in df.columns:
        create_boxplot_for_continuous_variables(df, '斑_TotalArea', output_dir)
    
    # 3. 相关性热图
    corr_matrix = create_correlation_heatmap(df, output_dir)
    
    # 4. 三线表格
    three_line_df = create_three_line_table(df, output_dir)
    
    # 保存所有结果
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"所有结果已保存到目录: {output_dir}")
    print("包含文件:")
    print("  1. 特征出现率比较图.png")
    print("  2. 斑_TotalArea_箱线图.png")
    print("  3. 特征指标相关性热图.png")
    print("  4. 三线统计表格.xlsx")
    print("\n统计分析建议:")
    print("  1. 对于特征出现率比较：使用卡方检验")
    print("  2. 对于面积/颜色比较：使用Kruskal-Wallis检验（推荐）或ANOVA")
    print("  3. 对于相关性分析：使用Spearman相关系数")
    print("  4. 对于事后比较：使用Dunn检验（非参数）或Tukey HSD（参数）")
    
    return {
        'summary': summary_df,
        'occurrence': occurrence_df,
        'correlation': corr_matrix,
        'three_line': three_line_df
    }

def main():
    """
    主函数
    """
    print("="*60)
    print("冠心病目诊特征统计分析系统")
    print("="*60)
    
    # 加载数据
    df = load_data()
    
    if df is None:
        return
    
    # 生成最终报告
    results = generate_final_report(df)
    
    print("\n" + "="*60)
    print("统计分析完成！")
    print("="*60)
    print("下一步建议:")
    print("1. 检查生成的图表和表格")
    print("2. 根据统计结果撰写论文")
    print("3. 对于显著差异的特征，进行深入分析")
    print("4. 考虑样本量差异，谨慎解释结果")
    print("\n注意事项:")
    print("- 样本量不同是常见情况，使用适当的统计方法")
    print("- 非参数检验对样本量差异更稳健")
    print("- 考虑进行多重比较校正")
    print("- 结合临床意义解释统计结果")

if __name__ == "__main__":
    main()
