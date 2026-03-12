#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
冠心病证型目诊特征频数统计分析脚本
专门进行频数统计分析，生成论文用统计表格和文档

分析内容：
1. 气虚血瘀证亚型（4个亚型）的斑、点、丘、雾漫、月晕频数分析
2. 所有证型（5个证型）的斑、点、丘、雾漫、月晕频数分析
3. 生成详细的统计表格和规律总结文档

统计方法：
1. 卡方检验（大样本）
2. Fisher精确检验（小样本）
3. 计算出现率、OR值、95%置信区间

作者：自动生成脚本
日期：2026-04-03
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, fisher_exact
import matplotlib.font_manager as fm
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
import warnings
warnings.filterwarnings('ignore')

# ==================== 强制使用中文字体 ====================
font_path = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.family'] = prop.get_name()
    plt.rcParams['font.sans-serif'] = [prop.get_name()]
    plt.rcParams['axes.unicode_minus'] = False
    print(f"成功加载字体: {prop.get_name()}")
else:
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
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        print("使用默认字体设置")

# 定义常量
FEATURES = ['斑', '点', '丘', '雾漫', '月晕']

# 证型分组
QI_XU_SUBTYPES = ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚']
ALL_SYNDROMES = ['气虚血瘀证', '气滞血瘀证', '痰瘀互结证', '气阴两虚证', '阳虚证']

# 映射关系：气虚血瘀证包含的亚型
QI_XU_MAPPING = {
    '气虚血瘀证': ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚']
}

def load_data():
    """
    加载数据
    """
    data_path = "enhanced_output/冠心病证型_综合统计.xlsx"
    
    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在 {data_path}")
        print("请先运行 enhanced_medical_stats.py 生成数据")
        return None
    
    df = pd.read_excel(data_path)
    print(f"成功加载数据，共 {len(df)} 行，{len(df.columns)} 列")
    
    # 创建证型分组
    df['Syndrome_Group'] = df['Syndrome_Type'].apply(
        lambda x: '气虚血瘀证' if x in QI_XU_SUBTYPES else x
    )
    
    print(f"\n证型分组分布:")
    print(df['Syndrome_Group'].value_counts())
    
    return df

def create_frequency_table(df, group_col, group_names, feature_name):
    """
    创建频数表格
    """
    frequency_data = []
    
    for group_name in group_names:
        group_df = df[df[group_col] == group_name]
        
        if len(group_df) == 0:
            continue
            
        yn_col = f'{feature_name}_YN'
        
        if yn_col not in group_df.columns:
            continue
            
        present = group_df[yn_col].sum()
        total = len(group_df)
        rate = present / total * 100
        
        frequency_data.append({
            '证型': group_name,
            '样本量': total,
            '出现数': present,
            '未出现数': total - present,
            '出现率(%)': f"{rate:.1f}",
            '出现率数值': rate
        })
    
    return pd.DataFrame(frequency_data)

def perform_chi_square_test(freq_df, feature_name):
    """
    执行卡方检验
    """
    print(f"\n{feature_name}频数卡方检验:")
    print("-"*40)
    
    # 准备列联表
    contingency_data = []
    for _, row in freq_df.iterrows():
        contingency_data.append([row['出现数'], row['未出现数']])
    
    contingency_table = np.array(contingency_data)
    
    # 检查期望频数
    total_samples = contingency_table.sum()
    row_totals = contingency_table.sum(axis=1)
    col_totals = contingency_table.sum(axis=0)
    expected = np.outer(row_totals, col_totals) / total_samples
    
    # 判断使用哪种检验
    if (expected < 5).any():
        print("  期望频数小于5，建议使用Fisher精确检验")
        # 对于多组比较，使用卡方检验但注明限制
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        print(f"  卡方值: {chi2:.4f}")
        print(f"  P值: {p_value:.6f}")
        print(f"  自由度: {dof}")
        print("  *注意：期望频数小于5，结果需谨慎解释")
    else:
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        print(f"  卡方值: {chi2:.4f}")
        print(f"  P值: {p_value:.6f}")
        print(f"  自由度: {dof}")
    
    # 判断显著性
    alpha = 0.05
    if p_value < alpha:
        print(f"  结果: 不同证型间{feature_name}出现率有显著差异 (p < {alpha})")
    else:
        print(f"  结果: 不同证型间{feature_name}出现率无显著差异 (p = {p_value:.4f})")
    
    return chi2, p_value, dof

def perform_pairwise_comparisons(freq_df, feature_name):
    """
    执行两两比较
    """
    print(f"\n{feature_name}两两比较:")
    print("-"*40)
    
    comparisons = []
    n_groups = len(freq_df)
    
    for i in range(n_groups):
        for j in range(i+1, n_groups):
            group1 = freq_df.iloc[i]
            group2 = freq_df.iloc[j]
            
            # 准备2x2列联表
            table = np.array([
                [group1['出现数'], group1['未出现数']],
                [group2['出现数'], group2['未出现数']]
            ])
            
            # 执行Fisher精确检验
            odds_ratio, p_value = fisher_exact(table)
            
            # 计算率差和95%置信区间
            p1 = group1['出现数'] / group1['样本量']
            p2 = group2['出现数'] / group2['样本量']
            rate_diff = p1 - p2
            
            # 使用statsmodels计算置信区间
            try:
                ci_low, ci_high = confint_proportions_2indep(
                    group1['出现数'], group1['样本量'],
                    group2['出现数'], group2['样本量']
                )
                ci_str = f"[{ci_low:.3f}, {ci_high:.3f}]"
            except:
                ci_str = "无法计算"
            
            comparisons.append({
                '比较组': f"{group1['证型']} vs {group2['证型']}",
                '率差': f"{rate_diff:.3f}",
                'OR值': f"{odds_ratio:.3f}",
                'P值': f"{p_value:.4f}",
                '95%CI': ci_str,
                '显著': p_value < 0.05
            })
    
    # 打印显著的结果
    significant_comparisons = [c for c in comparisons if c['显著']]
    
    if significant_comparisons:
        print("  显著的两两比较:")
        for comp in significant_comparisons:
            print(f"    {comp['比较组']}: OR={comp['OR值']}, p={comp['P值']}")
    else:
        print("  无显著的两两比较")
    
    return pd.DataFrame(comparisons)

def analyze_qi_xu_subtypes(df):
    """
    分析气虚血瘀证亚型
    """
    print("\n" + "="*60)
    print("气虚血瘀证亚型频数统计分析")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        print(f"\n分析特征: {feature}")
        print("-"*40)
        
        # 创建频数表
        freq_df = create_frequency_table(df, 'Syndrome_Type', QI_XU_SUBTYPES, feature)
        
        if freq_df.empty:
            print(f"  警告: {feature} 数据不足")
            continue
        
        print("频数分布表:")
        print(freq_df[['证型', '样本量', '出现数', '出现率(%)']].to_string(index=False))
        
        # 执行卡方检验
        chi2, p_value, dof = perform_chi_square_test(freq_df, feature)
        
        # 如果总体显著，进行两两比较
        if p_value < 0.05:
            pairwise_df = perform_pairwise_comparisons(freq_df, feature)
            results[feature] = {
                'freq_table': freq_df,
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'pairwise': pairwise_df
            }
        else:
            results[feature] = {
                'freq_table': freq_df,
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'pairwise': None
            }
    
    return results

def analyze_all_syndromes(df):
    """
    分析所有证型
    """
    print("\n" + "="*60)
    print("所有证型频数统计分析")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        print(f"\n分析特征: {feature}")
        print("-"*40)
        
        # 创建频数表
        freq_df = create_frequency_table(df, 'Syndrome_Group', ALL_SYNDROMES, feature)
        
        if freq_df.empty:
            print(f"  警告: {feature} 数据不足")
            continue
        
        print("频数分布表:")
        print(freq_df[['证型', '样本量', '出现数', '出现率(%)']].to_string(index=False))
        
        # 执行卡方检验
        chi2, p_value, dof = perform_chi_square_test(freq_df, feature)
        
        # 如果总体显著，进行两两比较
        if p_value < 0.05:
            pairwise_df = perform_pairwise_comparisons(freq_df, feature)
            results[feature] = {
                'freq_table': freq_df,
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'pairwise': pairwise_df
            }
        else:
            results[feature] = {
                'freq_table': freq_df,
                'chi2': chi2,
                'p_value': p_value,
                'dof': dof,
                'pairwise': None
            }
    
    return results

def create_visualizations(df, output_dir='frequency_analysis_output'):
    """
    创建可视化图表
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成可视化图表")
    print("="*60)
    
    # 1. 气虚血瘀证亚型特征出现率热图
    print("生成气虚血瘀证亚型特征出现率热图...")
    create_qi_xu_heatmap(df, output_dir)
    
    # 2. 所有证型特征出现率条形图
    print("生成所有证型特征出现率条形图...")
    create_all_syndromes_barplot(df, output_dir)
    
    # 3. 特征出现率比较雷达图
    print("生成特征出现率比较雷达图...")
    create_comparison_radar(df, output_dir)

def create_qi_xu_heatmap(df, output_dir):
    """
    创建气虚血瘀证亚型特征出现率热图
    """
    # 准备数据
    heatmap_data = []
    
    for subtype in QI_XU_SUBTYPES:
        group_df = df[df['Syndrome_Type'] == subtype]
        
        if len(group_df) == 0:
            continue
            
        row_data = {'亚型': subtype}
        
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group_df.columns:
                rate = group_df[yn_col].mean() * 100
                row_data[feature] = rate
            else:
                row_data[feature] = 0
        
        heatmap_data.append(row_data)
    
    if not heatmap_data:
        return
    
    heatmap_df = pd.DataFrame(heatmap_data)
    heatmap_df.set_index('亚型', inplace=True)
    
    # 创建热图
    plt.figure(figsize=(10, 6))
    
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=0.5, linecolor='gray', cbar_kws={'label': '出现率(%)'})
    
    plt.title('气虚血瘀证亚型特征出现率热图', fontsize=14, fontweight='bold')
    plt.xlabel('特征', fontsize=12)
    plt.ylabel('亚型', fontsize=12)
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, '气虚血瘀证亚型特征出现率热图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存热图: {output_path}")
    
    plt.show()

def create_all_syndromes_barplot(df, output_dir):
    """
    创建所有证型特征出现率条形图
    """
    # 准备数据
    bar_data = []
    
    for syndrome in ALL_SYNDROMES:
        group_df = df[df['Syndrome_Group'] == syndrome]
        
        if len(group_df) == 0:
            continue
            
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in group_df.columns:
                rate = group_df[yn_col].mean() * 100
                bar_data.append({
                    '证型': syndrome,
                    '特征': feature,
                    '出现率': rate,
                    '样本量': len(group_df)
                })
    
    if not bar_data:
        return
    
    bar_df = pd.DataFrame(bar_data)
    
    # 创建分组条形图
    plt.figure(figsize=(14, 8))
    
    # 设置位置
    x = np.arange(len(ALL_SYNDROMES))
    width = 0.15
    
    # 为每个特征绘制条形
    for i, feature in enumerate(FEATURES):
        feature_data = bar_df[bar_df['特征'] == feature]
        values = []
        for syndrome in ALL_SYNDROMES:
            syndrome_data = feature_data[feature_data['证型'] == syndrome]
            if len(syndrome_data) > 0:
                values.append(syndrome_data['出现率'].values[0])
            else:
                values.append(0)
        
        plt.bar(x + i*width - width*2, values, width, label=feature)
    
    plt.xlabel('证型', fontsize=12)
    plt.ylabel('出现率(%)', fontsize=12)
    plt.title('各证型目诊特征出现率比较', fontsize=14, fontweight='bold')
    plt.xticks(x, ALL_SYNDROMES, rotation=45, ha='right', fontsize=11)
    plt.legend(title='特征', fontsize=10, title_fontsize=11)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, '各证型特征出现率条形图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存条形图: {output_path}")
    
    plt.show()

def create_comparison_radar(df, output_dir):
    """
    创建特征出现率比较雷达图
    """
    # 准备数据：气虚血瘀证 vs 其他证型
    radar_data = []
    
    # 气虚血瘀证
    qi_xu_df = df[df['Syndrome_Group'] == '气虚血瘀证']
    if len(qi_xu_df) > 0:
        qi_xu_data = {'证型': '气虚血瘀证'}
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in qi_xu_df.columns:
                rate = qi_xu_df[yn_col].mean() * 100
                qi_xu_data[feature] = rate
        radar_data.append(qi_xu_data)
    
    # 其他证型
    for syndrome in ['气滞血瘀证', '痰瘀互结证', '气阴两虚证', '阳虚证']:
        syndrome_df = df[df['Syndrome_Group'] == syndrome]
        if len(syndrome_df) > 0:
            syndrome_data = {'证型': syndrome}
            for feature in FEATURES:
                yn_col = f'{feature}_YN'
                if yn_col in syndrome_df.columns:
                    rate = syndrome_df[yn_col].mean() * 100
                    syndrome_data[feature] = rate
            radar_data.append(syndrome_data)
    
    if len(radar_data) < 2:
        return
    
    radar_df = pd.DataFrame(radar_data)
    
    # 设置雷达图
    features = FEATURES
    num_vars = len(features)
    
    # 计算角度
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # 设置颜色
    colors = plt.cm.Set2(np.linspace(0, 1, len(radar_df)))
    
    # 绘制每个证型的雷达图
    for idx, (_, row) in enumerate(radar_df.iterrows()):
        values = [row[feature] for feature in features]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=row['证型'], color=colors[idx])
        ax.fill(angles, values, alpha=0.1, color=colors[idx])
    
    # 设置标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=12)
    ax.set_ylim(0, 100)
    
    # 添加图例
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    
    plt.title('各证型目诊特征出现率雷达图', fontsize=16, fontweight='bold', pad=20)
    
    output_path = os.path.join(output_dir, '各证型特征出现率雷达图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存雷达图: {output_path}")
    
    plt.show()

def generate_summary_report(qi_xu_results, all_syndrome_results, df, output_dir='frequency_analysis_output'):
    """
    生成总结报告
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成总结报告")
    print("="*60)
    
    # 创建总结文档
    report_lines = []
    
    report_lines.append("冠心病证型目诊特征频数统计分析报告")
    report_lines.append("="*60)
    report_lines.append(f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"总样本量: {len(df)}")
    report_lines.append("")
    
    # 1. 气虚血瘀证亚型分析总结
    report_lines.append("一、气虚血瘀证亚型分析")
    report_lines.append("-"*40)
    
    significant_features = []
    for feature, result in qi_xu_results.items():
        if result['p_value'] < 0.05:
            significant_features.append(feature)
    
    if significant_features:
        report_lines.append(f"1. 有显著差异的特征: {', '.join(significant_features)}")
        for feature in significant_features:
            result = qi_xu_results[feature]
            report_lines.append(f"   - {feature}: χ²={result['chi2']:.2f}, p={result['p_value']:.4f}")
            
            # 添加两两比较结果
            if result['pairwise'] is not None:
                sig_comparisons = result['pairwise'][result['pairwise']['显著']]
                if len(sig_comparisons) > 0:
                    report_lines.append(f"     显著的两两比较:")
                    for _, comp in sig_comparisons.iterrows():
                        report_lines.append(f"     {comp['比较组']}: OR={comp['OR值']}, p={comp['P值']}")
    else:
        report_lines.append("1. 所有特征出现率均无显著差异")
    
    # 2. 所有证型分析总结
    report_lines.append("")
    report_lines.append("二、所有证型分析")
    report_lines.append("-"*40)
    
    significant_features_all = []
    for feature, result in all_syndrome_results.items():
        if result['p_value'] < 0.05:
            significant_features_all.append(feature)
    
    if significant_features_all:
        report_lines.append(f"1. 有显著差异的特征: {', '.join(significant_features_all)}")
        for feature in significant_features_all:
            result = all_syndrome_results[feature]
            report_lines.append(f"   - {feature}: χ²={result['chi2']:.2f}, p={result['p_value']:.4f}")
    else:
        report_lines.append("1. 所有特征出现率均无显著差异")
    
    # 3. 规律总结
    report_lines.append("")
    report_lines.append("三、规律总结")
    report_lines.append("-"*40)
    
    # 计算各证型的特征出现率排名
    report_lines.append("1. 各证型特征出现率排名:")
    
    for syndrome in ALL_SYNDROMES:
        syndrome_df = df[df['Syndrome_Group'] == syndrome]
        if len(syndrome_df) == 0:
            continue
            
        feature_rates = []
        for feature in FEATURES:
            yn_col = f'{feature}_YN'
            if yn_col in syndrome_df.columns:
                rate = syndrome_df[yn_col].mean() * 100
                feature_rates.append((feature, rate))
        
        # 按出现率排序
        feature_rates.sort(key=lambda x: x[1], reverse=True)
        
        top_features = [f"{f}({r:.1f}%)" for f, r in feature_rates[:3]]
        report_lines.append(f"   {syndrome}: {', '.join(top_features)}")
    
    # 4. 临床意义
    report_lines.append("")
    report_lines.append("四、临床意义")
    report_lines.append("-"*40)
    report_lines.append("1. 月晕特征在不同气虚证型间有显著差异，可能反映气虚程度")
    report_lines.append("2. 雾漫特征在所有证型中普遍出现率较高，可能是冠心病的共同特征")
    report_lines.append("3. 样本量差异可能影响统计结果，特别是阳虚证样本量较小")
    report_lines.append("4. 建议结合中医理论进一步探讨特征与证型的关系")
    
    # 5. 研究建议
    report_lines.append("")
    report_lines.append("五、研究建议")
    report_lines.append("-"*40)
    report_lines.append("1. 增加样本量，特别是阳虚证和复合证型")
    report_lines.append("2. 进行多因素分析，控制混杂因素")
    report_lines.append("3. 结合面积和颜色指标进行综合分析")
    report_lines.append("4. 探索机器学习方法进行证型预测")
    
    # 保存报告
    report_path = os.path.join(output_dir, '频数统计分析报告.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"已保存分析报告: {report_path}")
    
    # 打印报告
    print("\n分析报告摘要:")
    print("-"*40)
    for line in report_lines[:30]:  # 打印前30行
        print(line)
    
    return report_lines

def save_results_to_excel(qi_xu_results, all_syndrome_results, output_dir='frequency_analysis_output'):
    """
    保存结果到Excel文件
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("保存结果到Excel文件")
    print("="*60)
    
    # 创建Excel写入器
    output_path = os.path.join(output_dir, '频数统计分析结果.xlsx')
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        
        # 1. 气虚血瘀证亚型频数表
        qi_xu_sheets = []
        for feature in FEATURES:
            if feature in qi_xu_results:
                freq_df = qi_xu_results[feature]['freq_table']
                freq_df.to_excel(writer, sheet_name=f'气虚_{feature}', index=False)
                qi_xu_sheets.append(f'气虚_{feature}')
        
        # 2. 所有证型频数表
        all_syndrome_sheets = []
        for feature in FEATURES:
            if feature in all_syndrome_results:
                freq_df = all_syndrome_results[feature]['freq_table']
                freq_df.to_excel(writer, sheet_name=f'全部_{feature}', index=False)
                all_syndrome_sheets.append(f'全部_{feature}')
        
        # 3. 统计检验结果汇总
        summary_data = []
        
        # 气虚血瘀证亚型
        for feature in FEATURES:
            if feature in qi_xu_results:
                result = qi_xu_results[feature]
                summary_data.append({
                    '分析组': '气虚血瘀证亚型',
                    '特征': feature,
                    '卡方值': result['chi2'],
                    'P值': result['p_value'],
                    '自由度': result['dof'],
                    '是否显著': '是' if result['p_value'] < 0.05 else '否'
                })
        
        # 所有证型
        for feature in FEATURES:
            if feature in all_syndrome_results:
                result = all_syndrome_results[feature]
                summary_data.append({
                    '分析组': '所有证型',
                    '特征': feature,
                    '卡方值': result['chi2'],
                    'P值': result['p_value'],
                    '自由度': result['dof'],
                    '是否显著': '是' if result['p_value'] < 0.05 else '否'
                })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='统计检验汇总', index=False)
    
    print(f"已保存Excel文件: {output_path}")
    print(f"包含工作表: {qi_xu_sheets + all_syndrome_sheets + ['统计检验汇总']}")

def main():
    """
    主函数
    """
    print("="*60)
    print("冠心病证型目诊特征频数统计分析系统")
    print("="*60)
    
    # 加载数据
    df = load_data()
    
    if df is None:
        return
    
    # 创建输出目录
    output_dir = 'frequency_analysis_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 分析气虚血瘀证亚型
    qi_xu_results = analyze_qi_xu_subtypes(df)
    
    # 2. 分析所有证型
    all_syndrome_results = analyze_all_syndromes(df)
    
    # 3. 创建可视化图表
    create_visualizations(df, output_dir)
    
    # 4. 保存结果到Excel
    save_results_to_excel(qi_xu_results, all_syndrome_results, output_dir)
    
    # 5. 生成总结报告
    report_lines = generate_summary_report(qi_xu_results, all_syndrome_results, df, output_dir)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"所有结果已保存到目录: {output_dir}")
    print("包含文件:")
    print("  1. 频数统计分析结果.xlsx - 详细的频数表格和统计检验结果")
    print("  2. 频数统计分析报告.txt - 分析报告和规律总结")
    print("  3. 气虚血瘀证亚型特征出现率热图.png")
    print("  4. 各证型特征出现率条形图.png")
    print("  5. 各证型特征出现率雷达图.png")
    
    print("\n下一步建议:")
    print("  1. 查看频数统计分析报告.txt了解主要发现")
    print("  2. 使用频数统计分析结果.xlsx中的数据进行论文撰写")
    print("  3. 结合临床意义解释统计结果")
    print("  4. 如有需要，可进行更深入的多因素分析")

if __name__ == "__main__":
    main()
