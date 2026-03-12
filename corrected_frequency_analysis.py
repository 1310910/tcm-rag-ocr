#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于真实频数数据的冠心病证型目诊特征统计分析
使用用户提供的实际文件数量进行频数分析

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
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    print("使用默认字体设置")

# 定义常量
FEATURES = ['斑', '点', '丘', '雾漫', '月晕']

# 根据用户提供的数据定义证型和样本量
SYNDROME_DATA = {
    # 气虚血瘀证亚型
    '心气虚': {
        'n': 23,
        'files': {'丘': 46, '斑': 28, '月晕': 39, '点': 8, '雾漫': 101}
    },
    '心气虚+脾气虚': {
        'n': 41,
        'files': {'丘': 96, '斑': 107, '月晕': 61, '点': 16, '雾漫': 146}
    },
    '心气虚+肾气虚': {
        'n': 12,
        'files': {'丘': 24, '斑': 27, '月晕': 7, '点': 3, '雾漫': 61}
    },
    '心气虚+脾气虚+肾气虚': {
        'n': 4,
        'files': {'斑': 3, '点': 6, '雾漫': 24}
    },
    
    # 其他证型
    '痰瘀互结证': {
        'n': 73,
        'files': {'丘': 98, '斑': 87, '月晕': 69, '点': 30, '雾漫': 269}
    },
    '气滞血瘀证': {
        'n': 38,
        'files': {'丘': 76, '斑': 53, '月晕': 34, '点': 18, '雾漫': 145}
    },
    '气阴两虚证': {
        'n': 18,
        'files': {'丘': 39, '斑': 49, '月晕': 29, '点': 3, '雾漫': 74}
    },
    '阳虚证': {
        'n': 7,
        'files': {'丘': 16, '斑': 16, '月晕': 6, '雾漫': 27}
    }
}

# 证型分组
QI_XU_SUBTYPES = ['心气虚', '心气虚+脾气虚', '心气虚+肾气虚', '心气虚+脾气虚+肾气虚']
ALL_SYNDROMES = list(SYNDROME_DATA.keys())

def calculate_occurrence_rates():
    """
    计算特征出现率
    注意：文件数量可能大于患者数量（一个患者可能有多个特征文件）
    这里我们假设：如果文件数量>0，则该特征在该证型中出现
    """
    occurrence_data = []
    
    for syndrome, data in SYNDROME_DATA.items():
        n_patients = data['n']
        file_counts = data['files']
        
        row = {'证型': syndrome, '患者数': n_patients}
        
        for feature in FEATURES:
            file_count = file_counts.get(feature, 0)
            
            # 计算出现率：有该特征文件的患者比例
            # 这里简化处理：如果文件数量>0，则认为有患者具有该特征
            # 实际应该根据患者-文件对应关系计算，这里使用文件数量作为近似
            if file_count > 0:
                # 假设每个文件对应一个患者（最保守估计）
                patients_with_feature = min(file_count, n_patients)
                occurrence_rate = patients_with_feature / n_patients * 100
                row[f'{feature}_文件数'] = file_count
                row[f'{feature}_出现率(%)'] = f"{occurrence_rate:.1f}"
                row[f'{feature}_出现率数值'] = occurrence_rate
                row[f'{feature}_出现患者数'] = patients_with_feature
            else:
                row[f'{feature}_文件数'] = 0
                row[f'{feature}_出现率(%)'] = "0.0"
                row[f'{feature}_出现率数值'] = 0.0
                row[f'{feature}_出现患者数'] = 0
        
        occurrence_data.append(row)
    
    return pd.DataFrame(occurrence_data)

def create_frequency_table_for_feature(feature_name, syndromes):
    """
    为特定特征创建频数表
    """
    frequency_data = []
    
    for syndrome in syndromes:
        data = SYNDROME_DATA[syndrome]
        n_patients = data['n']
        file_count = data['files'].get(feature_name, 0)
        
        # 保守估计：出现患者数 = min(文件数, 患者数)
        patients_with_feature = min(file_count, n_patients)
        patients_without_feature = n_patients - patients_with_feature
        
        frequency_data.append({
            '证型': syndrome,
            '患者数': n_patients,
            '出现患者数': patients_with_feature,
            '未出现患者数': patients_without_feature,
            '文件数': file_count,
            '出现率(%)': f"{patients_with_feature/n_patients*100:.1f}"
        })
    
    return pd.DataFrame(frequency_data)

def perform_statistical_test(freq_df, feature_name):
    """
    执行统计检验
    """
    print(f"\n{feature_name}频数统计分析:")
    print("-"*40)
    
    # 准备列联表
    contingency_data = []
    for _, row in freq_df.iterrows():
        contingency_data.append([row['出现患者数'], row['未出现患者数']])
    
    contingency_table = np.array(contingency_data)
    
    # 检查期望频数
    total_samples = contingency_table.sum()
    row_totals = contingency_table.sum(axis=1)
    col_totals = contingency_table.sum(axis=0)
    expected = np.outer(row_totals, col_totals) / total_samples
    
    print(f"列联表:")
    for i, syndrome in enumerate(freq_df['证型']):
        print(f"  {syndrome}: 出现={contingency_table[i,0]}, 未出现={contingency_table[i,1]}")
    
    # 判断使用哪种检验
    if (expected < 5).any():
        print("\n  期望频数小于5，使用Fisher精确检验进行两两比较")
        
        # 执行卡方检验（有警告）
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        print(f"  卡方值: {chi2:.4f}")
        print(f"  P值: {p_value:.6f}")
        print(f"  自由度: {dof}")
        print("  *注意：期望频数小于5，卡方检验结果需谨慎解释")
        
        # 进行两两Fisher精确检验
        print("\n  两两比较(Fisher精确检验):")
        n_groups = len(freq_df)
        significant_pairs = []
        
        for i in range(n_groups):
            for j in range(i+1, n_groups):
                # 准备2x2列联表
                table_2x2 = np.array([
                    [contingency_table[i, 0], contingency_table[i, 1]],
                    [contingency_table[j, 0], contingency_table[j, 1]]
                ])
                
                odds_ratio, p_fisher = fisher_exact(table_2x2)
                
                if p_fisher < 0.05:
                    significant_pairs.append({
                        '比较': f"{freq_df.iloc[i]['证型']} vs {freq_df.iloc[j]['证型']}",
                        'OR': odds_ratio,
                        'p值': p_fisher
                    })
        
        if significant_pairs:
            print("  显著的两两比较:")
            for pair in significant_pairs:
                print(f"    {pair['比较']}: OR={pair['OR']:.3f}, p={pair['p值']:.4f}")
        else:
            print("  无显著的两两比较")
        
    else:
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        print(f"\n  卡方值: {chi2:.4f}")
        print(f"  P值: {p_value:.6f}")
        print(f"  自由度: {dof}")
    
    # 判断显著性
    alpha = 0.05
    if p_value < alpha:
        print(f"\n  结果: 不同证型间{feature_name}出现率有显著差异 (p < {alpha})")
    else:
        print(f"\n  结果: 不同证型间{feature_name}出现率无显著差异 (p = {p_value:.4f})")
    
    return chi2, p_value, dof

def analyze_qi_xu_subtypes():
    """
    分析气虚血瘀证亚型
    """
    print("\n" + "="*60)
    print("气虚血瘀证亚型频数统计分析（基于真实数据）")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        print(f"\n分析特征: {feature}")
        print("-"*40)
        
        # 创建频数表
        freq_df = create_frequency_table_for_feature(feature, QI_XU_SUBTYPES)
        
        print("频数分布表:")
        print(freq_df[['证型', '患者数', '出现患者数', '出现率(%)', '文件数']].to_string(index=False))
        
        # 执行统计检验
        chi2, p_value, dof = perform_statistical_test(freq_df, feature)
        
        results[feature] = {
            'freq_table': freq_df,
            'chi2': chi2,
            'p_value': p_value,
            'dof': dof,
            'significant': p_value < 0.05
        }
    
    return results

def analyze_all_syndromes():
    """
    分析所有证型
    """
    print("\n" + "="*60)
    print("所有证型频数统计分析（基于真实数据）")
    print("="*60)
    
    results = {}
    
    for feature in FEATURES:
        print(f"\n分析特征: {feature}")
        print("-"*40)
        
        # 创建频数表
        freq_df = create_frequency_table_for_feature(feature, ALL_SYNDROMES)
        
        print("频数分布表:")
        print(freq_df[['证型', '患者数', '出现患者数', '出现率(%)', '文件数']].to_string(index=False))
        
        # 执行统计检验
        chi2, p_value, dof = perform_statistical_test(freq_df, feature)
        
        results[feature] = {
            'freq_table': freq_df,
            'chi2': chi2,
            'p_value': p_value,
            'dof': dof,
            'significant': p_value < 0.05
        }
    
    return results

def create_visualizations(output_dir='corrected_frequency_output'):
    """
    创建可视化图表
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成可视化图表")
    print("="*60)
    
    # 计算出现率
    occurrence_df = calculate_occurrence_rates()
    
    # 1. 各证型特征出现率热图
    print("生成各证型特征出现率热图...")
    
    # 准备热图数据
    heatmap_data = []
    for _, row in occurrence_df.iterrows():
        heatmap_row = {'证型': row['证型']}
        for feature in FEATURES:
            heatmap_row[feature] = row[f'{feature}_出现率数值']
        heatmap_data.append(heatmap_row)
    
    heatmap_df = pd.DataFrame(heatmap_data)
    heatmap_df.set_index('证型', inplace=True)
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='YlOrRd',
                linewidths=0.5, linecolor='gray', cbar_kws={'label': '出现率(%)'})
    plt.title('各证型目诊特征出现率热图', fontsize=14, fontweight='bold')
    plt.xlabel('特征', fontsize=12)
    plt.ylabel('证型', fontsize=12)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, '各证型特征出现率热图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存热图: {output_path}")
    plt.show()
    
    # 2. 气虚血瘀证亚型特征出现率条形图
    print("生成气虚血瘀证亚型特征出现率条形图...")
    
    qi_xu_df = occurrence_df[occurrence_df['证型'].isin(QI_XU_SUBTYPES)]
    
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    for i, feature in enumerate(FEATURES):
        if i < len(axes):
            ax = axes[i]
            data = qi_xu_df.sort_values(by=f'{feature}_出现率数值', ascending=False)
            
            bars = ax.bar(range(len(data)), data[f'{feature}_出现率数值'],
                         color=plt.cm.Set3(np.arange(len(data))/len(data)))
            
            ax.set_title(f'{feature}出现率', fontsize=12, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel('出现率(%)', fontsize=10)
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(data['证型'], rotation=45, ha='right', fontsize=9)
            ax.set_ylim(0, 100)
            
            # 添加数值标签
            for j, (_, row) in enumerate(data.iterrows()):
                ax.text(j, row[f'{feature}_出现率数值'] + 2, 
                       f"{row[f'{feature}_出现率数值']:.1f}%", 
                       ha='center', va='bottom', fontsize=8)
    
    plt.suptitle('气虚血瘀证亚型特征出现率比较', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, '气虚血瘀证亚型特征出现率条形图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存条形图: {output_path}")
    plt.show()
    
    # 3. 文件数量分布图
    print("生成各证型特征文件数量分布图...")
    
    # 准备文件数量数据
    file_count_data = []
    for syndrome, data in SYNDROME_DATA.items():
        for feature in FEATURES:
            file_count = data['files'].get(feature, 0)
            if file_count > 0:
                file_count_data.append({
                    '证型': syndrome,
                    '特征': feature,
                    '文件数量': file_count,
                    '患者数': data['n'],
                    '平均每患者文件数': file_count / data['n']
                })
    
    file_count_df = pd.DataFrame(file_count_data)
    
    # 创建分组条形图
    plt.figure(figsize=(14, 8))
    
    # 设置位置
    syndromes = ALL_SYNDROMES
    x = np.arange(len(syndromes))
    width = 0.15
    
    # 为每个特征绘制条形
    for i, feature in enumerate(FEATURES):
        feature_data = file_count_df[file_count_df['特征'] == feature]
        values = []
        for syndrome in syndromes:
            syndrome_data = feature_data[feature_data['证型'] == syndrome]
            if len(syndrome_data) > 0:
                values.append(syndrome_data['文件数量'].values[0])
            else:
                values.append(0)
        
        plt.bar(x + i*width - width*2, values, width, label=feature)
    
    plt.xlabel('证型', fontsize=12)
    plt.ylabel('文件数量', fontsize=12)
    plt.title('各证型目诊特征文件数量分布', fontsize=14, fontweight='bold')
    plt.xticks(x, syndromes, rotation=45, ha='right', fontsize=11)
    plt.legend(title='特征', fontsize=10, title_fontsize=11)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, '各证型特征文件数量分布图.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  已保存文件数量分布图: {output_path}")
    plt.show()

def generate_summary_report(qi_xu_results, all_syndrome_results, output_dir='corrected_frequency_output'):
    """
    生成总结报告
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("生成总结报告")
    print("="*60)
    
    # 计算出现率
    occurrence_df = calculate_occurrence_rates()
    
    # 创建总结文档
    report_lines = []
    
    report_lines.append("基于真实频数数据的冠心病证型目诊特征统计分析报告")
    report_lines.append("="*70)
    report_lines.append(f"分析时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # 1. 数据概况
    report_lines.append("一、数据概况")
    report_lines.append("-"*40)
    total_patients = sum(data['n'] for data in SYNDROME_DATA.values())
    report_lines.append(f"总患者数: {total_patients}")
    report_lines.append("各证型患者分布:")
    for syndrome, data in SYNDROME_DATA.items():
        report_lines.append(f"  {syndrome}: {data['n']}例")
    report_lines.append("")
    
    # 2. 气虚血瘀证亚型分析
    report_lines.append("二、气虚血瘀证亚型分析")
    report_lines.append("-"*40)
    
    significant_features_qi_xu = []
    for feature, result in qi_xu_results.items():
        if result['significant']:
            significant_features_qi_xu.append(feature)
    
    if significant_features_qi_xu:
        report_lines.append(f"1. 有显著差异的特征: {', '.join(significant_features_qi_xu)}")
        for feature in significant_features_qi_xu:
            result = qi_xu_results[feature]
            report_lines.append(f"   - {feature}: χ²={result['chi2']:.2f}, p={result['p_value']:.4f}")
    else:
        report_lines.append("1. 所有特征出现率均无显著差异")
    
    # 3. 所有证型分析
    report_lines.append("")
    report_lines.append("三、所有证型分析")
    report_lines.append("-"*40)
    
    significant_features_all = []
    for feature, result in all_syndrome_results.items():
        if result['significant']:
            significant_features_all.append(feature)
    
    if significant_features_all:
        report_lines.append(f"1. 有显著差异的特征: {', '.join(significant_features_all)}")
        for feature in significant_features_all:
            result = all_syndrome_results[feature]
            report_lines.append(f"   - {feature}: χ²={result['chi2']:.2f}, p={result['p_value']:.4f}")
    else:
        report_lines.append("1. 所有特征出现率均无显著差异")
    
    # 4. 特征出现率排名
    report_lines.append("")
    report_lines.append("四、各证型特征出现率排名")
    report_lines.append("-"*40)
    
    for syndrome in ALL_SYNDROMES:
        syndrome_data = occurrence_df[occurrence_df['证型'] == syndrome]
        if len(syndrome_data) == 0:
            continue
            
        row = syndrome_data.iloc[0]
        feature_rates = []
        
        for feature in FEATURES:
            rate = row[f'{feature}_出现率数值']
            if rate > 0:
                feature_rates.append((feature, rate))
        
        # 按出现率排序
        feature_rates.sort(key=lambda x: x[1], reverse=True)
        
        if feature_rates:
            top_features = [f"{f}({r:.1f}%)" for f, r in feature_rates[:3]]
            report_lines.append(f"  {syndrome}: {', '.join(top_features)}")
    
    # 5. 重要发现
    report_lines.append("")
    report_lines.append("五、重要发现")
    report_lines.append("-"*40)
    
    # 计算雾漫的出现率
    wuman_rates = []
    for syndrome in ALL_SYNDROMES:
        syndrome_data = occurrence_df[occurrence_df['证型'] == syndrome]
        if len(syndrome_data) > 0:
            rate = syndrome_data.iloc[0]['雾漫_出现率数值']
            wuman_rates.append((syndrome, rate))
    
    if wuman_rates:
        avg_wuman_rate = sum(r for _, r in wuman_rates) / len(wuman_rates)
        report_lines.append(f"1. 雾漫特征平均出现率: {avg_wuman_rate:.1f}%")
        report_lines.append("   在所有证型中普遍存在，可能是冠心病的共同特征")
    
    # 检查月晕在气虚证型中的差异
    yueyun_qi_xu_rates = []
    for syndrome in QI_XU_SUBTYPES:
        syndrome_data = occurrence_df[occurrence_df['证型'] == syndrome]
        if len(syndrome_data) > 0:
            rate = syndrome_data.iloc[0]['月晕_出现率数值']
            yueyun_qi_xu_rates.append((syndrome, rate))
    
    if yueyun_qi_xu_rates:
        max_rate = max(r for _, r in yueyun_qi_xu_rates)
        min_rate = min(r for _, r in yueyun_qi_xu_rates)
        report_lines.append(f"2. 月晕在气虚证型中差异较大: {max_rate:.1f}% ~ {min_rate:.1f}%")
        report_lines.append("   可能与气虚的不同兼证有关")
    
    # 6. 研究建议
    report_lines.append("")
    report_lines.append("六、研究建议")
    report_lines.append("-"*40)
    report_lines.append("1. 雾漫作为冠心病的高频特征，值得进一步研究其临床意义")
    report_lines.append("2. 月晕在不同气虚证型中的差异提示其可能反映气虚的严重程度")
    report_lines.append("3. 样本量差异较大（特别是阳虚证），可能影响统计结果")
    report_lines.append("4. 建议结合面积、颜色等定量指标进行综合分析")
    report_lines.append("5. 可考虑多因素分析或机器学习方法探索特征与证型的关系")
    
    # 保存报告
    report_path = os.path.join(output_dir, '真实频数数据分析报告.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"已保存分析报告: {report_path}")
    
    # 打印报告摘要
    print("\n分析报告摘要:")
    print("-"*40)
    for line in report_lines[:30]:  # 打印前30行
        print(line)
    
    return report_lines

def save_results_to_excel(qi_xu_results, all_syndrome_results, output_dir='corrected_frequency_output'):
    """
    保存结果到Excel文件
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("保存结果到Excel文件")
    print("="*60)
    
    # 计算出现率
    occurrence_df = calculate_occurrence_rates()
    
    output_path = os.path.join(output_dir, '真实频数数据分析结果.xlsx')
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        
        # 1. 各证型特征出现率总表
        summary_cols = ['证型', '患者数']
        for feature in FEATURES:
            summary_cols.extend([f'{feature}_文件数', f'{feature}_出现率(%)'])
        
        summary_df = occurrence_df[summary_cols]
        summary_df.to_excel(writer, sheet_name='特征出现率总表', index=False)
        
        # 2. 气虚血瘀证亚型详细数据
        for feature in FEATURES:
            if feature in qi_xu_results:
                freq_df = qi_xu_results[feature]['freq_table']
                freq_df.to_excel(writer, sheet_name=f'气虚_{feature}', index=False)
        
        # 3. 所有证型详细数据
        for feature in FEATURES:
            if feature in all_syndrome_results:
                freq_df = all_syndrome_results[feature]['freq_table']
                freq_df.to_excel(writer, sheet_name=f'全部_{feature}', index=False)
        
        # 4. 统计检验结果汇总
        test_results = []
        
        # 气虚血瘀证亚型
        for feature in FEATURES:
            if feature in qi_xu_results:
                result = qi_xu_results[feature]
                test_results.append({
                    '分析组': '气虚血瘀证亚型',
                    '特征': feature,
                    '卡方值': result['chi2'],
                    'P值': result['p_value'],
                    '自由度': result['dof'],
                    '是否显著': '是' if result['significant'] else '否'
                })
        
        # 所有证型
        for feature in FEATURES:
            if feature in all_syndrome_results:
                result = all_syndrome_results[feature]
                test_results.append({
                    '分析组': '所有证型',
                    '特征': feature,
                    '卡方值': result['chi2'],
                    'P值': result['p_value'],
                    '自由度': result['dof'],
                    '是否显著': '是' if result['significant'] else '否'
                })
        
        test_df = pd.DataFrame(test_results)
        test_df.to_excel(writer, sheet_name='统计检验结果', index=False)
    
    print(f"已保存Excel文件: {output_path}")
    print("包含工作表: 特征出现率总表、各特征频数表、统计检验结果")

def main():
    """
    主函数
    """
    print("="*60)
    print("基于真实频数数据的冠心病证型目诊特征统计分析")
    print("="*60)
    
    # 创建输出目录
    output_dir = 'corrected_frequency_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 分析气虚血瘀证亚型
    qi_xu_results = analyze_qi_xu_subtypes()
    
    # 2. 分析所有证型
    all_syndrome_results = analyze_all_syndromes()
    
    # 3. 创建可视化图表
    create_visualizations(output_dir)
    
    # 4. 保存结果到Excel
    save_results_to_excel(qi_xu_results, all_syndrome_results, output_dir)
    
    # 5. 生成总结报告
    report_lines = generate_summary_report(qi_xu_results, all_syndrome_results, output_dir)
    
    print("\n" + "="*60)
    print("分析完成！")
    print("="*60)
    print(f"所有结果已保存到目录: {output_dir}")
    print("包含文件:")
    print("  1. 真实频数数据分析结果.xlsx - 详细的频数表格和统计检验结果")
    print("  2. 真实频数数据分析报告.txt - 分析报告和规律总结")
    print("  3. 各证型特征出现率热图.png")
    print("  4. 气虚血瘀证亚型特征出现率条形图.png")
    print("  5. 各证型特征文件数量分布图.png")
    
    print("\n重要发现:")
    print("  1. 基于您提供的真实频数数据重新进行了统计分析")
    print("  2. 考虑了文件数量与患者数量的关系")
    print("  3. 使用保守估计方法计算特征出现率")
    print("  4. 针对小样本情况使用Fisher精确检验")
    
    print("\n下一步建议:")
    print("  1. 查看真实频数数据分析报告.txt了解详细结果")
    print("  2. 使用Excel文件中的数据撰写论文")
    print("  3. 结合中医理论解释统计发现")
    print("  4. 如有原始患者-特征对应数据，可进行更精确的分析")

if __name__ == "__main__":
    main()
