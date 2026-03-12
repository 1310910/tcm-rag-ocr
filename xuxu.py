import matplotlib.pyplot as plt
import numpy as np
import matplotlib.font_manager as fm
import os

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
            print(f"使用备选字体: {prop.get_name()}")
            break

# ==================== 数据 ====================
# 冠心病证型分布数据（根据最新数据修改）
categories = ['气虚血瘀证', '痰瘀互结证', '气滞血瘀证', '气阴两虚证', '阳虚证']
counts = [80, 73, 38, 18, 7]
total = sum(counts)  # 216
percentages = [round(c/total*100, 1) for c in counts]

# 证型说明（根据最新数据更新）
descriptions = [
    '包含单纯气虚血瘀，以及气虚血瘀兼气滞、痰浊、阴虚等复合证型中以气虚血瘀为核心者',
    '包含单纯痰瘀互结，以及痰瘀互结兼气虚、阴虚等复合证型中以痰瘀互结为核心者',
    '包含单纯气滞血瘀，以及气滞血瘀兼其他证型者',
    '包含单纯气阴两虚，以及气阴两虚兼血瘀、痰浊者',
    '包含心阳虚、心肾阳虚、脾肾阳虚等'
]

# ==================== 创建图形 ====================
fig = plt.figure(figsize=(18, 12))

# ==================== 子图1：证型数量分布（柱状图） ====================
ax1 = plt.subplot(2, 2, 1)
colors1 = plt.cm.viridis(np.linspace(0.2, 0.9, len(categories)))
bars1 = ax1.bar(categories, counts, color=colors1, edgecolor='black', linewidth=1, width=0.6)

# 添加数值标签
for bar, count, pct in zip(bars1, counts, percentages):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{count}例\n({pct}%)', ha='center', va='bottom', 
            fontsize=11, fontweight='bold')

ax1.set_title('冠心病患者中医证型分布 (柱状图)', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('证型分类', fontsize=12, fontweight='bold')
ax1.set_ylabel('例数', fontsize=12, fontweight='bold')
ax1.tick_params(axis='x', rotation=15)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim(0, max(counts) + 10)

# ==================== 子图2：证型占比（饼图） ====================
ax2 = plt.subplot(2, 2, 2)
colors2 = plt.cm.Set3(np.linspace(0, 1, len(categories)))
wedges, texts, autotexts = ax2.pie(percentages, labels=categories, autopct='%1.1f%%',
                                   colors=colors2, startangle=90,
                                   textprops={'fontsize': 11, 'fontweight': 'bold'})

# 美化饼图
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

ax2.set_title('冠心病患者中医证型占比', fontsize=14, fontweight='bold', pad=15)

# ==================== 子图3：证型占比（水平条形图） ====================
ax3 = plt.subplot(2, 2, 3)
colors3 = plt.cm.plasma(np.linspace(0.2, 0.9, len(categories)))
y_pos = np.arange(len(categories))
bars3 = ax3.barh(y_pos, percentages, color=colors3, edgecolor='black', linewidth=1)

# 添加数值标签
for i, (bar, pct, count) in enumerate(zip(bars3, percentages, counts)):
    width = bar.get_width()
    ax3.text(width + 0.5, bar.get_y() + bar.get_height()/2,
            f'{pct}% (n={count})', ha='left', va='center', 
            fontsize=10, fontweight='bold')

ax3.set_yticks(y_pos)
ax3.set_yticklabels(categories)
ax3.set_title('各证型占比排名', fontsize=14, fontweight='bold', pad=15)
ax3.set_xlabel('占比 (%)', fontsize=12, fontweight='bold')
ax3.grid(axis='x', alpha=0.3, linestyle='--')
ax3.set_xlim(0, max(percentages) + 10)

# ==================== 子图4：证型详细说明（表格） ====================
ax4 = plt.subplot(2, 2, 4)
ax4.axis('off')  # 隐藏坐标轴

# 创建表格数据
table_data = []
for cat, count, pct, desc in zip(categories, counts, percentages, descriptions):
    table_data.append([cat, f'{count}例', f'{pct}%', desc])

# 创建表格
table = ax4.table(cellText=table_data,
                 colLabels=['证型', '例数', '占比', '说明'],
                 cellLoc='left',
                 loc='center',
                 colWidths=[0.2, 0.1, 0.1, 0.6])

# 设置表格样式
table.auto_set_font_size(False)
table.set_fontsize(9)

# 设置表头样式
for (i, j), cell in table.get_celld().items():
    if i == 0:  # 表头
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(color='white', fontweight='bold')
    else:
        if i % 2 == 0:
            cell.set_facecolor('#F8F9F9')
        else:
            cell.set_facecolor('white')
    cell.set_edgecolor('#CCCCCC')
    cell.set_linewidth(1)
    cell.set_height(0.08)  # 增加行高

# ==================== 主标题 ====================
plt.suptitle('冠心病患者中医证型分布统计分析 (N=216例)', fontsize=18, fontweight='bold', y=0.98)

# 调整布局
plt.tight_layout()
plt.subplots_adjust(top=0.92, hspace=0.3, wspace=0.3)

# ==================== 保存图片 ====================
output_file = '冠心病证型分布统计.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 图片已保存为: {output_file}")

# ==================== 额外：绘制按数量排序的柱状图 ====================
fig2, axes = plt.subplots(1, 2, figsize=(16, 7))

# 按数量降序排序
sorted_indices = np.argsort(counts)[::-1]
sorted_cats = [categories[i] for i in sorted_indices]
sorted_counts = [counts[i] for i in sorted_indices]
sorted_pcts = [percentages[i] for i in sorted_indices]
sorted_desc = [descriptions[i] for i in sorted_indices]

# 左图：排序后的柱状图
ax1 = axes[0]
colors_sorted = plt.cm.coolwarm(np.linspace(0.2, 0.9, len(sorted_cats)))
bars = ax1.bar(sorted_cats, sorted_counts, color=colors_sorted, edgecolor='black', linewidth=1, width=0.6)

# 添加数值标签
for bar, count, pct in zip(bars, sorted_counts, sorted_pcts):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
            f'{count}例\n({pct}%)', ha='center', va='bottom',
            fontsize=11, fontweight='bold')

ax1.set_title('冠心病证型分布 (按例数排序)', fontsize=15, fontweight='bold', pad=15)
ax1.set_xlabel('证型分类', fontsize=12, fontweight='bold')
ax1.set_ylabel('例数', fontsize=12, fontweight='bold')
ax1.tick_params(axis='x', rotation=15)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim(0, max(sorted_counts) + 10)

# 右图：详细统计信息（文本）
ax2 = axes[1]
ax2.axis('off')

# 创建统计信息文本（根据最新数据更新）
stats_text = f"""
📊 冠心病证型统计分析
══════════════════════════

👥 总例数: {total} 例

📈 证型分布:
"""
for cat, count, pct, desc in zip(sorted_cats, sorted_counts, sorted_pcts, sorted_desc):
    stats_text += f"\n【{cat}】"
    stats_text += f"\n   • 例数: {count} 例 ({pct}%)"
    stats_text += f"\n   • 说明: {desc}"
    stats_text += "\n"

stats_text += f"\n📌 主要发现:"
stats_text += f"\n   • 气虚血瘀证占比最高 ({percentages[0]}%)"
stats_text += f"\n   • 痰瘀互结证次之 ({percentages[1]}%)"
stats_text += f"\n   • 二者合计占比 {percentages[0]+percentages[1]}%"

# 显示文本
ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes,
         fontsize=11, fontweight='normal', va='top',
         family='monospace', linespacing=1.5,
         bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.9, pad=15))

plt.tight_layout()

# 保存第二张图
output_file2 = '冠心病证型分布排序图.png'
fig2.savefig(output_file2, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 排序统计图已保存为: {output_file2}")

# 显示图形
try:
    plt.show()
    print("✅ 图片显示成功")
except Exception as e:
    print(f"⚠️ 显示失败，但图片已保存: {e}")
