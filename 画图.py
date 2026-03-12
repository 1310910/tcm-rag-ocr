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
            print(f"使用备选字体: {prop.get_name()}")
            break

# ==================== 数据 ====================
# 从你的统计结果中提取数据
categories = ['月晕', '巩膜', '雾漫', '斑', '丘', '点']
counts = [4275, 6431, 5574, 5153, 1913, 2053]
percentages = [16.8, 25.3, 21.9, 20.3, 7.5, 8.1]
avg_per_image = [0.86, 1.29, 1.12, 1.03, 0.38, 0.41]

total_images = 4979
total_boxes = 25399
avg_total = 5.10

# ==================== 创建图形 ====================
fig = plt.figure(figsize=(16, 12))

# ==================== 子图1：标签数量分布（柱状图） ====================
ax1 = plt.subplot(2, 2, 1)
colors1 = plt.cm.viridis(np.linspace(0.2, 0.9, len(categories)))
bars1 = ax1.bar(categories, counts, color=colors1, edgecolor='black', linewidth=1)

# 添加数值标签
for bar, count, pct in zip(bars1, counts, percentages):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 50,
            f'{count}\n({pct}%)', ha='center', va='bottom', 
            fontsize=10, fontweight='bold')

ax1.set_title('各标签标注数量分布', fontsize=14, fontweight='bold', pad=10)
ax1.set_xlabel('标签类别', fontsize=12)
ax1.set_ylabel('标注数量 (个)', fontsize=12)
ax1.tick_params(axis='x', rotation=0)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# ==================== 子图2：标签占比（饼图） ====================
ax2 = plt.subplot(2, 2, 2)
colors2 = plt.cm.Set3(np.linspace(0, 1, len(categories)))
wedges, texts, autotexts = ax2.pie(percentages, labels=categories, autopct='%1.1f%%',
                                   colors=colors2, startangle=90,
                                   textprops={'fontsize': 11, 'fontweight': 'bold'})

# 美化饼图
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

ax2.set_title('各标签占比分布', fontsize=14, fontweight='bold', pad=10)

# ==================== 子图3：平均每张图像标注数（条形图） ====================
ax3 = plt.subplot(2, 2, 3)
colors3 = plt.cm.plasma(np.linspace(0.2, 0.9, len(categories)))
y_pos = np.arange(len(categories))
bars3 = ax3.barh(y_pos, avg_per_image, color=colors3, edgecolor='black', linewidth=1)

# 添加数值标签
for i, (bar, val) in enumerate(zip(bars3, avg_per_image)):
    width = bar.get_width()
    ax3.text(width + 0.02, bar.get_y() + bar.get_height()/2,
            f'{val:.2f} 个/张', ha='left', va='center', 
            fontsize=10, fontweight='bold')

ax3.set_yticks(y_pos)
ax3.set_yticklabels(categories)
ax3.set_title('各标签平均每张图像出现次数', fontsize=14, fontweight='bold', pad=10)
ax3.set_xlabel('平均数量 (个/张)', fontsize=12)
ax3.set_ylabel('标签类别', fontsize=12)
ax3.grid(axis='x', alpha=0.3, linestyle='--')
ax3.set_xlim(0, max(avg_per_image) + 0.5)

# ==================== 子图4：总体统计信息（文本） ====================
ax4 = plt.subplot(2, 2, 4)
ax4.axis('off')  # 隐藏坐标轴

# 创建总体统计信息的文本
stats_text = f"""
📊 数据集总体统计
══════════════════════════

🖼️  总图像数: {total_images:,} 张

🏷️  总标注框数: {total_boxes:,} 个

📈  平均每张图像标注: {avg_total:.2f} 个/张

📋  标签类别数量: {len(categories)} 类

📌  标签详细统计:
"""
for cat, count, pct, avg in zip(categories, counts, percentages, avg_per_image):
    stats_text += f"\n   • {cat}:"
    stats_text += f"\n     - 数量: {count:,} 个 ({pct}%)"
    stats_text += f"\n     - 平均: {avg:.2f} 个/张"

# 在子图中显示文本
ax4.text(0.1, 0.95, stats_text, transform=ax4.transAxes,
         fontsize=12, fontweight='normal', va='top',
         family='monospace', linespacing=1.5,
         bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.9, pad=10))

# ==================== 主标题 ====================
plt.suptitle('目标检测数据集标签统计分析', fontsize=18, fontweight='bold', y=0.98)

# 调整布局
plt.tight_layout()
plt.subplots_adjust(top=0.92, hspace=0.3, wspace=0.3)

# ==================== 保存图片 ====================
output_file = '目标检测数据集统计.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 图片已保存为: {output_file}")

# 尝试显示
try:
    plt.show()
    print("✅ 图片显示成功")
except Exception as e:
    print(f"⚠️ 显示失败，但图片已保存: {e}")

# ==================== 额外：绘制详细分布图 ====================
# 创建第二个更详细的图表
fig2, axes = plt.subplots(2, 1, figsize=(14, 10))

# 柱状图 - 按数量排序
ax1 = axes[0]
sorted_indices = np.argsort(counts)[::-1]  # 降序排列
sorted_cats = [categories[i] for i in sorted_indices]
sorted_counts = [counts[i] for i in sorted_indices]
sorted_pcts = [percentages[i] for i in sorted_indices]

colors_sorted = plt.cm.coolwarm(np.linspace(0.2, 0.9, len(sorted_cats)))
bars = ax1.bar(sorted_cats, sorted_counts, color=colors_sorted, edgecolor='black', linewidth=1)

# 添加数值标签
for bar, count, pct in zip(bars, sorted_counts, sorted_pcts):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 50,
            f'{count:,}\n({pct}%)', ha='center', va='bottom',
            fontsize=11, fontweight='bold')

ax1.set_title('各标签标注数量排名 (降序)', fontsize=15, fontweight='bold', pad=15)
ax1.set_xlabel('标签类别', fontsize=12)
ax1.set_ylabel('标注数量 (个)', fontsize=12)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# 水平条形图 - 平均每张图数量
ax2 = axes[1]
sorted_avg = [avg_per_image[i] for i in sorted_indices]
y_pos = np.arange(len(sorted_cats))
bars_h = ax2.barh(y_pos, sorted_avg, color=colors_sorted[::-1], edgecolor='black', linewidth=1)

# 添加数值标签
for i, (bar, avg, cat, count) in enumerate(zip(bars_h, sorted_avg, sorted_cats, sorted_counts)):
    width = bar.get_width()
    ax2.text(width + 0.02, bar.get_y() + bar.get_height()/2,
            f'{avg:.2f} 个/张\n(总数: {count:,})', ha='left', va='center',
            fontsize=10, fontweight='bold')

ax2.set_yticks(y_pos)
ax2.set_yticklabels(sorted_cats)
ax2.set_title('各标签平均每张图像出现次数', fontsize=15, fontweight='bold', pad=15)
ax2.set_xlabel('平均数量 (个/张)', fontsize=12)
ax2.grid(axis='x', alpha=0.3, linestyle='--')
ax2.set_xlim(0, max(sorted_avg) + 0.5)

plt.tight_layout()

# 保存第二张图
output_file2 = '目标检测数据集详细统计.png'
fig2.savefig(output_file2, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 详细统计图已保存为: {output_file2}")

# 显示第二张图
try:
    plt.show()
except:
    pass
