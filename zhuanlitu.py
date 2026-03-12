import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, ConnectionPatch
import numpy as np
import matplotlib.font_manager as fm
import os

# ==================== 强制使用中文字体 ====================
def setup_chinese_font():
    """设置中文字体"""
    font_paths = [
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        'C:/Windows/Fonts/simhei.ttf',
        'C:/Windows/Fonts/msyh.ttc'
    ]
    
    for font_path in font_paths:
        if os.path.exists(font_path):
            fm.fontManager.addfont(font_path)
            prop = fm.FontProperties(fname=font_path)
            plt.rcParams['font.family'] = prop.get_name()
            plt.rcParams['font.sans-serif'] = [prop.get_name()]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"✅ 成功加载字体: {prop.get_name()}")
            return True
    
    print("⚠️ 未找到中文字体，使用默认字体")
    plt.rcParams['axes.unicode_minus'] = False
    return False

setup_chinese_font()

# ==================== 创建图形 ====================
fig = plt.figure(figsize=(24, 18))
ax = fig.add_subplot(111)
ax.set_xlim(0, 24)
ax.set_ylim(0, 18)
ax.axis('off')

# ==================== 颜色定义（柔和专业色系） ====================
colors = {
    'perception': '#5470A6',      # 感知智能体 - 深蓝
    'extraction': '#91CC75',       # 抽取智能体 - 浅绿
    'reasoning': '#FAC858',        # 推理智能体 - 金黄
    'execution': '#EE6666',        # 执行智能体 - 浅红
    'knowledge': '#73C0DE',        # 知识库智能体 - 天蓝
    'validation': '#3BA272',       # 验证智能体 - 翠绿
    'optimization': '#FC8452',     # 优化智能体 - 橙色
    'coordination': '#9A60B4',     # 协调智能体 - 紫色
    'sub_agent': '#E5EAF0',        # 子智能体背景
    'sub_text': '#2C3E50',         # 子智能体文字
    'border': '#2C3E50',           # 边框
    'bg_light': '#F8F9FC',         # 浅背景
    'title_bg': '#1A2B3C',         # 标题背景
    'data_bg': '#FFFFFF'           # 数据源背景
}

# ==================== 绘制背景装饰 ====================
# 绘制同心圆背景
for r in [5, 8, 11]:
    circle = Circle((12, 9), r, fill=False, 
                   edgecolor='#E0E7F0', linewidth=1, linestyle='--', alpha=0.3)
    ax.add_patch(circle)

# ==================== 绘制主标题 ====================
title_box = FancyBboxPatch((0, 17.2), 24, 1.2,
                           boxstyle="round,pad=0.3",
                           facecolor=colors['title_bg'],
                           edgecolor='none',
                           alpha=0.95)
ax.add_patch(title_box)
ax.text(12, 17.8, '疾病判断规则抽取智能体系统', 
        ha='center', va='center', fontsize=32, fontweight='bold',
        color='white')
ax.text(12, 17.3, 'Disease Diagnosis Rule Extraction Multi-Agent System',
        ha='center', va='center', fontsize=16, style='italic',
        color='#BDC3C7')

# ==================== 定义智能体位置（环形布局） ====================
center_x, center_y = 12, 9
radius = 6.5

# 上层智能体（4个）
agents_top = [
    {'name': '感知智能体\nPerception', 'angle': 90, 'color': colors['perception'], 
     'subs': ['医学文献采集', '临床指南解析', '患者数据接入']},
    {'name': '抽取智能体\nExtraction', 'angle': 45, 'color': colors['extraction'],
     'subs': ['规则抽取', '思维链构建', '结构化生成']},
    {'name': '推理智能体\nReasoning', 'angle': 0, 'color': colors['reasoning'],
     'subs': ['规则应用', '知识推理', '置信评估']},
    {'name': '执行智能体\nExecution', 'angle': -45, 'color': colors['execution'],
     'subs': ['治疗方案', '执行监控', '反馈收集']}
]

# 下层智能体（4个）
agents_bottom = [
    {'name': '知识库智能体\nKnowledge', 'angle': 135, 'color': colors['knowledge'],
     'subs': ['知识图谱管理', '规则库维护', '版本控制']},
    {'name': '验证智能体\nValidation', 'angle': 180, 'color': colors['validation'],
     'subs': ['结果验证', '性能评估', '偏差分析']},
    {'name': '优化智能体\nOptimization', 'angle': -135, 'color': colors['optimization'],
     'subs': ['规则优化', '参数调优', '自适应学习']},
    {'name': '协调智能体\nCoordination', 'angle': -90, 'color': colors['coordination'],
     'subs': ['任务调度', '通信协调', '冲突解决']}
]

all_agents = agents_top + agents_bottom

# ==================== 绘制智能体 ====================
agent_positions = {}

for agent in all_agents:
    # 计算位置
    angle_rad = np.deg2rad(agent['angle'])
    x = center_x + radius * np.cos(angle_rad)
    y = center_y + radius * np.sin(angle_rad)
    agent_positions[agent['name'].split('\n')[0]] = (x, y)
    
    # 绘制主智能体圆形
    main_circle = Circle((x, y), 1.2,
                        facecolor=agent['color'],
                        edgecolor='white',
                        linewidth=3,
                        alpha=0.95)
    ax.add_patch(main_circle)
    
    # 添加主智能体名称
    ax.text(x, y-0.1, agent['name'].split('\n')[0],
            ha='center', va='center', fontsize=12, fontweight='bold',
            color='white')
    ax.text(x, y-0.7, agent['name'].split('\n')[1],
            ha='center', va='center', fontsize=9, fontweight='normal',
            color='white', alpha=0.9)
    
    # 绘制子智能体（扇形排列）
    for i, sub_name in enumerate(agent['subs']):
        sub_angle = agent['angle'] - 20 + i * 20
        sub_angle_rad = np.deg2rad(sub_angle)
        sub_x = x + 1.8 * np.cos(sub_angle_rad)
        sub_y = y + 1.8 * np.sin(sub_angle_rad)
        
        # 子智能体小圆
        sub_circle = Circle((sub_x, sub_y), 0.5,
                           facecolor=colors['sub_agent'],
                           edgecolor=agent['color'],
                           linewidth=2,
                           alpha=0.9)
        ax.add_patch(sub_circle)
        
        # 子智能体文字
        ax.text(sub_x, sub_y, sub_name,
                ha='center', va='center', fontsize=8, fontweight='bold',
                color=colors['sub_text'])
        
        # 连接线
        ax.plot([x, sub_x], [y, sub_y],
                color=agent['color'], linewidth=1.5, linestyle='-', alpha=0.6)

# ==================== 绘制中心协调智能体（特殊处理） ====================
# 协调智能体的位置已经在上面定义了，这里添加中心连接线
coord_pos = agent_positions['协调智能体']

# 绘制从协调智能体到其他所有智能体的连接线
for agent_name, pos in agent_positions.items():
    if agent_name != '协调智能体':
        # 曲线连接
        ax.annotate('', xy=pos, xytext=coord_pos,
                   arrowprops=dict(arrowstyle='-|>', color=colors['coordination'],
                                 lw=1.5, linestyle='-', alpha=0.5,
                                 connectionstyle="arc3,rad=0.1"))

# ==================== 绘制数据源层（底部） ====================
data_sources = [
    {'name': '医学文献\n临床指南', 'x': 4, 'y': 2.5, 'icon': '📚', 'color': colors['perception']},
    {'name': '规则抽取\n思维链构建', 'x': 9, 'y': 2.5, 'icon': '⚙️', 'color': colors['extraction']},
    {'name': '规则应用\n知识推理', 'x': 14, 'y': 2.5, 'icon': '🧠', 'color': colors['reasoning']},
    {'name': '治疗方案\n执行监控', 'x': 19, 'y': 2.5, 'icon': '💊', 'color': colors['execution']}
]

for source in data_sources:
    # 绘制数据源框（圆角矩形）
    data_rect = FancyBboxPatch((source['x']-1.8, source['y']-0.8), 3.6, 1.6,
                               boxstyle="round,pad=0.2",
                               facecolor=colors['data_bg'],
                               edgecolor=source['color'],
                               linewidth=2.5,
                               alpha=0.95)
    ax.add_patch(data_rect)
    
    # 添加图标
    ax.text(source['x']-0.8, source['y'], source['icon'],
            ha='center', va='center', fontsize=24)
    
    # 添加文字
    ax.text(source['x']+0.5, source['y'], source['name'],
            ha='center', va='center', fontsize=11, fontweight='bold',
            color=colors['border'])

# ==================== 连接智能体到数据源 ====================
connections = [
    ('感知智能体', '医学文献\n临床指南'),
    ('抽取智能体', '规则抽取\n思维链构建'),
    ('推理智能体', '规则应用\n知识推理'),
    ('执行智能体', '治疗方案\n执行监控')
]

for agent_name, source_name in connections:
    agent_pos = agent_positions[agent_name]
    source = next(s for s in data_sources if s['name'] == source_name)
    
    # 绘制连接线
    ax.annotate('', xy=(source['x'], source['y']+0.8), xytext=(agent_pos[0], agent_pos[1]-1.2),
               arrowprops=dict(arrowstyle='->', color=source['color'],
                             lw=2, alpha=0.7))

# ==================== 添加工作流标注 ====================
workflow_steps = [
    {'step': '① 感知层', 'x': 2, 'y': 15, 'color': colors['perception']},
    {'step': '② 抽取层', 'x': 6, 'y': 15, 'color': colors['extraction']},
    {'step': '③ 推理层', 'x': 10, 'y': 15, 'color': colors['reasoning']},
    {'step': '④ 执行层', 'x': 14, 'y': 15, 'color': colors['execution']},
    {'step': '⑤ 知识层', 'x': 18, 'y': 15, 'color': colors['knowledge']},
    {'step': '⑥ 验证层', 'x': 22, 'y': 15, 'color': colors['validation']}
]

for step in workflow_steps:
    # 小圆点
    circle = Circle((step['x']-0.3, step['y']), 0.2,
                   facecolor=step['color'],
                   edgecolor='white',
                   linewidth=1.5)
    ax.add_patch(circle)
    ax.text(step['x'], step['y'], step['step'],
            ha='left', va='center', fontsize=11, fontweight='bold',
            color=step['color'])

# ==================== 添加系统功能说明 ====================
feature_box = FancyBboxPatch((0.5, 0.5), 7, 2.5,
                            boxstyle="round,pad=0.3",
                            facecolor='white',
                            edgecolor=colors['border'],
                            linewidth=2,
                            alpha=0.9)
ax.add_patch(feature_box)

features = [
    "系统核心功能：",
    "• 多源数据感知与采集",
    "• 智能规则抽取与结构化",
    "• 深度推理与证据链生成",
    "• 多智能体协同决策",
    "• 闭环验证与持续优化"
]

y_pos = 2.3
for feature in features:
    ax.text(1, y_pos, feature,
            ha='left', va='center', fontsize=10,
            color=colors['border'] if feature.startswith('•') else colors['title_bg'],
            fontweight='bold' if not feature.startswith('•') else 'normal')
    y_pos -= 0.4

# ==================== 添加技术栈说明 ====================
tech_box = FancyBboxPatch((16.5, 0.5), 7, 2.5,
                          boxstyle="round,pad=0.3",
                          facecolor='white',
                          edgecolor=colors['border'],
                          linewidth=2,
                          alpha=0.9)
ax.add_patch(tech_box)

tech_stack = [
    "核心技术栈：",
    "• NLP: BioBERT, Few-shot CoT",
    "• 知识图谱: Neo4j, Milvus",
    "• 推理引擎: Rule Engine, GNN",
    "• 优化: Bayesian Optimization",
    "• 通信: Message Queue"
]

y_pos = 2.3
for tech in tech_stack:
    ax.text(17, y_pos, tech,
            ha='left', va='center', fontsize=10,
            color=colors['border'] if tech.startswith('•') else colors['title_bg'],
            fontweight='bold' if not tech.startswith('•') else 'normal')
    y_pos -= 0.4

# ==================== 添加闭环说明 ====================
loop_text = "感知 → 抽取 → 推理 → 执行 → 验证 → 优化"
ax.text(12, 4.5, loop_text,
        ha='center', va='center', fontsize=14, fontweight='bold',
        color='white',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=colors['coordination'],
                 edgecolor='none', alpha=0.8))

# ==================== 添加版本信息 ====================
ax.text(23, 0.3, '版本 2.0 | 智能体系统架构',
        ha='right', va='center', fontsize=9,
        color='#95A5A6')

# ==================== 保存图片 ====================
output_file = '疾病判断规则抽取智能体系统_环形架构图.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 环形架构图已保存为: {output_file}")

# ==================== 创建第二个图：智能体协作流程图 ====================
fig2 = plt.figure(figsize=(22, 12))
ax2 = fig2.add_subplot(111)
ax2.set_xlim(0, 22)
ax2.set_ylim(0, 12)
ax2.axis('off')

# 标题
ax2.text(11, 11.5, '智能体协作流程图', 
         ha='center', va='center', fontsize=24, fontweight='bold',
         color=colors['title_bg'])

# 绘制协作流程
flow_positions = [
    {'name': '感知智能体', 'x': 3, 'y': 9, 'color': colors['perception']},
    {'name': '抽取智能体', 'x': 7, 'y': 9, 'color': colors['extraction']},
    {'name': '推理智能体', 'x': 11, 'y': 9, 'color': colors['reasoning']},
    {'name': '执行智能体', 'x': 15, 'y': 9, 'color': colors['execution']},
    {'name': '验证智能体', 'x': 11, 'y': 5, 'color': colors['validation']},
    {'name': '优化智能体', 'x': 7, 'y': 5, 'color': colors['optimization']},
    {'name': '知识库智能体', 'x': 3, 'y': 5, 'color': colors['knowledge']},
    {'name': '协调智能体', 'x': 19, 'y': 7, 'color': colors['coordination']}
]

# 绘制智能体
for agent in flow_positions:
    # 主框
    rect = FancyBboxPatch((agent['x']-1.2, agent['y']-0.6), 2.4, 1.2,
                          boxstyle="round,pad=0.2",
                          facecolor=agent['color'],
                          edgecolor='white',
                          linewidth=2,
                          alpha=0.95)
    ax2.add_patch(rect)
    
    # 名称
    ax2.text(agent['x'], agent['y'], agent['name'],
             ha='center', va='center', fontsize=11, fontweight='bold',
             color='white')

# 绘制主流程线
flow_arrows = [
    ((3.6, 9), (6.4, 9)),      # 感知 -> 抽取
    ((7.6, 9), (10.4, 9)),     # 抽取 -> 推理
    ((11.6, 9), (14.4, 9)),    # 推理 -> 执行
    ((15, 8.4), (15, 5.6)),    # 执行 -> 验证
    ((14.4, 5), (11.6, 5)),    # 验证 -> 优化
    ((10.4, 5), (7.6, 5)),     # 优化 -> 知识库
    ((7, 4.4), (7, 8.4)),      # 知识库 -> 抽取
    ((3, 5.6), (3, 8.4)),      # 知识库 -> 感知
]

for start, end in flow_arrows:
    ax2.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color='#E67E22',
                              lw=2, alpha=0.8))

# 协调智能体连接
coord = (19, 7)
for agent in flow_positions[:-1]:
    if agent['name'] != '协调智能体':
        ax2.plot([coord[0], agent['x']], [coord[1], agent['y']],
                color=colors['coordination'], linewidth=1, linestyle=':', alpha=0.5)

# 添加流程说明
flow_text = """
工作流程:
1. 感知智能体采集数据 → 2. 抽取智能体提取规则 → 3. 推理智能体进行诊断
4. 执行智能体生成方案 → 5. 验证智能体评估结果 → 6. 优化智能体调整规则
↳ 知识库智能体全程支持，协调智能体全局调度
"""
ax2.text(11, 2, flow_text, ha='center', va='center',
         fontsize=12, color='white',
         bbox=dict(boxstyle='round,pad=0.5', facecolor=colors['title_bg'],
                  edgecolor='none', alpha=0.9))

# 保存第二张图
output_file2 = '智能体协作流程图.png'
fig2.savefig(output_file2, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ 协作流程图已保存为: {output_file2}")

# 显示图形
try:
    plt.show()
    print("✅ 所有图片显示成功")
except Exception as e:
    print(f"⚠️ 显示失败，但图片已保存: {e}")
