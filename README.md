# YOLOv11-MedSAM Fusion: 眼科医学图像检测与分割系统

## 项目概述

本项目是一个将YOLOv11目标检测模型与MedSAM医学图像分割模型融合的系统，专门用于眼科医学图像的自动检测和精确分割。系统能够自动检测眼科图像中的多种病变（月晕、巩膜、雾漫、斑、丘、点），并对检测到的区域进行高精度分割。

## 主要特性

- **YOLOv11目标检测**：使用预训练的YOLOv11模型检测6种眼科病变
- **MedSAM精确分割**：对YOLO检测到的区域进行像素级精确分割
- **并行处理**：支持多线程并行处理，提高处理效率
- **交互式GUI**：提供PyQt5图形界面，支持手动标注和分割
- **批量处理**：支持大规模图像数据集的批量处理
- **统计分析**：内置多种统计分析工具，用于结果验证和数据分析

## 支持的检测类别

系统可以检测以下6种眼科病变：

| 类别ID | 类别名称 | 描述 |
|--------|----------|------|
| 0 | 月晕 | 眼部月晕状病变 |
| 1 | 巩膜 | 巩膜区域 |
| 2 | 雾漫 | 雾状弥漫性病变 |
| 3 | 斑 | 斑点状病变 |
| 4 | 丘 | 丘状隆起病变 |
| 5 | 点 | 点状病变 |

## 安装指南

### 环境要求

- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+ (GPU版本) 或 CPU版本

### 安装步骤

1. 创建虚拟环境：
```bash
conda create -n yolov11-medsam python=3.10 -y
conda activate yolov11-medsam
```

2. 安装PyTorch：
```bash
# CUDA版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 或CPU版本
pip install torch torchvision torchaudio
```

3. 安装项目依赖：
```bash
pip install -e .
```

4. 安装额外依赖：
```bash
pip install ultralytics  # YOLOv11
pip install opencv-python
pip install scikit-image
pip install PyQt5  # GUI支持
```

5. 下载预训练模型：
   - YOLOv11模型：`eyedetect.pt`（已包含在项目中）
   - MedSAM模型：从[官方仓库](https://github.com/bowang-lab/MedSAM)下载`medsam_vit_b.pth`，放置在`work_dir/MedSAM/`目录下

## 快速开始

### 1. 命令行批量处理

```bash
# 运行融合处理
python fusion.py

# 参数说明：
# - 输入目录：在fusion.py中修改input_dir变量
# - 输出目录：在fusion.py中修改output_base_dir变量
```

### 2. 交互式GUI

```bash
# 启动图形界面
python gui.py
```

GUI功能：
- 加载图像文件
- 手动绘制检测框
- 实时分割预览
- 保存分割结果
- 撤销操作 (Ctrl+Z)
- 退出程序 (Ctrl+Q)

### 3. 检查YOLO模型

```bash
# 查看YOLO模型支持的类别
python check_yolo_classes.py
```

### 4. 测试单个图像

```bash
# 使用MedSAM进行单图像分割
python MedSAM_Inference.py

# 参数：
# -i 输入图像路径
# -o 输出路径
# --box 分割目标的边界框坐标
```

## 项目结构

```
MedSAM-main/
├── fusion.py                    # 主融合处理脚本
├── gui.py                       # 图形用户界面
├── check_yolo_classes.py        # YOLO模型检查工具
├── MedSAM_Inference.py          # MedSAM推理脚本
├── eyedetect.pt                 # YOLOv11预训练模型
├── setup.py                     # 项目安装配置
├── README.md                    # 项目说明文档
├── LICENSE                      # Apache 2.0许可证
├── .gitignore                   # Git忽略文件
│
├── segment_anything/            # MedSAM模型代码
├── utils/                       # 工具函数
├── extensions/                  # 扩展功能
├── comparisons/                 # 对比实验代码
│
├── work_dir/                    # 工作目录（模型、临时文件）
│   └── MedSAM/
│       └── medsam_vit_b.pth     # MedSAM模型权重
│
├── test_output/                 # 测试输出目录
└── 目诊标注数据/                 # 眼科标注数据集
```

## 处理流程

1. **图像输入**：读取眼科医学图像
2. **YOLO检测**：使用YOLOv11检测6种病变的边界框
3. **特征提取**：使用MedSAM提取图像特征嵌入
4. **分割生成**：基于YOLO检测框，使用MedSAM生成精确分割掩码
5. **结果保存**：按类别保存分割结果和可视化图像
6. **统计分析**：生成各类别的检测统计报告

## 高级功能

### 并行处理
系统支持多线程并行处理，可显著提高批量图像的处理速度。在`fusion.py`中可调整线程数：
```python
num_workers = min(8, len(all_detection_args))  # 最大线程数
```

### 自适应阈值
MedSAM分割使用自适应阈值机制，根据预测值范围动态调整分割阈值，提高分割准确性。

### 结果可视化
系统生成两种类型的输出：
1. **掩码区域图像**：黑色背景上的分割区域
2. **目标检测图像**：带边界框和类别标签的可视化图像

## 模型训练

### YOLOv11训练
如需训练自定义的YOLOv11模型：
```bash
# 准备标注数据
# 使用YOLO格式的标注文件

# 训练命令
yolo train model=yolov11n.pt data=your_dataset.yaml epochs=100
```

### MedSAM微调
参考原始MedSAM项目的训练指南进行模型微调。

## 性能优化

- **设备分配**：YOLO模型运行在GPU上，MedSAM模型运行在CPU上，优化资源利用
- **内存管理**：批量处理控制内存使用
- **缓存机制**：每张图像只计算一次MedSAM特征嵌入

## 常见问题

### 1. 模型加载失败
- 确保模型文件路径正确
- 检查PyTorch版本兼容性
- 验证CUDA可用性（如使用GPU）

### 2. 内存不足
- 减少批量处理大小
- 使用CPU模式运行MedSAM
- 清理临时文件

### 3. 分割效果不佳
- 调整自适应阈值参数
- 检查YOLO检测框的准确性
- 考虑重新训练或微调模型

## 许可证

本项目基于Apache 2.0许可证开源。详见[LICENSE](LICENSE)文件。

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@software{yolov11_medsam_fusion,
  title = {YOLOv11-MedSAM Fusion: Ophthalmology Image Detection and Segmentation System},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/your-repo/yolov11-medsam-fusion}
}
```

## 致谢

- [MedSAM](https://github.com/bowang-lab/MedSAM)：医学图像分割基础模型
- [YOLOv11](https://github.com/ultralytics/ultralytics)：高效的目标检测模型
- [Segment Anything](https://github.com/facebookresearch/segment-anything)：Meta的通用分割模型

## 联系方式

如有问题或建议，请通过GitHub Issues提交反馈。

---

**注意**：本项目为研究用途，临床使用前需经过严格的验证和测试。
