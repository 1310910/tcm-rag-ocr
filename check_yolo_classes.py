from ultralytics import YOLO
import torch

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 加载YOLO模型
yolo_model = YOLO(model='eyedetect.pt').to(device)

# 查看模型信息
print("YOLO模型信息:")
print(f"  模型名称: {yolo_model.model}")
print(f"  类别数量: {yolo_model.model.nc if hasattr(yolo_model.model, 'nc') else '未知'}")
print(f"  类别名称: {yolo_model.names if hasattr(yolo_model, 'names') else '未知'}")

# 如果有类别名称，打印所有类别
if hasattr(yolo_model, 'names') and yolo_model.names:
    print("\n所有检测类别:")
    for class_id, class_name in yolo_model.names.items():
        print(f"  类别 {class_id}: {class_name}")

# 测试一张图像以查看实际检测结果
print("\n测试一张图像...")
test_img_path = "/media/liumai/homee/论文数据/0/20240411.09.08.58.122_LDown.jpg"
results = yolo_model.predict(source=test_img_path, save=False, show=False, verbose=False)

if results[0].boxes is not None:
    boxes = results[0].boxes.xyxy.cpu().numpy()
    labels = results[0].boxes.cls.cpu().numpy()
    confidences = results[0].boxes.conf.cpu().numpy()
    
    print(f"检测到 {len(boxes)} 个对象:")
    for i, (box, label, conf) in enumerate(zip(boxes, labels, confidences)):
        class_id = int(label)
        class_name = yolo_model.names[class_id] if hasattr(yolo_model, 'names') and class_id in yolo_model.names else f"类别{class_id}"
        print(f"  对象 {i+1}: {class_name} (置信度: {conf:.3f}), 框: {box}")
else:
    print("未检测到任何对象")
