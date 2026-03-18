from ultralytics import YOLO

# 1. 加载预训练模型（第一次运行时会自动下载权重文件）
# 你可以根据性能需求选择: yolo11n.pt (最快), yolo11s.pt, yolo11m.pt, yolo11l.pt, yolo11x.pt (最准)
model = YOLO("/Users/leo/Desktop/MutilModel/best.pt")

# 2. 对一张图片进行检测
# source 可以是本地路径、图片 URL，甚至是截图或视频
results = model.predict(source="/Users/leo/Desktop/MUSeg-Ins/MUSeg-Ins/images/val/img02803.png", save=True, conf=0.5)

# 3. 处理结果
for result in results:
    # 打印检测到的类别和坐标
    print(result.boxes)
    # 查看结果（会在同级目录下生成 'runs/detect/predict' 文件夹，里面有画好框的图）
