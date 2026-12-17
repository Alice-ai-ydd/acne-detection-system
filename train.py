from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov8n.pt')

    model.train(
        data='datasets/data.yaml',
        epochs=15,      # 15轮，兼顾速度和效果
        imgsz=416,      # 适当缩小尺寸，大幅加快 CPU 训练速度
        batch=16,
        device='cpu'    # 改用 CPU，彻底避开 Mac 报错
    )