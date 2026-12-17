"""训练与消融实验。

默认参数复现 weights/best.pt（取自 best.pt 中保存的 train_args）：
YOLOv8m，ACNE04 (Roboflow v2)，60 轮，batch 16，imgsz 640，AdamW lr0=0.002，余弦学习率。
原始训练在 CUDA GPU 上完成；CPU 上跑 60 轮 v8m 会非常慢。

消融时一次只改一个参数，其余保持默认，结果才可比：
    python train.py                                   # 基线，复现 best.pt
    python train.py --imgsz 1024 --batch 8            # 只改输入尺寸（显存不够时 batch 减半）
    python train.py --model yolo11m.pt                # 只换模型
每次训练结束后用 eval.py 在同一个测试集上评估，再把选中的 best.pt 复制到 weights/best.pt。
提高 imgsz 之前先看 eval.py 输出的数据集统计：如果导出的图片本身只有 640 像素，提高 imgsz 没有意义。
"""
import argparse

import torch
from ultralytics import YOLO


def pick_device():
    if torch.cuda.is_available():
        return '0'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default='datasets/data.yaml', help='Roboflow 导出的 acne04 v2，标签 fore 已改为 acne')
    p.add_argument('--model', default='yolov8m.pt')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default=None, help='默认自动选择 CUDA、MPS 或 CPU')
    p.add_argument('--name', default=None, help='输出目录名，默认按模型和尺寸生成')
    return p.parse_args()


if __name__ == '__main__':
    a = parse_args()
    name = a.name or f"{a.model.removesuffix('.pt')}_{a.imgsz}"
    YOLO(a.model).train(
        data=a.data,
        epochs=a.epochs,
        batch=a.batch,
        imgsz=a.imgsz,
        optimizer='AdamW',
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        seed=0,
        device=a.device or pick_device(),
        project='runs/detect',
        name=name,
    )
    print(f'训练完成：runs/detect/{name}/weights/best.pt')
