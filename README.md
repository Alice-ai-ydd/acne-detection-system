# 面部痤疮检测系统 (Facial Acne Detection System)

基于 PyTorch、YOLOv8 和 Flask 的面部痤疮目标检测 Web 应用。前端为单个 HTML 文件，不依赖任何 CDN 或在线字体，离线可用。

![检测结果界面](assets/demo_zh.png)

## 功能

- **痤疮检测**：在 ACNE04 数据集上微调 YOLOv8m，定位面部痤疮并给出每处的置信度。
- **实时阈值**：后端一次返回置信度 ≥ 0.05 的全部候选框，前端按滑块阈值即时筛选，不必重新推理。滑块上方的曲线是各阈值下的检出数量。
- **Hayashi 分级**：按检出数量分为轻度 (0–5)、中度 (6–20)、重度 (21–50)、极重度 (>50)，并给出护理参考。
- **皮损特写**：每处检出生成一张特写，按置信度排列。点击特写或照片上的圆环放大到该处，← → 逐个查看，Esc 返回。
- **面部区域过滤**（可选，默认关闭）：用人脸检测框出面部，排除头发、背景、衣物上的误检。是否默认开启应由 `eval.py --face-roi` 的结果决定。
- **隐私**：照片只在内存中处理，服务器不保存任何上传文件。
- **其他**：中英文、三档字号、标注图与原图切换、下载标注图、拖拽或粘贴上传、深色模式、手机布局。

## 严重程度分级

分级采用 Hayashi 标准，边界与 ACNE04 原论文代码一致（[xpwu95/ldl `code/train.py`](https://github.com/xpwu95/ldl)：`≤5 / ≤20 / ≤50 / >50`）。

两点局限：

1. Hayashi 标准按**半侧面部**计数，ACNE04 也是侧脸照片；上传正脸照片时，计数口径与标准不完全一致。
2. 模型验证集召回率为 0.390，会漏检相当一部分皮损，检出数量通常低于实际，分级可能偏轻。`eval.py` 用来量化这一偏差。

结果仅供课程设计演示，不构成医疗诊断。

## 模型训练

| 版本 | 模型 | 数据集 | 轮数 | mAP50 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline | YOLOv8s | 初始小规模数据集 | 50 | 0.094 | 0.127 | 0.242 |
| **当前版本** | **YOLOv8m** | **ACNE04 (1.42k)** | **60 (cos_lr)** | **0.295** | **0.366** | **0.390** |

两个版本同时更换了模型和数据集，提升不能单独归因于其中一项。

`train.py` 的默认参数取自 `weights/best.pt` 中保存的训练配置：

| 参数 | 值 |
| :--- | :--- |
| 初始权重 | `yolov8m.pt` |
| epochs / batch / imgsz | 60 / 16 / 640 |
| 优化器 | AdamW, lr0 = 0.002, lrf = 0.01, cos_lr |
| 设备 | CUDA GPU（脚本会自动选择 CUDA、MPS 或 CPU） |

复现与消融（一次只改一个参数）：

```bash
python train.py                          # 基线，复现 best.pt
python train.py --imgsz 1024 --batch 8   # 只改输入尺寸
python train.py --model yolo11m.pt       # 只换模型
```

数据集：从 Roboflow 下载 acne04 v2（YOLOv8 格式），解压到 `datasets/`，将标签 `fore` 改为 `acne`。提高 imgsz 之前先看 `eval.py` 输出的数据集统计：如果导出的图片本身只有 640 像素，提高 imgsz 没有意义。

## 评估：计数与分级

mAP 衡量的是框画得准不准；app 实际给出的是“计数 → 分级”。`eval.py` 直接评估后者：

```bash
python eval.py                  # 默认 datasets/data.yaml，val 上校准阈值，test 上报告
python eval.py --face-roi       # 同时对比开启面部区域过滤的结果
```

做法：每张图只推理一次，阈值从 0.05 到 0.60 离线扫描；在 val 上选计数 MAE 最小的阈值 t*，在 test 上报告 t*、0.15、0.25 三个阈值下的计数 MAE、偏差（负数表示少数）、分级准确率、相差不超过一级的比例，以及 IoU ≥ 0.5 时的 precision / recall。若数据集没有 test 划分，会退回 val 并警告结果偏乐观。

输出到 `runs/eval/`：

| 文件 | 内容 |
| :--- | :--- |
| `metrics.json` | 数据集统计、t*、test 指标 |
| `sweep_<split>.csv` | 完整阈值扫描表 |
| `sweep.png` | MAE 与分级准确率随阈值变化 |
| `counts.png` | 真实计数与预测计数散点，标出 5 / 20 / 50 |
| `confusion.png` | 4×4 分级混淆矩阵 |
| `failures/` | 计数误差最大的图片，绿框为标注、红框为预测 |

## 面部区域

`faceroi.py` 使用 OpenCV 的 YuNet 人脸检测，模型为 `weights/face_yunet.onnx`（227 KB）：来自 [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) 的 `face_detection_yunet_2023mar.onnx`，MIT 许可证，sha256 `8f2383e4…2552fa4`。删掉这个文件时退回 OpenCV 自带的 Haar 分类器。

在样例图上，YuNet 找到了正脸和侧脸各一张，Haar 漏掉侧脸并多出两处误检。得分阈值设为 0.75，只在少量样例图上看过；ACNE04 多为侧脸特写，默认开不开过滤，以 `eval.py --face-roi` 的对比为准。

## 目录结构

```text
acne-detection-system/
├── app.py              # Flask 后端与模型推理
├── faceroi.py          # 面部区域检测
├── train.py            # 训练与消融
├── eval.py             # 计数与分级评估
├── templates/
│   └── index.html      # 前端页面（HTML + CSS + JS，无外部依赖）
├── weights/
│   ├── best.pt         # YOLOv8m 训练权重
│   └── face_yunet.onnx # YuNet 人脸检测（opencv_zoo，MIT）
├── assets/
├── requirements.txt
└── README.md
```

## 本地运行

```bash
pip install -r requirements.txt
python app.py
```

浏览器打开 `http://127.0.0.1:5001`。

| 环境变量 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `MODEL_PATH` | `weights/best.pt` | 使用其他权重 |
| `DEVICE` | `cpu` | 推理设备，如 `mps`、`0` |
| `FLASK_DEBUG` | 未设置 | 设为 `1` 开启调试模式 |

## 接口

`POST /predict`，`multipart/form-data`：`file` 为图片（JPG / PNG / WebP / BMP，≤ 10 MB），`conf` 可选（置信度下限，0.01–0.95，默认 0.05）。

```json
{
  "width": 1280, "height": 720,
  "boxes": [[x1, y1, x2, y2, conf], ...],
  "faces": [[x1, y1, x2, y2], ...],
  "in_face": [true, ...],
  "face_method": "yunet",
  "conf_floor": 0.05,
  "time_ms": 598.4
}
```

出错时返回 `{"error": "<code>"}`，code 为 `no_file`、`bad_conf`、`bad_image`、`too_large`、`no_model` 之一。

## 数据集与参考

1. **标注数据集**：`acne04` (Version 2, 1,419 images)，作者 Umer (Roboflow Universe)，https://universe.roboflow.com/umer-jjskc/acne04-f3uqs/dataset/2 。仅用于课程设计模型训练与演示。
2. **原始论文**：Xiaoping Wu, Ni Wen, Jie Liang, Yu-Kun Lai, Dongyu She, Ming-Ming Cheng, Jufeng Yang. *Joint Acne Image Grading and Counting via Label Distribution Learning*. ICCV 2019.
3. **开源框架**：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)、[Flask](https://github.com/pallets/flask)、[OpenCV](https://github.com/opencv/opencv)
