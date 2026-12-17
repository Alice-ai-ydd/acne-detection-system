# 面部痤疮检测系统 (Facial Acne Detection System)

基于 PyTorch、YOLOv8、Flask 和 Tailwind CSS 开发的面部痤疮目标检测 Web 应用。

## 界面展示

### 中文界面
![中文检测界面](assets/demo_zh.png)

### 英文界面
![英文检测界面](assets/demo_en.png)

## 主要功能

- **痤疮检测**：基于 `ACNE04` 数据集微调 YOLOv8m 模型，定位面部痤疮位置并输出置信度。
- **统计与分级**：统计检出数量、平均置信度与单张推理耗时，根据检出数量划分严重程度（无明显 / 轻度 / 中度 / 重度）并给出对应护理参考。
- **前端交互**：
  - 支持中英文切换（包含分级结果与建议文本）。
  - 支持小 / 中 / 大三档全局字号调整。
  - 支持手动调节置信度阈值、原图与标注图并排/单图切换，以及结果图下载。

## 模型训练对比

| 版本 | 模型 | 数据集 | 轮数 (Epochs) | mAP50 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline | YOLOv8s | 初始小规模数据集 | 50 | 0.094 | 0.127 | 0.242 |
| **当前版本** | **YOLOv8m** | **ACNE04 (1.42k)** | **60 (cos_lr)** | **0.295** | **0.366** | **0.390** |

## 目录结构

```text
acne-detection-system/
├── app.py                  # Flask 后端与模型推理代码
├── templates/
│   └── index.html          # 前端页面
├── weights/
│   └── best.pt             # YOLOv8m 训练权重
├── assets/
│   ├── demo_zh.png         # 中文界面截图
│   └── demo_en.png         # 英文界面截图
├── static/                 # 静态资源与检测结果缓存
├── requirements.txt        # 依赖列表
└── README.md               # 说明文档
```

## 本地运行

1. 安装依赖
   ```bash
   pip install -r requirements.txt
   ```

2. 启动后端服务
   ```bash
   python app.py
   ```

3. 访问页面
   浏览器打开 `http://127.0.0.1:5001`，上传图片即可检测（推荐置信度阈值设为 `0.15`）。

## 数据集与参考

1. **标注数据集**
   - 名称：`acne04` (Version 2, 1,419 images)
   - 作者：Umer (Roboflow Universe)
   - 地址：https://universe.roboflow.com/umer-jjskc/acne04-f3uqs/dataset/2
   - 说明：仅用于课程设计模型训练与演示，训练前将原标签 `fore` 修改为 `acne`。

2. **原始论文 (ACNE04)**
   - Xiaoping Wu, Ni Wen, Jie Liang, Yu-Kun Lai, Dongyu She, Ming-Ming Cheng, Jufeng Yang. *"Joint Acne Image Grading and Counting via Label Distribution Learning"*, **ICCV 2019**.

3. **开源框架**
   - YOLOv8: https://github.com/ultralytics/ultralytics
   - Flask: https://github.com/pallets/flask
   - Tailwind CSS: https://tailwindcss.com