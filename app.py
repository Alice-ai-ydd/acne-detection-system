import os
import threading
import time

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from ultralytics import YOLO

import faceroi

MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join('weights', 'best.pt'))
DEVICE = os.environ.get('DEVICE', 'cpu')

# 推理时只用一个很低的下限，返回全部候选框；
# 置信度阈值由前端实时筛选，拖动滑块不必重新推理。
CONF_FLOOR = 0.05
MAX_UPLOAD_MB = 10

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

_model = None
_model_lock = threading.Lock()


def get_model():
    """加载 weights/best.pt（可用环境变量 MODEL_PATH 指定其他权重）。"""
    global _model
    with _model_lock:
        if _model is None:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(MODEL_PATH)
            _model = YOLO(MODEL_PATH)
            print(f'已加载模型权重: {MODEL_PATH}')
        return _model


def error(code, status):
    # 前端按 code 显示对应语言的提示
    return jsonify({'error': code}), status


@app.errorhandler(413)
def too_large(_):
    return error('too_large', 413)


@app.route('/')
def index():
    return render_template('index.html', max_mb=MAX_UPLOAD_MB)


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('file')
    if file is None or file.filename == '':
        return error('no_file', 400)

    try:
        conf = float(request.form.get('conf', CONF_FLOOR))
    except ValueError:
        return error('bad_conf', 400)
    if not 0.01 <= conf <= 0.95:
        return error('bad_conf', 400)

    # 照片只在内存中处理，不写入磁盘
    try:
        img = Image.open(file.stream)
        img = ImageOps.exif_transpose(img).convert('RGB')
    except Exception:  # ultralytics 替换了 Image.open，失败时可能抛出 HEIC 相关的其他异常
        return error('bad_image', 400)

    try:
        model = get_model()
    except FileNotFoundError:
        return error('no_model', 500)

    start = time.perf_counter()
    with _model_lock:
        result = model.predict(source=img, conf=conf, device=DEVICE, verbose=False)[0]
        faces = faceroi.detect_faces(img)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

    boxes = [
        [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(c, 4)]
        for (x1, y1, x2, y2), c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
    ]
    boxes.sort(key=lambda b: -b[4])

    return jsonify({
        'width': img.width,
        'height': img.height,
        'boxes': boxes,
        # 人脸区域只作参考，是否按它过滤由前端开关决定
        'faces': [[round(v, 1) for v in f] for f in faces],
        'in_face': [faceroi.in_faces(b, faces) for b in boxes],
        'face_method': faceroi.METHOD,
        'conf_floor': conf,
        'time_ms': elapsed_ms,
    })


if __name__ == '__main__':
    get_model()
    # 5001 端口：避开 macOS 隔空播放占用的 5000
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1', host='127.0.0.1', port=5001)
