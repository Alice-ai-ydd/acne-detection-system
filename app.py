import os
import glob
import time
import uuid
import cv2
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# 自动创建保存上传图片和结果图的文件夹
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def load_best_model():
    """自动寻找最新训练好的 best.pt 权重文件"""
    candidates = glob.glob('runs/detect/**/weights/best.pt', recursive=True)
    if os.path.exists('weights/best.pt'):
        candidates.append('weights/best.pt')
    if not candidates:
        raise FileNotFoundError("未找到 best.pt，请确认模型是否已训练完成！")
    # 按修改时间选最新的一个
    latest_model = max(candidates, key=os.path.getmtime)
    print(f"成功加载模型权重: {latest_model}")
    return YOLO(latest_model)


# 延迟加载模型（首次检测或启动时加载）
model = None


def get_severity_and_advice(count):
    """根据检测到的痤疮数量给出分级与护理建议"""
    if count == 0:
        return "无明显痤疮", "text-emerald-600 bg-emerald-50 border-emerald-200", "未检测到明显面部痤疮，皮肤状态良好。建议继续保持温和清洁、规律作息和日常防晒。"
    elif count <= 5:
        return "轻度痤疮", "text-blue-600 bg-blue-50 border-blue-200", "检测到少量痤疮。建议日常使用温和氨基酸洁面，避免用手挤压，可局部点涂水杨酸或壬二酸类护肤品，减少高糖高奶饮食。"
    elif count <= 15:
        return "中度痤疮", "text-amber-600 bg-amber-50 border-amber-200", "检测到较多面部痤疮。建议精简护肤流程，避免厚重彩妆堵塞毛孔，注意枕巾清洁，必要时咨询皮肤科医生进行规范外用药干预。"
    else:
        return "重度痤疮", "text-rose-600 bg-rose-50 border-rose-200", "检测到密集分布的痤疮。建议及时前往正规医院皮肤科就诊，在医生指导下进行系统性治疗，切勿自行挑破以防留下痘印或瘢痕。"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        try:
            model = load_best_model()
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    if 'file' not in request.files:
        return jsonify({'error': '未检测到上传的图片'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400

    # 读取前端传来的置信度阈值，默认 0.25
    conf_threshold = float(request.form.get('conf', 0.25))

    # 生成唯一文件名保存原图
    ext = os.path.splitext(file.filename)[1] or '.jpg'
    uid = uuid.uuid4().hex[:8]
    orig_filename = f"orig_{uid}{ext}"
    res_filename = f"res_{uid}.jpg"

    orig_path = os.path.join(UPLOAD_FOLDER, orig_filename)
    res_path = os.path.join(UPLOAD_FOLDER, res_filename)
    file.save(orig_path)

    # 执行模型推理并计时
    start_time = time.time()
    results = model.predict(source=orig_path, conf=conf_threshold, device='cpu')
    elapsed_ms = round((time.time() - start_time) * 1000, 1)

    result = results[0]
    boxes = result.boxes
    count = len(boxes)

    # 计算平均置信度
    if count > 0:
        avg_conf = round(float(boxes.conf.mean()) * 100, 1)
    else:
        avg_conf = 0.0

    # 绘制检测框并保存结果图
    annotated_img = result.plot()
    cv2.imwrite(res_path, annotated_img)

    severity, badge_style, advice = get_severity_and_advice(count)

    return jsonify({
        'original_url': f'/static/uploads/{orig_filename}',
        'result_url': f'/static/uploads/{res_filename}',
        'count': count,
        'avg_conf': avg_conf,
        'time_ms': elapsed_ms,
        'severity': severity,
        'badge_style': badge_style,
        'advice': advice
    })


if __name__ == '__main__':
    # 使用 5001 端口，避免与 Mac 自带的隔空播放(5000端口)冲突
    app.run(debug=True, host='127.0.0.1', port=5001)