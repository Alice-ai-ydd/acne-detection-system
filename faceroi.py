"""人脸区域：只保留落在面部范围内的检出框。

优先使用 OpenCV 的 YuNet 人脸检测（需要 weights/face_yunet.onnx，
来自 opencv_zoo 的 face_detection_yunet_2023mar.onnx）；文件不存在时
退回 OpenCV 自带的 Haar 分类器（正脸 + 左右侧脸）。
Haar 对大特写、强侧光、遮挡的检出不稳定；找不到人脸时调用方应退回全图结果。
"""
import os

import cv2
import numpy as np

YUNET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', 'face_yunet.onnx')
# opencv_zoo 示例默认 0.9；侧脸得分常在 0.85 上下，取 0.75。
# 只在少量样例图上看过，ACNE04 上是否合适以 eval.py --face-roi 为准。
YUNET_SCORE = 0.75
_yunet = None
if os.path.exists(YUNET_PATH):
    _yunet = cv2.FaceDetectorYN.create(YUNET_PATH, '', (320, 320), YUNET_SCORE, 0.3, 50)

METHOD = 'yunet' if _yunet is not None else 'haar'

_BASE = cv2.data.haarcascades
_FRONTAL = cv2.CascadeClassifier(_BASE + 'haarcascade_frontalface_default.xml')
_PROFILE = cv2.CascadeClassifier(_BASE + 'haarcascade_profileface.xml')

MAX_SIDE = 800       # 检测前缩小到的最长边，速度考虑
MIN_FACE = 0.12      # 人脸至少占短边的比例，过滤远处小脸和误检
EXPAND_X = 0.25      # Haar 框偏紧：左右各扩 25%
EXPAND_UP = 0.45     # 向上扩 45%，覆盖额头
EXPAND_DOWN = 0.25   # 向下扩 25%，覆盖下颌


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _yunet_faces(rgb, k):
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (round(w * k), round(h * k))) if k < 1 else bgr
    _yunet.setInputSize((small.shape[1], small.shape[0]))
    _, det = _yunet.detect(small)
    if det is None:
        return []
    m = min(small.shape[:2]) * MIN_FACE
    return [[x, y, x + fw, y + fh] for x, y, fw, fh in det[:, :4] if min(fw, fh) >= m]


def _haar_faces(rgb, k):
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (round(w * k), round(h * k))) if k < 1 else gray
    small = cv2.equalizeHist(small)
    sh, sw = small.shape
    m = max(24, int(min(sh, sw) * MIN_FACE))

    found = []
    for x, y, fw, fh in _FRONTAL.detectMultiScale(small, 1.1, 6, minSize=(m, m)):
        found.append([x, y, x + fw, y + fh])
    for x, y, fw, fh in _PROFILE.detectMultiScale(small, 1.1, 6, minSize=(m, m)):
        found.append([x, y, x + fw, y + fh])
    flipped = cv2.flip(small, 1)  # 侧脸分类器只认一个朝向，翻转后再找另一侧
    for x, y, fw, fh in _PROFILE.detectMultiScale(flipped, 1.1, 6, minSize=(m, m)):
        found.append([sw - x - fw, y, sw - x, y + fh])
    return found


def detect_faces(rgb):
    """rgb: HxWx3 uint8。返回扩展后的面部区域列表 [[x1, y1, x2, y2], ...]（原图坐标）。"""
    h, w = np.asarray(rgb).shape[:2]
    k = min(1.0, MAX_SIDE / max(h, w))
    found = _yunet_faces(rgb, k) if _yunet is not None else _haar_faces(rgb, k)

    # 同一张脸被多个分类器重复检出：按面积从大到小保留，去掉重叠的
    found.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    faces = []
    for b in found:
        if all(_iou(b, f) < 0.3 for f in faces):
            faces.append(b)

    out = []
    for x1, y1, x2, y2 in faces:
        fw, fh = x2 - x1, y2 - y1
        out.append([
            max(0.0, (x1 - fw * EXPAND_X) / k),
            max(0.0, (y1 - fh * EXPAND_UP) / k),
            min(float(w), (x2 + fw * EXPAND_X) / k),
            min(float(h), (y2 + fh * EXPAND_DOWN) / k),
        ])
    return out


def in_faces(box, faces):
    """框中心是否落在任一面部区域内。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return any(f[0] <= cx <= f[2] and f[1] <= cy <= f[3] for f in faces)
