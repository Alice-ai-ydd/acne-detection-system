"""评估痤疮计数和 Hayashi 分级。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO
from ultralytics.data import utils as data_utils


EXTENSIONS = {'.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.dng', '.mpo'}
THRESHOLDS = [i / 100 for i in range(5, 61)]
WARNING = '校准与测试使用同一划分，结果偏乐观'
LABELS = ['Mild', 'Moderate', 'Severe', 'Very severe']


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='datasets/data.yaml')
    parser.add_argument('--weights', default='weights/best.pt')
    parser.add_argument('--calib-split', default='val')
    parser.add_argument('--test-split', default='test')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--floor', type=float, default=0.05)
    parser.add_argument('--out', default='runs/eval')
    parser.add_argument('--face-roi', action='store_true')
    parser.add_argument('--worst', type=int, default=12)
    args = parser.parse_args()
    if not 0 < args.floor <= 0.05:
        parser.error('--floor 必须大于 0 且不超过 0.05，才能完整扫描')
    if args.imgsz <= 0 or args.worst < 0:
        parser.error('--imgsz 必须大于 0，--worst 不能为负')
    return args


def image_paths(source):
    paths = []
    for item in source if isinstance(source, list) else [source]:
        path = Path(item)
        if path.is_dir():
            paths.extend(p.resolve() for p in path.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
        elif path.is_file() and path.suffix.lower() == '.txt':
            for line in path.read_text(encoding='utf-8-sig').splitlines():
                line = line.strip()
                if line:
                    p = Path(line)
                    paths.append((p if p.is_absolute() else path.parent / p).resolve())
        elif path.is_file() and path.suffix.lower() in EXTENSIONS:
            paths.append(path.resolve())
        else:
            raise FileNotFoundError(f'找不到图片目录或列表: {path}')
    paths = sorted(set(paths))
    if not paths:
        raise ValueError(f'划分中没有图片: {source}')
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'找不到图片: {path}')
    return paths


def load_gt(path, width, height):
    label = Path(data_utils.img2label_paths([str(path)])[0])
    boxes = []
    if label.exists():
        for number, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
            values = line.split()
            if not values:
                continue
            if len(values) != 5:
                raise ValueError(f'标签格式错误: {label}:{number}')
            cls, x, y, w, h = map(float, values)
            if cls != 0 or not all(np.isfinite([x, y, w, h])) or w <= 0 or h <= 0:
                raise ValueError(f'标签类别或坐标错误: {label}:{number}')
            boxes.append([(x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height])
    return boxes


def infer(path, model, args, face_module):
    with Image.open(path) as original:
        img = ImageOps.exif_transpose(original).convert('RGB')
    width, height = img.size
    gt = load_gt(path, width, height)
    faces = face_module.detect_faces(np.asarray(img)) if face_module else []
    result = model.predict(source=img, conf=args.floor, imgsz=args.imgsz,
                           device=args.device, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    predictions = sorted([(box.tolist(), float(score),
                           bool(not faces or face_module.in_faces(box, faces)))
                          for box, score in zip(boxes, scores)], key=lambda p: -p[1])
    return {'path': str(path), 'width': width, 'height': height, 'gt': gt,
            'predictions': predictions, 'has_face': bool(faces)}


def grade(count):
    return 1 + (count > 5) + (count > 20) + (count > 50)


def selected(record, threshold, roi):
    return [p for p in record['predictions'] if p[1] >= threshold and (not roi or p[2])]


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def metrics(records, threshold, roi=False):
    errors, grade_diffs = [], []
    tp = total_pred = total_gt = 0
    for record in records:
        predictions = selected(record, threshold, roi)
        gt = record['gt']
        errors.append(len(predictions) - len(gt))
        grade_diffs.append(abs(grade(len(predictions)) - grade(len(gt))))
        total_pred += len(predictions)
        total_gt += len(gt)
        unmatched = set(range(len(gt)))
        for box, _, _ in predictions:
            best = max(unmatched, key=lambda i: iou(box, gt[i]), default=None)
            if best is not None and iou(box, gt[best]) >= 0.5:
                unmatched.remove(best)
                tp += 1
    errors = np.asarray(errors, dtype=float)
    differences = np.asarray(grade_diffs)
    return {'threshold': round(threshold, 2), 'mae': float(np.mean(np.abs(errors))),
            'rmse': float(np.sqrt(np.mean(errors ** 2))), 'bias': float(np.mean(errors)),
            'grade_accuracy': float(np.mean(differences == 0)),
            'grade_within_one_accuracy': float(np.mean(differences <= 1)),
            'precision': tp / total_pred if total_pred else 0.0,
            'recall': tp / total_gt if total_gt else 0.0}


def statistics(records, imgsz):
    widths = [r['width'] for r in records]
    heights = [r['height'] for r in records]
    counts = [len(r['gt']) for r in records]
    sides, scaled = [], []
    for record in records:
        for x1, y1, x2, y2 in record['gt']:
            side = np.sqrt((x2 - x1) * (y2 - y1))
            sides.append(side)
            scaled.append(side * imgsz / max(record['width'], record['height']))
    def dimensions(values):
        return {'min': int(min(values)), 'median': float(np.median(values)), 'max': int(max(values))}
    return {'images': len(records), 'width': dimensions(widths), 'height': dimensions(heights),
            'boxes_per_image': {'mean': float(np.mean(counts)), 'median': float(np.median(counts)), 'max': int(max(counts))},
            'box_side_pixels': {'median': float(np.median(sides)) if sides else None,
                                'p10': float(np.percentile(sides, 10)) if sides else None,
                                'scaled_under_16_fraction': float(np.mean(np.asarray(scaled) < 16)) if sides else None},
            'face_found_fraction': float(np.mean([r['has_face'] for r in records]))}


def write_sweep(path, tables, with_roi):
    fields = list(tables[0][1][0])
    if with_roi:
        fields.insert(0, 'roi')
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for roi, rows in tables:
            for row in rows:
                writer.writerow({'roi': roi, **row} if with_roi else row)


def sweep_plot(path, tables, best):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax2 = ax.twinx()
    for roi, rows in tables:
        suffix = 'ROI' if roi else 'All'
        style = '--' if roi else '-'
        ax.plot(THRESHOLDS, [r['mae'] for r in rows], style, label=f'MAE ({suffix})', color='tab:blue', alpha=0.65 if roi else 1)
        ax2.plot(THRESHOLDS, [r['grade_accuracy'] for r in rows], style, label=f'Grade accuracy ({suffix})', color='tab:orange', alpha=0.65 if roi else 1)
        ax.axvline(best[roi]['threshold'], color='tab:green', linestyle=style, alpha=0.7, label=f't* ({suffix})')
    ax.axvline(0.15, color='tab:red', linestyle=':', label='0.15')
    ax.set(xlabel='Confidence threshold', ylabel='Count MAE')
    ax2.set_ylabel('Grade accuracy')
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], fontsize='small')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plots_and_failures(out, records, threshold, roi, worst):
    gt = [len(r['gt']) for r in records]
    pred = [len(selected(r, threshold, roi)) for r in records]
    limit = max([51] + gt + pred) * 1.05
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gt, pred, alpha=0.7)
    ax.plot([0, limit], [0, limit], color='black')
    for boundary in (5, 20, 50):
        ax.axhline(boundary, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(boundary, color='gray', linestyle='--', alpha=0.5)
    ax.set(xlabel='GT count', ylabel='Predicted count', xlim=(0, limit), ylim=(0, limit))
    fig.tight_layout()
    fig.savefig(out / 'counts.png', dpi=150)
    plt.close(fig)
    matrix = np.zeros((4, 4), dtype=int)
    for a, b in zip(gt, pred):
        matrix[grade(a) - 1, grade(b) - 1] += 1
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(matrix, cmap='Blues')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS, xlabel='Predicted grade', ylabel='GT grade')
    plt.setp(ax.get_xticklabels(), rotation=25, ha='right')
    fig.tight_layout()
    fig.savefig(out / 'confusion.png', dpi=150)
    plt.close(fig)
    failures = out / 'failures'
    failures.mkdir(exist_ok=True)
    # 清理上一次本脚本生成的图片，避免混入旧结果。
    for old in failures.glob('failure_*.jpg'):
        old.unlink()
    order = sorted(range(len(records)), key=lambda i: -abs(pred[i] - gt[i]))[:worst]
    for rank, i in enumerate(order, 1):
        record = records[i]
        with Image.open(record['path']) as original:
            img = ImageOps.exif_transpose(original).convert('RGB')
        draw = ImageDraw.Draw(img)
        width = max(2, round(max(img.size) / 500))
        for box in record['gt']:
            draw.rectangle(box, outline='lime', width=width)
        for box, _, _ in selected(record, threshold, roi):
            draw.rectangle(box, outline='red', width=width)
        text = f'GT {gt[i]} / Pred {pred[i]}'
        bounds = draw.textbbox((0, 0), text)
        draw.rectangle((0, 0, bounds[2] + 8, bounds[3] + 8), fill='black')
        draw.text ( (4, 4), text, fill='white')
        img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        img.save(failures / f'failure_{rank:03d}.jpg', quality=90)


def main():
    args = arguments()
    if not Path(args.data).is_file() or not Path(args.weights).is_file():
        raise FileNotFoundError('数据 YAML 和权重必须是存在的本地文件')
    # 禁止数据集检查过程中的字体下载。
    data_utils.check_font = lambda *a, **kw: None
    data = data_utils.check_det_dataset(str(Path(args.data).resolve()), autodownload=False)
    if not data.get(args.calib_split):
        raise ValueError(f'缺少校准划分: {args.calib_split}')
    test_split = args.test_split
    warnings = []
    if not data.get(test_split):
        test_split = args.calib_split
    if test_split == args.calib_split:
        warnings.append(WARNING)
        print('警告:', WARNING)
    sources = {name: image_paths(data[name]) for name in dict.fromkeys([args.calib_split, test_split])}
    face_module = None
    if args.face_roi:
        import faceroi as face_module
    model = YOLO(str(Path(args.weights).resolve()))
    cache = {}
    for paths in sources.values():
        for path in paths:
            if path not in cache:
                print(f'推理: {path}')
                cache[path] = infer(path, model, args, face_module)
    splits = {name: [cache[p] for p in paths] for name, paths in sources.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    modes = [False, True] if args.face_roi else [False]
    sweeps = {name: [(roi, [metrics(records, t, roi) for t in THRESHOLDS]) for roi in modes]
              for name, records in splits.items()}
    best = {roi: min(rows, key=lambda r: (r['mae'], -r['grade_accuracy'], r['threshold']))
            for roi, rows in sweeps[args.calib_split]}
    results = {}
    for roi in modes:
        key = 'face_roi' if roi else 'all'
        threshold = best[roi]['threshold']
        results[key] = {'t_star': threshold, 'test': {name: metrics(splits[test_split], t, roi)
                        for name, t in [('t_star', threshold), ('0.15', 0.15), ('0.25', 0.25)]}}
    report = {'calib_split': args.calib_split, 'test_split': test_split, 'warnings': warnings,
              'dataset_statistics': {name: statistics(records, args.imgsz) for name, records in splits.items()},
              'results': results}
    if not args.face_roi:
        for stats in report['dataset_statistics'].values():
            del stats['face_found_fraction']
    (out / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for name, tables in sweeps.items():
        write_sweep(out / f'sweep_{name}.csv', tables, args.face_roi)
    sweep_plot(out / 'sweep.png', sweeps[args.calib_split], best)
    # 单组图和失败样例使用未过滤结果；ROI 对照保存在表中。
    plots_and_failures(out, splits[test_split], best[False]['threshold'], False, args.worst)
    print('\nMode       Threshold    MAE   RMSE   Bias  Grade  Within1  Prec  Recall')
    for mode, result in results.items():
        for name, row in result['test'].items():
            print(f"{mode:10} {name:6}={row['threshold']:.2f} {row['mae']:6.2f} {row['rmse']:6.2f} {row['bias']:6.2f} {row['grade_accuracy']:6.3f} {row['grade_within_one_accuracy']:7.3f} {row['precision']:6.3f} {row['recall']:6.3f}")
    if args.face_roi:
        for name, records in splits.items():
            print(f"{name} 找到人脸的图片比例: {np.mean([r['has_face'] for r in records]):.3f}")
    print(f'图表和失败样例使用未过滤结果，输出目录: {out}')


if __name__ == '__main__':
    main()
