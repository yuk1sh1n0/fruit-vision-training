"""红球闭环取景工具：抓帧 + 红色分割 + 指标量化。

用法（在 execute_code 里）：
    import sys; sys.path.insert(0, r'D:\\date\\camera_check')
    from redmetrics import grab, metrics, report

    p = grab('step_x')          # 抓一帧 1920x1080 到 D:\\date\\camera_check\\step_x.jpg
    m = metrics(p); report(p, m)

判定闭环是否到位（经验阈值，1080p）：
    - frac 在 2%~12%：目标在合理取景范围内，不贴脸也不是远处小点
    - sharp > 8：边缘清晰（贴脸虚焦时只有 1.5~4）
    - edge = False：红区不触画面四边，即目标完整入画
    - |center_x-960|、|center_y-540| 越小越居中
"""
import subprocess
import numpy as np
from PIL import Image, ImageFilter

OUT_DIR = r'D:\date\camera_check'
CAM = 'video=USB Camera'


def grab(name, size='1920x1080', vcodec='mjpeg', frames=5, timeout=90):
    """抓一帧，返回 Windows 路径。多帧取最后一帧，避开刚上电的暗帧。"""
    out = rf'{OUT_DIR}\{name}.jpg'
    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error',
        '-f', 'dshow', '-rtbufsize', '8M',
        '-video_size', size, '-framerate', '30',
    ]
    if vcodec == 'mjpeg':
        cmd += ['-vcodec', 'mjpeg']
    else:
        cmd += ['-pixel_format', vcodec]
    cmd += ['-i', CAM, '-frames:v', str(frames), '-update', '1', '-y', out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not r.returncode == 0:
        pass
    return out, r.returncode, r.stderr.strip()[-300:]


def metrics(path):
    im = Image.open(path).convert('RGB')
    a = np.asarray(im).astype(np.int16)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mask = (R > 90) & (R - G > 45) & (R - B > 45)
    h, w = mask.shape
    frac = float(mask.mean() * 100)
    g = np.asarray(im.convert('L').filter(ImageFilter.FIND_EDGES)).astype(np.float32)
    sharp = float(g[mask].mean()) if mask.sum() > 200 else 0.0
    ys, xs = np.where(mask)
    if len(xs) > 200:
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        center = (int(xs.mean()), int(ys.mean()))
        edge = bbox[0] < 5 or bbox[1] < 5 or bbox[2] > w - 6 or bbox[3] > h - 6
        b = mask[bbox[1]:bbox[3] + 1, bbox[0]:bbox[2] + 1]
        fill = float(b.mean() * 100)
    else:
        bbox = center = None
        edge = False
        fill = 0.0
    return dict(size=(w, h), frac=round(frac, 2), sharp=round(sharp, 1),
                bbox=bbox, center=center, fill=round(fill, 1),
                edge=bool(edge), ok=bool(2 <= frac <= 12 and sharp > 8 and not edge))


def report(path, m):
    print(path.split('\\')[-1], m)
    return m


# 红球 ROI（只看画面下方中央，避开左边橙色条纹物和右侧人脸肤色）
ROI = (700, 520, 1750, 1080)


def roi_metrics(path, roi=ROI):
    """只统计 ROI 内的红色像素，避免场景里其他偏红物体污染指标。"""
    im = Image.open(path).convert('RGB')
    x0, y0, x1, y1 = roi
    crop = im.crop((x0, y0, x1, y1))
    a = np.asarray(crop).astype(np.int16)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mask = (R > 90) & (R - G > 45) & (R - B > 45)
    h, w = mask.shape
    frac = float(mask.mean() * 100)
    g = np.asarray(crop.convert('L').filter(ImageFilter.FIND_EDGES)).astype(np.float32)
    sharp = float(g[mask].mean()) if mask.sum() > 200 else 0.0
    ys, xs = np.where(mask)
    if len(xs) > 200:
        bbox = (int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0, int(ys.max()) + y0)
        size = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        center = (int(xs.mean()) + x0, int(ys.mean()) + y0)
        edge = bbox[0] <= x0 + 2 or bbox[1] <= y0 + 2 or bbox[2] >= x1 - 4 or bbox[3] >= y1 - 4
    else:
        bbox = size = center = None
        edge = False
    return dict(frac=round(frac, 2), sharp=round(sharp, 1), bbox=bbox,
                w_h=size, center=center, edge=bool(edge))
