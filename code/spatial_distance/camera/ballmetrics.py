"""红球单体测量：连通域提取 + 几何指标。

为什么需要它：直接对全图做红色阈值时，画面左侧的橙色条纹物、右侧人脸肤色
都会混进统计，bbox 会贴住裁剪边界，宽度数据不可用。这里先阈值，再用连通域
只取包含球心种子的那一块。

用法：
    from redmetrics import grab, ball_metrics
    p,_,_ = grab('t1')
    print(ball_metrics(p))
"""
import numpy as np
from PIL import Image, ImageFilter

RED = lambda a: (a[:, :, 0] > 90) & (a[:, :, 0] - a[:, :, 1] > 45) & (a[:, :, 0] - a[:, :, 2] > 45)


def _label_largest(mask, seed_xy=None):
    """4 邻域 flood fill，返回面积最大的连通域 mask（若给 seed 则取含 seed 的域）。"""
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    best = np.zeros((h, w), bool)
    best_area = 0
    stack = []
    if seed_xy is not None:
        sx, sy = seed_xy
        stack = [(sy, sx)]
    else:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return best
        # 从最亮点附近开始
        stack = [(ys[len(ys) // 2], xs[len(xs) // 2])]
    while stack:
        y, x = stack.pop()
        if y < 0 or x < 0 or y >= h or x >= w or seen[y, x] or not mask[y, x]:
            continue
        seen[y, x] = True
        comp = []
        comp.append((y, x))
        comp_stack = [(y, x)]
        while comp_stack:
            cy, cx = comp_stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and mask[ny, nx]:
                    seen[ny, nx] = True
                    comp.append((ny, nx))
                    comp_stack.append((ny, nx))
        if len(comp) > best_area:
            best_area = len(comp)
            best = np.zeros((h, w), bool)
            ys2 = np.array([c[0] for c in comp])
            xs2 = np.array([c[1] for c in comp])
            best[ys2, xs2] = True
    return best


def ball_metrics(path, scale=4, roi=(600, 400, 1850, 1080)):
    """下采样后做连通域，再回到原图坐标，返回球本体的 bbox/宽高/中心/清晰度。"""
    im = Image.open(path).convert('RGB')
    x0, y0, x1, y1 = roi
    crop = im.crop((x0, y0, x1, y1))
    small = crop.resize((crop.width // scale, crop.height // scale), Image.BILINEAR)
    a = np.asarray(small).astype(np.int16)
    m = RED(a)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return dict(ok=False, reason='no red pixels')
    seed = (int(np.median(xs)), int((ys.max() + int(np.percentile(ys, 60))) // 2))
    comp = _label_largest(m, seed)
    ys, xs = np.nonzero(comp)
    if len(xs) < 50:
        return dict(ok=False, reason='component too small')
    bx0, bx1 = int(xs.min()) * scale + x0, (int(xs.max()) + 1) * scale + x0
    by0, by1 = int(ys.min()) * scale + y0, (int(ys.max()) + 1) * scale + y0
    full = np.asarray(im).astype(np.int16)
    fmask = RED(full)
    band = fmask[by0:by1, bx0:bx1]
    g = np.asarray(im.convert('L').filter(ImageFilter.FIND_EDGES)).astype(np.float32)
    sharp = float(g[by0:by1, bx0:bx1][band].mean()) if band.sum() > 200 else 0.0
    return dict(w=bx1 - bx0, h=by1 - by0, bbox=(bx0, by0, bx1, by1),
                center=(int(full[by0:by1, bx0:bx1, 0][band].mean() * 0),
                        None) if False else (int((bx0 + bx1) / 2), int((by0 + by1) / 2)),
                area_pct=round(float(band.mean() * 100), 1),
                sharp=round(sharp, 1),
                clip_bottom=bool(by1 >= 1074), clip_left=bool(bx0 <= 604),
                clip_right=bool(bx1 >= 1846))
