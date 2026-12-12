from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

IMG_SIZE = 128


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def features(img_path):
    im = Image.open(img_path)
    im = ImageOps.exif_transpose(im).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(im).astype(np.float32) / 255.0
    mean = arr.mean(axis=(0, 1))
    std = arr.std(axis=(0, 1))
    gray = np.asarray(im.convert("L")).astype(np.float32) / 255.0
    bright = np.array([(gray < 0.2).mean(), (gray > 0.8).mean(), gray.mean(), gray.std()], dtype=np.float32)
    edges = np.asarray(im.convert("L").filter(ImageFilter.FIND_EDGES)).astype(np.float32) / 255.0
    tex = np.array([edges.mean(), edges.std(), np.percentile(edges, 90)], dtype=np.float32)
    hsv = np.asarray(im.convert("HSV")).astype(np.float32)
    h = hsv[:, :, 0] / 255.0
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0
    hsvf = np.array([h.mean(), h.std(), s.mean(), s.std(), v.mean(), v.std(), (s > 0.5).mean(), (v < 0.35).mean()], dtype=np.float32)
    c = arr[40:88, 40:88].mean(axis=(0, 1))
    diff = np.abs(c - mean)
    hist = []
    for ch in range(3):
        hist.extend(np.histogram(arr[:, :, ch], bins=12, range=(0, 1), density=True)[0].tolist())
    grid = []
    for gy in range(4):
        for gx in range(4):
            patch = arr[gy * 32:(gy + 1) * 32, gx * 32:(gx + 1) * 32]
            grid.extend(patch.mean(axis=(0, 1)).tolist())
            grid.append(float(np.asarray(patch.mean(axis=2) < 0.25).mean()))
    return np.concatenate([mean, std, bright, tex, hsvf, diff, np.array(hist, dtype=np.float32), np.array(grid, dtype=np.float32)]).astype(np.float32)


def predict_quality(img_path, model_path):
    model_path = Path(model_path)
    m = np.load(model_path)
    w = m["w"]
    b = float(m["b"][0])
    mu = m["mu"]
    sd = m["sd"]
    x = (features(img_path) - mu) / sd
    p_good = float(sigmoid(x @ w + b))
    label = "good" if p_good >= 0.5 else "bad"
    return {"label_proposal": label, "prob_good": p_good, "confidence": max(p_good, 1 - p_good), "model": str(model_path)}
