"""在素材里追动点：只在弧线附近的一条带子里找，避免被画面别处的亮点带跑。"""
from __future__ import annotations
import numpy as np
import cv2


def luma(img):
    f = np.asarray(img, dtype=np.float32)
    return f.mean(2) if f.ndim == 3 else f


def find_in_band(score, edge, dy0, dy1, x0=0, x1=None, sigma=5.0):
    """在「弧线上方 dy0 到下方 dy1」这条带里找 score 最大的位置，返回 (x, y)。
    dy 以弧线为 0，向下为正。score 是二维数组（越大越像动点）。"""
    h, w = score.shape
    g = cv2.GaussianBlur(score.astype(np.float32), (0, 0), sigma)
    yy = np.arange(h)[:, None]
    d = yy - np.asarray(edge)[None, :]
    m = (d >= dy0) & (d <= dy1)
    m[:, :x0] = False
    if x1 is not None:
        m[:, x1:] = False
    g = np.where(m, g, -np.inf)
    y, x = np.unravel_index(np.argmax(g), g.shape)
    return float(x), float(y)


def track_dot(frames, edge, dy0=-10, dy1=40, sigma=5.0, score="bright", x0=0, x1=None):
    """逐帧追动点，返回 N×2 数组 (x, y)。
    frames：可迭代的帧（BGR）。edge：素材的弧（每列 y，用 arc.detect_edge + arc.fit_edge 量）。
    score："bright" 找最亮，"dark" 找最暗（液滴、剪影），也可以传函数 f(frame) -> 二维数组。"""
    out = []
    for f in frames:
        if callable(score):
            s = score(f)
        elif score == "bright":
            s = luma(f)
        elif score == "dark":
            s = -luma(f)
        else:
            raise ValueError(score)
        out.append(find_in_band(s, edge, dy0, dy1, x0, x1, sigma))
    return np.array(out, dtype=np.float32)


def speed(track, k_range=None):
    """轨迹的平均速度（像素 / 帧），用直线拟合，不怕个别帧跳。"""
    p = np.asarray(track)[:, 0]
    k = np.arange(len(p)) if k_range is None else np.arange(*k_range)
    return float(np.polyfit(k, p[k], 1)[0])
