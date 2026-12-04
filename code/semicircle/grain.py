"""胶片颗粒。放在成片的最后一步、在成片分辨率上加。

为什么要最后加
- 小样不加颗粒：颗粒会干扰判断，还浪费渲染时间。
- 烧进 720p 的颗粒放大到 1080p 会变成一团团的脏斑；超分模型会把它当细节放大或者抹成污渍。
- 平台二次压缩会把每帧都在变的颗粒压成糊块，所以给平台的低码率版本（例如 720p）可以不加。

做法
- 每帧不同的随机数（按帧号做种子，重渲某一帧结果不变）。
- 中间调最强，高光减半，纯黑为 0（颗粒不会把黑场抬灰）。
- 颗粒大小按分辨率缩放：同一套参数在 720p 和 1080p 上看起来一样粗。
"""
from __future__ import annotations
import numpy as np
import cv2


def luma_weight(lum):
    """颗粒强度随亮度的变化：黑 0 → 暗部很快升到 1 → 中间调 1 → 白 0.5。lum 取 0..1。"""
    rise = np.clip(lum / 0.18, 0, 1)
    fall = 1 - 0.5 * np.clip((lum - 0.5) / 0.5, 0, 1)
    return rise * fall


def film_grain(img, n, amount=2.2, chroma=0.35, ref_height=720, seed=0):
    """img：BGR，0..255（uint8 或 float32）。n：帧号。amount：颗粒标准差（8 位色阶），
    ref_height 分辨率下的值；chroma：彩色噪声相对亮度噪声的比例（半分辨率，更柔）。
    返回 float32，未截断。"""
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape[:2]
    s = h / ref_height
    rng = np.random.default_rng((seed * 1_000_003 + n) & 0xFFFFFFFF)
    g = rng.standard_normal((h, w)).astype(np.float32)
    if s > 1.05:                                       # 分辨率高于参考时，把颗粒放大同样倍数
        g = cv2.GaussianBlur(g, (0, 0), 0.55 * s)
        g /= g.std() + 1e-6
    lum = f.mean(2) / 255.0 if f.ndim == 3 else f / 255.0
    wgt = luma_weight(lum)
    out = f + (amount * g * wgt)[..., None] if f.ndim == 3 else f + amount * g * wgt
    if chroma > 0 and f.ndim == 3:
        c = rng.standard_normal((max(1, h // 2), max(1, w // 2), 3)).astype(np.float32)
        c = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
        c /= c.std() + 1e-6
        out += amount * chroma * c * wgt[..., None]
    return out


def dither(img, n, levels=0.5, seed=1):
    """只加不到一个色阶的随机抖动，用来打散大面积渐变（毛玻璃、天空）里的色带。"""
    rng = np.random.default_rng((seed * 7919 + n) & 0xFFFFFFFF)
    return np.asarray(img, dtype=np.float32) + rng.uniform(-levels, levels, np.shape(img)).astype(np.float32)


def gate_weave(img, n, amp_px=0.6, seed=2):
    """轻微的画面抖动（胶片过片门的不稳）。amp_px 按 1080p 计，会随分辨率缩放。"""
    h, w = img.shape[:2]
    s = h / 1080
    rng = np.random.default_rng((seed * 104729 + n) & 0xFFFFFFFF)
    dx, dy = rng.normal(0, amp_px * s, 2)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(np.asarray(img, dtype=np.float32), m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
