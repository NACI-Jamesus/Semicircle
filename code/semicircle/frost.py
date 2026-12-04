"""毛玻璃和水流扭曲：结尾字幕、鸣谢的背景。

- 大半径模糊，横向比竖向更虚（约 1.7 倍），再叠一层缓慢的水流扭曲，像隔着一层流水看。
- 毛玻璃上不加颗粒，只加不到一个色阶的抖动（grain.dither），打散色带。
- 1080p 下大半径模糊很慢：先缩到 1/4、模糊、再放回，结果几乎一样，速度快几十倍。
- 水流扭曲的位移场要抹得很平（大尺度平滑），让东西整体跟着水晃，而不是被剪切变形。
"""
from __future__ import annotations
import numpy as np
import cv2
from .sand import periodic_noise


def frost(img, sigma_y, aniso=1.7, fast=True):
    """各向异性的大半径模糊。sigma_y：竖向模糊半径（像素）；横向 = sigma_y × aniso。"""
    f = np.asarray(img, dtype=np.float32)
    if sigma_y <= 0.3:
        return f
    h, w = f.shape[:2]
    if fast and sigma_y > 12:
        small = cv2.resize(f, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma_y * aniso / 4, sigmaY=sigma_y / 4,
                                 borderType=cv2.BORDER_REFLECT)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(f, (0, 0), sigmaX=sigma_y * aniso, sigmaY=sigma_y, borderType=cv2.BORDER_REFLECT)


class WaterWarp:
    """缓慢流动的位移场。field(t) 返回 (dx, dy)，单位像素；apply(img, t) 直接扭曲图像。
    amp：位移的典型幅度（标准差，像素，按 1080p 计，会随分辨率缩放；峰值约是它的 3 倍）；scale：水纹的大小（画面高度的比例）；
    speed：流速（画面高度 / 秒）；vy：竖向位移相对横向的比例（小于 1 时更像水平的水流）；smooth：额外平滑。"""

    def __init__(self, size, amp=10.0, scale=0.18, speed=0.04, vy=0.5, smooth=70.0, fps=25, seed=7):
        self.w, self.h = size
        s = self.h / 1080
        self.amp, self.vy, self.fps = amp * s, vy, fps
        cell = max(8.0, scale * self.h)
        self.N = [periodic_noise(1024, 1024, cell / 4, cell / 4, seed + i) for i in range(2)]
        self.k = 1024 / (self.h * 2.0)
        self.speed = speed * self.h
        self.smooth = smooth * s
        self.xx, self.yy = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))

    def field(self, t):
        sec = t / self.fps
        out = []
        for i, N in enumerate(self.N):
            u = (self.xx + self.speed * sec * (1 if i == 0 else -0.6)) * self.k
            v = (self.yy + self.speed * sec * 0.3) * self.k
            d = cv2.remap(N, np.mod(u, 1024).astype(np.float32), np.mod(v, 1024).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            if self.smooth > 1:
                small = cv2.resize(d, (max(8, self.w // 8), max(8, self.h // 8)), interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), self.smooth / 8)
                d = cv2.resize(small, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
                d /= d.std() + 1e-6
            out.append(d)
        return out[0] * self.amp, out[1] * self.amp * self.vy

    def apply(self, img, t, strength=1.0):
        dx, dy = self.field(t)
        return cv2.remap(np.asarray(img, dtype=np.float32), self.xx + dx * strength, self.yy + dy * strength,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def dissolve_front(h, w, progress, width=0.35, wave=None):
    """从上往下的溶解：progress 0→1 时，波前从画面顶部移到底部以下。
    width：每个位置从开始到溶完占全程的比例；wave：可选的 (h, w) 起伏图（像素），让波前随水流起伏。
    返回每个像素的「还剩多少」（1 = 完整，0 = 溶完）。"""
    yy = np.arange(h, dtype=np.float32)[:, None] / h
    yy = np.broadcast_to(yy, (h, w)).copy()
    if wave is not None:
        yy += wave / h
    front = progress * (1 + width) - width
    u = np.clip((yy - front) / width, 0, 1)
    return u * u * (3 - 2 * u)
