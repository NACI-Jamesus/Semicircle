"""风沙：一层有独立轨迹的沙粒，沿弧面一跳一跳往右走。

《寓言》火星沙丘的沙子改了七版才过，得出的规则：
- 一张噪声图在画面上平移，看起来永远是「贴上去的一层」。真正让人觉得在流动的，是每颗都有自己轨迹的粒子。
- 底图不能动。任何让人觉得沙丘本身在变形的东西，都会被读成液体。
- 运动方向要有物理理由。扬尘往上斜，会被读成「被吸上去」。
- 先量参考视频，再写代码。

这里的实现：粒子在「地面坐标」里走（u 沿风向，v 是到弧线的深度），近大远小；
跳跃高度贴着弧线最高、往坡下递减；每颗画成 2–8 像素的短痕（顺着坡度），双线性分摊到像素上。
"""
from __future__ import annotations
import numpy as np
import cv2


class Saltation:
    def __init__(self, arc, size, n=60000, speed=(5.0, 11.0), n_frames=None, lanes=150, lane_share=0.68,
                 far=0.70, near=1.30, depth=1.0, seed=2026):
        """arc：全片的弧（会按 size 宽度缩放）。size：(宽, 高)。n：粒子数（1080p 上用 15 万左右）。
        speed：近处的速度范围（像素 / 帧，按 size 分辨率）。
        n_frames：给定时，所有粒子按这个帧数精确循环（整片要首尾相接时用）；不给就单向流过。
        lanes、lane_share：约三分之二的粒子集中在固定的「沙道」里，看起来是一条条风痕。
        far、near：弧线处和画面底部的透视缩放。depth：粒子分布到弧下多深（0..1，1 = 到画面底）。"""
        self.w, self.h = size
        self.arc = arc.resized(self.w) if arc.width != self.w else arc
        self.far, self.near = far, near
        self.dmax = (self.h - float(np.min(self.arc.ys))) * depth
        self.n_frames = n_frames
        r = np.random.default_rng(seed)
        lane_v = np.sort(r.uniform(0, 1, lanes) ** 1.12)
        in_lane = r.uniform(0, 1, n) < lane_share
        v = np.where(in_lane, lane_v[r.integers(0, lanes, n)] + r.normal(0, 0.002, n), r.uniform(0, 1, n) ** 1.12)
        self.v = np.clip(v, 0.0, 1.0)
        self.spd = r.uniform(*speed, n)                       # 近处的速度；远处按透视变慢
        if n_frames:                                          # 精确循环：每颗粒子的轨道长 = 速度 × 帧数
            self.L = self.spd * n_frames
            self.u0 = r.uniform(0, 1, n) * self.L
        else:                                                 # 单向流过：起点铺满「画面左侧以外」到画面右缘
            span = self.w / far + speed[1] * 400
            self.u0 = r.uniform(-span + self.w / far, self.w / far, n)
        self.q = r.integers(3, 8, n)                          # 跳跃频率（每 n_frames 跳几次，或每 ~40 帧）
        self.ph = r.uniform(0, 1, n)
        self.h0 = np.abs(r.normal(0, 1, n)) * 1.3 + 0.3
        self.br = r.uniform(0.35, 1.0, n) ** 1.5

    def alpha(self, n):
        """第 n 帧的沙粒遮罩（高 × 宽，0..1）。用法：img = img·(1-α) + 沙色·α。"""
        w, h = self.w, self.h
        if self.n_frames:
            u = np.mod(self.u0 + self.spd * n, self.L)
            per = self.n_frames
        else:
            u = self.u0 + self.spd * n
            per = 40.0
        P = self.far + (self.near - self.far) * self.v
        x = u * P
        ok = (x > -20) & (x < w + 20)
        x, P, v = x[ok], P[ok], self.v[ok]
        idx = np.where(ok)[0]
        dep = v * self.dmax
        hop = np.abs(np.sin(np.pi * (self.q[idx] * n / per + self.ph[idx])))
        lift = self.h0[idx] * (1.0 + 5.5 * np.exp(-dep / 26.0) * self.br[idx]) * P * hop
        xs_ = np.clip(x, 0, w - 1)
        ry = self.arc.y(xs_)
        sl = self.arc.slope(xs_)
        y = ry + dep - lift
        a = self.br[idx] * (0.55 + 0.45 * P) * (0.55 + 0.45 * hop)
        ln = self.spd[idx] * P * 0.55                         # 短痕长度 ≈ 半帧的位移
        acc = np.zeros(h * w, np.float32)
        for s in (0.0, 0.34, 0.67, 1.0):
            px, py = x - s * ln, y - s * ln * sl
            x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
            fx, fy = px - x0, py - y0
            for ox, oy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                xi, yi = x0 + ox, y0 + oy
                k = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                acc += np.bincount(yi[k] * w + xi[k], weights=(a * wt)[k] * 0.25, minlength=h * w).astype(np.float32)
        return 1 - np.exp(-cv2.GaussianBlur(acc.reshape(h, w), (0, 0), 0.55) * 2.6)


def periodic_noise(w, h, sx, sy, seed):
    """可平铺的平滑噪声（单位标准差），特征尺寸约 sx × sy 像素。宽度 = 每帧位移 × 循环帧数时可精确循环。"""
    r = np.random.default_rng(seed).normal(0, 1, (h, w))
    F = np.fft.rfft2(r)
    fx = np.fft.rfftfreq(w)[None, :]
    fy = np.fft.fftfreq(h)[:, None]
    F *= np.exp(-2 * (np.pi ** 2) * ((fx * sx) ** 2 + (fy * sy) ** 2))
    n = np.fft.irfft2(F, s=(h, w))
    return ((n - n.mean()) / n.std()).astype(np.float32)


class CrestDust:
    """贴着弧线的薄尘，沿弧往右飘，没有向上的倾斜。只能当粒子层的陪衬：单独用就是「平移的噪声」。"""

    def __init__(self, arc, size, speed=4.0, thickness=30.0, seed=55):
        self.w, self.h = size
        self.arc = arc.resized(self.w) if arc.width != self.w else arc
        self.speed = speed
        self.N1 = periodic_noise(2048, 256, 80, 12, seed)
        self.N2 = periodic_noise(2048, 256, 30, 5, seed + 1)
        yy = np.arange(self.h, dtype=np.float32)[:, None]
        self.d = yy - self.arc.ys[None, :].astype(np.float32)              # 到弧线的距离，下正上负
        self.prof = np.where(self.d < 0, np.exp(self.d / thickness), np.exp(-self.d / (thickness * 0.6))).astype(np.float32)
        self.xx = np.broadcast_to(np.arange(self.w, dtype=np.float32)[None, :], (self.h, self.w))

    def alpha(self, n):
        def s(N, u, v):
            return cv2.remap(N, np.mod(u, N.shape[1]).astype(np.float32), np.mod(v, N.shape[0]).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        v = self.d * 2.0 + 128
        f = s(self.N1, self.xx - self.speed * n, v) + 0.5 * s(self.N2, self.xx * 1.06 - self.speed * 1.5 * n, v * 1.1 + 40)
        return np.clip(f / 1.5 * 0.42 + 0.48, 0, 1) ** 1.35 * self.prof
