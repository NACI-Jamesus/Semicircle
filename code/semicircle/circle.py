"""整圆段：每张图一直往中心推、先快后慢，镜头之间 2–3 帧快速叠化，下一张的主体落在上一张的画面中心。

参数来自逐帧实测官方整圆段（25 帧/秒）：
- 每张 16 帧（0.64 秒）。按自己的配乐剪时，改成一拍一张。
- 每张累计推近约 1.3–1.5 倍（个别重点镜头到 1.7 倍）：头几帧每帧放大约 4–5%，之后平滑减速。
  如果每帧倍率突然从 4.8% 掉到 0.8%，看起来像急刹车；要让对数速度线性下降，而不是分段。
- 推进统一在后期加：生成视频时镜头锁死，只让画面里的东西动。所以每个元素本身要有明显的自然运动。
- 标签比画面慢半步：旧标签提前约 1 帧开始淡出，新标签晚 1–2 帧才出现。
- 环套环转场（新的环把上一张包在洞里）：洞里旧画面每帧剩 55%、27%、14%、6%、3%，第 3 帧基本就没了。
"""
from __future__ import annotations
import math
import numpy as np
import cv2


def push_scales(n, total=1.45, first_rate=1.04, first_frames=3, end_rate=None):
    """一张图 n 帧里每帧的累计放大倍数（第 0 帧 = 1）。
    前 first_frames 帧每帧乘 first_rate；之后每帧的倍率在对数上线性下降到 end_rate，
    end_rate 不给时自动求，使整张累计放大 = total。返回长度 n 的数组。"""
    r0 = math.log(first_rate)
    k = n - 1 - first_frames                       # 减速段的步数
    if k <= 0:
        steps = [r0] * (n - 1)
    else:
        need = math.log(total) - r0 * first_frames
        if end_rate is None:                       # 减速段 k 步从 r0 线性降到 r_end，总和 = (k+1)(r0+r_end)/2 - r0
            r_end = 2 * (need + r0) / (k + 1) - r0
            if r_end < 0:
                raise ValueError(f"total={total} 太小：前 {first_frames} 帧每帧 ×{first_rate} 之后无法平滑减速到这个倍数，"
                                 "请调大 total，或调小 first_rate / first_frames")
        else:
            r_end = math.log(end_rate)
        steps = [r0] * first_frames + list(np.linspace(r0, r_end, k + 1)[1:])
    return np.exp(np.concatenate([[0.0], np.cumsum(steps)]))[:n]


def zoom_about(img, s, cx=None, cy=None, interp=cv2.INTER_CUBIC):
    """以 (cx, cy) 为中心放大 s 倍（默认画面中心）。"""
    h, w = img.shape[:2]
    cx = (w - 1) / 2 if cx is None else cx
    cy = (h - 1) / 2 if cy is None else cy
    m = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    return cv2.warpAffine(np.asarray(img, dtype=np.float32), m, (w, h), flags=interp, borderMode=cv2.BORDER_REFLECT)


def centre_on(img, subject_xy):
    """把素材里主体的位置平移到画面中心（下一张的主体要落在上一张的画面中心）。"""
    h, w = img.shape[:2]
    dx, dy = (w - 1) / 2 - subject_xy[0], (h - 1) / 2 - subject_xy[1]
    return cv2.warpAffine(np.asarray(img, dtype=np.float32), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def dissolve_weight(i, n=3):
    """叠化第 i 帧（0..n-1）里新画面的权重。n=3 时是 0.25、0.5、0.75，接近硬切但不跳。"""
    return (i + 1) / (n + 1)


HOLE_FADE = (0.55, 0.27, 0.14, 0.06, 0.03)     # 环套环：洞里旧画面每帧剩多少


def ring_reveal(prev, new, hole_mask, i, fade=HOLE_FADE):
    """环套环转场第 i 帧：新画面在外面，旧画面透过新环的洞露出来并迅速变暗。
    hole_mask：新画面里环中间那个洞（1 = 洞，羽化过的 0..1）。"""
    k = fade[i] if i < len(fade) else 0.0
    m = (np.asarray(hole_mask, dtype=np.float32) * k)[..., None]
    return np.asarray(new, dtype=np.float32) * (1 - m) + np.asarray(prev, dtype=np.float32) * m


def disk_mask(h, w, r, cx=None, cy=None, feather=2.0):
    cx = (w - 1) / 2 if cx is None else cx
    cy = (h - 1) / 2 if cy is None else cy
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip((r - np.hypot(xx - cx, yy - cy)) / feather + 0.5, 0, 1)


def label_alpha(f, start, length, lag_in=2, lead_out=1, fade=3):
    """标签的透明度：画面在 start 帧切进来，标签晚 lag_in 帧才开始淡入；
    下一张切进来之前 lead_out 帧开始淡出。fade 是淡入淡出的帧数。"""
    a = np.clip((f - (start + lag_in)) / fade, 0, 1)
    b = np.clip(((start + length - lead_out) - f) / fade, 0, 1)
    return float(min(a, b))
