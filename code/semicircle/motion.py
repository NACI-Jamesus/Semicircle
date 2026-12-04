"""运动：运动模糊、光流慢放、车轮效应的速度上限。"""
from __future__ import annotations
import math
import numpy as np
import cv2


def motion_blur(render, t, disp_px, shutter=0.5, max_samples=48):
    """快门时间内多次采样再平均。
    render(t) 返回 float32 图像；t 是帧号（可以是小数）；disp_px 是这一帧里画面最快的东西移动多少像素。
    采样数按位移自适应，约每个采样移动 1 像素。采样太少会出现梳齿状的重影。"""
    n = int(np.clip(math.ceil(abs(disp_px) * shutter), 1, max_samples))
    if n == 1:
        return render(t)
    acc = None
    for i in range(n):
        img = render(t + shutter * (i / (n - 1) - 0.5)).astype(np.float32)
        acc = img if acc is None else acc + img
    return acc / n


def no_wagon_wheel(period_px, safety=1 / 3):
    """重复图案（刻度、齿、马、辐条）每帧最多能移动多少像素，超过就会看起来往回转。
    经验值：不超过图案间距的约三分之一。"""
    return period_px * safety


_DIS = None


def flow_interp(a, b, f):
    """在两帧 a、b 之间按比例 f（0..1）用光流插一帧。视频生成的片段太快、要慢放时用。"""
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ga = cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(np.clip(b, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    flow = _DIS.calc(ga, gb, None)
    h, w = ga.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wa = cv2.remap(a, xx - f * flow[..., 0], yy - f * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(b, xx + (1 - f) * flow[..., 0], yy + (1 - f) * flow[..., 1], cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    return wa * (1 - f) + wb * f


def sample(get_frame, k, flow=True):
    """取素材第 k 帧（k 可以是小数）。flow=True 用光流插帧，否则线性叠化。
    get_frame(i) 返回第 i 帧（整数）。"""
    k0 = int(math.floor(k))
    f = k - k0
    if f < 1e-3:
        return np.asarray(get_frame(k0), dtype=np.float32)
    a, b = get_frame(k0), get_frame(k0 + 1)
    if flow:
        return flow_interp(a, b, f)
    return np.asarray(a, np.float32) * (1 - f) + np.asarray(b, np.float32) * f


def damped_settle(t, amp, freq=1.2, decay=4.0):
    """阻尼振荡：指针、转轮停下时回弹一次。t 秒，返回偏移量（从 amp 衰减到 0）。"""
    return amp * math.exp(-decay * t) * math.cos(2 * math.pi * freq * t)
