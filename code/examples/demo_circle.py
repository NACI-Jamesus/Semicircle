"""整圆段演示：6 张图，每张 16 帧，一直往中心推、先快后慢；张与张之间 3 帧叠化；
第 4 张用「环套环」进场；标签比画面慢半步。所有画面由代码生成。运行：

    python3 demo_circle.py          # 960×540，输出 out/demo_circle.mp4
    python3 demo_circle.py --hd     # 1920×1080

几条规矩（来自逐帧实测官方整圆段）：
- 每张推近约 1.45 倍：头 3 帧每帧 ×1.04，之后对数速度线性下降（不是突然降速，否则像急刹车）。
- 下一张的主体落在上一张的画面中心（这里都在正中）。
- 相邻两张同一个色系，再跳到下一种颜色。
- 标签大小不随推镜变化。
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from semicircle import circle as C                                  # noqa: E402
from semicircle.sand import periodic_noise                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hd", action="store_true")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
args = ap.parse_args()

W, H = (1920, 1080) if args.hd else (960, 540)
S = W / 960.0
L = 16                                     # 每张帧数
DIS = 3                                    # 叠化帧数
NAMES = ["ripple", "cells", "ember ring", "corona", "star trails", "petals"]
N = L * len(NAMES)
SCALES = C.push_scales(L + DIS, total=1.58, first_rate=1.04, first_frames=3)   # 多算 DIS 帧：叠化时旧画面还在继续推

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
cx, cy = (W - 1) / 2, (H - 1) / 2
R = np.hypot(xx - cx, yy - cy) / S
TH = np.arctan2(yy - cy, xx - cx)
NZ = periodic_noise(1024, 1024, 8, 8, 3)
NZ2 = periodic_noise(1024, 1024, 30, 30, 4)


def tex(N_, u, v):
    return cv2.remap(N_, np.mod(u, 1024).astype(np.float32), np.mod(v, 1024).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def col(c, a):
    return a[..., None] * np.array(c, np.float32)


# 每个主体：t 是镜头内帧号。都画在画面正中（下一张的主体落在上一张的中心）。
def ripple(t):
    w = np.sin(R * 0.16 - t * 0.55) * np.exp(-R / 260)
    img = col((120, 95, 20), np.ones_like(R)) + col((90, 80, 30), 0.5 + 0.5 * w)
    return img + col((255, 240, 200), np.clip(w - 0.6, 0, 1) * 1.4)


def cells(t):
    img = col((40, 70, 20), np.ones_like(R)) + col((60, 140, 60), ss(150, 120, R))
    n = tex(NZ, (xx / S) * 1.4 + t * 1.2, (yy / S) * 1.4 - t * 0.6)
    img += col((80, 200, 120), np.clip(n - 0.8, 0, 1) * ss(150, 120, R))
    return img + col((180, 255, 200), np.exp(-((R - 150) / 3) ** 2) * 0.6)


def ember(t):
    ring = np.exp(-((R - 135) / 26) ** 2)
    fl = tex(NZ2, TH * 160 + t * 3.0, R * 0.8 - t * 2.5) * 0.5 + 0.6
    a = np.clip(ring * fl, 0, 1.4)
    return col((10, 12, 22), np.ones_like(R)) + col((40, 120, 255), a) + col((150, 220, 255), np.clip(a - 0.8, 0, 1))


CORONA_HOLE = 92


def corona(t):
    fl = tex(NZ2, TH * 220 - t * 2.0, R * 0.5 - t * 1.5) * 0.4 + 0.8
    glow = np.exp(-np.clip(R - CORONA_HOLE, 0, None) / 30) * (R > CORONA_HOLE) * fl
    return col((20, 60, 160), glow) + col((140, 220, 255), np.exp(-((R - CORONA_HOLE) / 2.5) ** 2) * 1.2)


def star_trails(t):
    img = col((50, 20, 8), np.ones_like(R)) + col((60, 30, 10), ss(400, 0, R))
    deg = (TH + np.pi) * 180 / np.pi
    trails = np.clip(tex(NZ, R * 2.6, deg * 0.35 + t * 0.5) - 1.6, 0, None)      # 沿圆周拉长的噪声 = 一段段星轨
    return img + col((255, 225, 200), trails * 1.6)


def petals(t):
    k = np.cos(TH * 14 + 0.02 * t) * 0.5 + 0.5
    inner = ss(230, 60, R + 40 * k)
    img = col((60, 10, 50), np.ones_like(R)) + col((150, 40, 220), inner * (0.6 + 0.4 * k))
    return img + col((120, 220, 255), np.exp(-R / 18) * 1.2)


SUBJ = [ripple, cells, ember, corona, star_trails, petals]
FONT = None
for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"):
    try:
        FONT = ImageFont.truetype(path, int(15 * S))
        break
    except OSError:
        pass
FONT = FONT or ImageFont.load_default()


def shot_img(k, t):
    """第 k 张、镜头内第 t 帧（已推镜）。"""
    return C.zoom_about(SUBJ[k](t), float(SCALES[min(t, len(SCALES) - 1)]))


def frame(f):
    k, t = divmod(f, L)
    img = shot_img(k, t)
    if k > 0 and t < DIS:
        prev = shot_img(k - 1, L + t)                  # 旧画面继续推
        if SUBJ[k] is corona:                          # 环套环：旧画面从新环的洞里露出来，迅速变暗
            hole = C.disk_mask(H, W, CORONA_HOLE * S * SCALES[t], feather=2 * S)
            img = C.ring_reveal(prev, img, hole, t)
        else:
            a = C.dissolve_weight(t, DIS)
            img = prev * (1 - a) + img * a
    # 标签：比画面慢半步，大小不随推镜变化
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    for j in (k - 1, k):
        if j < 0:
            continue
        a = C.label_alpha(f, j * L, L, lag_in=2, lead_out=1, fade=2)
        if a <= 0:
            continue
        txt = f"\\ {NAMES[j]} \\"
        bb = d.textbbox((0, 0), txt, font=FONT)
        pos = ((W - (bb[2] - bb[0])) / 2, (H - (bb[3] - bb[1])) / 2)
        d.text(pos, txt, font=FONT, fill=int(255 * a))
    m = np.asarray(mask, np.float32)[..., None] / 255.0
    return np.clip(img * (1 - m) + 238 * m, 0, 255).astype(np.uint8)


os.makedirs(args.out, exist_ok=True)
out = os.path.join(args.out, "demo_circle.mp4")
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                      "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
                      "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                      "-vf", "scale=out_color_matrix=bt709", out], stdin=subprocess.PIPE)
for f in range(N):
    p.stdin.write(np.ascontiguousarray(frame(f)).tobytes())
p.stdin.close()
p.wait()
print("每帧累计放大：", " ".join(f"{s:.3f}" for s in SCALES[:L]))
print("写好", out)
