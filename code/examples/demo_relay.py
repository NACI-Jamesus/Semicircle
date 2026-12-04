"""动点接力演示：6 个镜头、125 BPM（25 帧/秒下一拍正好 12 帧）、每镜两拍。
所有画面都由代码生成，不需要任何素材。运行：

    python3 demo_relay.py                 # 960×540，输出到 out/
    python3 demo_relay.py --hd            # 1920×1080
    python3 demo_relay.py --guides        # 另出一版带辅助线的（全片弧线、计划位置、速度）

演示了这几件事：
1. 每个镜头的画面先按「它自己的弧」生成（弧顶高低、弯度都不一样，模拟每张图、每段视频各不相同），
   再用 arc.remap_to_arc 对齐到全片统一的弧。切镜头时弧线不跳。
2. 动点的位置来自 relay.plan 的一张表：位置严格连续，速度只在切点处换挡（2.6 → 4.6 → 7.2 像素/帧）。
3. 第 4 镜模拟「视频素材」：素材里的液滴按它自己的速度、在它自己的位置走。
   先用 track.track_dot 量出轨迹，再用 relay.fit_clip 算出取景和播放速度，让液滴正好接上前后镜头的动点。
4. 渲染完再从成片里把动点追一遍，和计划的位置比，打印误差。
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from semicircle import arc as A, relay, track, sand, grain           # noqa: E402
from semicircle.sand import periodic_noise                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--hd", action="store_true", help="1920×1080（默认 960×540）")
ap.add_argument("--guides", action="store_true", help="另出一版带辅助线的")
ap.add_argument("--grain", action="store_true", help="成片那样加颗粒（默认不加：小样不加颗粒）")
ap.add_argument("--keyframes", default="", help="只出这些帧的 PNG，例如 10,40,80（检查画面用）")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
args = ap.parse_args()

W, H = (1920, 1080) if args.hd else (960, 540)
S = W / 960.0                                   # 所有像素量按 960 宽写，乘 S
FPS, BPM = 25, 125
BEAT = 12                                       # 60 × 25 / 125
CUTS = [i * 2 * BEAT for i in range(7)]         # 6 镜，每镜两拍：[0, 24, 48, ..., 144]
N = CUTS[-1]

FILM_ARC = A.Arc.circle(W, apex_y=0.50 * H, sag=0.072 * H)           # 全片的弧
SHOTS = relay.plan(CUTS, x_start=110 * S, speeds=[2.6 * S, 2.6 * S, 4.6 * S, 4.6 * S, 7.2 * S, 7.2 * S])

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def src_edge(apex_y, sag, apex_x=0.5, width=W, height=H):
    """每个镜头「自己的弧」：故意和全片的弧不一样。"""
    return A.Arc.circle(width, apex_y=apex_y * height, sag=sag * height, apex_x=apex_x * width).ys.astype(np.float32)


def glow(img, x, y, sigma, color, amp, vx=0.0):
    """在 (x, y) 加一个高斯光点；vx 是这一帧的位移，按半帧快门拉成短痕（运动模糊）。"""
    n = max(1, int(abs(vx) * 0.5) + 1)
    r = int(sigma * 4 + abs(vx) + 2)
    x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
    if x0 >= x1 or y0 >= y1:
        return
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    acc = 0
    for i in range(n):
        cx = x + (vx * 0.5) * ((i / (n - 1) - 0.5) if n > 1 else 0)
        acc = acc + np.exp(-((gx - cx) ** 2 + (gy - y) ** 2) / (2 * sigma * sigma)) / n
    img[y0:y1, x0:x1] += acc[..., None] * np.array(color, np.float32) * amp


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


NZ = {k: periodic_noise(1024, 1024, s1, s2, seed) for k, (s1, s2, seed) in {
    "fine": (6, 2, 1), "mid": (40, 12, 2), "big": (160, 60, 3), "curt": (14, 220, 4), "cry": (5, 5, 5),
    "star": (1.2, 1.2, 6), "band": (120, 10, 7)}.items()}


def tex(name, u, v):
    N = NZ[name]
    return cv2.remap(N, np.mod(u, 1024).astype(np.float32), np.mod(v, 1024).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def mix(c0, c1, t):
    return np.array(c0, np.float32) * (1 - t[..., None]) + np.array(c1, np.float32) * t[..., None]


# ============================================================================ 6 个镜头的画面（BGR）
# 每个 plate_*(t, e) 按传入的弧 e（每列 y）画画面；t 是镜头内的帧号。

def plate_dune(t, e):
    d = (yy - e[None, :]) / S                          # 到弧线的距离（960 基准像素），下正上负
    sky = mix((78, 52, 40), (95, 150, 222), smooth(-260, 0, d) ** 1.6)
    sky += (smooth(-60, 0, d) ** 3)[..., None] * np.array([40, 90, 150], np.float32)
    warp = 14 * tex("big", xx / S, d * 0.6)
    rip = np.sin(2 * np.pi * ((xx / S) * 0.035 + d * 0.11 + warp * 0.08)) * np.exp(-np.clip(d, 0, None) / 160)
    body = mix((76, 120, 176), (24, 44, 78), smooth(0, 260, d) ** 0.8)
    body *= (1 + 0.05 * rip + 0.05 * tex("mid", xx / S * 0.5, d * 0.8))[..., None]
    rim = np.exp(-np.abs(d) / 1.5)[..., None] * np.array([90, 150, 220], np.float32) * 0.6
    m = np.clip(d + 0.5, 0, 1)[..., None]
    return sky * (1 - m) + body * m + rim


def plate_limb(t, e):
    d = (yy - e[None, :]) / S
    space = np.full((H, W, 3), (8, 6, 6), np.float32)
    st = np.clip(tex("star", xx / S * 0.7, yy / S * 0.7) - 3.2, 0, None)
    space += (st * 60)[..., None] * (d < 0)[..., None]
    flow = tex("band", xx / S * 0.8 - 0.9 * t, d * 2.8 + 6 * tex("big", xx / S - 0.3 * t, d))
    planet = mix((120, 90, 40), (180, 150, 60), np.clip(0.5 + 0.35 * flow, 0, 1))
    planet *= (0.25 + 0.75 * np.exp(-np.clip(d, 0, None) / 140))[..., None]
    atm = (np.exp(-np.clip(-d, 0, None) / 7) * np.exp(-np.clip(d, 0, None) / 2.5))[..., None]
    m = np.clip(d + 0.5, 0, 1)[..., None]
    return space * (1 - m) + planet * m + atm * np.array([255, 220, 140], np.float32) * 0.9


def plate_wave(t, e):
    d = (yy - e[None, :]) / S
    sky = mix((140, 100, 175), (165, 140, 215), smooth(-280, 0, d))
    sky += tex("big", xx / S * 0.5 + 0.4 * t, yy / S)[..., None] * np.array([10, 8, 12], np.float32)
    ph = xx / S * 0.045 - 0.20 * t
    wave = np.sin(ph + 0.6 * tex("big", xx / S - 1.2 * t, d)) * np.exp(-np.clip(d, 0, None) / 200)
    body = mix((110, 120, 40), (60, 50, 20), smooth(0, 240, d))
    body *= (1 + 0.12 * wave + 0.10 * tex("mid", xx / S - 2.4 * t, d * 1.5))[..., None]
    foam = np.clip(tex("fine", xx / S * 0.8 - 3.0 * t, d * 2) * 0.5 + 0.5, 0, 1) * np.exp(-np.clip(d, 0, None) / 6)
    m = np.clip(d + 0.5, 0, 1)[..., None]
    return sky * (1 - m) + body * m + (foam * (d > 1.5))[..., None] * np.array([200, 215, 215], np.float32) * 0.35


def plate_aurora(t, e):
    d = (yy - e[None, :]) / S
    sky = mix((26, 12, 8), (58, 30, 16), smooth(-300, 0, d))
    xb = xx / S
    base = -38 - 22 * np.sin(xb * 0.009 + 0.04 * t) - 14 * tex("big", xb * 0.6 + 0.8 * t, 0 * xb)   # 光幕下缘（相对弧线）
    up = base - d                                      # 在下缘之上多高
    shape = np.where(up > 0, np.exp(-up / 95), np.exp(up / 5))
    rays = np.clip(tex("curt", xb * 2.4 + 1.2 * t, yy / S * 0.25) * 0.45 + 0.6, 0, None) ** 2.0
    a = shape * rays
    hue = smooth(10, 120, up)[..., None]
    sky += a[..., None] * (np.array([130, 255, 110], np.float32) * (1 - hue) + np.array([170, 70, 140], np.float32) * hue) * 0.75
    ground = np.full((H, W, 3), (10, 8, 6), np.float32)
    lights = np.clip(tex("star", xb * 0.9, d * 0.9) - 2.4, 0, None) * (0.7 + 0.3 * np.sin(0.7 * t + xx * 0.01))
    ground += (lights * 140)[..., None] * np.array([0.45, 0.75, 1.0], np.float32) * (d > 6)[..., None]
    m = np.clip(d + 0.5, 0, 1)[..., None]
    return sky * (1 - m) + ground * m + np.exp(-np.abs(d) / 2)[..., None] * np.array([90, 140, 70], np.float32) * 0.5


def plate_crystal(t, e, front_x):
    d = (yy - e[None, :]) / S
    xb = xx / S
    bg = mix((16, 13, 12), (30, 24, 22), smooth(-300, 300, d))
    lines = 0
    for k, ang in enumerate((0.0, 60.0, 120.0)):       # 冰晶的三个生长方向，互成 60°
        c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        u, v = xb * c + d * s_, -xb * s_ + d * c
        n = tex("cry", u * 0.12 + 200 * k, v * 1.4)
        lines = np.maximum(lines, np.clip(n - 0.9, 0, None))
    jag = 10 * tex("mid", xb * 0.4, d * 0.4)
    grown = smooth(front_x / S + 2, front_x / S - 14, xb + 0.45 * np.clip(d, 0, None) + jag) * (d > 0)
    crys = (np.array([95, 88, 80], np.float32) + (np.clip(lines * 1.6, 0, 1.2))[..., None] * np.array([150, 150, 140], np.float32))
    crys *= np.exp(-np.clip(d, 0, None) / 240)[..., None]
    out = bg * (1 - grown[..., None]) + crys * grown[..., None]
    edge = np.exp(-np.abs(xb + 0.45 * np.clip(d, 0, None) + jag - front_x / S + 6) / 3) * (d > 0) * np.exp(-np.clip(d, 0, None) / 60)
    out += edge[..., None] * np.array([200, 200, 190], np.float32) * 0.5
    out += np.exp(-np.abs(d) / 1.2)[..., None] * np.array([120, 110, 100], np.float32) * 0.5
    return out


# ---------------------------------------------------------------------------- 第 4 镜：模拟的「视频素材」
SW, SH = 1280, 720                     # 素材分辨率
CLIP_EDGE = src_edge(0.58, 0.085, 0.45, SW, SH)       # 素材自己的弧：比全片的低、偏左
CH, RD, LAM, U = 104.0, 34.0, 142.0, 3.1              # 流道宽、液滴半径、间距、液滴速度（素材像素/帧）
X0 = 170.0                                            # 带细胞的那一颗（被追的）第 0 帧在 x=170
syy, sxx = np.mgrid[0:SH, 0:SW].astype(np.float32)
SD = syy - CLIP_EDGE[None, :]


def clip_frame(k):
    """素材第 k 帧（k 可以是小数）：明场显微镜下的流道，一串液滴向右走，被追的那颗里有一个细胞。"""
    img = np.full((SH, SW, 3), (196, 210, 222), np.float32)
    img *= (1 - 0.14 * (((sxx - 640) / 900) ** 2 + ((syy - 330) / 620) ** 2))[..., None]
    for wall in (0.0, CH):
        img *= (1 - 0.55 * np.exp(-((SD + wall) / 3.0) ** 2))[..., None]
    for j in range(-4, 12):                            # j = 0 是带细胞的那一颗
        cx = X0 + U * k + j * LAM
        if cx < -RD * 2 or cx > SW + RD * 2:
            continue
        cy = float(np.interp(cx, np.arange(SW), CLIP_EDGE)) - CH / 2
        r = np.hypot(sxx - cx, syy - cy) / RD
        img *= (1 - 0.55 * np.exp(-((r - 0.93) / 0.09) ** 2))[..., None]
        img *= (1 + 0.06 * np.exp(-(r / 0.6) ** 2))[..., None]
        if j == 0:
            ang = 0.08 * k
            ccx, ccy = cx + 8 * np.cos(ang), cy + 8 * np.sin(ang)
            cell = np.exp(-(((sxx - ccx) ** 2 + (syy - ccy) ** 2) / (2 * 9.0 ** 2)))
            img = img * (1 - 0.8 * cell[..., None]) + cell[..., None] * np.array([40, 40, 175], np.float32) * 0.8
    return img


def redness(f):
    return f[..., 2] - 0.5 * (f[..., 0] + f[..., 1])


print("量素材里的动点……")
TRACK = track.track_dot((clip_frame(k) for k in range(140)), CLIP_EDGE, dy0=-CH, dy1=0, sigma=3, score=redness)
FIT = relay.fit_clip(TRACK[:, 0], SHOTS[3], SW, W, k_mid=112)
print(f"  素材里液滴速度 {track.speed(TRACK):.2f} 像素/帧；取景放大 {FIT['zoom']:.3f}、左边裁掉 {FIT['crop_x']:.1f} 像素、"
      f"播放速度 {FIT['rate']:.3f} 倍、从素材第 {FIT['k0']:.1f} 帧开始")
print(f"  接上以后：本镜第一帧 x={FIT['x_first']:.1f}（计划 {SHOTS[3].x0:.1f}），"
      f"最后一帧 x={FIT['x_last']:.1f}（计划 {SHOTS[3].x(SHOTS[3].end - 1):.1f}）")

# ---------------------------------------------------------------------------- 组装
SAND = sand.Saltation(FILM_ARC, (W, H), n=int(26000 * S * S), speed=(4.0 * S, 9.0 * S), seed=11)
DUST = sand.CrestDust(FILM_ARC, (W, H), speed=3.0 * S, thickness=18 * S)
EDGES = {0: src_edge(0.44, 0.11, 0.47), 1: src_edge(0.56, 0.05, 0.52), 2: src_edge(0.47, 0.09, 0.5),
         4: src_edge(0.53, 0.06, 0.55), 5: src_edge(0.50, 0.08, 0.48)}
DOT = {0: ((200, 235, 255), 2.2, 1.0), 1: ((255, 245, 235), 2.0, 1.3), 2: ((235, 245, 255), 2.2, 1.7),
       4: ((220, 255, 220), 2.0, 1.2), 5: ((255, 255, 255), 2.2, 1.2)}


def frame(f, guides=False):
    i = next(k for k in range(6) if CUTS[k] <= f < CUTS[k + 1])
    sh = SHOTS[i]
    t = f - sh.start
    x, y = relay.dot_xy(SHOTS, f, FILM_ARC)
    if i == 3:                                          # 视频素材：取景、变速，再对齐到全片的弧
        k = FIT["k0"] + FIT["rate"] * t
        img = A.remap_to_arc(clip_frame(k), CLIP_EDGE, FILM_ARC, (W, H), mode="shift",
                             crop_x=FIT["crop_x"], zoom=FIT["zoom"])
    else:
        e = EDGES[i]
        if i == 5:   # 晶体：生长前沿就是动点。stretch 对齐不左右平移，所以前沿的 x 在两套坐标里相同
            src = plate_crystal(t, e, x)
        else:
            src = {0: plate_dune, 1: plate_limb, 2: plate_wave, 4: plate_aurora}[i](t, e)
        img = A.remap_to_arc(src, e, FILM_ARC, (W, H), mode="stretch")
        if i == 0:                                      # 风沙和贴脊的薄尘：在全片坐标里加
            a = SAND.alpha(f)[..., None]
            dust = DUST.alpha(f)[..., None] * 0.35
            img = img * (1 - dust) + np.array([150, 190, 235], np.float32) * dust
            img = img * (1 - a * 0.6) + np.array([170, 205, 240], np.float32) * a * 0.6
        col, sig, amp = DOT[i]
        lift = 3.0 * S
        glow(img, x, y - lift, sig * S * 5, col, 0.16 * amp, sh.v)       # 外圈光晕
        glow(img, x, y - lift, sig * S, col, 1.1 * amp, sh.v)            # 亮核
        if i == 1:                                      # 行星边缘：太阳刚露头的横向光芒
            glow(img, x, y - lift, 1.2 * S, col, 0.5, sh.v + 60 * S)
    if guides:
        img = A.draw_arc(np.clip(img, 0, 255).astype(np.uint8), FILM_ARC, (90, 255, 90), step=3, radius=max(1, int(S)))
        cv2.circle(img, (int(round(x)), int(round(y - 3 * S))), int(9 * S), (0, 220, 255), max(1, int(S)), cv2.LINE_AA)
        txt = f"shot {i + 1}  frame {f:3d}  x={x:6.1f}  v={sh.v / S:.1f} px/f"
        cv2.putText(img, txt, (int(14 * S), int(26 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * S, (230, 230, 230), max(1, int(S)), cv2.LINE_AA)
    if args.grain:
        img = grain.film_grain(img, f, amount=2.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def write(name, guides):
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                          "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                          "-vf", "scale=out_color_matrix=bt709", path], stdin=subprocess.PIPE)
    frames = []
    for f in range(N):
        im = frame(f, guides)
        p.stdin.write(im.tobytes())
        if not guides:
            frames.append(im)
    p.stdin.close()
    p.wait()
    print("写好", path)
    return frames


print(relay.report(SHOTS))
if args.keyframes:
    os.makedirs(args.out, exist_ok=True)
    for f in map(int, args.keyframes.split(",")):
        cv2.imwrite(os.path.join(args.out, f"key_{f:03d}.png"), frame(f, args.guides))
    sys.exit(0)
frames = write("demo_relay.mp4", False)
if args.guides:
    write("demo_relay_guides.mp4", True)

# ---------------------------------------------------------------------------- 自检：从成片里把动点再追一遍
plan = np.array([relay.dot_x(SHOTS, f) for f in range(N)])
got = []
for f, im in enumerate(frames):
    i = next(k for k in range(6) if CUTS[k] <= f < CUTS[k + 1])
    if i == 3:
        s = redness(im.astype(np.float32))
        got.append(track.find_in_band(s, FILM_ARC.ys, -90 * S, 0, sigma=3 * S)[0])
    else:
        lum = im.astype(np.float32).mean(2)
        got.append(track.find_in_band(lum - cv2.GaussianBlur(lum, (0, 0), 6 * S), FILM_ARC.ys, -12 * S, 6 * S, sigma=1.5 * S)[0])
got = np.array(got)
err = got - plan
for i in range(6):
    a, b = CUTS[i], CUTS[i + 1]
    note = "（追的是液滴里的细胞，它在液滴里打转，所以有几像素的摆动）" if i == 3 else ""
    print(f"第 {i + 1} 镜：成片里追到的动点和计划位置的偏差  平均 {err[a:b].mean():+.2f}  最大 {np.abs(err[a:b]).max():.2f} 像素{note}")

# 位置–时间图：位置连续、只在切点处换挡
plot = np.full((420, 960, 3), 250, np.uint8)
X = lambda f: int(50 + f / N * 880)
Y = lambda x: int(380 - x / W * 340)
for c in CUTS:
    cv2.line(plot, (X(c), 20), (X(c), 385), (210, 210, 210), 1)
for f in range(N - 1):
    cv2.line(plot, (X(f), Y(plan[f])), (X(f + 1), Y(plan[f + 1])), (60, 60, 60), 2, cv2.LINE_AA)
    cv2.circle(plot, (X(f), Y(got[f])), 2, (40, 120, 255), -1, cv2.LINE_AA)
cv2.putText(plot, "dot x vs frame    line: plan    dots: tracked in output    grey: cuts", (50, 408),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(args.out, "relay_plot.png"), plot)
print("写好", os.path.join(args.out, "relay_plot.png"))
