"""拆原片：找切点、拼缩略图、量推镜倍率、节拍换算。"""
from __future__ import annotations
import numpy as np
import cv2


def read_frames(path, size=None):
    """逐帧读视频（BGR uint8）。size=(宽, 高) 时缩小后再给，拆片时用小图就够了。"""
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.resize(f, size, interpolation=cv2.INTER_AREA) if size else f
    cap.release()


def frame_diffs(path, size=(160, 90)):
    """相邻帧的平均差值。切点处会突然变大。"""
    prev, out = None, []
    for f in read_frames(path, size):
        g = f.astype(np.float32)
        if prev is not None:
            out.append(float(np.abs(g - prev).mean()))
        prev = g
    return np.array(out)


def detect_cuts(path, k=4.0, floor=12.0):
    """找切点，返回每个新镜头的第一帧帧号。
    判据：差值 > 中位数 × k，且 > floor，且是前后两帧里的最大值（叠化会连着几帧都大，只取峰）。
    快速叠化（2–3 帧）可能被报成两个相邻切点，也可能被漏掉（每帧变化都不大），要对着缩略图核一遍。"""
    d = frame_diffs(path)
    thr = max(floor, k * float(np.median(d)))
    return [i + 1 for i in range(len(d)) if d[i] > thr and d[i] >= d[max(0, i - 2):i + 3].max()]


def contact_sheet(path, out_png, cols=6, rows=6, width=320, label=True):
    """全片缩略图：均匀取 cols×rows 帧拼成一张，每格标帧号。一眼看清结构。"""
    frames = list(read_frames(path))
    n = len(frames)
    idx = np.linspace(0, n - 1, cols * rows).round().astype(int)
    h = int(round(frames[0].shape[0] * width / frames[0].shape[1]))
    tiles = []
    for i in idx:
        t = cv2.resize(frames[i], (width, h), interpolation=cv2.INTER_AREA)
        if label:
            cv2.putText(t, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_png), grid)
    return idx


def zoom_between(a, b, iters=80):
    """两帧之间的缩放倍数（b 相对 a），用 ECC 对齐估算。量推镜「每帧放大多少」用。
    逐帧量出来再看曲线，不要用直线去拟合推镜：官方的推镜是先快后慢。"""
    ga = cv2.cvtColor(np.asarray(a, np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(np.asarray(b, np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        _, warp = cv2.findTransformECC(ga, gb, warp, cv2.MOTION_AFFINE, crit, None, 5)
    except cv2.error:
        return float("nan")
    return float(np.sqrt(abs(np.linalg.det(warp[:, :2]))))      # > 1 表示 b 比 a 放大了（推近）


def frames_per_beat(bpm, fps=25):
    """一拍多少帧。125 BPM、25 帧/秒正好 12 帧一拍；120 BPM 是 12.5 帧（剪辑点会落在半帧上，要取整）。"""
    return 60.0 * fps / bpm


def beat_frames(bpm, n_beats, fps=25, offset_frames=0.0):
    """第 0..n_beats 拍各自落在哪一帧（四舍五入）。剪辑点卡在这些帧上。"""
    return [int(round(offset_frames + i * frames_per_beat(bpm, fps))) for i in range(n_beats + 1)]
