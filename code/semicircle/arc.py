"""弧线：全片统一的那条弧，以及把每段素材的弧对齐到它。

约定
- 一条弧用「每一列的 y 值」表示：长度等于画面宽度的一维数组。成片里的 RY.npy 就是这种格式。
- 坐标原点在左上角，y 向下增大。上凸的弧，弧顶的 y 最小。
- 图像是 OpenCV 的 BGR 数组（uint8 或 float32 都行）。

两种对齐方法
1. align_similarity：整张图只缩放和平移，让弧顶落到统一高度。图不变形，适合 GPT 静图（《半圆》用的办法）。
   代价是弯度对不上，放大也有上限（约 1.22 倍以上画面会明显变软）。
2. remap_to_arc：逐列重映射，让素材的弧精确贴到全片的弧上。适合视频素材（第四支起用的办法）。
   硬物用 mode="shift"（整列平移，不变形），软物用 mode="stretch"（弧上、弧下分别拉伸）。
"""
from __future__ import annotations
import numpy as np
import cv2


# ----------------------------------------------------------------------------- 全片的弧
class Arc:
    """全片统一的弧。ys[x] 是第 x 列弧线的 y 值。"""

    def __init__(self, ys):
        self.ys = np.asarray(ys, dtype=np.float64)
        self.width = len(self.ys)
        self._x = np.arange(self.width, dtype=np.float64)
        d = np.gradient(self.ys)
        self._s = np.concatenate([[0.0], np.cumsum(np.sqrt(1 + ((d[1:] + d[:-1]) / 2) ** 2))])

    # 构造 ------------------------------------------------------------------
    @classmethod
    def circle(cls, width, apex_y, sag, apex_x=None):
        """圆弧：弧顶在 (apex_x, apex_y)，两端比弧顶低 sag 像素。
        例：1920 宽、弧顶 540、两端约 616 → Arc.circle(1920, 540, 76)，半径约 6100。"""
        apex_x = (width - 1) / 2 if apex_x is None else apex_x
        half = max(apex_x, width - 1 - apex_x)
        r = (half ** 2 + sag ** 2) / (2 * sag)
        x = np.arange(width, dtype=np.float64)
        return cls(apex_y + r - np.sqrt(np.maximum(r ** 2 - (x - apex_x) ** 2, 0)))

    @classmethod
    def through(cls, width, left_y, apex, right_y):
        """过三点的圆：左缘 (0, left_y)、弧顶附近一点 apex=(x, y)、右缘 (width-1, right_y)。
        两端高度不一样时用它（《寓言》的弧：左 614.5、弧顶 (960, 539.4)、右 618.2）。"""
        p = np.array([[0, left_y], apex, [width - 1, right_y]], dtype=np.float64)
        a = 2 * (p[1:] - p[0])
        b = (p[1:] ** 2).sum(1) - (p[0] ** 2).sum()
        cx, cy = np.linalg.solve(a, b)
        r = np.hypot(*(p[0] - (cx, cy)))
        x = np.arange(width, dtype=np.float64)
        return cls(cy - np.sqrt(np.maximum(r ** 2 - (x - cx) ** 2, 0)))

    @classmethod
    def load(cls, path):
        return cls(np.load(path))

    def save(self, path):
        np.save(path, self.ys.astype(np.float32))

    def resized(self, width):
        """换分辨率（比如 1920 → 960），y 按同样比例缩放。"""
        k = width / self.width
        x = np.arange(width) / k
        return Arc(np.interp(x, self._x, self.ys) * k)

    # 查询 ------------------------------------------------------------------
    def y(self, x):
        return np.interp(x, self._x, self.ys)

    def slope(self, x):
        """dy/dx。"""
        return (self.y(np.asarray(x) + 1) - self.y(np.asarray(x) - 1)) / 2

    def angle(self, x):
        """切线角度（度），给沿弧排字、让物体顺着弧倾斜用。"""
        return np.degrees(np.arctan(self.slope(x)))

    def s(self, x):
        """从左缘量起的弧长。"""
        return np.interp(x, self._x, self._s)

    def x_at_s(self, s):
        """弧长 → x。要让点沿弧「匀速」走时用。"""
        return np.interp(s, self._s, self._x)

    @property
    def apex(self):
        i = int(np.argmin(self.ys))
        return i, float(self.ys[i])

    def mask(self, height, soft=1.0):
        """弧下方为 1、上方为 0 的软遮罩（height × width，float32）。"""
        yy = np.arange(height, dtype=np.float32)[:, None]
        return np.clip((yy - self.ys[None, :].astype(np.float32)) / soft + 0.5, 0, 1)


# ----------------------------------------------------------------------------- 量素材的弧
def _medfilt(a, k):
    k = max(1, int(k) | 1)
    pad = np.pad(np.asarray(a, dtype=np.float64), k // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)


def fit_edge(raw, deg=4, keep=75, x=None, width=None, smooth=41):
    """把逐列测到的弧线位置（会有噪点、被前景物体挡住的地方）拟合成一条光滑曲线。
    先中值滤波，再多项式拟合，反复丢掉离得最远的点（只留 keep%）重新拟合。
    x：只在部分列上测到时，传这些列的横坐标；width：输出宽度（默认等于 raw 的长度）。"""
    raw = np.asarray(raw, dtype=np.float64)
    x = np.arange(len(raw), dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    y = _medfilt(raw, smooth)
    p = np.polyfit(x, y, deg)
    for _ in range(4):
        r = np.abs(np.polyval(p, x) - y)
        k = r <= np.percentile(r, keep)
        p = np.polyfit(x[k], y[k], deg)
    width = len(raw) if width is None else width
    return np.polyval(p, np.arange(width))


def detect_edge(img, y0, y1, mode="first_change", thr=20.0, blur=1.5, ref_rows=40):
    """在 y0..y1 行之间逐列找弧线，返回每列的原始 y（未拟合，交给 fit_edge）。
    mode:
      first_change  从上往下，第一个和上方背景（y0 之上 ref_rows 行的中位色）差异超过 thr 的像素。
                    适合「上面是天/黑、下面是物体」的弧。
      brightest     最亮的像素。适合亮边（大气辉光、丝线、发光的边）。
      darkest       最暗的像素。适合暗线。
      step_down     从上往下由亮变暗最剧烈的地方。
      step_up       从上往下由暗变亮最剧烈的地方。"""
    f = cv2.GaussianBlur(np.asarray(img, dtype=np.float32), (0, 0), blur)
    if mode == "first_change":
        ref = np.median(f[max(0, y0 - ref_rows):y0], axis=0)
        d = np.linalg.norm((f[y0:y1] - ref[None]).reshape(y1 - y0, f.shape[1], -1), axis=2)
        hit = d > thr
        idx = np.where(hit.any(0), np.argmax(hit, axis=0), (y1 - y0) // 2)
        return (idx + y0).astype(np.float64)
    lum = f.mean(2) if f.ndim == 3 else f
    if mode == "brightest":
        return (np.argmax(lum[y0:y1], axis=0) + y0).astype(np.float64)
    if mode == "darkest":
        return (np.argmin(lum[y0:y1], axis=0) + y0).astype(np.float64)
    g = np.diff(lum, axis=0)[y0:y1]
    if mode == "step_down":
        return (np.argmin(g, axis=0) + y0).astype(np.float64)
    if mode == "step_up":
        return (np.argmax(g, axis=0) + y0).astype(np.float64)
    raise ValueError(mode)


def fit_parabola(edge):
    """抛物线拟合，返回 (弧顶 x, 弧顶 y, 弯曲系数 a)。y = a (x - x0)^2 + y0，上凸时 a > 0。"""
    x = np.arange(len(edge), dtype=np.float64)
    a, b, c = np.polyfit(x, edge, 2)
    x0 = -b / (2 * a)
    return x0, a * x0 ** 2 + b * x0 + c, a


# ----------------------------------------------------------------------------- 对齐
def align_similarity(img, edge, target_apex, out_size=None, max_scale=1.22, match_curvature=None):
    """只缩放、平移（不变形），把素材的弧顶移到 target_apex=(x, y)。
    match_curvature：传全片弧的弯曲系数 a 时，同时用缩放去匹配弯度（缩放 k 倍，a 变成 a/k），
    但缩放不超过 max_scale。返回 (结果图, 用到的缩放倍数)。"""
    h, w = img.shape[:2]
    out_w, out_h = out_size or (w, h)
    x0, y0, a = fit_parabola(edge)
    k = out_w / w
    if match_curvature:
        k = float(np.clip(a / match_curvature, k, k * max_scale))
    m = np.float32([[k, 0, target_apex[0] - k * x0], [0, k, target_apex[1] - k * y0]])
    out = cv2.warpAffine(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return out, k


def remap_to_arc(img, edge, arc, out_size=None, mode="stretch", crop_x=0.0, zoom=1.0, dy=0.0):
    """逐列重映射，让素材的弧 edge（素材每列的 y）精确贴到全片的弧 arc 上。
    out_size：输出 (宽, 高)，默认和 arc 同宽、高按素材比例。
    crop_x, zoom：横向取景。输出第 x 列取素材第 crop_x + x·(素材宽/输出宽)/zoom 列。
      zoom ≥ 1 才不会露边；crop_x 用来左右移动取景（让素材里的动点落到全片要的位置）。
    mode:
      shift    整列上下平移，不变形。硬物（金属、晶体、器物）用它。
      stretch  弧上方把 [0, 弧] 拉到 [0, 素材弧]，弧下方把 [弧, 底] 拉到 [素材弧, 素材底]。
               画面上下边都不露。软物（天、水、云、沙）用它。
    dy：素材弧整体上下偏移的微调。"""
    h, w = img.shape[:2]
    out_w = out_size[0] if out_size else arc.width
    out_h = out_size[1] if out_size else int(round(h * out_w / w))
    if arc.width != out_w:
        arc = arc.resized(out_w)
    sx = w / out_w
    cx = (crop_x + np.arange(out_w, dtype=np.float32) * sx / zoom).astype(np.float32)
    e = (np.interp(cx, np.arange(w), edge) + dy).astype(np.float32)[None, :]
    yy = np.arange(out_h, dtype=np.float32)[:, None]
    r = arc.ys.astype(np.float32)[None, :]
    if mode == "shift":
        sy = e + (yy - r) * (sx / zoom)
    elif mode == "stretch":
        sy = np.where(yy < r, yy * e / np.maximum(r, 1e-3), e + (yy - r) * (h - 1 - e) / np.maximum(out_h - 1 - r, 1e-3))
    else:
        raise ValueError(mode)
    mx = np.ascontiguousarray(np.broadcast_to(cx[None, :], (out_h, out_w)))
    return cv2.remap(img, mx, sy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def draw_arc(img, arc, color=(0, 255, 0), step=2, radius=1):
    """在图上画出弧线，做检查图用。"""
    out = img.copy()
    k = out.shape[1] / arc.width
    for x in range(0, out.shape[1], step):
        cv2.circle(out, (x, int(round(arc.y(x / k) * k))), radius, color, -1, cv2.LINE_AA)
    return out
