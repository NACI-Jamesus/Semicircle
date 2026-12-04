"""动点接力：一个点贴着弧线一路往右走，跨过剪辑点也接得上。

全片只有一个动点，像一条进度条。要守住三件事：
1. 每一帧点在弧线上的位置由一张表决定，不靠目测。
2. 切镜头时位置连续：上一镜最后一帧的位置往前走一步，就是下一镜第一帧的位置。
3. 速度只在切点处换挡（安静段慢、高潮段快），镜头内部匀速。观众看到的是「同一个点换了一种样子继续走」。

视频素材里本来就有一个在动的东西（液滴、海鸥、光点）。fit_clip 算出怎么取景、按什么速度放，
让素材里的那个东西正好落在这张表的位置上，并且速度一致。
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Shot:
    start: int      # 第一帧（全片帧号）
    length: int     # 帧数
    x0: float       # 本镜第一帧动点的 x
    v: float        # 本镜内的速度（像素 / 帧）

    @property
    def end(self):
        return self.start + self.length

    def x(self, f):
        return self.x0 + self.v * (f - self.start)


def plan(cuts, x_start, speeds):
    """cuts：每个镜头的起始帧，最后再加一个全片结束帧，例如 [0, 24, 48, 72]（3 个镜头）。
    speeds：每个镜头的速度（像素 / 帧），个数 = 镜头数。
    返回 Shot 列表。每镜的 x0 = 上一镜的 x0 + 上一镜速度 × 上一镜帧数，所以位置严格连续。"""
    if len(speeds) != len(cuts) - 1:
        raise ValueError("speeds 的个数要等于镜头数（len(cuts) - 1）")
    shots, x = [], float(x_start)
    for a, b, v in zip(cuts[:-1], cuts[1:], speeds):
        shots.append(Shot(int(a), int(b - a), x, float(v)))
        x += v * (b - a)
    return shots


def plan_by_distance(cuts, x_start, x_end, weights):
    """已知起点和终点，按权重分配各镜速度（权重大的镜头走得快）。返回 Shot 列表。"""
    n = np.diff(cuts).astype(float)
    w = np.asarray(weights, dtype=float)
    unit = (x_end - x_start) / float((w * n).sum())
    return plan(cuts, x_start, list(w * unit))


def shot_at(shots, f):
    for s in shots:
        if s.start <= f < s.end:
            return s
    return shots[-1]


def dot_x(shots, f, arc=None, along="x"):
    """第 f 帧动点的 x。along="arc" 时把 x 当作「弧长坐标」，换算成真实 x，
    这样点沿弧的速度恒定（弧弯得厉害时才看得出差别）。"""
    x = shot_at(shots, f).x(f)
    if along == "arc" and arc is not None:
        return float(arc.x_at_s(arc.s(shots[0].x0) + (x - shots[0].x0)))
    return float(x)


def dot_xy(shots, f, arc, lift=0.0, along="x"):
    """动点的 (x, y)。lift：点在弧线上方多少像素（沿弧的法线方向抬起）。"""
    x = dot_x(shots, f, arc, along)
    y = float(arc.y(x))
    if lift:
        k = float(arc.slope(x))
        n = np.array([k, -1.0]) / np.hypot(k, 1.0)
        x, y = x + lift * n[0], y + lift * n[1]
    return x, y


def report(shots):
    """检查接力：每个切点前后的位置差和速度。位置差应为 0（浮点误差内）。"""
    lines = []
    for a, b in zip(shots[:-1], shots[1:]):
        jump = b.x0 - a.x(b.start)
        lines.append(f"切点 {b.start:4d}: 出 x={a.x(a.end - 1):8.2f} 进 x={b.x0:8.2f}  "
                     f"位置差 {jump:+.4f}  速度 {a.v:.2f} → {b.v:.2f} 像素/帧")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- 视频素材怎么接上
def fit_track(track_x, k_range=None):
    """素材里动点的轨迹（每帧的 x）拟合成直线 p(k) = a + b·k。返回 (a, b)。
    k_range：只用其中一段（比如动点匀速走的那段）。"""
    p = np.asarray(track_x, dtype=np.float64)
    k = np.arange(len(p)) if k_range is None else np.arange(*k_range)
    b, a = np.polyfit(k, p[k], 1)
    return a, b


def fit_clip(track_x, shot, src_width, out_width, k_mid, k_range=None, rate=None):
    """让视频素材里的动点接上全片的动点。
    track_x：素材每帧动点的 x（素材像素），用 track.track_dot 量。
    shot：全片里这个镜头的 Shot。
    k_mid：希望放在镜头正中那一帧的素材帧号（挑动得最好的一段的中间）。
    rate：播放速度（素材帧 / 全片帧）。默认自动算，让素材动点的速度等于 shot.v。
    返回 dict：
      zoom、crop_x  交给 arc.remap_to_arc，横向取景
      rate          素材播放速度，< 1 是慢放（< 0.95 时建议用光流补帧，见 motion.flow_interp）
      k0            全片这一镜第 0 帧对应的素材帧号（素材帧 k = k0 + rate × 镜内帧号）"""
    a, b = fit_track(track_x, k_range)
    s = out_width / src_width                         # 素材 → 全片的基本缩放
    x_mid = shot.x0 + shot.v * (shot.length - 1) / 2  # 镜头正中那一帧，全片要求的 x
    p_mid = a + b * k_mid                             # 那一帧素材里动点的 x
    # zoom 至少 1；如果动点离素材边缘太近，就放大一点，保证取景框不出素材
    z = max(1.0, x_mid / (s * p_mid), (out_width - x_mid) / (s * (src_width - p_mid)))
    crop_x = p_mid - x_mid / (s * z)
    if rate is None:
        rate = shot.v / (s * z * b)
    k0 = max(0.0, k_mid - rate * (shot.length - 1) / 2)
    return dict(zoom=z, crop_x=crop_x, rate=rate, k0=k0,
                x_first=(a + b * k0 - crop_x) * s * z,
                x_last=(a + b * (k0 + rate * (shot.length - 1)) - crop_x) * s * z)
