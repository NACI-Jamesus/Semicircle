"""交付：响度、BT.709 编码、GIF。都是调用 ffmpeg（需要装好 ffmpeg，带 libx264）。

响度
- 目标 -14 LUFS（各大平台的常用值），真峰值 -1.5 dBTP 左右。
- 做法：量响度 → 算增益 → 4 倍过采样后加增益、限幅 → 降回 48 kHz → 再量一次。
- loudnorm 的动态模式在音乐很动态时到不了 -14，所以这里不用它。

色彩
- 没打标签的 H.264，ffmpeg 默认按 BT.601 解码；手机和浏览器会把高清视频当 BT.709。两边不一致，红蓝会偏。
- 成片要按 BT.709 转换并打标签。不要用 scale 直接做 YUV→YUV 的矩阵转换（实测整体偏暗约 2 个色阶），
  要先解成 RGB 再转回 YUV。
"""
from __future__ import annotations
import json
import math
import re
import subprocess

BT709_VF = ("scale=in_color_matrix=bt601:in_range=tv,format=gbrp,"
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + p.stderr[-2000:])
    return p


def measure_lufs(path):
    """返回 (综合响度 LUFS, 真峰值 dBTP)。"""
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"])
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", tail).group(1))
    tp = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail).group(1))
    return i, tp


def normalize_loudness(src, dst, target=-14.0, limit=0.83, passes=2):
    """把音频调到 target LUFS。limit 是限幅器的线性上限（0.83 ≈ -1.6 dBFS）。返回最终 (LUFS, 真峰值)。"""
    gain = target - measure_lufs(src)[0]
    for _ in range(max(1, passes)):
        af = (f"aresample=192000,volume={gain:.3f}dB,"
              f"alimiter=limit={limit}:level=false:attack=2:release=60,aresample=48000")
        run(["ffmpeg", "-y", "-hide_banner", "-i", str(src), "-af", af, "-c:a", "pcm_s24le", str(dst)])
        i, _ = measure_lufs(dst)
        if abs(i - target) < 0.15:
            break
        gain += target - i          # 限幅吃掉了一部分响度，补上再来一遍
    return measure_lufs(dst)


def encode_bt709(src, dst, crf=16, preset="slow", audio=None, audio_bitrate="320k", extra=None):
    """视频（或图片序列，如 out/%04d.png）→ H.264 + BT.709 标签。audio：可选的音频文件。"""
    cmd = ["ffmpeg", "-y", "-hide_banner"]
    if "%" in str(src):
        cmd += ["-framerate", "25"]
    cmd += ["-i", str(src)]
    if audio:
        cmd += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", audio_bitrate, "-shortest"]
    cmd += ["-vf", BT709_VF, "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
            "-level", "4.1", "-pix_fmt", "yuv420p", *BT709_TAGS, "-movflags", "+faststart"]
    cmd += list(extra or []) + [str(dst)]
    return run(cmd)


def encode_size_capped(src, dst, max_mb, audio_kbps=192, scale_w=None):
    """两遍编码，把文件控制在 max_mb 以内（预览、平台版用）。scale_w：先缩到这个宽度。"""
    dur = float(json.loads(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json",
                                str(src)]).stdout)["format"]["duration"])
    kbps = int(max_mb * 8192 * 0.96 / dur - audio_kbps)
    vf = (f"scale={scale_w}:-2:flags=lanczos," if scale_w else "") + BT709_VF
    common = ["-vf", vf, "-c:v", "libx264", "-preset", "slow", "-b:v", f"{kbps}k", *BT709_TAGS]
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(src), *common, "-pass", "1", "-an", "-f", "mp4", "/dev/null"])
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(src), *common, "-pass", "2", "-c:a", "aac", "-b:a",
         f"{audio_kbps}k", "-movflags", "+faststart", str(dst)])


def make_gif(src, dst, start=0.0, dur=4.0, width=640, fps=15, colors=256):
    """视频片段 → 循环 GIF。每段单独生成调色板（GIF 只有 256 色，渐变多的画面用全局调色板会出色带）。
    选段：从一个剪辑点开始、到另一个剪辑点结束，循环接缝就藏在剪辑点里。"""
    pal = str(dst) + ".palette.png"
    base = f"fps={fps},scale={width}:-2:flags=lanczos"
    run(["ffmpeg", "-y", "-hide_banner", "-ss", f"{start}", "-t", f"{dur}", "-i", str(src),
         "-vf", f"{base},palettegen=max_colors={colors}:stats_mode=full", pal])
    run(["ffmpeg", "-y", "-hide_banner", "-ss", f"{start}", "-t", f"{dur}", "-i", str(src), "-i", pal,
         "-lavfi", f"{base}[x];[x][1:v]paletteuse=dither=sierra2_4a", "-loop", "0", str(dst)])
    import os
    os.remove(pal)


def db_to_linear(db):
    return math.pow(10, db / 20)
