# code

半圆系列短片里反复用到的工具，从制作脚本里提炼出来，去掉了写死的路径和对素材的依赖。每个工具都配了能直接跑的例子，所有画面由代码生成。

## 安装

```bash
pip install -r requirements.txt      # numpy、opencv-python、pillow
```

另需 [ffmpeg](https://ffmpeg.org/)（带 libx264），用来写视频、做响度和 GIF。

## 跑例子

```bash
cd examples
python3 demo_relay.py --guides       # 动点接力：6 个镜头，960×540，约 1 分钟
python3 demo_relay.py --hd           # 1920×1080
python3 demo_relay.py --keyframes 12,60,108   # 只出几帧 PNG，检查画面
python3 demo_circle.py               # 整圆段：推镜、叠化、环套环、标签
```

输出在 `examples/out/`：

| 文件 | 内容 |
|---|---|
| `demo_relay.mp4` | 6 个镜头，每个镜头的画面按「它自己的弧」生成，再对齐到全片的弧；动点位置严格连续，速度只在切点换挡 |
| `demo_relay_guides.mp4` | 同上，叠加全片弧线、计划位置和速度 |
| `relay_plot.png` | 动点 x 随帧号的变化：线是计划，点是从成片里追回来的位置 |
| `demo_circle.mp4` | 整圆段的 6 张图 |

`demo_relay.py` 跑完会打印每个切点的位置差和速度，再从成片里把动点追一遍，和计划比：

```
切点   24: 出 x=  169.80 进 x=  172.40  位置差 +0.0000  速度 2.60 → 2.60 像素/帧
切点   48: 出 x=  232.20 进 x=  234.80  位置差 +0.0000  速度 2.60 → 4.60 像素/帧
...
第 1 镜：成片里追到的动点和计划位置的偏差  平均 +0.18  最大 0.60 像素
```

（「出 x」是上一镜最后一帧的位置，「进 x」是下一镜第一帧的位置，两者正好差一帧的位移。）

## 模块

| 模块 | 内容 | 对应文档 |
|---|---|---|
| `arc.py` | 全片统一的弧（`Arc`）；量素材的弧（`detect_edge`、`fit_edge`）；两种对齐（`align_similarity` 只缩放平移，`remap_to_arc` 逐列重映射） | [04 §1](../docs/04-post.md) |
| `relay.py` | 动点接力：每帧位置表（`plan`、`dot_xy`）、切点检查（`report`）、视频素材怎么取景和变速才能接上（`fit_clip`） | [04 §2](../docs/04-post.md) |
| `track.py` | 在弧线附近的一条带子里追动点 | [02 §3](../docs/02-analyze.md) |
| `motion.py` | 运动模糊、光流插帧、车轮效应的速度上限、阻尼回弹 | [04 §3](../docs/04-post.md) |
| `sand.py` | 风沙粒子（`Saltation`）、贴着弧线的薄尘（`CrestDust`）、可平铺的噪声 | [04 §4](../docs/04-post.md) |
| `circle.py` | 整圆段：先快后慢的推镜（`push_scales`）、叠化、环套环（`ring_reveal`）、标签节奏 | [05](../docs/05-circle.md) |
| `frost.py` | 毛玻璃、水流扭曲、从上往下的溶解 | [05 §8](../docs/05-circle.md) |
| `grain.py` | 胶片颗粒（随亮度变化、随分辨率缩放）、抖动、画面晃动 | [06](../docs/06-sound-delivery.md) |
| `analyze.py` | 拆原片：找切点、缩略图、量推镜倍率、节拍换算 | [02](../docs/02-analyze.md) |
| `deliver.py` | 响度 -14 LUFS、BT.709 编码、按大小两遍编码、GIF | [06](../docs/06-sound-delivery.md) |

## 约定

- 图像是 OpenCV 的 BGR 数组，0..255，中间计算用 float32。
- 坐标原点在左上角，y 向下。弧用「每一列的 y 值」表示，长度等于画面宽度。
- 帧号从 0 算，25 帧/秒。
- 像素量都按参考分辨率写，再乘缩放系数，同一份代码出样片和 1080p。

## 用在自己的片子上

1. 定一条全片的弧：`Arc.circle(...)` 或 `Arc.through(...)`，存成 `.npy`。
2. 每张图、每段视频：`detect_edge` + `fit_edge` 量出它自己的弧，再用 `align_similarity` 或 `remap_to_arc` 对齐。
3. 列出切点和每镜速度：`relay.plan`。画动点、或者用 `track_dot` + `fit_clip` 让素材里的东西接上。
4. 样片不加颗粒。成片最后一步：`grain.film_grain` → `deliver.normalize_loudness` → `deliver.encode_bt709`。
