# Semicircle

半圆系列 · 影像创作档案

一个人和 AI 一起，照着 Anthropic 官方宣传片的风格做的一组短片，以及做这些片子攒下来的方法、教训和代码。

> 非官方致敬作品，与 Anthropic 无关。仓库里不含官方音乐、官方画面和任何字标。

<p align="center">
<img src="media/sonnet.gif" width="49%"> <img src="media/fable.gif" width="49%">
<img src="media/fable-tone.gif" width="49%"> <img src="media/gewu-semicircle.gif" width="49%">
</p>
<p align="center"><sub>左上起：《十四行诗》 · 《寓言》 · 《寓言》基调的原创片 · 「致知在格物」的半圆段。每张动图都跨过了几个剪辑点。</sub></p>

## 一道弧，一个点

每个镜头里都有一道弧：地平线、碗沿、液面、星球的边缘。切镜头时，画面换了，弧还停在原处，像同一道弧穿过了一个个不同的世界。

从第二支起，弧上多了一个点，一直往右走，跨过剪辑点也接得上：上一镜它是台秤的指针，下一镜是罗盘的指针、毛笔的笔尖；在后来的片子里，它是一颗液滴、一只海鸥、晶体生长的前沿。

<p align="center"><img src="media/demo-relay.gif" width="80%"></p>
<p align="center"><sub>上图由 <a href="code/examples/demo_relay.py">code/examples/demo_relay.py</a> 生成，所有画面都是代码画的，不需要任何素材。</sub></p>

点要接得上，得用代码精确控制三件事：

1. **同一道弧**：每张图、每段视频的弧高低弯度都不一样，要先逐列对齐到全片统一的那条弧上。
2. **位置连续**：每一帧点在弧上的位置由一张表决定。上一镜最后一帧再往前走一步，就是下一镜第一帧的位置。
3. **速度连续**：镜头内部匀速，只在切点处换挡。视频素材里那个本来就在动的东西，要算好取景和播放速度，让它的位置和速度正好接上。

方法在 [docs/01](docs/01-overview.md) 和 [docs/04](docs/04-post.md)，代码在 [code/](code/)。

## 六支片

| # | 片子 | 长度 | 做法 | 抖音 |
|---|---|---|---|---|
| 1 | 《半圆》 · 复刻 Opus 5.5 官方片 | 约 20 秒 | 图像模型出图；动效、字幕、剪辑全部用代码完成，没有用视频模型。纯半圆，还没有动点 | [观看](https://v.douyin.com/yMUmrn807_E/) |
| 2 | 《十四行诗》 · 复刻 Sonnet 5.5 官方片 | 13.28 秒，14 镜 | 5 镜用视频模型，其余是静帧加代码，毛笔纯代码。指针、笔尖、刻刀一路接力往右 | [观看](https://v.douyin.com/75k2rn5Ct-U/) |
| 3 | 《寓言》 · 复刻 Fable 5.2 官方片 | 18.52 秒，11 镜 | 静图加代码（风沙、液滴、气泡室……），只有 1 镜用视频模型。动点像一条进度条，从画面最左走到最右 | [观看](https://v.douyin.com/KRduRjUbr2U/) |
| 4 | 以《寓言》为基调的原创 | 25.96 秒，15 镜 | 15 镜都是「首帧图 + 视频模型」，代码把每段素材的弧对齐到同一条弧，动点接力。配乐是自己生成的 | [观看](https://v.douyin.com/5fTy5AtXeH4/) |
| 5 | 「致知在格物」 | 约 30 秒 | 前半段半圆，经过地球过渡到整圆。整圆的出现方式和标签参考 Anthropic 上市当天的官方短片 | [观看](https://v.douyin.com/tX5FzQsHkd8/) |
| 6 | 「还有更多答案，等「我们」去发现」 · 复刻 Anthropic 上市短片 | 76 秒 | 用原曲删减：问句段、地球、30 个整圆、结尾鸣谢 | [观看](https://v.douyin.com/o0ubDJoQHNE/) |

前三支照着官方原片逐镜复刻，剪辑点和音乐都照原片；第四支开始自己构建镜头；第五、六支从半圆走到了整圆。

## 整圆

半圆和整圆是同一套逻辑：全片有一个贯穿的几何元素，镜头之间靠它接力。到了整圆，接力的不再是弧上的点，而是画面中心：每张图一直往中心推，下一张的主体正好落在上一张的中心。

<p align="center">
<img src="media/ipo-circles.gif" width="49%"> <img src="media/demo-circle.gif" width="49%">
</p>
<p align="center"><sub>左：第六支的整圆段。右：<a href="code/examples/demo_circle.py">code/examples/demo_circle.py</a> 生成的演示（推镜先快后慢、3 帧叠化、环套环、标签慢半步）。</sub></p>

详见 [docs/05 整圆](docs/05-circle.md)。

## 手册

| | 章节 | 内容 |
|---|---|---|
| 01 | [方法总览](docs/01-overview.md) | 三样东西：贯穿的几何元素、每镜真实的运动、卡在音乐上的剪辑；动点接力；整个流程 |
| 02 | [拆原片](docs/02-analyze.md) | 找切点、量弧线、量动点、量推镜、量节拍 |
| 03 | [出图和视频](docs/03-images-video.md) | 提示词怎么写弧线、静帧和空景成对出、首帧不对不出视频 |
| 04 | [代码后期](docs/04-post.md) | 弧线对齐、动点接力、运动模糊、风沙粒子、光流慢放 |
| 05 | [整圆](docs/05-circle.md) | 推镜、叠化、环套环、标签、地球过渡、结尾 |
| 06 | [声音和交付](docs/06-sound-delivery.md) | 手机外放、-14 LUFS、颗粒放最后、BT.709、带封面版 |
| 07 | [失败和弯路](docs/07-failures.md) | 放弃的一支片、改了七版的沙子、先按学科选元素…… |
| 08 | [和 AI 怎么分工](docs/08-ai.md) | 谁决定、谁执行；交接文档；AI 看不到动态、听不到声音 |

## 代码

```bash
cd code
pip install -r requirements.txt        # numpy、opencv-python、pillow；另需 ffmpeg
python3 examples/demo_relay.py --guides
python3 examples/demo_circle.py
```

工具说明见 [code/README.md](code/README.md)。这些是从制作脚本里提炼出来的通用工具，每个都配了不依赖素材、能直接跑的例子。

## 怎么做出来的

片子由 iridescent 和 Claude（Anthropic 的 AI 模型）合作完成：iridescent 定方向、选元素、逐帧审片拍板；Claude 拆原片、写提示词、写代码做动效和后期、混音和交付。画面素材来自图像生成模型和视频生成模型。这份手册也是两人一起整理的。

## 仓库里没有什么

- 官方的音乐、画面和字标（Claude、Anthropic 和各模型名称的字标）。它们的版权和商标属于 Anthropic。
- 完整的成片：只放了几秒的动图，完整的片子在抖音。
- 制作时用到的素材图和视频片段。

## 许可

- `code/` 里的代码：[MIT](LICENSE)。
- `docs/` 里的文档：[CC BY 4.0](LICENSE-docs.md)，转载请署名。
- `media/` 里来自片子的动图只作展示，不在上面两个许可的范围内（`demo-relay.gif`、`demo-circle.gif` 由代码生成，随代码按 MIT 许可）。
