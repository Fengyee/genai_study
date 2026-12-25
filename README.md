# GenAI Study · 从概率建模到图像、视频与 3D 生成

[全书目录](#全书目录) · [怎么读](docs/book/00-introduction.md) · [学习路线](docs/learning-path.md) · [编译 PDF](#编译成-pdf) · [第一次运行](#第一次成功运行)

一本面向 CS 研究生的中文教科书：熟悉 PyTorch、接触过生成模型但没有系统掌握，读完能从第一性原理推导主线方法，并把新论文放进谱系里。全书只讲一个故事——**把一个简单分布运输到数据分布**。每章都有大白话开场、逐步推导、图、十几行代码、论文谱系、带答案的练习和“回想骨架”。

## 全书目录

| 部分 | 章节 |
| --- | --- |
| 导论 | [00 导论与全书地图](docs/book/00-introduction.md) |
| 一 · 基础 | [01 概率工具](docs/book/01-probability-tools.md) · [02 似然模型](docs/book/02-likelihood-models.md) · [03 GAN 与对抗训练](docs/book/03-gans.md) |
| 二 · 扩散与流 | [04 Score 与 Langevin](docs/book/04-score-langevin.md) · [05 DDPM](docs/book/05-ddpm.md) · [06 SDE 与概率流 ODE](docs/book/06-sde-probability-flow.md) · [07 Flow matching](docs/book/07-flow-matching.md) · [08 参数化与加权](docs/book/08-parameterization-weighting.md) · [09 采样器](docs/book/09-samplers.md) · [10 条件与引导](docs/book/10-conditioning-guidance.md) |
| 三 · 表示与架构 | [11 潜空间与 tokenizer](docs/book/11-latent-tokenizers.md) · [12 U-Net 到 DiT](docs/book/12-architectures.md) · [13 高分辨率与效率](docs/book/13-high-resolution-efficiency.md) · [14 评价](docs/book/14-evaluation.md) |
| 四 · 少步生成 | [15 轨迹蒸馏与一致性模型](docs/book/15-trajectory-distillation.md) · [16 分布匹配与对抗蒸馏](docs/book/16-distribution-matching.md) |
| 五 · 视频 | [17 视频扩散基础](docs/book/17-video-diffusion.md) · [18 视频 DiT](docs/book/18-video-dit.md) |
| 六 · 离散与自回归 | [19 自回归、掩码与离散生成](docs/book/19-discrete-autoregressive.md) |
| 七 · 3D | [20 3D 表示](docs/book/20-3d-representations.md) · [21 Score distillation](docs/book/21-score-distillation.md) · [22 多视角与前馈重建](docs/book/22-multiview-reconstruction.md) · [23 原生 3D 与 4D](docs/book/23-native-3d-4d.md) |
| 八 · 专题 | [24 信号视角](docs/book/24-signal-frequency.md) · [25 高效高分辨率生成](docs/book/25-efficient-high-resolution.md) · [26 世界模型与生成系统](docs/book/26-world-models.md) |
| 九 · 研究 | [27 进入研究](docs/book/27-research.md) |

章节设计与分级论文清单见[内容框架](docs/curriculum.md)，符号见[符号表](docs/notation.md)，查词见[中英术语索引](docs/glossary.md)。

## 动手实践

书里的代码都能在 CPU 上几分钟内跑完。成套的实验在下面这些页面，和对应章节配合使用：

| 实践 | 配合章节 |
| --- | --- |
| [二维 DDPM / flow 实验](docs/experiment-report.md)（命令见[第一次运行](#第一次成功运行)） | 05、07、09 |
| [CPU 图像生成](docs/chapters/07-image-flow-lab.md)、[条件丢弃与引导](docs/chapters/08-image-guidance-lab.md) | 09、10、12 |
| [预训练图像 SD1.4](docs/chapters/09-pretrained-image-lab.md)（另需约 5.11 GiB 权重） | 10、11 |
| [视频时序反例](docs/chapters/06-video-temporal-lab.md)、[SVD 运行与失败分析](docs/chapters/10-pretrained-video-lab.md)（另需约 8.40 GiB 权重） | 17 |
| [高效 attention](docs/chapters/11-efficient-attention.md) | 13、25 |

读完一段后可用[课程自测](docs/self-assessment.md)定位薄弱处。

## 编译成 PDF

编好的全书在仓库根目录：[genai-study-book.pdf](genai-study-book.pdf)（685 页，约 40 MiB）。它是 2026-12-25 的快照，之后改动的正文以 `docs/book/` 为准。

自己编译需要 Node.js 20+、Chromium 和中文字体（Noto Serif CJK SC 与 Noto Sans CJK SC；macOS 用系统自带的宋体与苹方）：

```bash
cd scripts/pdf && npm ci && npx playwright install chromium && node build.mjs
```

输出在 `artifacts/pdf/genai-study-book.pdf`，带可点击的目录、书签与跨章链接。只编译部分章节用 `node build.mjs --only 05,07`。更新根目录那份用 `node build.mjs --out ../../genai-study-book.pdf`；每次提交都会让 Git 历史增加约 40 MiB，建议攒够改动再更新。

## 第一次成功运行

已验证目标是 Linux x86_64、Python 3.12、CPU PyTorch 2.6.0。锁文件对应这一平台；macOS/Windows 需要各自的依赖锁定与验证。云环境首次安装需要 PyPI 与 PyTorch 官方软件源可达。下面命令从仓库根目录运行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-lock.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m genai_study.experiment --method flow --steps 5000 --output artifacts/first-flow
```

如果使用本任务准备好的云环境，直接 `source .venv/bin/activate` 后运行实验。没有系统 Python 3.12 时可用预装的 `uv venv --python 3.12 --seed .venv` 创建带 pip 的环境；云环境写缓存遇权限问题时给 uv 设置 `UV_CACHE_DIR=/workspace/.cache/uv`。

成功标志是进程退出码为 0，并生成 `metrics.json`、`samples.npz`、`samples.png`、`loss.png` 和 `checkpoint.pt`。推荐5000次更新：已有三个seed实测中，约92%–93%的生成点进入目标模式邻域，八个簇更清楚；继续对照散点图、留出损失和诊断指标检查剩余误差。记录的训练/评估/采样/指标耗时约8–9秒，完整命令还包括启动、导入、绘图与保存。数值和计时范围见 [实测报告](docs/experiment-report.md)。省略`--steps`时CLI默认800次更新，可用作短训练的欠拟合对照。

安装会下载百 MiB 量级的 CPU torch wheel，具体大小以固定版本安装输出为准；连同其他依赖和缓存，需预留数 GB 空间。

输出目录默认保护已有结果。跨章节复用时，先查看`metrics.json`中的`config.steps`确认训练预算。已有800步结果可保留作对照；需要5000步结果时使用新目录，例如`--output artifacts/first-flow-5000`，后续求解器使用`--checkpoint artifacts/first-flow-5000/checkpoint.pt`。已有5000步结果时可直接重用。

接着运行扩散并检查实现：

```bash
python -m genai_study.experiment --method ddpm --steps 5000 --output artifacts/first-ddpm
bash scripts/quality.sh
```

脚本检查公式性质、文档链接，直接执行19个已审查的CPU教学代码块，并运行二维生成、图像生成和视频时序反例。短 smoke 用于检查程序路径；训练质量由完整实验评估。二维实验与 07 图像实践提供固定 checkpoint 和初始噪声的求解器步数实验。完整实验按 seed 固定 CPU 随机性；跨 PyTorch/平台的位级一致性仍需另行验证。随机种子、多次评估和教学指标解释见 [实验说明](examples/README.md)。

恢复后的CPU实例已跑通首次训练与求解器路径；四条命令的实际成本、配置及固定checkpoint后的微小浮点差异见[恢复实例核验](docs/experiment-report.md#恢复实例后的首次路径与浮点差异)。

## 阅读卡

每张卡精读一个专题，是对应章节的延伸阅读。各卡固定原始论文、官方实现或模型版本，并列出可以独立核对的公式与接口。

| 方向 | 入口与重点 |
| --- | --- |
| 扩散与流的数学连接 | [噪声、score与概率流ODE](docs/readings/diffusion-flow-bridge.md)：条件期望、时间方向、DDIM与SVD坐标 |
| 扩散训练目标 | [预测量与损失权重](docs/readings/prediction-and-loss-weighting.md)：clean/noise/VP误差、有限容量与时间采样校正 |
| 少步生成 | [从积分到轨迹端点](docs/readings/consistency-endpoint-map.md)：一致性模型、CD/CT配对与解析Euler对照 |
| 流的耦合更新 | [Reflow与端点配对](docs/readings/reflow-coupling.md)：生成配对、跨轮边缘、恒速轨迹与二次OT反例 |
| 两时间少步生成 | [MeanFlow平均速度](docs/readings/meanflow-average-velocity.md)：位移恒等式、JVP输入换元、停止目标梯度与解析反例 |
| 条件表示 | [文本与图像怎样进入生成网络](docs/readings/conditioning-attention.md)：Q/K/V、CLIP接口、单token与联合置换反例 |
| 潜空间表示 | [固定VAE编码与解码](docs/vae-reconstruction-report.md)：后验采样、缩放往返、六案例重建及完整重复 |
| 空间网络接口 | [patch、位置与预测输出](docs/readings/spatial-tokens-and-position.md)：重排索引、卷积等价、自注意力与空间还原 |
| 图像编辑 | [FLUX.1 Kontext 2025](docs/readings/flux-kontext-2025.md)：参考图token、时间方向与guidance蒸馏 |
| 视频生成 | [Wan 2025](docs/readings/wan-video-2025.md)：时空表示、条件与公开模型接口 |
| 视频解码与资源 | [固定SVD时间VAE的分块对照](docs/svd-decoder-chunk-report.md)：同一latent、时间卷积/GroupNorm、逐帧差与CPU成本 |
| 视频训练基础 | [SVD与CogVideoX](docs/readings/video-training-svd-cogvideox.md)：训练阶段、视频压缩、VP预测量与版本差异 |
| 离散图像生成 | [ResTok 2026](docs/readings/restok-image-ar-2026.md)：128个token、9轮采样与分组条件独立 |
| 音画联合生成 | [LTX-2 2026](docs/readings/ltx2-video-audio-2026.md)：联合分布、双流条件与两阶段采样成本 |

## 参与和维护

贡献方法见 [CONTRIBUTING.md](CONTRIBUTING.md)，写作标准见[内容准则](docs/content-guide.md)，当前进度见[全书状态](records/book-status.md)。

原创代码和文档使用 [Apache-2.0](LICENSE)，外部模型、许可副本及生成示例的来源见 [SOURCES.md](SOURCES.md)。
