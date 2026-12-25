# 学习路线：怎样用这本书

面向熟练使用 PyTorch、有研究经验、没有系统学过生成模型的 CS 研究生。理论在 [docs/book](book/00-introduction.md)，动手实验在 `docs/chapters`，精读材料在 `docs/readings`。第一次打开先读 [00 导论](book/00-introduction.md)：主线图、各章的位置和阅读方法都在那里。

## 先修诊断

开始前尝试回答以下四题。不会某一项时先读 [01 概率工具](book/01-probability-tools.md)，不需要先补完整门概率论。

1. 解释条件概率、边缘化和期望；为什么 $`\mathbb E[f(X)]`$ 一般不等于 $`f(\mathbb E[X])`$？
2. 对独立标准高斯 $`X,E`$，求 $`aX+bE`$ 的均值和协方差。
3. 在 PyTorch 中区分 `model.train()`、`model.eval()`、`torch.no_grad()`，解释广播如何使每个样本使用不同噪声强度。
4. 区分训练损失下降、验证分布拟合改善、生成样本观感改善，给出其中两者不等价的情形。

<details>
<summary>参考答案与补课方向</summary>

1. 非线性函数不能一般地与期望交换。例如 $`X=\pm1`$ 等概率，则 $`\mathbb E[X^2]=1`$，而 $`(\mathbb E[X])^2=0`$。
2. 均值为 0，协方差为 $`(a^2+b^2)I`$；独立性使交叉协方差为 0。
3. 前两者切换 Dropout/BatchNorm 等层的行为；`no_grad()` 控制自动微分记录，不能代替 `eval()`。标量时间批次应按输入维度展开，例如图像上的 `B,1,1,1`。
4. 记忆训练样本可能降低训练损失却不改善泛化；只生成少数好看样本也可能丢失大量模式。

</details>

## 主线与依赖

```mermaid
flowchart LR
  accTitle: 学习依赖图
  accDescr: 01 至 03 基础之后是必须按顺序读的主线 04 至 10；之后分成表示与架构、少步生成、视频、离散、3D 与专题几条分支，最后汇入 27 进入研究。
  A[01-03 基础] --> B[04-10 扩散与流]
  B --> C[11-14 表示、架构与评价]
  B --> D[15-16 少步生成]
  C --> E[17-18 视频]
  C --> F[19 离散与自回归]
  D --> G[20-23 3D]
  C --> H[24-25 信号与效率]
  E --> I[26 世界模型]
  E --> J[27 进入研究]
  F --> J
  G --> J
  H --> J
  I --> J
```

文字版：01–03 → 04–10（按顺序）→ 按兴趣选分支：11–14、15–16、17–18（需 11、12）、19（需 02、11）、20–23（需 10、16）、24–25（需 12、13）、26（需 18）→ 27。

## 时间紧时怎么读

每章先读「先用大白话说一遍」和「一段话总结」，再看图，最后只跟带框的核心推导。下面的时间是阅读预算建议，没有实测。

| 目标 | 读什么 | 预算 |
| --- | --- | --- |
| 一周建立主线 | 04 §3、05 §2–§6、06 §4–§5、07 §3–§4、08 §2–§4、09 §2–§4、10 §3 | 每天 2–3 小时 |
| 高分辨率与效率 | 主线之后：11 §1–§3、12 §3–§5、13、24、25、15 | 再加 1–2 周 |
| 视频与世界模型 | 主线之后：11、12、17、18、26 | 再加 1–2 周 |
| 3D 生成 | 主线之后：16、20–23 | 再加 1–2 周 |
| 系统通读 | 00 → 27，做练习，每部分配一次实践 | 2–3 个月 |

## 每章的实践与延伸阅读

| 章 | 动手 | 阅读卡 |
| --- | --- | --- |
| 05、07 | [二维 DDPM / flow 实验](#第一组可执行任务)、[DDPM 解析对照](ddpm-oracle-report.md) | [扩散与流的理论衔接](readings/diffusion-flow-bridge.md) |
| 08 | — | [预测目标与损失权重](readings/prediction-and-loss-weighting.md) |
| 09、12 | [CPU 图像生成](chapters/07-image-flow-lab.md) | [空间 token 与位置](readings/spatial-tokens-and-position.md) |
| 10 | [条件丢弃与引导](chapters/08-image-guidance-lab.md) | [条件注意力](readings/conditioning-attention.md)、[FLUX.1 Kontext](readings/flux-kontext-2025.md) |
| 11 | [SD1.4 图像实践](chapters/09-pretrained-image-lab.md)、[VAE 往返重建](vae-reconstruction-report.md) | — |
| 13、25 | [高效 attention](chapters/11-efficient-attention.md) | — |
| 15 | — | [一致性端点映射](readings/consistency-endpoint-map.md)、[Reflow](readings/reflow-coupling.md)、[MeanFlow](readings/meanflow-average-velocity.md) |
| 17 | [视频时序反例](chapters/06-video-temporal-lab.md)、[SVD 运行与失败分析](chapters/10-pretrained-video-lab.md)、[解码分块](svd-decoder-chunk-report.md) | [SVD 与 CogVideoX](readings/video-training-svd-cogvideox.md) |
| 18 | — | [Wan 2025](readings/wan-video-2025.md)、[LTX-2 2026](readings/ltx2-video-audio-2026.md) |
| 19 | — | [ResTok 2026](readings/restok-image-ar-2026.md) |

## 第一组可执行任务

完成README的安装后，在仓库根目录运行以下尚未完成的实验。若已有`artifacts/first-flow`或`artifacts/first-ddpm`，先查看对应`metrics.json`的`config.steps`；5000步结果可直接重用，800步结果保留作短训练对照。需要新的5000步结果时，把`--output`改成新目录，例如`artifacts/first-flow-5000`，后续checkpoint路径也相应更新。

```bash
python -m genai_study.experiment --method flow --steps 5000 --output artifacts/first-flow
python -m genai_study.experiment --method ddpm --steps 5000 --output artifacts/first-ddpm
```

`--steps`表示优化器更新次数；这里显式选择5000次，省略参数时CLI默认800次。这两条训练命令的默认采样预算为100步。比较方法时还需控制数据、训练与采样预算，并检查收敛和多种子结果。单独改变flow积分步数使用 `python -m genai_study.solver_study`。实际依赖、输出文件、测量记录和可调参数以README与实验命令的`--help`为准。

完成后保存配置与完整输出，写下随机种子、训练预算、采样配置、样本覆盖情况，以及各指标支持的结论和适用条件。随后可运行[DDPM解析对照](ddpm-oracle-report.md)，用已知分布的最优预测器检查采样方差，并解释邻域率与分量离散程度的关系。

## 无需训练的视频时序实践

读完 [14 评价](book/14-evaluation.md) 后，在同一环境首次运行下列命令。若已生成`artifacts/video-counterexample`，直接复用结果阅读 06 实践；重做时将`--output`改为新目录。

```bash
python -m genai_study.video_diagnostics --output artifacts/video-counterexample
```

程序直接构造移动高斯光点序列及其乱序、静止对照，生成 `metrics.json`、`contact_sheet.png` 和原始帧 `frames.npz`，无需下载数据、权重或训练模型。按 [06 视频时序反例](chapters/06-video-temporal-lab.md) 对照结果：同一组帧乱序后，无视顺序的帧统计可以完全不变，运动却不同；静止序列的帧间变化最小，也未必符合目标运动。记录所用 fps、长度、度量定义和实际结果，再说明这些反例对设计真实视频评价协议的启发。

## 进入研究前的检查

能在白纸上完成下面几项，就可以进入 [27 进入研究](book/27-research.md)：

- 从单步加噪推出 DDPM 的一步闭式、后验均值与噪声回归损失（05）。
- 由 Fokker–Planck 方程推出概率流 ODE（06），并说明条件速度回归为什么学到边缘速度（07）。
- 在 ε、x₀、v、score 之间换算，说明各自的隐式权重（08）。
- 写出 DDIM 的一步，并说明它与 Euler 的关系（09）。
- 推导 CFG，并解释强引导为什么过饱和（10）。
- 说明分辨率升高时为什么要平移时间步（13），以及高频为什么先被噪声淹没（24）。
- 用反例说明单个指标为什么不足（14）。

想逐题检查可做[课程自测](self-assessment.md)；做过的实验都应能说清版本、种子、预算和适用范围。
