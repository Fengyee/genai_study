# 内容框架：从概率建模到图像、视频与 3D 生成

本页是全书的设计蓝图：章节划分、每章必须讲透的结论、分级论文清单、素材来源与迁移计划。写作方式遵循[内容准则](content-guide.md)。

**目标读者与目标**见内容准则：深入理解优先，学完具备进入图像、视频与 3D 生成研究的知识储备和论文储备。

## 全书主线

全书只讲一个故事：**把一个简单分布运输到数据分布。**

```text
简单分布（高斯噪声）  ──  概率路径 p_t  ──→  数据分布
                         由谁刻画？  score ∇log p_t / 速度场 v_t
                         怎么学？    去噪回归 / 速度回归（条件期望）
                         怎么走？    SDE / ODE 数值求解
                         走在哪里？  像素 / 潜空间 / token / 3D 表示
                         走多少步？  多步求解 / 蒸馏成少步
```

每章开头说明本章改动的是这张图的哪一格：第一、二部分建立框架本身（似然模型是“一步到位”的运输，扩散与 flow 是“沿路径”的运输）；第三部分换“走在哪里”和网络；第四部分换“走多少步”；第五至七部分把同一框架搬到视频、离散 token 和 3D；第八部分是三个专题：频域里的路径、每一步的算力、可交互的系统。

## 目录

文件位于 `docs/book/`，编号即阅读顺序。

| 部分 | 编号 | 章节 | 主线中的位置 |
| --- | --- | --- | --- |
| 导论 | 00 | 导论与全书地图 | 主线总览 |
| 一 · 基础 | 01 | 概率工具 | 密度、变量替换、高斯噪声 |
| | 02 | 似然模型：自回归、VAE、归一化流 | 一步到位的运输与 ELBO |
| | 03 | GAN 与对抗训练 | 不算似然的运输；后来成为蒸馏工具 |
| 二 · 扩散与流 | 04 | Score 与 Langevin 动力学 | “谁刻画路径”：score |
| | 05 | DDPM | 离散时间路径与去噪回归 |
| | 06 | SDE 统一视角与概率流 ODE | 连续时间框架本身 |
| | 07 | Flow matching 与 rectified flow | “谁刻画路径”：速度场 |
| | 08 | 参数化、噪声日程与损失加权 | 同一路径的不同回归目标 |
| | 09 | 采样器 | “怎么走” |
| | 10 | 条件生成与引导 | 条件分布上的路径 |
| 三 · 表示与架构 | 11 | 潜空间与 tokenizer | “走在哪里” |
| | 12 | 网络架构：U-Net 到 DiT | 学 score/速度的网络 |
| | 13 | 高分辨率生成与效率 | 规模与成本 |
| | 14 | 评价 | 怎么判断走到了数据分布 |
| 四 · 少步生成 | 15 | 轨迹蒸馏与一致性模型 | “走多少步”：沿轨迹压缩 |
| | 16 | 分布匹配与对抗蒸馏 | “走多少步”：直接对齐分布 |
| 五 · 视频 | 17 | 视频扩散基础 | 加上时间轴 |
| | 18 | 视频 DiT 与大规模视频模型 | 时空 token 与规模 |
| 六 · 离散与自回归 | 19 | 自回归、掩码与离散生成 | 走在离散 token 上 |
| 七 · 3D | 20 | 3D 表示：从生成的角度 | 3D 里的“x”是什么 |
| | 21 | Score distillation：用 2D 先验优化 3D | 借用 2D 的 score |
| | 22 | 多视角扩散与前馈重建 | 先生成多视角，再重建 |
| | 23 | 原生 3D 生成与 4D | 直接在 3D 潜空间走路径 |
| 八 · 专题 | 24 | 信号视角：频谱、Wiener 滤波与由粗到细 | 路径在频域里做了什么 |
| | 25 | 高效高分辨率生成：冗余、稀疏与部署 | 每一步花多少算力、花在哪里 |
| | 26 | 世界模型与生成系统 | 带动作条件、可交互的路径；多模型流水线 |
| 九 · 研究 | 27 | 进入研究 | 读论文、复现、选题 |

依赖关系：

```mermaid
flowchart LR
  accTitle: 全书章节依赖
  accDescr: 00 导论后进入 01 至 03 基础；04 至 10 是扩散与流主线，按顺序依赖；11 至 14 依赖主线；15、16 依赖 06 至 09；17、18 依赖 11、12；19 依赖 02 与 11；20 至 23 依赖主线与 10、16；24 至 26 专题依赖 12、13、18；27 收尾。
  A[00 导论] --> B[01-03 基础]
  B --> C[04-10 扩散与流]
  C --> D[11-14 表示与架构]
  C --> E[15-16 少步生成]
  D --> F[17-18 视频]
  D --> G[19 离散与自回归]
  C --> H[20-23 3D]
  E --> H
  D --> J[24-26 专题]
  F --> J
  G --> I[27 进入研究]
  H --> I
  J --> I
```

文字路径：00 → 01–03 → 04–10（主线，必须按顺序）→ 之后按兴趣分支：11–14（表示与架构）、15–16（少步）、17–18（视频，需 11–12）、19（离散，需 02、11）、20–23（3D，需 10 与 16）、24–25（信号与效率，需 12、13）、26（世界模型，需 18）→ 27。

## 各章设计

每章列出：**核心问题**、**必须推出的结论**（读者读完能在白纸上推出来）、**论文**（必读 / 应读 / 了解，括号内为 arXiv 编号）、**素材**（仓库内可复用的旧章节、阅读卡与实践）。论文清单的条目在 Zotero collection “genai_study” 中按章分组收录。

### 00 导论与全书地图

- **核心问题：** 生成模型要解决什么问题；为什么扩散与 flow 成为主流；这本书怎么读。
- **必须讲清：** 主线图的每一格；各部分在主线中的位置；推荐的阅读路线（主线 + 分支）；如何使用回想骨架和论文分级。
- **素材：** README、旧 `learning-path.md`。全书完成后由主编最后撰写。

### 01 概率工具

- **核心问题：** 后续每章都要用的概率工具。
- **必须推出：** 变量替换（一维由 CDF 推导，推广到 Jacobian）；潜变量模型中采样容易而边缘似然难；蒙特卡洛误差与等效样本数；高斯线性组合、条件与边缘的区别；DDPM 一步加噪闭式。
- **论文：** 必读 DDPM §2 式 (4)（2006.11239）。了解 Theis et al. 2016 生成模型评价笔记（1511.01844）。
- **素材：** 已重写的 `chapters/00-foundations.md`，按内容准则精简：去量化与重要性采样移到 02 章，补论文谱系。

### 02 似然模型：自回归、VAE、归一化流

- **核心问题：** 能精确或近似计算似然的三类模型怎样把简单分布变成数据分布。
- **必须推出：** 自回归链式分解与 teacher forcing，因果掩码与输入移位；ELBO 的两种推导（Jensen；log p 减去 KL 差距），重建项与 KL 项的含义，重参数化；变量替换在多层可逆网络中的累加，耦合层为何让 Jacobian 行列式易算；连续归一化流的瞬时变量替换 $`\tfrac{d}{dt}\log p=-\nabla\cdot v`$。
- **论文：** 必读 VAE（1312.6114）、RealNVP（1605.08803）、Neural ODE（1806.07366）。应读 PixelRNN/PixelCNN（1601.06759）、NICE（1410.8516）、Glow（1807.03039）、FFJORD（1810.01367）、IWAE（1509.00519）。
- **素材：** 旧 `chapters/01-generative-models.md` §2、§3、§5。

### 03 GAN 与对抗训练

- **核心问题：** 不计算似然，靠判别器信号能否学到分布；为什么 GAN 后来在扩散时代成了蒸馏与 tokenizer 训练的工具。
- **必须推出：** 最优判别器与 JS 散度；非饱和损失的梯度对比；Wasserstein 距离与 Lipschitz 约束的动机；模式崩溃的机制。
- **论文：** 必读 GAN（1406.2661）。应读 WGAN（1701.07875）、WGAN-GP（1704.00028）、StyleGAN2（1912.04958）。了解 StyleGAN-XL（2202.00273）、GigaGAN（2303.05511）。
- **素材：** 旧 `chapters/01-generative-models.md` §4。

### 04 Score 与 Langevin 动力学

- **核心问题：** 不知道归一化常数时怎样表示和学习一个分布；为什么要加噪声。
- **必须推出：** score 与归一化常数无关；score matching 目标（分部积分）；去噪 score matching 等价于显式 score matching，Tweedie 公式 $`\mathbb E[x_0\mid x_t]`$ 与 score 的关系；Langevin 动力学采样；低密度区 score 不准与多噪声尺度（NCSN）的动机。
- **论文：** 必读 Vincent 2011 去噪 score matching（DOI 10.1162/NECO_a_00142）、NCSN（1907.05600）。应读 Hyvärinen 2005 score matching（JMLR v6）、Improved techniques for score-based models（2006.09011）。
- **素材：** 阅读卡 `readings/diffusion-flow-bridge.md` 中 score 与条件期望部分。

### 05 DDPM

- **核心问题：** 离散时间扩散怎样定义、训练和采样。
- **必须推出：** 正向过程与一步闭式；后验 $`q(x_{t-1}\mid x_t,x_0)`$ 的均值与方差；扩散 ELBO 拆成逐步 KL；ε 参数化下 KL 化为噪声回归，简化损失；ε 预测与 score 的换算；祖先采样；学习方差与 cosine 日程的动机。
- **论文：** 必读 Sohl-Dickstein 2015（1503.03585）、DDPM（2006.11239）。应读 Improved DDPM（2102.09672）。
- **素材：** 旧 `chapters/02-diffusion.md`；二维 DDPM 实验与 `ddpm-oracle-report.md`。

### 06 SDE 统一视角与概率流 ODE

- **核心问题：** 让步数趋于无穷，扩散变成什么；NCSN 与 DDPM 为何是同一件事。
- **必须推出：** VP / VE SDE 及其离散化分别对应 DDPM 与 NCSN；反向时间 SDE（给出结论与直觉，Anderson 1982）；Fokker–Planck 方程与概率流 ODE 的边缘一致性；ODE 下的精确似然；VDM 的 SNR 视角，连续时间 ELBO 只依赖 SNR 端点与加权。
- **论文：** 必读 Score SDE（2011.13456）。应读 Variational Diffusion Models（2107.00630）。了解 Anderson 1982（DOI 10.1016/0304-4149(82)90051-5）。
- **素材：** 阅读卡 `readings/diffusion-flow-bridge.md`。

### 07 Flow matching 与 rectified flow

- **核心问题：** 不经过 SDE，直接回归速度场能否训练连续流；它与扩散的关系。
- **必须推出：** 连续性方程；条件 flow matching 与边缘 flow matching 梯度相同（条件期望论证）；线性路径与条件速度 $`x_1-x_0`$；高斯路径下 FM 与扩散的参数换算；rectified flow 与 reflow 拉直轨迹；OT 耦合（minibatch OT）的动机；stochastic interpolants 的统一视角。
- **论文：** 必读 Flow Matching（2210.02747）、Rectified Flow（2209.03003）。应读 Stochastic Interpolants（2209.15571、2303.08797）、OT-CFM（2302.00482）、Flow Matching Guide and Code（2412.06264）。
- **素材：** 旧 `chapters/03-flow-matching.md`；二维 flow 实验；阅读卡 `readings/reflow-coupling.md` 的 reflow 部分。

### 08 参数化、噪声日程与损失加权

- **核心问题：** 预测 ε、x₀、v、score 还是速度，选哪个噪声日程，怎样给不同噪声水平加权；这些选择为何影响巨大。
- **必须推出：** 五种参数化之间的线性换算；各自的损失等价于对 x₀ 误差按 SNR 不同加权；v 预测的动机；EDM 的预条件化（输入/输出缩放，使网络输入输出单位方差）；终端 SNR 不为零的问题；时间步采样分布（logit-normal）与加权的等价。
- **论文：** 必读 EDM（2206.00364）、Kingma & Gao 2023（2303.00848）。应读 Progressive Distillation 的 v 参数化（2202.00512）、Min-SNR（2303.09556）、Common Diffusion Noise Schedules Are Flawed（2305.08891）、SD3 rectified flow transformers 的时间步采样（2403.03206）。
- **素材：** 阅读卡 `readings/prediction-and-loss-weighting.md`。

### 09 采样器

- **核心问题：** 训练好的 score/速度场怎样用最少的步数积出好样本。
- **必须推出：** DDIM 由非马尔可夫正向过程推出，及其作为概率流 ODE 的 Euler 离散；Euler 与 Heun 的局部误差阶；半线性结构与指数积分器（DPM-Solver 的推导主干）；随机采样（churn）与确定采样的取舍；步数分配（EDM 的 σ 网格）。
- **论文：** 必读 DDIM（2010.02502）、DPM-Solver（2206.00927）。应读 DPM-Solver++（2211.01095）、EDM 采样部分（2206.00364）。了解 DEIS（2204.13902）、UniPC（2302.04867）。
- **素材：** 旧 `chapters/03-flow-matching.md` 求解器步数实验；`chapters/07-image-flow-lab.md` 的步数对比。

### 10 条件生成与引导

- **核心问题：** 怎样生成满足条件的样本；为什么需要引导，引导到底在做什么。
- **必须推出：** 条件 score 的贝叶斯分解与 classifier guidance；classifier-free guidance 的推导与“锐化分布”解释；引导强度对多样性与保真度的影响，过饱和的成因；条件注入方式（拼接、交叉注意力、adaLN）；ControlNet 的零初始化设计；奖励微调的最优解 $`p_{\mathrm{ref}}e^{r/\beta}`$ 与带噪时的正确引导，Diffusion-DPO 损失，扩散与 flow 模型的策略梯度。
- **论文：** 必读 ADM / Diffusion Models Beat GANs（2105.05233）、CFG（2207.12598）、ControlNet（2302.05543）、Diffusion-DPO（2311.12908）。应读 Guidance interval（2404.07724）、Autoguidance（2406.02507）、DDPO（2305.13301）、Flow-GRPO（2505.05470）。了解 IP-Adapter（2308.06721）、T2I-Adapter（2302.08453）、FLUX.1 Kontext（2506.15742）。
- **素材：** `chapters/08-image-guidance-lab.md`；阅读卡 `readings/conditioning-attention.md`、`readings/flux-kontext-2025.md`。

### 11 潜空间与 tokenizer

- **核心问题：** 为什么不在像素上直接生成；好的潜空间应满足什么条件。
- **必须推出：** 感知压缩与语义生成的分工；KL 正则自编码器与潜变量缩放因子；VQ-VAE 的离散瓶颈、直通估计与码本损失；VQGAN 的感知与对抗损失；压缩率、通道数与可生成性的权衡；表示对齐（REPA）为何加速训练。
- **论文：** 必读 VQ-VAE（1711.00937）、VQGAN（2012.09841）、Latent Diffusion（2112.10752）。应读 SDXL（2307.01952）、DC-AE（2410.10733）、REPA（2410.06940）。
- **素材：** `vae-reconstruction-report.md`；`chapters/09-pretrained-image-lab.md`。

### 12 网络架构：U-Net 到 DiT

- **核心问题：** 学 score/速度的网络长什么样；为什么从 U-Net 走向 Transformer。
- **必须推出：** 扩散 U-Net 的结构（残差块、注意力层、时间嵌入）；DiT 的 patchify、adaLN-Zero 与其零初始化动机；MMDiT 的双流联合注意力；参数量与 FLOPs 的计算，扩展规律。
- **论文：** 必读 DiT（2212.09748）、SD3 / MMDiT（2403.03206）。应读 ADM 架构部分（2105.05233）、U-ViT（2209.12152）、PixArt-α（2310.00426）。
- **素材：** 阅读卡 `readings/spatial-tokens-and-position.md`、`readings/conditioning-attention.md`；`chapters/07-image-flow-lab.md`。

### 13 高分辨率生成与效率

- **核心问题：** 怎样生成高分辨率图像且算得起。
- **必须推出：** 分辨率升高时同一噪声日程的有效 SNR 偏移，及日程平移；级联扩散与噪声条件增强；多尺度联合（Matryoshka）；分块生成与重叠融合（MultiDiffusion）；注意力的平方复杂度与 FlashAttention 的 IO 分析；线性注意力与高压缩潜空间（Sana）。
- **论文：** 必读 Cascaded Diffusion（2106.15282）、simple diffusion（2301.11093）、FlashAttention（2205.14135）。应读 Imagen（2205.11487）、Matryoshka Diffusion（2310.15111）、MultiDiffusion（2302.08113）、Sana（2410.10629）。
- **素材：** `chapters/11-efficient-attention.md`。

### 14 评价

- **核心问题：** 怎样判断模型学到了数据分布；常用指标各自测的是什么。
- **必须推出：** FID 的定义（特征空间高斯 Fréchet 距离）与样本数偏差；precision / recall 对质量与覆盖的分离；CLIP score 测什么不测什么；FVD；记忆与训练数据提取；指标与人类判断的偏差。
- **论文：** 必读 FID（1706.08500）、Improved Precision and Recall（1904.06991）。应读 CLIPScore（2104.08718）、Rethinking FID / CMMD（2401.09603）、Exposing Flaws of Generative Model Evaluation Metrics（2306.04675）、Extracting Training Data from Diffusion Models（2301.13188）。了解 FVD（1812.01717）。
- **素材：** 旧 `chapters/05-evaluation.md`、`evaluation-metrics-audit.md`。

### 15 轨迹蒸馏与一致性模型

- **核心问题：** 怎样把多步 ODE 求解压缩成一两步，同时保留同一条轨迹。
- **必须推出：** 渐进蒸馏（两步教一步）；一致性函数与自一致性条件，CD 与 CT 的目标；连续时间一致性模型；reflow 拉直后少步生成；平均速度与 MeanFlow 恒等式；shortcut 模型。
- **论文：** 必读 Progressive Distillation（2202.00512）、Consistency Models（2303.01469）、MeanFlow（2505.13447）。应读 iCT（2310.14189）、sCM（2410.11081）、LCM（2310.04378）、InstaFlow（2309.06380）、Shortcut Models（2410.12557）。
- **素材：** 阅读卡 `readings/consistency-endpoint-map.md`、`readings/reflow-coupling.md`、`readings/meanflow-average-velocity.md`；`assets/meanflow-gaussian.png`。

### 16 分布匹配与对抗蒸馏

- **核心问题：** 不再追随教师轨迹，而是直接让学生的输出分布对齐教师分布。
- **必须推出：** 分布匹配梯度等于两个 score 之差（DMD），与第 21 章 SDS 梯度的同构；回归正则与双时间尺度更新（DMD2）；对抗蒸馏中判别器的作用（ADD）。
- **论文：** 必读 DMD（2311.18828）、ADD（2311.17042）。应读 DMD2（2405.14867）。了解 SDXL-Lightning（2402.13929）。
- **素材：** 无旧素材，新写。

### 17 视频扩散基础

- **核心问题：** 从图像到视频多了什么：时间一致性、计算量、数据。
- **必须推出：** 视频张量与因子化时空注意力；在图像模型上插入时间层（inflate）与零初始化；视频潜空间与时间压缩；图像预训练迁移的动机；运动模块（AnimateDiff）；评价时间一致性的困难。
- **论文：** 必读 Video Diffusion Models（2204.03458）、Align Your Latents（2304.08818）、Stable Video Diffusion（2311.15127）。应读 Make-A-Video（2209.14792）、AnimateDiff（2307.04725）。
- **素材：** `chapters/06-video-temporal-lab.md`、`chapters/10-pretrained-video-lab.md`、`svd-decoder-chunk-report.md`；阅读卡 `readings/video-training-svd-cogvideox.md`。

### 18 视频 DiT 与大规模视频模型

- **核心问题：** 当前大规模视频模型的配方：因果 3D VAE、时空 patch、全注意力、数据与训练阶段。
- **必须推出：** 因果 3D 卷积 VAE 的时间压缩；时空 patch 后的 token 数与注意力成本；全注意力与因子化注意力的取舍；多阶段训练（低分辨率到高分辨率、图像与视频联合）；长视频与自回归视频生成（diffusion forcing 的逐帧噪声水平）。
- **论文：** 必读 CogVideoX（2408.06072）、Wan（2503.20314）。应读 HunyuanVideo（2412.03603）、LTX-Video（2501.00103）、Diffusion Forcing（2407.01392）、OpenAI 视频生成技术报告（2024，openai.com/index/video-generation-models-as-world-simulators）。了解 Self Forcing（2506.08009）、LTX-2（2601.03233）、Genie（2402.15391）。
- **素材：** 阅读卡 `readings/wan-video-2025.md`、`readings/video-training-svd-cogvideox.md`、`readings/ltx2-video-audio-2026.md`。

### 19 自回归、掩码与离散生成

- **核心问题：** 在离散 token 上怎样生成图像；与连续扩散相比的取舍。
- **必须推出：** token 化后的自回归似然；MaskGIT 的掩码预测与并行解码日程；next-scale 预测（VAR）；不用 VQ 的自回归（MAR 的扩散损失头）；离散扩散的吸收态过程（了解层面）。
- **论文：** 必读 MaskGIT（2202.04200）、VAR（2404.02905）、MAR（2406.11838）。应读 DALL·E（2102.12092）、Parti（2206.10789）、LlamaGen（2406.06525）、D3PM（2107.03006）、ResTok（2601.03955）。了解 MDLM（2406.07524）、Transfusion（2408.11039）。
- **素材：** 旧 `chapters/01-generative-models.md` §2 自回归部分；阅读卡 `readings/restok-image-ar-2026.md`。

### 20 3D 表示：从生成的角度

- **核心问题：** 3D 生成里被生成的“x”是什么；不同表示对生成意味着什么。
- **必须推出：** NeRF 体渲染积分与离散化；3DGS 的投影与 alpha 合成；三平面（triplane）表示与 EG3D 的 3D 感知 GAN；隐式 SDF 与网格提取；各表示的可微性、存储与渲染成本，以及它们作为生成目标的难易。
- **论文：** 必读 NeRF（2003.08934）、3D Gaussian Splatting（2308.04079）、EG3D（2112.07945）。了解 Instant-NGP（2201.05989）。
- **素材：** 新写；读者熟悉 INR，体渲染部分从简，重点放在“作为生成目标”。

### 21 Score distillation：用 2D 先验优化 3D

- **核心问题：** 没有 3D 数据时，怎样借 2D 扩散模型的知识生成 3D。
- **必须推出：** SDS 梯度的推导（略去 U-Net Jacobian 的理由）；SDS 与第 16 章分布匹配梯度的关系；高 CFG 与过饱和、Janus 多面问题的成因；VSD 用粒子与 LoRA 估计渲染分布 score；两阶段粗到细（Magic3D）；从 NeRF 换到 3DGS 的加速（DreamGaussian）。
- **论文：** 必读 DreamFusion（2209.14988）、ProlificDreamer（2305.16213）。应读 Score Jacobian Chaining（2212.00774）、Magic3D（2211.10440）、DreamGaussian（2309.16653）。
- **素材：** 新写。

### 22 多视角扩散与前馈重建

- **核心问题：** 先生成一致的多视角图像，再用前馈网络重建 3D。
- **必须推出：** 相机条件的新视角扩散（Zero-1-to-3）；多视角联合注意力保证一致性（MVDream）；大重建模型（LRM）的 triplane 解码；前馈 3DGS 重建（LGM、pixelSplat 的逐像素高斯）；多视角生成加重建的流水线误差来源。
- **论文：** 必读 Zero-1-to-3（2303.11328）、MVDream（2308.16512）、LRM（2311.04400）。应读 Instant3D（2311.06214）、LGM（2402.05054）、pixelSplat（2312.12337）、CAT3D（2405.10314）。了解 SV3D（2403.12008）。
- **素材：** 新写。

### 23 原生 3D 生成与 4D

- **核心问题：** 直接在 3D 数据上训练生成模型：3D 潜空间怎么设计；场景与动态。
- **必须推出：** 点云与隐式函数的直接扩散（Point-E、Shap-E）；集合式 3D 潜表示（3DShape2VecSet）与其上的扩散；结构化稀疏潜空间（TRELLIS）；几何与纹理分阶段生成；4D 生成的时间维度扩展。
- **论文：** 必读 3DShape2VecSet（2301.11445）、TRELLIS（2412.01506）。应读 Point-E（2212.08751）、Shap-E（2305.02463）、CLAY（2406.13897）。了解 Hunyuan3D 2.0（2501.12202）、CAT4D（2411.18613）。
- **素材：** 新写。

### 24 信号视角：频谱、Wiener 滤波与由粗到细

- **核心问题：** 加噪与去噪在频域里分别做了什么；为什么需要一整串噪声水平；低频和高频能否分开处理。
- **必须推出：** 卷积定理与循环卷积的 DFT 对角化；平稳高斯信号的最优线性去噪器就是 Wiener 滤波 $`P/(P+\bar\sigma^2)`$，与 Tweedie 后验均值一致；$`1/f^2`$ 谱下高频先被噪声淹没、生成时低频先确定（截止频率 $`f_c(\bar\sigma)`$）；空间—频率不确定性 $`\Delta x\,\Delta\omega\ge\tfrac12`$ 及其对 patch、小波、局部频率分配的含义；由此理解多级噪声、谱自回归、级联与日程平移 $`\tfrac{st}{1+(s-1)t}`$；隐式神经表示中的空间自适应频率掩码（SASNet）与“高频区域给更多算力”的联系。
- **论文：** 必读 Generative Modelling With Inverse Heat Dissipation（2206.13397）、Fourier Features（2006.10739）。应读 SIREN（2006.09661）、SASNet（2503.09750）、Blurring Diffusion Models（2209.05557）、Field 1987。了解 Dieleman 博客 Diffusion is spectral autoregression（2024）。
- **素材：** 12 章 §2 的频谱增益、13 章 §1.3 的频域读法、11 章的 $`1/f^2`$ 率失真。

### 25 高效高分辨率生成：冗余、稀疏与部署

- **核心问题：** 高分辨率图像里大部分 token 是冗余的，怎样把算力花在需要的地方；算法省下的 FLOPs 怎样变成硬件上省下的时间。
- **必须推出：** 三种冗余（空间、去噪步之间、数值精度）与各自的省法；token 合并（ToMe）；局部与稀疏注意力的误差由丢掉的注意力质量控制；由粗到细的分阶段采样与换分辨率时的噪声修正；区域自适应算力；跨步特征缓存的误差来源；roofline 模型与算力/带宽瓶颈判断；量化的误差与逐时间步校准；端侧部署的预算算例。
- **论文：** 必读 ToMe for SD（2303.17604）、DeepCache（2312.00858）、Pyramidal Flow Matching（2410.05954）。应读 Swin（2103.14030）、TeaCache（2411.19108）、Region-Adaptive Sampling（2502.10389）、SVDQuant（2411.05007）、Q-Diffusion（2302.04304）、SnapFusion（2306.00980）。了解 Roofline（DOI 10.1145/1498765.1498785）。
- **素材：** `chapters/11-efficient-attention.md`、13 章 §6–§8、24 章。

### 26 世界模型与生成系统

- **核心问题：** 视频模型怎样变成可交互的世界模型；怎样把多个生成与理解模型组织成一条可靠的流水线。
- **必须推出：** 世界模型作为动作条件的转移分布 $`p(o_{t+1}\mid o_{\le t},a_{\le t})`$，与视频扩散、POMDP 的关系；潜动作的推断（Genie）；动作条件的注入；滚动误差的累积与 diffusion forcing；空间记忆与显式 3D（3DGS）的互补；实时预算；“生成—评价—修正”智能体流水线的成功率与成本推导，best-of-N 与验证器误差。
- **论文：** 必读 World Models（1803.10122）、Genie（2402.15391）、GameNGen（2408.14837）。应读 DIAMOND（2405.12399）、DreamerV3（2301.04104）、Cosmos（2501.03575）、Diffusion Forcing（2407.01392）。
- **素材：** 18 章 §9，20、22 章。

### 27 进入研究

- **核心问题：** 读完这本书之后，怎样开始做这个领域的研究。
- **必须讲清：** 怎样读一篇新论文并放进主线图；复现的最小闭环（从二维 toy 到小规模图像）；算力预算与实验设计；当前开放问题（少步生成的质量上限、视频长时一致性、3D 数据稀缺、评价）；如何跟踪前沿。
- **素材：** 旧 `chapters/04-image-video-roadmap.md`、`docs/reading-paper-template.md`。

## 实践章节与阅读卡的去向

现有 CPU 实践保留在 `docs/chapters/`，作为对应理论章的“动手”入口；理论章在合适位置链接它们。旧理论章（00–05，含 04 路线图）已移入 `docs/chapters/_archive/`，下文“素材”里的旧章都在那里；它们的内容由本书对应章节取代。

| 现有材料 | 归入 |
| --- | --- |
| 二维 DDPM / flow 实验（旧 02、03 章） | 05、07、09 |
| `06-video-temporal-lab` | 17 |
| `07-image-flow-lab` | 09、12 |
| `08-image-guidance-lab` | 10 |
| `09-pretrained-image-lab` | 10、11 |
| `10-pretrained-video-lab` | 17 |
| `11-efficient-attention` | 13 |
| 12 张阅读卡 | 各自归入上表“素材”所列章节，阅读卡保留为该章的延伸阅读 |

## 写作分工与流程

- 每章由一位写作者负责，只修改本章文件 `docs/book/NN-slug.md`、本章绘图脚本 `scripts/figures/bookNN_*.py` 和本章图片 `docs/assets/bookNN-*.png`。
- 共享文件（`notation.md`、`glossary.md`、`learning-path.md`、README、本页）由主编统一修改；写作者需要新增或修改符号时在交付说明里列出。
- 每章完成后运行 `scripts/check_docs.py`，主编按内容准则的评审清单审稿后合入。
- 写作顺序：第一批主线理论 01、02、04–09；第二批 03、10–14；第三批 15–19；第四批 20–23；第五批专题 24–26；最后 27 与 00。
