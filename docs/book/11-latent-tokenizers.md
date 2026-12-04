# 11 · 潜空间与 tokenizer

**先修：** [02 似然模型 §2.4](02-likelihood-models.md#24-重建项与-kl-项)（ELBO、重建项与 KL 项；本章直接引用，不重推）；[03 GAN §3](03-gans.md#3-最优判别器与-js-散度)（最优判别器与对抗损失）；[04 Score 与 Langevin §3.3](04-score-langevin.md#33-tweedie-公式最优去噪器是后验均值)（平方误差的最优解是后验均值）；[08 参数化与加权 §1.2](08-parameterization-weighting.md#12-snr-是唯一有内容的坐标)、[§6.2](08-parameterization-weighting.md#62-问题终端-snr-不为零)（log-SNR、终端 SNR）。用到的结论在第一次出现时重述。

**本章局部符号：** 编码器 $`\mathcal E`$、解码器 $`\mathcal D`$（判别器写 $`D_\psi`$）；潜变量 $`z`$，形状 $`C\times h\times w`$；空间下采样倍数 $`r=H/h`$（论文里写 $`f`$，如“f8”；本书的 $`f`$ 留给可逆流的逆映射，所以正文符号用 $`r`$，型号名仍写 f8c4）；缩放因子 $`\kappa`$；码本 $`\{e_k\}_{k=1}^K`$；停止梯度 $`\mathrm{sg}[\cdot]`$；承诺权重 $`\beta`$（与 DDPM 的 $`\beta_t`$ 无关）；预训练表示编码器 $`\phi`$。潜变量每个坐标的标准差写 $`s`$；全书的 $`\sigma_u`$ 留给噪声系数，§1 的 $`\sigma^2`$、$`\sigma_i^2`$ 只表示信源方差。§1 里 $`D`$、$`D_i`$ 是失真，$`\theta`$ 是逆注水的水位（不是网络参数），$`\lvert f\rvert`$ 是空间频率（§1、§5.4）。§5.6 的 $`\delta`$ 是 VQGAN 式 7 分母里的小常数；§6 的 $`\nu_i`$ 是第 $`i`$ 个主成分的标准差，$`\Delta_i`$ 是该通道上的生成误差；§7 的 $`h_t`$、$`h_\varphi`$ 是 REPA 论文的中间层特征与投影头（与网格高度 $`h`$ 无关），$`\omega`$ 是单位方向。时间：§2–§3 用离散步 $`t`$（SD1.x 是 DDPM 日程），§7 与练习 2 用流时间 $`t`$（$`t=0`$ 是噪声）。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 高斯信源的率失真函数 $`R(D)=\frac12\log\frac{\sigma^2}{D}`$ 与逆注水；$`1/f^2`$ 频谱下绝大部分比特花在能量很小的高频上，所以把生成拆成“感知压缩 + 语义生成”两段 | [13 高分辨率与效率](13-high-resolution-efficiency.md)的高压缩潜空间；[17 视频扩散](17-video-diffusion.md)的时空压缩 |
| 两阶段模型的 ELBO 拆成 失真 + $`I_q(x;z)`$ + $`D_{\mathrm{KL}}(q(z)\Vert p_\theta(z))`$；潜变量标准差为 $`s`$ 时有效 log-SNR 平移 $`2\ln s`$，所以乘缩放因子 $`\kappa=1/s`$（SD1.x 的 0.18215） | [12 架构](12-architectures.md)在潜变量上 patchify；08 章的日程与 13 章的分辨率平移 |
| VQ-VAE 三项损失各自把梯度送到哪里：编码器收到 $`\nabla_{z_q}L_{\mathrm{rec}}+2\beta(z_e-e_k)`$，码本收到 $`2\sum(e_k-z_e)`$（k-means），没被选中的码梯度为零 | [19 离散与自回归](19-discrete-autoregressive.md)的 token 与码本设计 |
| L2 解码器的最优解是后验均值 $`\mathbb E[x\mid z]`$，丢掉 $`z`$ 没记下的全部细节；从后验采样的重建 MSE 恰好是它的两倍；感知损失与对抗损失沿这条“感知—失真”曲线移动 | [16 分布匹配与对抗蒸馏](16-distribution-matching.md)里同一个论证解释少步模型的模糊 |
| 重建质量主要由潜变量标量数 $`C\,hw`$ 决定、随它单调变好（同样的标量数下，$`r`$ 越大越难优化）；生成误差在固定模型容量下随通道数上升；REPA 的最优对齐目标是 $`\mathbb E[\phi(x)\mid x_t]`$，与去噪器共用同一个后验 | 13 章 DC-AE；[18 视频 DiT](18-video-dit.md)的 tokenizer 选择；[24 进入研究](24-research.md) |

## 0. 动机：运输发生在哪个空间

04–10 章把“从噪声运输到数据”这件事讲完了：路径、score 或速度场、采样器、引导。这些推导对数据的维数和含义没有任何要求，$`x`$ 可以是像素，也可以是别的向量。本章改的是主线图里“走在哪里”这一格：

```text
走在哪里：像素 x  →  潜变量 z = E(x)（连续，潜空间扩散）
                  →  token 序列 k = 最近邻索引（离散，自回归 / 掩码生成）
其余各格（路径、score/速度、求解器、引导）原样搬到 z 上
```

直接在像素上做有两个代价。计算上，$`512\times512`$ 的 RGB 图有 786432 个标量，SD 的潜变量 $`4\times64\times64`$ 只有 16384 个，差 48 倍；按像素做自注意力，token 数是 $`262144`$ 对 $`4096`$，注意力矩阵差 4096 倍。建模上，像素里绝大部分信息量是人眼几乎不在意的细节，生成模型的容量和每一步去噪的计算都被摊在这些细节上。§1 把第二点算清楚。

本章回答三个问题：为什么可以把细节交给一个单独的自编码器（§1–§2）；这个自编码器怎么训练，连续版（§3）、离散版（§4）、以及为什么必须用感知损失和对抗损失（§5）；什么样的潜空间好生成（§6–§7）。动手部分见 [SD VAE 重建实验](../vae-reconstruction-report.md)与[预训练图像模型实验](../chapters/09-pretrained-image-lab.md)，前者在 SD1.4 的 VAE 上测了本章 §3 的几个数字。

## 1. 率失真：像素里的比特花在哪

### 1.1 问题

把图像压到每像素 $`R`$ 比特，能达到的最小失真是多少？这是率失真理论（rate–distortion theory）的问题。我们用它回答：把重建质量从“看得出内容”提高到“像素级精确”，要多付多少比特，这些比特描述的是什么。

### 1.2 推导：单个高斯分量

设 $`X\sim\mathcal N(0,\sigma^2)`$，用 $`\hat X`$ 表示它，要求 $`\mathbb E(X-\hat X)^2\le D`$。率失真函数是满足失真约束的最小互信息 $`R(D)=\min I(X;\hat X)`$。当 $`D\lt \sigma^2`$ 时：

```math
\begin{aligned}
I(X;\hat X)&=h(X)-h(X\mid\hat X) &&\text{互信息的定义}\\ &=h(X)-h(X-\hat X\mid\hat X) &&\text{已知 }\hat X\text{ 时平移不改变微分熵}\\ &\ge h(X)-h(X-\hat X) &&\text{条件不增加熵}\\ &\ge \tfrac12\log(2\pi e\sigma^2)-\tfrac12\log(2\pi eD) &&\text{方差不超过 }D\text{ 时高斯的熵最大}\\ &=\tfrac12\log\frac{\sigma^2}{D}.
\end{aligned}
```

下界可以取到：令 $`\hat X\sim\mathcal N(0,\sigma^2-D)`$、$`X=\hat X+N`$、$`N\sim\mathcal N(0,D)`$ 与 $`\hat X`$ 独立，上面两个不等号都取等。所以

```math
\boxed{\ R(D)=\max\Big(0,\ \tfrac12\log\frac{\sigma^2}{D}\Big)\ }
```

$`D\ge\sigma^2`$ 时一比特都不用发，直接输出均值 0。直觉：失真每减半（信噪比 +3 dB）多付半比特；幅度误差每减半（+6 dB）多付 1 比特。

### 1.3 推导：多个分量与逆注水

图像的傅里叶系数近似独立，方差随频率衰减。设第 $`i`$ 个分量方差 $`\sigma_i^2`$，给它分配失真 $`D_i\le\sigma_i^2`$，总失真 $`\sum_iD_i=D`$，总码率 $`\sum_i\frac12\log(\sigma_i^2/D_i)`$。对 $`D_i`$ 用拉格朗日乘子 $`\mu`$：

```math
\frac{\partial}{\partial D_i}\Big[\sum_j\tfrac12\log\frac{\sigma_j^2}{D_j}+\mu\sum_jD_j\Big]=-\frac{1}{2D_i}+\mu=0\quad\Longrightarrow\quad D_i=\frac{1}{2\mu}\equiv\theta .
```

所有被编码的分量失真相同，都等于水位 $`\theta`$；方差低于水位的分量碰到约束 $`D_i\le\sigma_i^2`$，整个丢掉：

```math
D_i=\min(\theta,\sigma_i^2),\qquad R(\theta)=\sum_i\max\Big(0,\tfrac12\log\frac{\sigma_i^2}{\theta}\Big),\qquad D(\theta)=\sum_i\min(\theta,\sigma_i^2).
```

这叫逆注水（reverse water-filling）。水位高时只有少数大方差分量（低频）被编码；水位降低，更多高频分量浮出水面，每个新增分量此后每 6 dB 要 1 比特。

### 1.4 图：$`1/f^2`$ 频谱上的结果

自然图像的功率谱近似按 $`1/\lvert f\rvert^2`$ 衰减。取 $`64\times64`$ 的频率网格、方差 $`\propto1/\lvert f\rvert^2`$、总方差归一：

![左：系数方差随空间频率按幂律下降，两条水平虚线是信号失真比 20 dB 和 35 dB 对应的水位，35 dB 的水位低于所有系数的方差。中：码率随信号失真比的曲线，约 8 dB 以后是直线，20 dB 需要 2.53 比特每像素，35 dB 需要 5.02 比特每像素。右：按频率累计的信号能量份额与 35 dB 时的比特份额，频率不超过 4 的系数占 45% 的能量，只占 2% 的比特](../assets/book11-rate-distortion.png)

三个数字：

- 信号失真比 20 dB 需要 2.53 bit/px，35 dB 需要 5.02 bit/px。所有分量都浮出水面后，每 6.02 dB 给**每个像素**加 1 比特。
- $`\lvert f\rvert\le4`$ 的 48 个系数（4095 个里的 1.2%）携带 44.7% 的能量，在 35 dB 的码率里只占 1.9% 的比特。
- 反过来说：35 dB 的码流里 98% 的比特在描述高频系数，它们合起来只有一半多一点的能量，而且决定的是纹理的具体相位这类人眼难以分辨的内容。

这就是 LDM 论文图 2 的那句话：数字图像的大部分比特对应感知不到的细节。DDPM 论文 §4.3 在 CIFAR-10 上直接量过：无损码长里一半以上描述的是感知不到的失真。高斯模型低估了真实图像的结构，但结论的方向不依赖它：语义（有什么物体、怎么摆放）是低码率的，细节是高码率的。

### 1.5 代码

```python
import numpy as np
f = np.fft.fftfreq(64) * 64
radius = np.hypot(*np.meshgrid(f, f))
var = 1 / np.maximum(radius, 1) ** 2; var[0, 0] = 0; var /= var.sum()   # σ_i^2

def rate_distortion(theta):                                   # θ：水位
    rate = 0.5 * np.log2(np.maximum(var / theta, 1)).sum()    # Σ max(0, ½ log σ_i²/θ)
    dist = np.minimum(var, theta).sum()                       # Σ min(θ, σ_i²)
    return rate / var.size, -10 * np.log10(dist)              # bit/px，信号失真比 (dB)

print(rate_distortion(2.44e-6), rate_distortion(7.72e-8))     # (2.53, 20.0), (5.02, 35.0)
```

### 1.6 与扩散的关系：两段分工

扩散模型自己也是一个渐进的有损编码器：噪声水平 $`u`$ 越大，$`x_u`$ 保留的信息越少，相当于水位越高（DDPM 论文 §4.3 与图 5 的率失真曲线）。像素扩散把语义和细节放在同一条路径上，用同一个网络、在全分辨率上处理。$`L_{\mathrm{simple}}`$ 之类的加权（[08 章](08-parameterization-weighting.md)）可以让损失少关心高 SNR 段，但每一步前向和反向仍然要在所有像素上算一遍。

潜空间方法把这两段拆开：

- **感知压缩（perceptual compression）：** 一个自编码器丢掉高码率、低感知价值的细节，并且负责在解码时把它们补回来。它只训练一次，前向一次。
- **语义生成：** 扩散（或自回归）模型只在压缩后的 $`z`$ 上学分布，几十步采样都在小得多的张量上进行。

**替代方案。** 级联扩散先生成低分辨率再逐级超分；像素空间的多尺度扩散改损失和架构而不换空间。它们在 [13 章](13-high-resolution-efficiency.md)讨论。潜空间方案成为主流的原因是工程上最简单：一个冻结的自编码器，后面所有模型共用。

**推导起点：** $`I(X;\hat X)=h(X)-h(X\mid\hat X)`$ 加“高斯熵最大”；对 $`\sum_i\frac12\log(\sigma_i^2/D_i)`$ 在 $`\sum D_i=D`$ 下求极值。

## 2. 两阶段模型在优化什么

### 2.1 推导：把先验换成一个可学的模型

[02 章 §2.4](02-likelihood-models.md#24-重建项与-kl-项) 的 ELBO 推导没有用到先验的具体形式，对任意先验成立。把固定先验 $`p(z)=\mathcal N(0,I)`$ 换成一个带参数的 $`p_\theta(z)`$，编码器 $`q(z\mid x)`$、解码器 $`p(x\mid z)`$ 不变：

```math
\log p(x)\ \ge\ \mathbb E_{q(z\mid x)}\big[\log p(x\mid z)\big]-D_{\mathrm{KL}}\big(q(z\mid x)\,\Vert\,p_\theta(z)\big).
```

对数据取平均，处理 KL 项。记聚合后验（aggregate posterior）$`q(z)=\mathbb E_{x}[q(z\mid x)]`$，它是“把所有训练图像编码后得到的潜变量分布”。在 KL 的对数里乘除 $`q(z)`$：

```math
\begin{aligned}
\mathbb E_x\,D_{\mathrm{KL}}\big(q(z\mid x)\Vert p_\theta(z)\big)
&=\mathbb E_x\mathbb E_{q(z\mid x)}\Big[\log\frac{q(z\mid x)}{q(z)}+\log\frac{q(z)}{p_\theta(z)}\Big] &&\text{对数拆成两项}\\ &=\underbrace{\mathbb E_x\,D_{\mathrm{KL}}\big(q(z\mid x)\Vert q(z)\big)}_{I_q(x;z)}+\underbrace{D_{\mathrm{KL}}\big(q(z)\Vert p_\theta(z)\big)}_{\text{先验匹配}} &&\text{第二项只依赖 }z\text{，对 }x\text{ 边缘化得 }q(z).
\end{aligned}
```

第一项是 $`x`$ 与 $`z`$ 在编码分布下的互信息（互信息的定义就是条件分布到边缘分布的平均 KL）。于是平均负 ELBO 是三项之和：

```math
\boxed{\ -\mathbb E_x[\mathrm{ELBO}]=\underbrace{\mathbb E_x\mathbb E_{q(z\mid x)}\big[-\log p(x\mid z)\big]}_{\text{失真}}+\underbrace{I_q(x;z)}_{\text{码率}}+\underbrace{D_{\mathrm{KL}}\big(q(z)\Vert p_\theta(z)\big)}_{\text{第二阶段}}\ }
```

### 2.2 读这个式子

- **第一阶段**训练 $`\mathcal E,\mathcal D`$，决定失真和码率，也就决定了 $`q(z)`$ 的形状。
- **第二阶段**冻结自编码器，只剩最后一项。$`D_{\mathrm{KL}}(q(z)\Vert p_\theta(z))=-\mathbb E_{q(z)}\log p_\theta(z)+\text{常数}`$，就是在编码后的潜变量上做最大似然，也就是在 $`z`$ 上训练扩散模型。05–10 章的全部内容原样适用，把 $`x_0`$ 换成 $`z`$：

```math
L_{\mathrm{LDM}}=\mathbb E_{z=\mathcal E(x),\,\epsilon,\,t}\big\Vert\epsilon-\epsilon_\theta(z_t,t)\big\Vert^2,\qquad z_t=\sqrt{\bar\alpha_t}\,z+\sqrt{1-\bar\alpha_t}\,\epsilon .
```

- **为什么普通 VAE 的样本差。** VAE 把 $`p_\theta(z)`$ 固定成 $`\mathcal N(0,I)`$，要让第三项小，只能靠编码器把 $`q(z)`$ 压成标准高斯的形状，这需要大的 KL 权重，代价是失真变大。换成可学的先验后，匹配 $`q(z)`$ 的工作交给扩散模型，编码器的 KL 权重可以取得极小。

**一个好潜空间的三个条件**直接从这三项读出来：

1. **失真低：** 解码后感知上与原图接近（§5 说明“感知上”三个字为什么必须写进损失）。
2. **$`q(z)`$ 好学：** 在给定的模型容量和训练预算下 $`D_{\mathrm{KL}}(q(z)\Vert p_\theta(z))`$ 能压到多低。这取决于 $`z`$ 的维数、尺度和结构（§3.3、§6、§7）。
3. **解码器对生成误差不敏感：** 采样时 $`z\sim p_\theta`$，不是 $`q`$。解码器在 $`q`$ 的支撑附近要平滑，生成的小误差才不会被放大成可见的伪影。

条件 1 希望 $`z`$ 记下尽量多，条件 2 希望 $`z`$ 尽量简单，两者冲突，这是本章后半部分的主题。

**推导起点：** 把 $`q(z)`$ 乘除进 $`D_{\mathrm{KL}}(q(z\mid x)\Vert p_\theta(z))`$ 的对数，再对 $`x`$ 取平均。这个分解在文献中称为“ELBO surgery”（Hoffman & Johnson 2016）。

## 3. KL 正则自编码器与缩放因子

### 3.1 模型与损失

LDM 的连续自编码器（Stable Diffusion 里叫“VAE”）是卷积编码器加卷积解码器，潜变量保持二维网格：$`x\in\mathbb R^{3\times H\times W}\mapsto z\in\mathbb R^{C\times H/r\times W/r}`$。SD1.x 取 $`r=8`$、$`C=4`$（f8c4）。保留二维结构的理由：卷积和注意力网络的空间归纳偏置在 $`z`$ 上继续可用，压缩率也可以取得温和。

训练目标（LDM 附录 G 式 25）写成

```math
L_{\mathrm{AE}}=\min_{\mathcal E,\mathcal D}\max_{\psi}\Big(L_{\mathrm{rec}}\big(x,\mathcal D(\mathcal E(x))\big)-L_{\mathrm{adv}}\big(\mathcal D(\mathcal E(x))\big)+\log D_\psi(x)+L_{\mathrm{reg}}(x;\mathcal E,\mathcal D)\Big).
```

$`L_{\mathrm{rec}}`$ 是像素误差加感知损失，$`L_{\mathrm{adv}}`$ 与 $`\log D_\psi`$ 是 patch 判别器的对抗项（§5 解释这两项）。$`L_{\mathrm{reg}}`$ 有两种选择：

- **KL-reg：** 编码器输出对角高斯 $`q(z\mid x)=\mathcal N(\mu(x),\mathrm{diag}\,\sigma^2(x))`$，加上 $`D_{\mathrm{KL}}(q(z\mid x)\Vert\mathcal N(0,I))`$，权重约 $`10^{-6}`$。
- **VQ-reg：** 在解码器入口放一层向量量化（§4），码本很大。

KL 权重 $`10^{-6}`$ 意味着这个模型几乎是一个普通自编码器。[重建实验](../vae-reconstruction-report.md)在 SD1.4 VAE 上对一张 $`512\times512`$ 图测得：后验标准差在 16384 个坐标上平均 0.000378，而潜变量自身的标准差在 5.5 左右（§3.2）；用后验均值解码与用后验样本解码，输出 RGB 只差 RMS $`3\times10^{-5}`$（$`[0,1]`$ 坐标），重建误差 RMS 都是 0.0211。也就是说，$`q(z\mid x)`$ 的“采样”在这个模型里可以忽略，KL 项的实际作用只是轻微约束 $`z`$ 的幅度，不让它任意漂移。把 $`q(z)`$ 变成可采样分布的工作全部在第二阶段。

### 3.2 问题：潜变量的尺度不是 1

KL 权重这么小，$`z`$ 的尺度基本由重建决定。SD1.x 的 VAE 输出每个坐标标准差约 $`s=5.49`$。扩散模型的噪声日程却是按“数据方差约为 1”设计的。把原始 $`z`$ 直接送进去会怎样？

### 3.3 推导：尺度等价于平移 log-SNR

设 $`z`$ 的每个坐标均值约为 0、方差 $`s^2`$，扩散模型看到的是 $`\kappa z`$。VP 路径上

```math
z_t=\sqrt{\bar\alpha_t}\,\kappa z+\sqrt{1-\bar\alpha_t}\,\epsilon .
```

信号项的方差是 $`\bar\alpha_t\kappa^2s^2`$，噪声项的方差是 $`1-\bar\alpha_t`$（两者独立，方差相加）。有效信噪比及其对数：

```math
S_{\mathrm{eff}}(t)=\kappa^2s^2\,\frac{\bar\alpha_t}{1-\bar\alpha_t},\qquad
\boxed{\ \ell_{\mathrm{eff}}(t)=\ell(t)+2\ln(\kappa s)\ }
```

$`\ell(t)=\log\frac{\bar\alpha_t}{1-\bar\alpha_t}`$ 是日程名义上的 log-SNR。[08 章 §1.2](08-parameterization-weighting.md#12-snr-是唯一有内容的坐标) 说过，对一条高斯路径真正有内容的坐标只有 SNR；这里多出的一句是：**数据的尺度与日程的平移是同一个自由度**。$`\kappa s\ne1`$ 时，整条日程在 log-SNR 轴上被平移了 $`2\ln(\kappa s)`$。同一个式子还给出网络输入的方差：

```math
\mathop{\mathrm{Var}}\nolimits(z_t)=\bar\alpha_t\kappa^2s^2+1-\bar\alpha_t ,
```

只有 $`\kappa s=1`$ 时它恒为 1（[01 章 §4.4](01-probability-tools.md#44-ddpm从逐步加噪到一步到位)的“方差保持”要求数据本身单位方差）。

取 $`\kappa=1/s`$ 同时解决两件事。LDM 的做法（附录 G）是在第一个训练 batch 上估计 $`z`$ 的全局标准差 $`\hat s`$（对 batch、通道、空间位置一起求；论文记作 $`\hat\sigma`$），然后令 $`z\leftarrow z/\hat s`$。SD1.x 发布配置里的

```math
\kappa=0.18215=\frac{1}{5.49}
```

就是这个数。它是一个标量，不逐通道白化。

### 3.4 图与数字：不缩放的后果

SD1.x 的日程是 $`T=1000`$、$`\sqrt{\beta_t}`$ 从 $`\sqrt{0.00085}`$ 线性到 $`\sqrt{0.012}`$，$`\bar\alpha_T=0.00466`$。

![左：SD1.x 日程下有效 log-SNR 随离散步 t 的曲线，未缩放的潜变量整条曲线比缩放后高 3.41。右：网络输入每个坐标的标准差随 t 的变化，缩放后恒为 1，未缩放时从 5.49 下降到 1.07](../assets/book11-latent-scale.png)

用 $`s=5.49`$、$`\kappa=1`$（忘了缩放）代入：

- log-SNR 整体上移 $`2\ln5.49=3.41`$ nat。1000 步里 $`S_{\mathrm{eff}}\lt 1`$ 的步数从 646 步降到 184 步：大部分训练步落在几乎没有噪声的区间，决定全局结构的高噪声段只剩不到五分之一。
- 终端信噪比从 0.0047 升到 0.141，$`z_T`$ 的标准差是 1.07 且带着可见的信号。采样却从 $`\mathcal N(0,I)`$ 出发，训练与采样的起点不一致（[08 章 §6.2](08-parameterization-weighting.md#62-问题终端-snr-不为零) 的终端 SNR 问题，被放大了 $`5.49^2\approx30`$ 倍）。
- 网络输入的标准差在 5.49 与 1.07 之间随 $`t`$ 变化，网络要同时适应不同幅度。

反方向的错误发生在解码端：扩散模型输出的是 $`\kappa z`$，解码前要除以 $`\kappa`$。[重建实验](../vae-reconstruction-report.md)测了漏掉这一步的结果：把 $`\kappa\mu`$ 直接送进解码器，重建误差 RMS 从 0.0211 升到 0.160，画面变成低对比的灰棕色纹理。

### 3.5 代码

```python
kappa = 1.0 / z_train.std()            # 在一批 z = E(x) 上估计，SD1.x 得 0.18215
# 训练：扩散模型只见到 kappa * z
z = vae.encode(x).latent_dist.sample() * kappa
z_t = abar[t].sqrt() * z + (1 - abar[t]).sqrt() * eps
# 采样结束：先除回去再解码
x_hat = vae.decode(z_0 / kappa).sample
```

`z_train.std()` 对应 $`s`$，`kappa` 对应 $`\kappa`$，`abar` 对应 $`\bar\alpha_t`$。

### 3.6 设计取舍

- **为什么是标量而不是逐通道归一化？** 标量缩放不改变通道之间的相对尺度，解码器不用改。后来的做法更细：SDXL 重新训练了同结构的 VAE（batch size 从 9 提到 256，加 EMA；论文 §2.4 表 3），缩放因子随之变为 0.13025；SD3 与 FLUX 的 16 通道 VAE 在缩放之外先减去一个标量均值，$`z\mapsto\kappa\,(z-m)`$，官方参考实现里 SD3 是 $`m=0.0609`$、$`\kappa=1.5305`$，FLUX 是 $`m=0.1159`$、$`\kappa=0.3611`$；也有模型逐通道存均值与标准差（diffusers 配置里的 `latents_mean`、`latents_std`，如 Playground v2.5）。
- **与 EDM 的 $`\sigma_{\mathrm{data}}`$ 是同一件事。** [08 章 §5](08-parameterization-weighting.md#5-edm-预条件化让网络输入与训练目标都是单位方差) 的预条件化假设数据标准差为 $`\sigma_{\mathrm{data}}`$；潜空间里要么把 $`z`$ 缩放到 1，要么把 $`\sigma_{\mathrm{data}}`$ 设成 $`s`$。
- **尺度对了不等于日程对了。** $`\ell_{\mathrm{eff}}`$ 的平移公式说明“合适的日程”依赖潜变量的统计。潜变量分辨率越高、空间冗余越大，同一个名义 SNR 下低频信息越难被噪声盖住，日程要向噪声端平移（[08 章 §6.5](08-parameterization-weighting.md#65-延伸分辨率越高日程越要向噪声端平移)，展开在 [13 章](13-high-resolution-efficiency.md)）。LDM 附录 D.1 已经观察到尺度的影响：KL 潜空间不缩放时信噪比过高，高分辨率卷积采样的全局结构变差，按标准差缩放后恢复（论文图 15）；VQ 潜空间的方差本来就接近 1，不用缩放。

**推导起点：** $`z_t=\sqrt{\bar\alpha_t}\kappa z+\sqrt{1-\bar\alpha_t}\epsilon`$，对两项分别求方差。

## 4. VQ-VAE：离散瓶颈

### 4.1 问题

连续潜变量适合扩散。自回归模型（[02 章 §1](02-likelihood-models.md#1-自回归把联合分布拆成一串条件分布)、[19 章](19-discrete-autoregressive.md)）要的是离散符号序列，每一步输出一个类别分布。VQ-VAE 的任务：把图像变成一个 $`h\times w`$ 的整数网格，每个整数取自 $`\{1,\ldots,K\}`$，并且能从整数网格解码回图像。困难在于“取整数”这一步不可导。

### 4.2 模型

编码器对每个空间位置输出一个向量 $`z_e(x)\in\mathbb R^d`$。码本（codebook）是 $`K`$ 个可学向量 $`e_1,\ldots,e_K\in\mathbb R^d`$。量化就是找最近邻（VQ-VAE 式 1–2）：

```math
k(x)=\arg\min_j\Vert z_e(x)-e_j\Vert_2,\qquad z_q(x)=e_{k(x)} .
```

解码器只看到 $`z_q`$。索引网格 $`k`$ 就是 token，每个 token $`\log_2K`$ 比特。VQ-VAE 在 ImageNet $`128\times128`$ 上用 $`32\times32`$ 的网格和 $`K=512`$：$`128\cdot128\cdot3\cdot8`$ 比特压成 $`32\cdot32\cdot9`$ 比特，压缩 42.6 倍。

**放回 ELBO。** 后验 $`q(k\mid x)`$ 是 one-hot，先验取均匀分布 $`p(k)=1/K`$，KL 项为

```math
D_{\mathrm{KL}}\big(q(k\mid x)\Vert p(k)\big)=\sum_jq(j\mid x)\log\frac{q(j\mid x)}{1/K}=1\cdot\log\frac{1}{1/K}=\log K ,
```

是常数，训练时可以丢掉。码率被码本大小和网格大小硬性限定，不需要 KL 权重来调。训练完之后再在 token 上拟合一个自回归先验，对应 §2.1 的第二阶段。

### 4.3 直通估计

$`\arg\min`$ 的输出对 $`z_e`$ 的导数几乎处处为零。直通估计（straight-through estimator, STE；Bengio et al. 2013）规定：前向用 $`z_q`$，反向把 $`\partial z_q/\partial z_e`$ 当成单位矩阵。实现是一行：

```math
z_q=z_e+\mathrm{sg}[e_k-z_e] .
```

$`\mathrm{sg}`$ 内部在前向时正常取值，所以数值上 $`z_q=e_k`$；反向时 $`\mathrm{sg}`$ 的梯度为零，只剩第一项，$`\partial z_q/\partial z_e=I`$。

**这个近似差多少。** 编码器实际收到的是 $`g_q=\nabla_{z_q}L_{\mathrm{rec}}`$ 在 $`z_q=e_k`$ 处的值。假如没有量化、解码器直接吃 $`z_e`$，梯度应在 $`z_e`$ 处取值。对梯度做一阶泰勒展开（$`H`$ 是 $`L_{\mathrm{rec}}`$ 对解码器输入的 Hessian）：

```math
\nabla L_{\mathrm{rec}}(e_k)=\nabla L_{\mathrm{rec}}(z_e)+H\,(e_k-z_e)+O\big(\Vert e_k-z_e\Vert^2\big).
```

误差正比于量化间隙 $`\Vert z_e-e_k\Vert`$。STE 可用的前提是编码器输出贴近它被分到的码，这是下面两项辅助损失存在的理由。

### 4.4 推导：三项损失，梯度各去哪里

VQ-VAE 式 3（单个位置；重建项以平方误差为例）：

```math
L=\underbrace{\big\Vert x-\mathcal D(z_q)\big\Vert^2}_{L_{\mathrm{rec}}}+\underbrace{\big\Vert\mathrm{sg}[z_e]-e_k\big\Vert^2}_{\text{码本损失}}+\beta\underbrace{\big\Vert z_e-\mathrm{sg}[e_k]\big\Vert^2}_{\text{承诺损失}} .
```

逐项看谁收到梯度。

**解码器：** 只有 $`L_{\mathrm{rec}}`$ 含解码器参数，正常反传。

**编码器（通过 $`z_e`$）：** $`L_{\mathrm{rec}}`$ 经 STE 给出 $`g_q`$；码本损失里 $`z_e`$ 在 $`\mathrm{sg}`$ 内，贡献为零；承诺损失对 $`z_e`$ 求导得 $`2\beta(z_e-e_k)`$。

```math
\boxed{\ \frac{\partial L}{\partial z_e}=g_q+2\beta\,(z_e-e_k)\ }
```

**码本（$`e_j`$）：** $`L_{\mathrm{rec}}`$ 里 $`e_k`$ 只出现在 $`\mathrm{sg}`$ 内，贡献为零，重建误差的梯度**不到达码本**；承诺损失里 $`e_k`$ 也在 $`\mathrm{sg}`$ 内。只剩码本损失，对一个 batch 里所有分到 $`j`$ 的位置求和：

```math
\boxed{\ \frac{\partial L}{\partial e_j}=2\sum_{i:\,k_i=j}\big(e_j-z_e^{(i)}\big)\ },\qquad\text{没有任何位置选中 }j\text{ 时梯度为 }0 .
```

令它为零得 $`e_j=\frac{1}{n_j}\sum_{i:k_i=j}z_e^{(i)}`$：每个码是分到它的编码器输出的均值。这正是 k-means 的更新步，码本损失就是 k-means 目标的梯度下降版本。VQ-VAE 附录 A.1（式 6–8）给了它的滑动平均版本，用 EMA 累计计数 $`N_j`$ 和求和 $`m_j`$，令 $`e_j=m_j/N_j`$，不再需要码本损失项；后来的实现多用这个版本。

**一句话直觉：** 码本追着编码器跑（k-means），编码器被拴在码本旁边（承诺），重建梯度跳过量化直接推编码器（STE）。

### 4.5 代码：核对两个梯度

```python
import torch
torch.manual_seed(0)
z_e = torch.randn(5, 2, requires_grad=True)            # 编码器输出 z_e
code = torch.randn(4, 2, requires_grad=True)           # 码本 e_1..e_K
W, x, beta = torch.randn(2, 2), torch.randn(5, 2), 0.25   # 线性解码器，便于核对

k = torch.cdist(z_e, code).argmin(1)                   # 最近邻索引 k
e = code[k]
z_q = z_e + (e - z_e).detach()                         # 直通：前向 = e，反向 ∂z_q/∂z_e = I
rec = ((z_q @ W - x) ** 2).sum()                       # L_rec
loss = rec + ((e - z_e.detach()) ** 2).sum() + beta * ((z_e - e.detach()) ** 2).sum()
loss.backward()

g_q = 2 * (e @ W - x) @ W.T                            # ∇_{z_q} L_rec，在 z_q = e 处
print(torch.allclose(z_e.grad, g_q + 2 * beta * (z_e - e)))            # True
manual = torch.zeros(4, 2).index_add_(0, k, 2 * (e - z_e)).detach()
print(torch.allclose(code.grad, manual), k.tolist(), code.grad[1])     # True [0, 2, 2, 3, 0] tensor([0., 0.])
```

第 1 号码没有被任何样本选中，梯度是零向量。

### 4.6 码本坍缩

“没被选中的码梯度为零”有一个直接后果：一个码一旦离所有编码器输出都比别的码远，它永远收不到更新，永远不会被选中。这叫死码；大部分码死掉、只有少数在用，叫码本坍缩（codebook collapse）。衡量指标是码本困惑度（perplexity）$`\exp\big(-\sum_jp_j\log p_j\big)`$，$`p_j`$ 是第 $`j`$ 个码的使用频率；全部均匀使用时等于 $`K`$。

最简单的演示：去掉编码器（$`z_e=x`$），数据是二维的八个高斯团，$`K=16`$，只做码本更新。

![四幅图。第一幅：码本初始化在远离数据的右上角，训练后只有 3 个码移到数据附近，其余 13 个留在原地成为死码，困惑度 2.9。第二幅：用数据点初始化，16 个码全部在用，困惑度 14.2。第三幅：远处初始化但每 20 步把死码重置到数据点上，16 个码全部在用，困惑度 11.4。第四幅：三种设置的困惑度随训练步的曲线，远处初始化始终停在 3 左右](../assets/book11-vq-collapse.png)

码本初始化在远处时，离数据最近的三个码赢得所有样本并被拉向数据，它们越靠近，其余 13 个越没有机会，困惑度停在 2.9。两个常用修复都很直接：用编码器输出（这里是数据点）初始化码本，困惑度 14.2；或者定期把死码重置到当前的编码器输出上，困惑度 11.4。

**其他修复及其逻辑。** EMA 更新不改变死码问题，但去掉了码本学习率这个超参数。降低码向量维数并做 L2 归一化（ViT-VQGAN §3.2）让最近邻搜索在低维球面上进行：论文表 4 里查表维数从 256 降到 16，码本使用率从 4% 升到约 95%；去掉 L2 归一化，使用率从 96% 掉到 2%。更彻底的做法是去掉可学码本：FSQ 把每一维独立舍入到几个固定档位，LFQ（MAGVIT-v2 §3.1）每维只取 $`\pm1`$，隐式码本是各维取值的笛卡尔积，没有可学的码向量，也就没有“收不到梯度的码”，论文的码本大小取到 $`2^{18}`$。这些在 [19 章](19-discrete-autoregressive.md)展开。

### 4.7 承诺权重 $`\beta`$ 的作用

加回编码器：二维数据经 MLP 编码到二维潜空间，$`K=16`$，MLP 解码，三项损失用同一个 Adam 优化器、3000 步，扫 $`\beta`$（每个取 3 个种子的中位数）：

![四幅图。第一幅：β=0 时编码器输出散布在正负三四千的范围，全部码挤在原点附近。第二幅：β=4 时编码器输出在正负 1 的范围内成八团，码落在各团内部。第三幅：相对量化间隙与重建误差随 β 增大而下降。第四幅：码本困惑度随 β 从 4 升到 12](../assets/book11-vq-commitment.png)

| $`\beta`$ | 编码器输出标准差 | 量化间隙 $`\mathbb E\Vert z_e-e_k\Vert^2`$ | 重建 MSE | 困惑度（共 16） |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2145 | $`9.2\times10^6`$ | 0.347 | 4.0 |
| 0.05 | 5.04 | 10.9 | 0.324 | 4.0 |
| 0.25 | 2.61 | 2.60 | 0.264 | 4.8 |
| 1 | 1.20 | 0.203 | 0.101 | 7.3 |
| 4 | 0.64 | 0.0098 | 0.021 | 10.3 |
| 16 | 0.36 | 0.0023 | 0.018 | 12.2 |

$`\beta=0`$ 时没有任何一项把编码器拉向码本。重建梯度经 STE 推着 $`z_e`$ 往外走，码本追不上，$`z_e`$ 的幅度涨到几千，量化间隙巨大，STE 的梯度（§4.3）不再有意义，16 个码只用了 4 个。$`\beta`$ 增大，间隙收窄，更多的码被用上，重建变好。VQ-VAE 论文用 $`\beta=0.25`$，并报告 0.1 到 2.0 之间结果差别不大；这个 toy 需要更大的 $`\beta`$，因为合适的值取决于重建损失的尺度（论文也指出这一点），这里的重建损失比图像上小得多。

**反事实：$`\beta`$ 太大会怎样。** 承诺项压过重建项，编码器输出被钉在当前的码上，重建梯度推不动它，编码器学不到新的区分。这个 toy 里数据只有八个团，没有触到这个上限。图像上的两个参考值：VQ-VAE 用 0.25；VQGAN 公开的模型实际以 $`\beta=1`$ 训练（论文附录 A 的更正说明）。

**推导起点：** 写出 $`z_q=z_e+\mathrm{sg}[e_k-z_e]`$ 与三项损失，对 $`z_e`$ 和 $`e_j`$ 分别求导，$`\mathrm{sg}`$ 内的量当常数。

## 5. 为什么 L2 重建是模糊的：VQGAN 的两项损失

### 5.1 问题

VQ-VAE 用平方误差训练，在 4–8 倍下采样时重建尚可，压缩率再高就明显模糊。VQGAN 的目标是 16 倍下采样（$`256\times256\to16\times16`$ 个 token，自回归 Transformer 才吃得消这个长度），还要重建清晰。它把 $`L_{\mathrm{rec}}`$ 从 L2 换成感知损失，再加对抗损失。先说清 L2 为什么不行。

### 5.2 推导：L2 最优解码器是后验均值

固定编码器。解码器对每个 $`z`$ 输出一个 $`\hat x=\mathcal D(z)`$，最小化 $`\mathbb E\Vert x-\mathcal D(z)\Vert^2`$。对固定的 $`z`$，记 $`m(z)=\mathbb E[x\mid z]`$，在平方里加减 $`m`$：

```math
\mathbb E\big[\Vert x-\hat x\Vert^2\mid z\big]=\mathbb E\big[\Vert x-m\Vert^2\mid z\big]+\Vert m-\hat x\Vert^2+2\,\big\langle\underbrace{\mathbb E[x-m\mid z]}_{=0},\,m-\hat x\big\rangle .
```

交叉项为零（$`m`$ 是条件均值），第一项与 $`\hat x`$ 无关，所以

```math
\boxed{\ \mathcal D^*(z)=\mathbb E[x\mid z],\qquad \min\ \mathbb E\Vert x-\mathcal D(z)\Vert^2=\mathbb E\,\mathrm{tr}\,\mathop{\mathrm{Cov}}\nolimits(x\mid z)\ }
```

这与 [04 章 §3.3](04-score-langevin.md#33-tweedie-公式最优去噪器是后验均值) 是同一个事实：平方误差回归的最优解是条件均值。那里的条件是带噪图像 $`x_u`$，结论是最优去噪器 $`\mathbb E[x_0\mid x_u]`$（Tweedie 公式）；这里的条件是压缩后的 $`z`$。两处的后果也相同：**条件没有确定的东西被平均掉**。$`z`$ 压缩得越狠，与同一个 $`z`$ 相容的图像越多（它们在纹理的具体位置、相位上各不相同），均值就越平滑。由全方差公式，后验均值的能量比真实图像少：

```math
\mathop{\mathrm{Var}}\nolimits\big(\mathbb E[x\mid z]\big)=\mathop{\mathrm{Var}}\nolimits(x)-\mathbb E\,\mathop{\mathrm{Var}}\nolimits(x\mid z),
```

少掉的恰好是 $`z`$ 没记下的那部分，按 §1 就是高频。模糊不是网络能力不足，是 L2 目标的正确解。

### 5.3 推导：从后验采样，MSE 恰好翻倍

反过来问：如果解码器输出一张“看起来真实”的图，即从 $`p(x\mid z)`$ 里采一个样本 $`x'`$（与 $`x`$ 在给定 $`z`$ 时独立），MSE 是多少？同样加减 $`m`$：

```math
\mathbb E\big[\Vert x-x'\Vert^2\mid z\big]=\mathbb E\Vert x-m\Vert^2+\mathbb E\Vert x'-m\Vert^2-2\,\big\langle\mathbb E[x-m\mid z],\,\mathbb E[x'-m\mid z]\big\rangle=2\,\mathrm{tr}\,\mathop{\mathrm{Cov}}\nolimits(x\mid z).
```

第三项用了条件独立把期望拆成乘积，两个因子都是零；前两项相等，因为 $`x`$ 与 $`x'`$ 同分布。所以

```math
\boxed{\ \mathrm{MSE}(\text{后验样本})=2\times\mathrm{MSE}(\text{后验均值})\ }
```

后验样本的分布与真实图像完全一致（感知质量完美），代价是 MSE 翻倍。这是感知—失真权衡（perception–distortion tradeoff，Blau & Michaeli 2018）的一个端点：失真最小的重建不真实，真实的重建失真不是最小，而完美真实最多只需付出两倍的 MSE。PSNR 高与看起来清晰是两个目标。[03 章 §9.2](03-gans.md#92-用途一tokenizer-的解码器) 在二维圆环上演示了同一件事：加上对抗项后重建落回数据上，MSE 从 1.99 升到 3.92。

```python
z = torch.randn(200_000)                       # 潜变量记下的部分
x = z + 0.7 * torch.randn(200_000)             # 数据 = z + 没被记下的细节，Var(x|z) = 0.49
mmse, sample = z, z + 0.7 * torch.randn(200_000)   # E[x|z]；从 p(x|z) 独立再采一次
print(((x - mmse) ** 2).mean(), ((x - sample) ** 2).mean())   # 0.491, 0.983：两倍
print(x.var(), mmse.var(), sample.var())                      # 1.48, 1.00, 1.49：均值的方差少了 0.49
```

### 5.4 图：一个能算到底的例子

取随机相位纹理：$`96\times96`$ 的图像，傅里叶幅度固定为 $`a_f\propto\lvert f\rvert^{-1.3}`$，相位独立均匀。潜变量 $`z`$ 记下 $`\lvert f\rvert\le6`$ 的低频系数。给定 $`z`$ 时高频相位仍然均匀，所以后验均值的高频为零，就是一张低通滤波后的图。

![五幅图。原图是有丰富细节的云状纹理。L2 最优的后验均值是同一构图的模糊版本，MSE 0.215。L2 加特征损失的最优输出有细节但对比度比原图弱，MSE 0.264。后验样本与原图同样清晰但细节位置不同，MSE 0.427。最右是径向功率谱：后验均值在截止频率 6 之后骤降，L2 加特征损失的结果保留四分之一的高频功率，后验样本与原图重合](../assets/book11-posterior-mean-blur.png)

- 后验均值的 MSE 是 0.215，等于高频段的方差 0.2145。
- 图中那一个后验样本的 MSE 是 0.427，32 个样本平均 0.429，是前者的两倍；功率谱与原图重合。
- 中间那张用的损失是 L2 加一项**特征损失**，特征取幅度谱 $`\varphi(x)=\lvert\mathcal F x\rvert`$，它对相位不敏感。

第三张图可以解析算出。在某个高频上，解码器输出复系数 $`c`$，真实系数是 $`a\,e^{i\vartheta}`$，相位 $`\vartheta`$ 均匀。L2 项的期望是 $`\lvert c\rvert^2+a^2`$（交叉项对 $`\vartheta`$ 平均为零），特征项是 $`w(\lvert c\rvert-a)^2`$。对 $`\lvert c\rvert`$ 求导并令其为零：

```math
2\lvert c\rvert+2w(\lvert c\rvert-a)=0\quad\Longrightarrow\quad\lvert c\rvert=\frac{w}{1+w}\,a,\qquad\frac{\mathrm{MSE}}{\mathrm{MSE}_{\min}}=1+\Big(\frac{w}{1+w}\Big)^2 .
```

$`w=0`$ 是后验均值（幅度 0，MSE 比 1）；$`w\to\infty`$ 幅度恢复到 $`a`$，MSE 比趋于 2，与后验样本相同。图中 $`w=1`$：幅度一半、功率四分之一、MSE 比 1.25，实测 $`0.264/0.215=1.23`$。**特征损失的权重就是在感知—失真曲线上选点。**

### 5.5 感知损失与对抗损失各做什么

**感知损失（LPIPS）。** 把 $`x`$ 与 $`\hat x`$ 都送进一个预训练分类网络（VGG），比较各层特征：$`L_{\mathrm{perc}}=\sum_l\Vert w_l\odot(\varphi_l(x)-\varphi_l(\hat x))\Vert^2`$。深层特征对纹理的精确位置不敏感、对“有没有这种纹理”敏感，起的作用与上面的幅度谱相同：有细节的输出比抹平的输出损失更低。特征空间里的最优解仍是一个条件均值，$`\mathbb E[\varphi(x)\mid z]`$，但特征把相位之类的无关变量先丢掉了，对它取均值不再抹掉纹理。

**对抗损失。** 判别器 $`D_\psi`$ 分辨真实图像与重建（VQGAN 式 5）：

```math
L_{\mathrm{GAN}}=\log D_\psi(x)+\log\big(1-D_\psi(\hat x)\big).
```

[03 章 §3.2](03-gans.md#32-推导代回得到-js-散度) 的结论：判别器最优时，生成一侧最小化的是 $`\hat x`$ 的分布与真实图像分布之间的 JS 散度（公开实现把这个对数形式换成 hinge 形式，见 [03 章 §6.4](03-gans.md#64-怎样实现-lipschitz-约束)，分工不变）。它不关心 $`\hat x`$ 与这张 $`x`$ 逐像素差多少，只要求重建的**分布**像真的，于是模糊的输出（分布明显不同）被惩罚，任何一个合理的细节实现都被接受。这就是把解码器从后验均值推向后验样本的那个力。VQGAN 用 patch 判别器（PatchGAN）：输出一张真假图，每个位置只看一个局部感受野，只管局部纹理是否真实，全局内容由重建项负责。

两者分工：感知损失给出稳定的、逐样本的训练信号；对抗损失补上感知损失管不到的高频真实感，但训练不稳定。因此实践中先只用重建项训练，再打开对抗项（VQGAN 附录 B：对抗权重在预热阶段置零，建议至少一个 epoch）。

### 5.6 自适应权重

对抗项与重建项的梯度尺度可以差几个数量级，而且随训练变化。VQGAN 的总目标（式 6）是 $`L_{\mathrm{VQ}}+\lambda L_{\mathrm{GAN}}`$，权重按式 7 自适应：

```math
\lambda=\frac{\big\Vert\nabla_{G_L}L_{\mathrm{rec}}\big\Vert}{\big\Vert\nabla_{G_L}L_{\mathrm{GAN}}\big\Vert+\delta},\qquad\delta=10^{-6},
```

$`\nabla_{G_L}`$ 是对解码器最后一层权重的梯度。乘上 $`\lambda`$ 之后，对抗项在最后一层产生的梯度范数与重建项相等：$`\Vert\lambda\nabla_{G_L}L_{\mathrm{GAN}}\Vert\approx\Vert\nabla_{G_L}L_{\mathrm{rec}}\Vert`$。两个力始终同量级，谁也不会压倒谁。

```python
def adaptive_weight(l_rec, l_gan, last_layer, delta=1e-6):
    g_rec = torch.autograd.grad(l_rec, last_layer, retain_graph=True)[0]   # ∇_{G_L} L_rec
    g_gan = torch.autograd.grad(l_gan, last_layer, retain_graph=True)[0]   # ∇_{G_L} L_GAN
    return (g_rec.norm() / (g_gan.norm() + delta)).detach()                # λ，不反传

loss_ae = l_rec + l_vq + adaptive_weight(l_rec, l_gan, decoder.conv_out.weight) * l_gan
```

`l_rec` 是像素误差加感知损失，`l_vq` 是 §4.4 的码本与承诺项，`l_gan` 是生成一侧的对抗损失。

### 5.7 设计取舍

- **去掉对抗损失：** 解码器退向后验均值一侧，重建偏软，按 §5.3 应当是 PSNR 升高而 rFID 变差（练习 5）。
- **只用对抗损失：** 内容不受约束，重建与输入对不上。
- **解码器在“生成”细节。** 高压缩率下，解码器输出的高频不是从 $`z`$ 里读出来的，是按 $`z`$ 的内容补出来的，与原图只在分布上一致。小字、人脸、规则纹理是这类自编码器最常出错的地方；提高通道数（§6）是直接的补救。
- **同一个论证在后面反复出现：** 一步生成器用回归损失训练会得到条件均值，样本模糊，所以蒸馏方法要加对抗项或分布匹配项（[15 章](15-trajectory-distillation.md)、[16 章](16-distribution-matching.md)）。

**推导起点：** 在 $`\mathbb E[\Vert x-\hat x\Vert^2\mid z]`$ 里加减 $`\mathbb E[x\mid z]`$；对后验样本 $`x'`$ 做同样的展开并用条件独立。

## 6. 压缩率、通道数与可生成性

### 6.1 记账：三个数

一个网格自编码器由下采样倍数 $`r`$ 和通道数 $`C`$ 描述。三个量要分开算：

```math
\text{潜变量标量数}=C\cdot\frac{HW}{r^2},\qquad\text{标量压缩比}=\frac{3r^2}{C},\qquad\text{token 数}=\frac{HW}{(r\,p)^2}\ \ (p:\ \text{patch 边长}).
```

- **标量数**决定瓶颈能装多少信息，主导重建质量。
- **token 数**决定生成网络的计算量（注意力按 token 数平方增长），由 $`r`$ 和 [12 章](12-architectures.md)的 patchify 边长 $`p`$ 共同决定：DiT 在 f8 潜变量上取 $`p=2`$，每边合计压缩 16 倍。
- $`r`$ 与 $`p`$ 的区别：$`r`$ 是自编码器学出来的非线性压缩，$`p`$ 是生成网络入口的一层线性映射。

| 自编码器 | $`r`$ | $`C`$ | 标量压缩比 $`3r^2/C`$ | 重建指标（出处） |
| --- | ---: | ---: | ---: | --- |
| LDM KL-f4 | 4 | 3 | 16 | rFID 0.27，PSNR 27.53（LDM 表 8，ImageNet-val） |
| LDM KL-f8（SD1.x 同构） | 8 | 4 | 48 | rFID 0.90，PSNR 24.19（同表） |
| LDM KL-f16 | 16 | 16 | 48 | rFID 0.87，PSNR 24.08（同表） |
| LDM KL-f32 | 32 | 64 | 48 | rFID 2.04，PSNR 22.27（同表） |
| LDM KL-f16 | 16 | 8 | 96 | rFID 2.63，PSNR 21.94（同表） |
| LDM KL-f32 | 32 | 16 | 192 | rFID 7.3，PSNR 20.38（同表） |
| SD3 VAE（2024） | 8 | 16 | 12 | PSNR 28.62；同设置下 4 通道 25.12、8 通道 26.40（SD3 表 3） |
| DC-AE f64c128（2024） | 64 | 128 | 96 | rFID 0.22（ImageNet 512，DC-AE 表 2） |

按标量压缩比读这张表（下面是本章对这些公开数字的归纳）。LDM 的 KL 自编码器里，压缩比从 16 到 48、96、192，PSNR 依次是 27.5、24.2、21.9、20.4，rFID 依次是 0.27、0.90、2.63、7.3：标量数每减半，PSNR 掉 2 dB 左右。SD3 在 $`r=8`$ 下把通道数从 4 提到 16，PSNR 提高 3.5 dB。重建质量主要跟着标量数走，单调变好，方向与 §1 的率失真曲线一致。

标量数相同的三个模型（压缩比都是 48）给出第二条信息：f8c4 与 f16c16 几乎相同，f32c64 明显变差（rFID 2.04，PSNR 低 2 dB）。瓶颈容量相同，$`r`$ 越大自编码器越难训好。DC-AE 把同样的结构推到 f64 时 rFID 到 28.3，并指出原因在优化而不在容量（§6.5）。VQ 模型不能按标量数记账，它的容量是每个 token $`\log_2K`$ 比特（§4.2）。

### 6.2 问题：通道越多越好吗

如果只看重建，应该把 $`C`$ 一直加大。但第二阶段要学的是 $`q(z)`$，$`z`$ 维数越高，分布越难学。LDM §4.1 的实验是这个权衡的第一份证据：在 ImageNet 上比较 $`r\in\{1,2,4,8,16,32\}`$，$`r`$ 小（LDM-1、LDM-2）训练进展慢，$`r=32`$ 很快停滞（重建已经丢了太多），LDM-4 与 LDM-8 最好（论文图 6、图 7）。固定 $`r`$、改变 $`C`$ 时出现同样的现象：

![三幅图。左：toy 实验中重建误差随潜变量通道数单调下降，而生成误差在三种网络宽度下都先降后升，宽度 32 的最优点在 8 到 16 通道，宽度 64 和 128 的最优点在 32 通道。中：同一 toy 中前四个主成分上的生成误差随通道数上升，网络越窄上升越快。右：VA-VAE 论文表 2 的数据，f16 的 tokenizer 通道数从 16 增到 64，rFID 从 0.49 降到 0.17，三种大小的 LightningDiT 的 gFID 都上升，B 模型从 16.2 升到 36.8](../assets/book11-channels-tradeoff.png)

右图是 ImageNet 256 上的公开数字（VA-VAE 表 2，2025）：f16 的自编码器，通道数 16、32、64，rFID 从 0.49 降到 0.26、0.17；每个模型大小固定训练轮数（B 为 160 epoch，L 与 XL 为 80 epoch），LightningDiT-B 的 gFID（FID-10K）从 16.24 升到 22.62、36.83，XL 从 8.28 升到 10.92、17.24。模型越大，恶化越慢。SD3（2024，§5.2.1 与附录 B.2 图 10）报告了同一方向：通道数越高的潜变量越难预测，而 16 通道的自编码器随模型加大，样本 FID 改善得更多。

### 6.3 推导：生成损失按通道均摊，像素误差不是

用一个线性模型把机制写清楚。设数据在主成分基下第 $`i`$ 个系数 $`c_i`$ 的标准差是 $`\nu_i`$，从大到小排列。“自编码器”保留前 $`d`$ 个系数，并把每个通道缩放到单位方差（§3 的缩放的逐通道版本）：$`z_i=c_i/\nu_i`$。解码把 $`z_i`$ 乘回 $`\nu_i`$，其余系数补零。

设生成模型在第 $`i`$ 个潜通道上的均方根误差是 $`\Delta_i`$（归一化坐标下）。解码把它乘回 $`\nu_i`$，数据空间里这一维的平方误差是 $`\nu_i^2\Delta_i^2`$；被丢掉的第 $`i\gt d`$ 个系数整个成为误差，贡献它的方差 $`\nu_i^2`$。各维相加：

```math
\text{数据空间的生成误差}\ \approx\ \underbrace{\sum_{i\gt d}\nu_i^2}_{\text{截断，随 }d\text{ 下降}}+\underbrace{\sum_{i\le d}\nu_i^2\,\Delta_i^2(d)}_{\text{建模，随 }d\text{ 上升}} .
```

生成模型的训练损失却是归一化坐标下的 $`\frac1d\sum_{i\le d}\mathbb E(v_i-\hat v_i)^2`$，每个通道权重相同。于是：

- 新增的通道（小 $`\nu_i`$）在损失里与主成分等权，在像素里几乎不计。模型的容量被平均分给 $`d`$ 个通道，而它们对图像的贡献按 $`\nu_i^2`$ 悬殊。
- 容量固定时，每个通道的误差 $`\Delta_i(d)`$ 随 $`d`$ 增大，其中主成分上的 $`\Delta_i`$ 被 $`\nu_i^2`$ 放大得最多。
- 两项相加是 U 形，最优的 $`d`$ 随模型容量增大而右移。

### 6.4 代码与 toy 结果

toy 完全按上面的设定：64 维数据，$`\nu_i=1/i`$（代码里的 `nu`），每个主成分上是由 8 个类别决定符号的双峰分布；潜变量是前 $`d`$ 个归一化系数；生成模型是两层隐层的 MLP，flow matching 训练 2000 步，Euler 100 步采样；误差用数据空间的切片 Wasserstein 距离（sliced $`W_2^2`$）度量。

```python
z = pc_data(256)[:, :d] / nu[:d]                 # 编码：取前 d 个主成分，除以 ν_i
t, eps = torch.rand(256, 1), torch.randn(256, d)
loss = (net(torch.cat([t * z + (1 - t) * eps, t], 1)) - (z - eps)).square().mean()   # 各通道等权
# ... 训练、采样得到 z_gen ...
x_gen = torch.zeros(n, 64); x_gen[:, :d] = z_gen * nu[:d]    # 解码：乘回 ν_i，其余补零
```

| 通道数 $`d`$ | 重建（无生成器） | 生成，宽 32 | 生成，宽 64 | 生成，宽 128 | 前 4 个主成分误差，宽 32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.059 | 0.066 | 0.066 | 0.063 | 0.023 |
| 8 | 0.028 | **0.049** | 0.044 | 0.042 | 0.042 |
| 16 | 0.013 | 0.050 | 0.030 | 0.020 | 0.074 |
| 32 | 0.006 | 0.062 | **0.022** | **0.015** | 0.133 |
| 64 | 0.002 | 0.108 | 0.031 | 0.020 | 0.312 |

重建一列单调下降。生成各列先降后升，宽 32 的最优点在 $`d=8`$，宽 64 与 128 在 $`d=32`$。最后一列是机制本身：通道从 4 加到 64，窄网络在前 4 个主成分（“语义”）上的误差涨了 14 倍。（数字为 3 个种子平均，由 `scripts/figures/book11_figures.py` 输出。）

### 6.5 设计取舍与当前的三条路（2024–2025）

矛盾是“重建要更多维数，生成要更少、更有结构的维数”。三类做法：

- **加大生成模型，接受更高的通道数。** SD3 与 FLUX 用 16 通道 f8，配数十亿参数的 Transformer。
- **把压缩从 patchify 挪进自编码器。** DC-AE（2024）指出 SD-VAE 结构直接推到 f64 时 rFID 从 0.90 恶化到 28.3（ImageNet 256，论文引言与图 2a），并用 §3.1 的对照实验说明问题出在高压缩自编码器难优化；它用空间到通道的残差捷径（residual autoencoding）解决，得到 f32c32、f64c128、f128c512，token 数大幅减少：ImageNet 512 上 UViT-H 从 SD-VAE-f8（$`p=2`$）换到 DC-AE-f64（$`p=1`$），推理吞吐提高 19.1 倍，带引导的 FID 从 3.55 到 3.01（DC-AE 表 3）。展开见 [13 章](13-high-resolution-efficiency.md)。
- **给潜空间加结构，让高维也好学。** 让 $`z`$ 与预训练视觉表示对齐（VA-VAE，2025：上图同一张表里，加了 DINOv2 对齐损失的 f16d32 把 LightningDiT-B 的 gFID 从 22.62 拉回 15.82，rFID 从 0.26 到 0.28），或要求 $`z`$ 对缩放、旋转等变（EQ-VAE，2025），或直接用冻结的表示编码器当潜空间（RAE，2025）。它们与 §7 是同一个想法的两端：一个把语义结构放进潜空间，一个放进生成网络。

**推导起点：** 潜通道归一化 $`z_i=c_i/\nu_i`$；解码误差 $`\nu_i\Delta_i`$；损失对通道等权。

## 7. 表示对齐（REPA）

### 7.1 问题

扩散 Transformer 训练很慢：SiT-XL/2 在 ImageNet 256 上训练 700 万步，不加引导的 FID 才到 8.3。REPA 论文（2024）§3.2 的观察：把训练好的 SiT 各层特征拿去做线性探针，语义质量远低于 DINOv2 这类自监督编码器；它与 DINOv2 特征的对齐度随训练缓慢上升，700 万步之后仍然很低（论文图 2）。扩散模型在学去噪的同时，要从头学出一个语义表示，这一步是瓶颈。

### 7.2 做法

取一个冻结的预训练编码器 $`\phi`$（DINOv2），对**干净**图像算 patch 特征 $`y^*=\phi(x)\in\mathbb R^{N\times d_\phi}`$。扩散 Transformer 输入带噪潜变量 $`z_t`$，取第 $`l`$ 层的 patch 特征 $`h_t`$，经一个可训练的小 MLP $`h_\varphi`$ 投影后与 $`y^*`$ 逐 patch 算余弦相似度（REPA 式 8、9）：

```math
L_{\mathrm{REPA}}=-\mathbb E_{x,\epsilon,t}\Big[\frac1N\sum_{n=1}^N\mathrm{sim}\big(y^*_{[n]},\,h_\varphi(h_{t,[n]})\big)\Big],\qquad L=L_{\mathrm{velocity}}+\lambda\,L_{\mathrm{REPA}} .
```

论文的主设置：SiT-XL/2 对齐第 8 层，$`\lambda=0.5`$，编码器 DINOv2-B。只在训练时使用，采样时没有任何额外开销。

### 7.3 推导：对齐目标是特征空间里的去噪

对单个 patch，记 $`\bar y=y^*/\Vert y^*\Vert`$，投影输出的方向 $`\omega(z_t)`$ 是单位向量。最大化 $`\mathbb E\langle\bar y,\omega(z_t)\rangle`$。$`\omega`$ 只依赖 $`z_t`$，用全期望公式把 $`\bar y`$ 换成条件均值，再对每个 $`z_t`$ 用 Cauchy–Schwarz（$`\langle a,\omega\rangle\le\Vert a\Vert\,\Vert\omega\Vert=\Vert a\Vert`$，等号当 $`\omega`$ 与 $`a`$ 同向）：

```math
\mathbb E\langle\bar y,\omega(z_t)\rangle=\mathbb E\big\langle\mathbb E[\bar y\mid z_t],\,\omega(z_t)\big\rangle\le\mathbb E\big\Vert\mathbb E[\bar y\mid z_t]\big\Vert,\qquad\text{等号当 }\omega^*(z_t)=\frac{\mathbb E[\bar y\mid z_t]}{\Vert\mathbb E[\bar y\mid z_t]\Vert}.
```

最优的投影输出指向 $`\mathbb E[\phi(x)\mid z_t]`$（归一化后）：**从带噪输入预测干净图像的语义特征的后验均值**。这与 $`x`$ 预测是同一种回归，只是目标从像素（潜变量）换成了表示。

再看去噪器本身。设数据由若干语义模式组成，第 $`k`$ 个模式的后验权重是 $`w_k(z_t)=p(k\mid z_t)`$。[07 章 §3.4](07-flow-matching.md#34-直觉后验平均) 的后验平均（把对数据的积分按模式分组）给出

```math
\mathbb E[z\mid z_t]=\sum_kw_k(z_t)\,m_k(z_t),\qquad\mathbb E[\phi(x)\mid z_t]\approx\sum_kw_k(z_t)\,\phi_k ,
```

$`m_k`$ 是模式内的去噪均值，$`\phi_k`$ 是模式 $`k`$ 的特征。两个目标共用同一组后验权重 $`w_k(z_t)`$，“这张带噪图是什么”。去噪损失只通过潜变量空间的回归误差间接监督 $`w`$；REPA 在中间层直接监督它，而且监督信号来自一个已经把语义组织好的空间。网络前几层的任务于是被明确规定为“推断语义”，后面的层负责把它变回细节。这解释了论文表 2 的两个消融：对齐前面的层（第 6–8 层）最好，对齐到第 16 层时线性探针精度更高而 FID 变差，因为后面的层要留给高频细节；目标编码器越强，生成越好。

### 7.4 图：后验在哪些噪声水平上是确定的

二维八高斯团、直线路径 $`x_t=tx+(1-t)\epsilon`$，取 $`\phi`$ 为“模式的 one-hot”，则 $`\mathbb E[\phi(x)\mid x_t]`$ 就是后验权重向量 $`w(x_t)`$，上面的上界 $`\mathbb E\Vert\mathbb E[\bar y\mid x_t]\Vert`$ 可以直接算：

![三幅图。左：流时间 0.3 时后验熵在整个平面上都接近最大值，模式无法分辨。中：流时间 0.6 时平面被分成八个低熵扇区，扇区边界和中心是高熵区。右：平均后验熵随流时间从 1 降到 0，可达到的最佳余弦对齐从 0.35 升到 1，两条曲线在 0.45 附近交叉](../assets/book11-repa-posterior.png)

| 流时间 $`t`$ | 后验熵 / $`\log8`$ | 可达到的最大余弦对齐 |
| ---: | ---: | ---: |
| 0.3 | 0.85 | 0.45 |
| 0.6 | 0.30 | 0.79 |
| 0.8 | 0.01 | 0.99 |

噪声大时后验分散，最优对齐也只有 0.45：对齐损失在这一段要求的是“给出语义的后验分布”，不是“认出这张图”。噪声小时后验集中，对齐接近 1。对齐损失降不到 $`-1`$ 的原因与 flow matching 损失降不到 0 的原因相同（[07 章 §4.3](07-flow-matching.md#43-损失降不到零)）：条件均值不等于样本。

### 7.5 代码

```python
v_pred, h = model(z_t, t, y, return_layer=8)       # h: 第 8 层 patch 特征 h_t，形状 (B, N, width)
with torch.no_grad():
    y_star = dinov2(x_clean)                       # y* = φ(x)，干净图像，(B, N, d_φ)
l_repa = -F.cosine_similarity(proj(h), y_star, dim=-1).mean()   # 式 8，proj = h_φ（MLP）
loss = F.mse_loss(v_pred, z - eps) + 0.5 * l_repa               # 式 9，λ = 0.5
```

`x_clean` 是像素图像（DINOv2 不看潜变量），`z` 是它的潜变量，`z_t = t*z + (1-t)*eps`。

### 7.6 结果与取舍

SiT-XL/2 加 REPA 在 40 万步达到 FID 7.9（不加引导），原版 700 万步是 8.3，论文据此称收敛快 17.5 倍以上（表 3）；加引导与引导区间后 FID 1.42（表 4）。

- **代价：** 训练时多一次冻结编码器的前向；依赖一个外部预训练模型，它的偏好（DINOv2 的数据与增广）被带进生成模型。
- **替代：** 把同样的语义结构放进 tokenizer（§6.5 的 VA-VAE、RAE），生成网络不用改；两者可以叠加。
- **适用范围：** 论文的证据在 ImageNet 类条件上，外加附录 K 的一个文生图实验。文本条件本身已经提供很强的语义监督，对齐带来的增益在大规模文生图和视频上如何变化，是 2025 年仍在展开的问题（[24 章](24-research.md)）。

**推导起点：** $`\mathbb E\langle\bar y,\omega(z_t)\rangle`$ 对 $`z_t`$ 取条件期望，Cauchy–Schwarz；把 $`\mathbb E[\,\cdot\mid z_t]`$ 按模式展开。

## 8. 放回主线图

```text
走在哪里      连续 z = κ·E(x)                    离散 k = argmin ‖z_e − e_j‖
第一阶段      KL-reg 自编码器（§3）               VQ-VAE / VQGAN（§4、§5）
              L_rec(像素+感知) + 对抗 + 10⁻⁶·KL    L_rec + 码本 + β·承诺 (+ 感知 + 对抗)
第二阶段      扩散 / flow matching（05–10 章）     自回归 / 掩码生成（19 章）
接口          缩放因子 κ；解码前除以 κ             token 序列；码本查表后解码
共同的问题    失真 ↔ 码率 ↔ q(z) 是否好学（§2、§6）；解码器补细节（§5）
```

两条路在第一阶段共用同一套重建损失，区别只在瓶颈是加轻微的 KL 还是做量化。之后 [12 章](12-architectures.md)讲在潜变量网格上工作的网络（U-Net 与 patchify 之后的 Transformer），[13 章](13-high-resolution-efficiency.md)讲把压缩率推高之后的日程与效率，[17 章](17-video-diffusion.md)把同一个自编码器加上时间轴，[19 章](19-discrete-autoregressive.md)讲离散 token 上的生成。

## 9. 论文谱系与阅读指引

### 9.1 谱系

| 级别 | 论文 | 面对的问题 | 关键想法 | 关键公式 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 必读 | van den Oord, Vinyals & Kavukcuoglu 2017，*Neural Discrete Representation Learning*（VQ-VAE），[arXiv:1711.00937](https://arxiv.org/abs/1711.00937) | VAE 的连续潜变量配强解码器会后验坍缩；自回归模型需要离散符号 | 最近邻量化的离散瓶颈；直通估计；码本损失与承诺损失；先验事后用自回归模型拟合 | 式 (1)–(2) 量化，式 (3) 三项损失，附录 A.1 式 (6)–(8) EMA 更新 | L2 重建模糊，压缩率上不去；码本利用率低 |
| 必读 | Esser, Rombach & Ommer 2021，*Taming Transformers for High-Resolution Image Synthesis*（VQGAN），[arXiv:2012.09841](https://arxiv.org/abs/2012.09841) | Transformer 的序列长度限制要求 16 倍压缩，L2 的 VQ-VAE 在这个压缩率下太糊 | 感知损失替换 L2，加 patch 判别器与自适应权重；Transformer 在 token 上自回归 | 式 (4) $`L_{\mathrm{VQ}}`$，式 (5) $`L_{\mathrm{GAN}}`$，式 (6) 总目标，式 (7) 自适应 $`\lambda`$，式 (9) token 似然 | 自回归采样慢；量化限制了重建上限 |
| 必读 | Rombach et al. 2022，*High-Resolution Image Synthesis with Latent Diffusion Models*（LDM），[arXiv:2112.10752](https://arxiv.org/abs/2112.10752) | 像素扩散训练与采样都贵 | 感知压缩与生成分两阶段；温和压缩的 KL/VQ 正则自编码器 + 潜空间扩散；交叉注意力条件 | 式 (2) $`L_{\mathrm{LDM}}`$，式 (3) 条件版，附录 G 式 (25) 自编码器目标 | 4 通道 f8 的重建上限（小字、人脸）；潜空间的尺度与日程靠经验 |
| 应读 | Podell et al. 2023，SDXL，[arXiv:2307.01952](https://arxiv.org/abs/2307.01952) | SD 的 VAE 细节不足 | 同结构重新训练：大 batch、EMA | §2.4 表 3 | 通道数仍是 4 |
| 应读 | Chen et al. 2024，DC-AE，[arXiv:2410.10733](https://arxiv.org/abs/2410.10733) | 高压缩率自编码器重建崩溃，token 数降不下来 | 空间到通道的残差捷径；解耦的高分辨率适配 | §3.1–§3.2，表 2、表 3 | 高通道潜空间的可生成性（§6） |
| 应读 | Yu et al. 2024，REPA，[arXiv:2410.06940](https://arxiv.org/abs/2410.06940) | 扩散 Transformer 收敛慢，内部表示语义弱 | 中间层特征与冻结的自监督表示对齐 | 式 (8) $`L_{\mathrm{REPA}}`$，式 (9) 总损失 | 依赖外部编码器；在文生图与视频上的增益 |
| 了解 | Blau & Michaeli 2018，*The Perception-Distortion Tradeoff*，[arXiv:1711.06077](https://arxiv.org/abs/1711.06077) | 低失真与高感知质量能否兼得 | 两者存在权衡；完美感知质量最多付出两倍 MSE | — | — |
| 了解 | Zhang et al. 2018，LPIPS，[arXiv:1801.03924](https://arxiv.org/abs/1801.03924) | 用什么度量感知相似 | 深度特征距离与人的判断一致 | — | — |
| 了解 | Razavi et al. 2019，VQ-VAE-2，[arXiv:1906.00446](https://arxiv.org/abs/1906.00446)；Yu et al. 2021，ViT-VQGAN，[arXiv:2110.04627](https://arxiv.org/abs/2110.04627) | 多尺度离散潜变量；码本利用率 | 分层码本；低维归一化码向量 | — | — |
| 了解 | Mentzer et al. 2023，FSQ，[arXiv:2309.15505](https://arxiv.org/abs/2309.15505)；Yu et al. 2023，MAGVIT-v2 / LFQ，[arXiv:2310.05737](https://arxiv.org/abs/2310.05737) | 码本坍缩，码本难放大 | 去掉可学码本，逐维标量量化 | — | 见 19 章 |
| 了解 | Esser et al. 2024，SD3，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206) §5.2.1 | 4 通道重建上限 | 16 通道 f8 自编码器 | 表 3 | 高通道需要更大的生成模型 |
| 了解 | Yao et al. 2025，VA-VAE，[arXiv:2501.01423](https://arxiv.org/abs/2501.01423)；Kouzelis et al. 2025，EQ-VAE，[arXiv:2502.09509](https://arxiv.org/abs/2502.09509)；Zheng et al. 2025，RAE，[arXiv:2510.11690](https://arxiv.org/abs/2510.11690) | 重建与生成的优化两难 | 潜空间与视觉基础模型对齐；等变正则；表示编码器作潜空间 | VA-VAE 表 2 | 进行中 |

**谱系中的接力。** VQ-VAE 确立了“先学表示、再学先验”的两阶段结构，以及离散瓶颈的训练方法。它的重建用 L2，压缩率一高就模糊。VQGAN 把图像翻译和超分里成熟的感知损失加 patch 对抗损失搬进来，使 16 倍压缩可用，第二阶段用 Transformer。LDM 保留 VQGAN 的第一阶段训练配方，把瓶颈放宽成轻微的 KL 正则（或大码本 VQ），把第二阶段换成扩散：扩散模型不要求离散符号，也比自回归更能容忍温和的压缩率，于是自编码器只需做感知压缩。Stable Diffusion 是 LDM 在大规模文本—图像数据上的实例。之后的工作沿两个方向推进这个接口：重建一侧提高通道数（SD3、FLUX）与压缩率（DC-AE），生成一侧给潜空间或网络内部加语义结构（REPA、VA-VAE、RAE）。离散一侧的后续（MaskGIT、VAR、MAR、无码本量化）在 [19 章](19-discrete-autoregressive.md)。

### 9.2 必读：VQ-VAE（1711.00937）

符号对照：论文的 $`z_e(x)`$、$`z_q(x)`$、$`e_k`$、$`\mathrm{sg}`$、$`\beta`$ 与本章相同；论文用 $`D`$ 表示码向量维数，本章写 $`d`$。

1. **§3.1**，式 (1)–(2)：one-hot 后验与最近邻量化；说明先验均匀时 KL 恒为 $`\log K`$。对应本章 §4.2。
2. **§3.2**，式 (3) 与**图 1**：三项损失与直通估计，图 1 右半画的是梯度 $`\nabla_zL`$ 如何推动编码器输出并改变下一次的最近邻。对应本章 §4.3–§4.4。读完后自己写出每一项对编码器和码本的梯度，再对照 §4.4。
3. **附录 A.1**，式 (4)–(8)：EMA 码本更新。式 (6)–(8) 是实际实现最常用的版本。
4. **§3.3**：先验在第一阶段保持均匀，事后用 PixelCNN / WaveNet 拟合。对应本章 §2 的两阶段。
5. **§4.2**：图像实验，$`128\times128\to32\times32`$、$`K=512`$ 的压缩比计算。**§4.1** 与连续 VAE 的似然比较读结论即可。**§4.3、§4.4**（音频、视频）第一遍可以跳过。

### 9.3 必读：VQGAN（2012.09841）

符号对照：论文的 $`E,G,\mathcal Z`$ 是本章的 $`\mathcal E,\mathcal D`$ 与码本；$`\hat z=E(x)`$ 是 $`z_e`$；$`z_{\mathbf q}`$ 是 $`z_q`$。

1. **§3.1**，式 (2)–(7)：量化 (2)、重建 (3)、VQ 损失 (4)、对抗损失 (5)、总目标 (6)、自适应权重 (7)。“Learning a Perceptually Rich Codebook”一段说明 $`L_{\mathrm{rec}}`$ 换成感知损失。对应本章 §5.5–§5.6。
2. **§3.2**，式 (8)–(10)：把 $`z_q`$ 换成索引序列 $`s`$，自回归似然 (9)，条件版 (10)；“Generating High-Resolution Images”一段的滑动窗口注意力。这部分属于 [19 章](19-discrete-autoregressive.md)的内容，这里读懂接口即可。
3. **§4.3** 与图 7：固定 Transformer，改变下采样倍数，只有 16 倍的设置能合成全局一致的人脸。这是“压缩率要够高，第二阶段才学得了全局结构”的实验依据，与本章 §6 互为补充。附录 C（On Context-Rich Vocabularies）是同一实验的补充：下采样倍数再大重建开始变差，人脸在 $`f=16`$ 以上、风景在 $`f=32`$ 以上。
4. **附录 B**（Implementation Details）：架构与超参数，对抗权重预热。**附录 A**（Changelog）更正了承诺权重：公开模型实际以 $`\beta=1`$ 训练。
5. §2 的式 (1) 是注意力的定义；§4.1、§4.2、§4.4 的各项合成结果按兴趣读。

### 9.4 必读：LDM（2112.10752）

符号对照：论文的 $`\mathcal E,\mathcal D,z`$ 与本章相同，下采样倍数 $`f`$ 是本章的 $`r`$，通道数 $`c`$ 是本章的 $`C`$；时间是离散步 $`t`$，与 [05 章](05-ddpm.md)一致。

1. **§1 与图 2**：感知压缩与语义压缩的分工。对应本章 §1。
2. **§3.1**：自编码器的两种正则（KL-reg、VQ-reg）与保留二维结构的理由。完整目标在**附录 G** 式 (25)，同一节给出 KL 权重（约 $`10^{-6}`$）和用第一个 batch 估计标准差做缩放的做法。对应本章 §3。
3. **§3.2**，式 (1)–(2)：像素扩散损失与 $`L_{\mathrm{LDM}}`$。对应本章 §2.2。
4. **§4.1**，图 6、图 7 与**附录 D.2 表 8**：不同下采样倍数的训练曲线、采样效率和自编码器重建指标。对应本章 §6。
5. **附录 D.1** 与图 15：潜空间尺度决定信噪比，影响高分辨率卷积采样。对应本章 §3.3、§3.6。
6. **§3.3**，式 (3)：交叉注意力条件，属于 [10 章](10-conditioning-guidance.md)与 [12 章](12-architectures.md)。§4.2–§4.5 的各任务结果第一遍读表头和结论。

### 9.5 应读论文怎么读

- **SDXL：** 只读 §2.4 和表 3（自编码器）；其余属于 [12](12-architectures.md)、[13 章](13-high-resolution-efficiency.md)。
- **DC-AE：** §3.1（动机实验，图 3：同样的潜变量形状下高压缩自编码器更难优化）与 §3.2（残差自编码、三阶段训练）；表 2 看重建，表 3 看生成吞吐。
- **REPA：** §3.2 与图 2（观察）、§3.3 式 (8)–(9)（方法）、§4.2 表 2（对齐深度、编码器、相似度函数的消融）、§4.3 的表 3 与表 4（结果）、§4.4 表 5（$`\lambda`$ 的消融）。§2 是 flow 与扩散的复述，对应 [07 章](07-flow-matching.md)，可跳过。

## 10. 练习

**练习 1（推导）：两个分量的逆注水。** 两个独立高斯分量，方差 $`\sigma_1^2=1`$、$`\sigma_2^2=0.01`$。分别对总失真 $`D=0.1`$ 与 $`D=0.002`$ 求最优水位、各分量码率和总码率（以 bit 计）。第二个分量从什么失真水平开始被编码？

<details><summary>提示与答案</summary>

提示：先假设两个分量都被编码（$`\theta=D/2`$），检查 $`\theta\le\sigma_2^2`$ 是否成立。

$`D=0.1`$：若都编码则 $`\theta=0.05\gt 0.01`$，矛盾。所以第二个分量丢弃，$`D_2=0.01`$，$`D_1=\theta=0.09`$。码率 $`R_1=\frac12\log_2(1/0.09)=1.74`$ bit，$`R_2=0`$。

$`D=0.002`$：$`\theta=0.001\le0.01`$，成立。$`R_1=\frac12\log_2(1000)=4.98`$ bit，$`R_2=\frac12\log_2(10)=1.66`$ bit，合计 6.64 bit。

第二个分量在 $`\theta=0.01`$、即 $`D=0.02`$ 时开始被编码。从 $`D=0.1`$ 到 $`D=0.002`$，失真只减少了总方差的不到 10%，码率却从 1.74 bit 涨到 6.64 bit。

</details>

**练习 2（推导）：换一个日程重算缩放的影响。** 直线路径 $`z_t=t\,\kappa z+(1-t)\epsilon`$（流时间，$`t=0`$ 是噪声），$`z`$ 每个坐标方差 $`s^2`$。写出有效 SNR；求有效 SNR 等于 1 的时刻 $`t_{1/2}`$ 关于 $`\kappa s`$ 的表达式，并对 $`\kappa s=1`$ 与 $`\kappa s=5.49`$ 求值。

<details><summary>提示与答案</summary>

提示：信号方差 $`t^2\kappa^2s^2`$，噪声方差 $`(1-t)^2`$。

$`S_{\mathrm{eff}}(t)=\kappa^2s^2\,t^2/(1-t)^2`$。令其为 1：$`\kappa s\,t=1-t`$，$`t_{1/2}=1/(1+\kappa s)`$。

$`\kappa s=1`$：$`t_{1/2}=0.5`$，时间轴的一半在高噪声段。$`\kappa s=5.49`$：$`t_{1/2}=0.154`$，均匀采样 $`t`$ 时只有 15% 的训练样本落在噪声占主导的区间。

这与 [08 章 §6.5](08-parameterization-weighting.md#65-延伸分辨率越高日程越要向噪声端平移) 的时间步平移是同一件事。换到扩散时间 $`u=1-t`$，有效的噪声信号比是 $`\frac{u}{(1-u)\,\kappa s}`$，等于名义日程在时刻 $`u'`$ 的值 $`\frac{u'}{1-u'}`$，其中 $`u'=\frac{r\,u}{1+(r-1)u}`$、$`r=1/(\kappa s)`$：尺度偏大 $`\kappa s`$ 倍，等价于把日程按平移参数 $`1/(\kappa s)`$ 推向数据端。

</details>

**练习 3（推导）：EMA 码本更新的不动点。** 设编码器固定，每个 batch 中分到码 $`j`$ 的样本数为 $`n_j`$、它们的编码器输出之和为 $`S_j`$。EMA 更新 $`N_j\leftarrow\gamma N_j+(1-\gamma)n_j`$，$`m_j\leftarrow\gamma m_j+(1-\gamma)S_j`$，$`e_j=m_j/N_j`$。证明当各 batch 的 $`n_j`$、$`S_j`$ 的期望不变时，$`e_j`$ 的不动点与码本损失梯度为零的解相同。

<details><summary>提示与答案</summary>

提示：对两条递推取期望，求稳态。

稳态下 $`\mathbb E N_j=\gamma\,\mathbb E N_j+(1-\gamma)\mathbb E n_j`$，得 $`\mathbb E N_j=\mathbb E n_j`$；同理 $`\mathbb E m_j=\mathbb E S_j`$。于是 $`e_j\to\mathbb E S_j/\mathbb E n_j`$，即分到 $`j`$ 的编码器输出的均值。

§4.4 中码本损失的梯度 $`2\sum_{i:k_i=j}(e_j-z_e^{(i)})=2(n_je_j-S_j)`$，令其期望为零得同一个解 $`e_j=\mathbb E S_j/\mathbb E n_j`$。

区别在动力学：EMA 的步长由 $`\gamma`$ 决定且与 $`n_j`$ 成比例地自归一化；梯度下降的有效步长正比于 $`n_j`$ 乘学习率，常用的码收敛快、少用的码收敛慢。

</details>

**练习 4（反事实）：去掉直通，换成 Gumbel-softmax。** 设不用最近邻加 STE，而是让编码器输出 $`K`$ 个 logit，用 Gumbel-softmax 得到码向量的软组合，温度逐渐降到 0。相比 VQ-VAE：码本损失和承诺损失还需要吗？KL 项还是常数吗？温度很低时梯度会怎样？

<details><summary>提示与答案</summary>

提示：看码向量如何进入解码器输入，以及后验是否还是 one-hot。

解码器输入是 $`\sum_j\pi_je_j`$，对 logit 和对 $`e_j`$ 都可导，重建梯度直接到达码本，不需要码本损失；编码器输出的是 logit 而不是连续向量，没有“量化间隙”，不需要承诺损失。

后验 $`q(k\mid x)=\mathrm{softmax}(\text{logit})`$ 不再是 one-hot，$`D_{\mathrm{KL}}(q\Vert\text{均匀})=\log K-H(q)`$ 不是常数，要作为正则项保留并加权（DALL·E 的 dVAE 就是这样做的：Gumbel-softmax 松弛，温度从 1 退火到 1/16，KL 权重取到 6.6，论文 §2.1 与附录 A.2）。

温度趋于 0 时软组合趋于 one-hot，梯度的方差变大；温度高时梯度平稳但训练时的软输入与推理时的硬输入不一致。VQ-VAE 的 STE 回避了温度日程，代价是 §4.3 的梯度偏差和死码问题。

</details>

**练习 5（诊断）：PSNR 上升，rFID 变差。** 一个 f16 自编码器训练到一半，把对抗损失权重调成 0 继续训练。之后验证集 PSNR 从 24.1 升到 25.0，rFID 从 1.2 变成 6.5，重建图看起来发软。用 §5 解释两个指标为什么反向移动；如果把这个自编码器接上扩散模型，生成的图会怎样？

<details><summary>提示与答案</summary>

提示：没有对抗项时解码器向哪个解移动？

去掉对抗项后，解码器向 L2 加感知损失的最优解移动，更接近后验均值 $`\mathbb E[x\mid z]`$。后验均值的 MSE 最小，所以 PSNR 上升；但它的高频能量低于真实图像，重建图的分布偏离真实分布，rFID 变差。这是感知—失真权衡的直接表现：§5.3 说明完美真实的重建 MSE 可以是最小值的两倍，对应 PSNR 低 3 dB。

接上扩散模型后，即使潜变量的分布学得很好，解码出来的图也带着同样的发软，gFID 的下限被 rFID 抬高。判断一个自编码器能否用于生成，要看 rFID 与感知指标，不能只看 PSNR。

</details>

**练习 6（诊断）：换了自编码器，生成变差。** 把一个 f8c4 的潜空间扩散模型换到同一数据上的 f8c16 自编码器，网络入口和出口的通道数相应改动，其余超参数不变。rFID 从 0.9 降到 0.3，但同样训练步数后 gFID 从 12 升到 19，样本细节锐利而整体结构松散。列出两个可能的原因，各给一个检查方法和一个修改方向。

<details><summary>提示与答案</summary>

提示：一个原因在 §3（尺度与日程），一个在 §6（容量按通道均摊）。

原因一：潜变量尺度没有重新估计。新自编码器的 $`s`$ 不同，仍用旧的 $`\kappa`$ 会使有效 log-SNR 平移 $`2\ln(\kappa s)`$；若 $`\kappa s\gt 1`$，训练集中在低噪声段，全局结构学得差，局部细节反而好，正是这个现象。检查：在一批数据上算 $`\kappa z`$ 的标准差（最好逐通道）。修改：重新估计 $`\kappa`$，或逐通道归一化。16 个通道携带更多高频信息，即使标准差为 1，也可能需要把日程向噪声端平移。

原因二：容量被细节通道摊薄（§6.3）。损失在 16 个通道上等权，其中多数通道描述的是高码率细节。检查：看训练损失在高噪声段是否明显高于 4 通道模型，或者用更大的模型、更长的训练看 gFID 是否反超。修改：加大模型或训练预算；或者给潜空间、网络加语义结构（VA-VAE 式的对齐损失、REPA）。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`I(X;\hat X)=h(X)-h(X\mid\hat X)`$，高斯熵最大；$`\sum_i\frac12\log(\sigma_i^2/D_i)`$ 在 $`\sum D_i=D`$ 下的极值 | $`R(D)=\frac12\log(\sigma^2/D)`$；逆注水 $`D_i=\min(\theta,\sigma_i^2)`$；每 6 dB 每像素 1 bit；比特在高频、能量在低频 |
| $`D_{\mathrm{KL}}(q(z\mid x)\Vert p_\theta(z))`$ 的对数里乘除 $`q(z)`$，对 $`x`$ 平均 | 失真 + $`I_q(x;z)`$ + $`D_{\mathrm{KL}}(q(z)\Vert p_\theta(z))`$；第二阶段 = 在 $`\mathcal E(x)`$ 上做最大似然；好潜空间的三个条件 |
| $`z_t=\sqrt{\bar\alpha_t}\kappa z+\sqrt{1-\bar\alpha_t}\epsilon`$，$`\mathop{\mathrm{Var}}\nolimits(z)=s^2`$ | $`\ell_{\mathrm{eff}}=\ell+2\ln(\kappa s)`$；$`\mathop{\mathrm{Var}}\nolimits(z_t)=\bar\alpha_t\kappa^2s^2+1-\bar\alpha_t`$；取 $`\kappa=1/s`$，SD1.x 为 0.18215 |
| $`z_q=z_e+\mathrm{sg}[e_k-z_e]`$；$`L=L_{\mathrm{rec}}+\Vert\mathrm{sg}[z_e]-e_k\Vert^2+\beta\Vert z_e-\mathrm{sg}[e_k]\Vert^2`$ | $`\partial L/\partial z_e=g_q+2\beta(z_e-e_k)`$；$`\partial L/\partial e_j=2\sum_{k_i=j}(e_j-z_e^{(i)})`$ → k-means / EMA；死码梯度为零；STE 偏差 $`\propto\Vert z_e-e_k\Vert`$ |
| $`\mathbb E[\Vert x-\hat x\Vert^2\mid z]`$ 加减 $`\mathbb E[x\mid z]`$；对后验样本 $`x'`$ 同样展开 | $`\mathcal D^*=\mathbb E[x\mid z]`$，MSE $`=\mathbb E\,\mathrm{tr}\,\mathrm{Cov}(x\mid z)`$；后验样本的 MSE 是它的两倍；感知与对抗损失在两端之间选点；自适应 $`\lambda`$ 让两项梯度范数相等 |
| 潜通道归一化 $`z_i=c_i/\nu_i`$，解码误差 $`\nu_i\Delta_i`$，损失对通道等权 | 生成误差 $`\approx\sum_{i\gt d}\nu_i^2+\sum_{i\le d}\nu_i^2\Delta_i^2(d)`$，U 形，最优 $`d`$ 随容量右移 |
| $`\mathbb E\langle\bar y,\omega(z_t)\rangle`$ 对 $`z_t`$ 取条件期望，Cauchy–Schwarz | 最优对齐方向 $`\propto\mathbb E[\phi(x)\mid z_t]`$；与 $`\mathbb E[z\mid z_t]`$ 共用后验权重 $`p(k\mid z_t)`$ |

## 一段话总结

像素里绝大部分比特描述的是能量很小、感知价值很低的高频细节：高斯信源的逆注水表明每提高 6 dB 的保真度要给每个像素加 1 比特，而决定语义的低频只占码率的零头。潜空间方法因此把生成拆成两段，自编码器做感知压缩，扩散或自回归模型在压缩后的表示上学分布；把先验换成可学模型后，ELBO 拆成失真、码率与“第二阶段拟合聚合后验”三项，第二阶段就是在编码后的潜变量上做最大似然。连续版自编码器用极小的 KL 权重，潜变量的尺度由重建决定，尺度 $`s`$ 等价于把噪声日程在 log-SNR 轴上平移 $`2\ln s`$，所以要乘缩放因子 $`1/s`$（SD1.x 的 0.18215）。离散版用最近邻量化，直通估计把重建梯度送给编码器，码本损失是 k-means，承诺损失把编码器拴在码旁边以保证直通近似成立，没被选中的码没有梯度是码本坍缩的根源。两种版本的重建都不能只用 L2：L2 的最优解是后验均值，$`z`$ 没记下的细节被平均成模糊，而从后验采样的清晰重建 MSE 恰是它的两倍；感知损失和对抗损失把解码器沿感知—失真曲线推向清晰的一端。重建质量随潜变量总维数单调变好，生成却因为损失按通道均摊、容量被细节通道分走而在固定容量下变差，最优通道数随模型变大而右移；高压缩自编码器（DC-AE）与表示对齐（REPA、VA-VAE）分别从 token 数和潜空间的语义结构两头缓解这个矛盾，后者的对齐目标是 $`\mathbb E[\phi(x)\mid z_t]`$，与去噪器共用“这张带噪图是什么”的后验。留给后面的问题：在潜变量网格上用什么网络（12 章）；压缩率更高、分辨率更高时日程和效率怎么处理（13 章）；离散 token 上怎么生成（19 章）。

## 来源

- van den Oord, Vinyals & Kavukcuoglu, *Neural Discrete Representation Learning*, NeurIPS 2017，[arXiv:1711.00937](https://arxiv.org/abs/1711.00937)。
- Esser, Rombach & Ommer, *Taming Transformers for High-Resolution Image Synthesis*, CVPR 2021，[arXiv:2012.09841](https://arxiv.org/abs/2012.09841)。
- Rombach, Blattmann, Lorenz, Esser & Ommer, *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022，[arXiv:2112.10752](https://arxiv.org/abs/2112.10752)。
- Podell et al., *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*，[arXiv:2307.01952](https://arxiv.org/abs/2307.01952)；SDXL VAE 的缩放因子 0.13025 取自其[发布配置](https://huggingface.co/stabilityai/sdxl-vae/blob/main/config.json)；SD3 与 FLUX 的均值和缩放因子取自官方参考实现 [sd3-ref `sd3_impls.py`](https://github.com/Stability-AI/sd3-ref/blob/master/sd3_impls.py)（`SD3LatentFormat`）与 [flux `util.py`](https://github.com/black-forest-labs/flux/blob/main/src/flux/util.py)（`AutoEncoderParams`）。
- Chen et al., *Deep Compression Autoencoder for Efficient High-Resolution Diffusion Models*，[arXiv:2410.10733](https://arxiv.org/abs/2410.10733)。
- Yu et al., *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think*，[arXiv:2410.06940](https://arxiv.org/abs/2410.06940)。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*（SD3），[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)：§5.2.1 表 3，附录 B.2 图 10。
- Yao, Yang & Wang, *Reconstruction vs. Generation: Taming Optimization Dilemma in Latent Diffusion Models*（VA-VAE），[arXiv:2501.01423](https://arxiv.org/abs/2501.01423)；Kouzelis et al., EQ-VAE，[arXiv:2502.09509](https://arxiv.org/abs/2502.09509)；Zheng et al., *Diffusion Transformers with Representation Autoencoders*，[arXiv:2510.11690](https://arxiv.org/abs/2510.11690)。
- Blau & Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018，[arXiv:1711.06077](https://arxiv.org/abs/1711.06077)；Zhang et al., LPIPS，[arXiv:1801.03924](https://arxiv.org/abs/1801.03924)；Isola et al., pix2pix（PatchGAN），[arXiv:1611.07004](https://arxiv.org/abs/1611.07004)。
- Bengio, Léonard & Courville, *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*，[arXiv:1308.3432](https://arxiv.org/abs/1308.3432)；Razavi et al., VQ-VAE-2，[arXiv:1906.00446](https://arxiv.org/abs/1906.00446)；Yu et al., ViT-VQGAN，[arXiv:2110.04627](https://arxiv.org/abs/2110.04627)；Mentzer et al., FSQ，[arXiv:2309.15505](https://arxiv.org/abs/2309.15505)；Yu et al., MAGVIT-v2，[arXiv:2310.05737](https://arxiv.org/abs/2310.05737)；Ramesh et al., *Zero-Shot Text-to-Image Generation*（DALL·E 的 dVAE），[arXiv:2102.12092](https://arxiv.org/abs/2102.12092)；Ho, Jain & Abbeel, DDPM，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239) §4.3。
- Hoffman & Johnson, *ELBO surgery: yet another way to carve up the variational evidence lower bound*, NeurIPS 2016 Workshop on Advances in Approximate Bayesian Inference；率失真与逆注水见 Cover & Thomas, *Elements of Information Theory*, 第 10 章。
- §3 中 SD1.4 VAE 的实测数字（后验标准差、均值与采样解码之差、漏除缩放因子的重建误差）来自[VAE 重建实验](../vae-reconstruction-report.md)：单张 $`512\times512`$ 图，CPU float32，命令与原始指标见该报告 §5。
- 图与 toy 数字由 `scripts/figures/book11_figures.py` 生成（CPU，固定种子，约 70 秒，从仓库根目录运行）：率失真与日程曲线是闭式计算；§4.6、§4.7、§6.4 的表来自其中的二维 VQ 与 64 维 flow matching 小实验；§5.4 的后验均值用 256 个后验样本的蒙特卡洛平均。
- 动手入口：[预训练图像模型实验](../chapters/09-pretrained-image-lab.md)（SD1.4 的“生成潜变量 → 解码”全流程）、[VAE 重建实验](../vae-reconstruction-report.md)（“编码 → 解码”往返）。

下一章：[12 · 网络架构：U-Net 到 DiT](12-architectures.md)。
