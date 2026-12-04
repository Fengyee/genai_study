# 13 · 高分辨率生成与效率

**先修：** [08 参数化、噪声日程与损失加权](08-parameterization-weighting.md) 的对数信噪比 $`\ell=\log S`$、噪声日程（§6）和 logit-normal 采样（§7.3）；[11 潜空间与 tokenizer](11-latent-tokenizers.md) 的压缩倍数；[12 网络架构](12-architectures.md) 的 patch 化与 token 数。[09 采样器](09-samplers.md) 的 DDIM 一步更新在 §5 用到一次。概率工具只用到独立高斯的方差相加、高斯共轭和 KL 的链式法则，用到时就地写出。符号见[符号表](../notation.md)。

本章的扩散公式用扩散时间 $`u\in[0,1]`$（$`u=0`$ 是数据，$`u=1`$ 是噪声），$`x_u=\alpha_ux_0+\sigma_u\epsilon`$；提到 SD3 一类 flow 模型时同时给出流时间 $`t=1-u`$ 下的写法。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 对 $`r\times r`$ 个像素取平均，独立噪声的方差除以 $`r^2`$，低频信号不变，所以同一个名义 SNR 在粗尺度上是 $`r^2S`$；要让高分辨率模型和基准分辨率模型在粗尺度上看到同样的信噪比，日程平移 $`\ell\to\ell-2\log r`$，在线性路径上就是 $`u'=ru/(1+(r-1)u)`$ | 读任何高分辨率模型的 `shift` 参数；[17](17-video-diffusion.md)、[18](18-video-dit.md) 章视频模型的日程（帧数也算进冗余） |
| 级联把 $`p(x)`$ 分解成低分辨率先验乘以超分条件分布；超分级必须在加噪的低分辨率输入上训练，因为测试时拿到的是基础模型的样本；加噪强度 $`\kappa`$ 把基础模型的方差误差按 $`(1+\kappa^2)^{-2}`$ 收缩 | [17 章](17-video-diffusion.md)的时空超分级联；[23 章](23-native-3d-4d.md)粗到细的 3D 生成 |
| 多尺度损失等于按频带重新加权：频带 $`b`$ 的权重是所有不低于它的分辨率的权重之和 | Matryoshka 式联合训练；[19 章](19-discrete-autoregressive.md)的按尺度自回归 |
| 重叠分块生成的融合步是一个最小二乘问题，解是逐像素（加权）平均；它等价于用“各窗口去噪器的平均”走一步 DDIM | 全景图、长视频的滑窗生成（[18 章](18-video-dit.md)） |
| 注意力的 FLOPs 是 $`4N^2d`$；FlashAttention 不改 FLOPs，只把 HBM 读写从 $`\Theta(N^2)`$ 降到 $`\Theta(N^2d_h^2/M)`$，依据是 online softmax 的精确递推；线性注意力把 $`N^2`$ 换成 $`Nd_h^2`$；高压缩潜空间直接减小 $`N`$ | [17](17-video-diffusion.md)、[18](18-video-dit.md) 章：视频把 $`N`$ 再乘上帧数 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)汇总。

## 动机：边长翻倍，三件事同时变坏

到 12 章为止，主线框架的每一格都有了内容：概率路径（05–07）、回归目标与权重（08）、求解器（09）、条件（10）、表示空间（11）、网络（12）。这些章节里的实验和推导都默认一个“舒服”的分辨率：$`64\times64`$ 像素，或者 $`32\times32`$ 的潜变量。把边长从 $`d`$ 加到 $`2d`$，有三件事同时发生。

1. **计算。** 像素数变成 4 倍。卷积的计算量乘 4；全局自注意力的 token 数 $`N`$ 乘 4，计算量 $`\propto N^2`$ 乘 16，分数矩阵的内存也乘 16。
2. **噪声日程失配。** 同一条日程、同一个时间 $`u`$，高分辨率图像“看起来更干净”。原本负责决定全局结构的那段噪声水平，在高分辨率下全局结构早已清晰可见，模型分配给全局结构的训练样本和采样步数都不够。这是一个与算力无关的问题：算力无限，直接放大分辨率训练，结果仍然差。
3. **建模难度。** 网络要同时管从全局布局到单像素纹理的所有尺度，优化更慢，数据也更少。

本章按“改了框架里的哪一格”组织六条路线：

| 路线 | 改的是哪一格 | 代表工作 | 本章小节 |
| --- | --- | --- | --- |
| 日程平移 | 噪声日程（08 章的旋钮） | simple diffusion、SD3 | §1–§2 |
| 级联 | 把一个生成问题拆成几个条件生成问题 | Cascaded Diffusion、Imagen | §3 |
| 多尺度联合 | 损失权重与网络输入输出 | simple diffusion、Matryoshka | §4 |
| 分块融合 | 采样过程（训练不变） | MultiDiffusion | §5 |
| 更省的注意力实现与替代 | 网络算子 | FlashAttention、线性注意力 | §6–§7 |
| 更高压缩的潜空间 | 表示空间（11 章） | DC-AE、Sana | §7 |

潜空间扩散本身（把 $`512^2`$ 像素变成 $`64^2`$ 潜变量）是最常用的一条路线，已在 [11 章](11-latent-tokenizers.md)讲过。本章的每条路线都可以叠在潜空间上：把下文的“像素”换成“潜变量元素”即可。

## 1. 同一条日程，分辨率越高越“干净”

### 1.1 现象

取一张只含低频内容的合成图，分别渲染成 $`64^2`$、$`256^2`$、$`1024^2`$，用**同一组** $`(\alpha,\sigma)=(0.316,0.949)`$ 加噪，名义 SNR 都是 $`S=\alpha^2/\sigma^2=0.111`$。再把三张带噪图都平均池化到 $`64\times64`$ 来看：

![四幅图。前三幅是同一张低频合成图分别在 64、256、1024 边长下用相同的 α 与 σ 加噪，再平均池化到 64×64 的结果：64 边长的几乎是纯噪声，粗尺度 SNR 为 0.11；256 边长的能看出圆盘和明暗条纹，粗尺度 SNR 为 1.71；1024 边长的结构清晰，粗尺度 SNR 为 27.59。第四幅是双对数坐标下池化后 SNR 与池化前 SNR 之比随池化倍数 r 的变化：低频图像的曲线与参考线 r 的平方重合，从 1 升到约 1000；逐像素独立的纹理的曲线保持在 1](../assets/book13-snr-resolution.png)

$`64^2`$ 的图里圆盘已被淹没；$`1024^2`$ 的图池化后结构一目了然，粗尺度上的 SNR 是 27.6，约为名义值的 $`16^2=256`$ 倍（实测 249：池化抹掉约 1% 的信号方差，其余是单次噪声实现的抽样误差）。一个去噪网络不需要显式池化，它的卷积和注意力自己会做这种平均。所以“$`u`$ 时刻全局结构是否还看得见”这件事，由粗尺度 SNR 决定，名义 SNR 说了不算。

### 1.2 推导：平均池化把噪声方差除以 $`r^2`$

设高分辨率图像 $`x_0\in\mathbb R^{d\times d}`$，$`x_u=\alpha x_0+\sigma\epsilon`$，$`\epsilon`$ 的各像素独立同分布于 $`\mathcal N(0,1)`$。记 $`A_r`$ 为 $`r\times r`$ 平均池化：把图像划成不重叠的 $`r\times r`$ 块，每块输出块内均值。

**第一步：池化是线性的。**

```math
A_rx_u=\alpha\,A_rx_0+\sigma\,A_r\epsilon .
```

**第二步：噪声项。** $`A_r\epsilon`$ 的每个元素是 $`r^2`$ 个独立 $`\mathcal N(0,1)`$ 的均值。独立变量的方差相加，再除以个数的平方：

```math
\mathop{\mathrm{Var}}\nolimits\Big(\frac{1}{r^2}\sum_{k=1}^{r^2}\epsilon_k\Big)=\frac{1}{r^4}\cdot r^2=\frac{1}{r^2}.
```

不同块用到的像素不重叠，所以池化后各元素仍然独立。于是 $`A_r\epsilon=\epsilon'/r`$，$`\epsilon'`$ 是 $`(d/r)\times(d/r)`$ 的标准白噪声。

**第三步：信号项。** $`A_rx_0`$ 就是同一张图的低分辨率版本，记作 $`x_0^{\downarrow}`$。低分辨率数据集本来就是这样（面积下采样）做出来的，所以这一步是定义，没有近似。

**合起来：**

```math
A_rx_u=\alpha\,x_0^{\downarrow}+\frac{\sigma}{r}\,\epsilon' ,\qquad S_{\downarrow}=\frac{\alpha^2}{\sigma^2/r^2}=r^2S .
```

**直觉：** 高分辨率模型在时间 $`u`$ 拿到的输入里，藏着一份“低分辨率模型在 SNR 为 $`r^2S`$ 时拿到的输入”。分辨率每翻一倍，粗尺度上的 $`\ell`$ 增加 $`2\log2\approx1.39`$。

**适用条件：** 增益 $`r^2`$ 属于低频内容，也就是池化后方差几乎不变的那部分信号。逐像素独立的纹理被池化时方差同样除以 $`r^2`$，信噪比不变（上图右的橙线）。自然图像的能量集中在低频，全局布局、物体形状都属于拿到增益的部分。

### 1.3 频域读法：噪声地板不动，信号抬高

换成读者更熟悉的频谱语言。对 $`d\times d`$ 图像做酉 DFT。白噪声在每个频率系数上的方差都是 $`\sigma^2`$，与分辨率无关，是一条平的噪声地板。信号这边，同一张图渲染得更大时总能量 $`\Vert x_0\Vert^2`$ 正比于像素数 $`d^2`$，而这些能量仍集中在同样那几个低频系数（以“每幅图多少个周期”计的频率不变）上。所以每个低频系数的能量正比于 $`d^2`$，逐频率的 SNR 也正比于 $`d^2`$。这与 §1.2 是同一件事的两种写法。

这个读法还给出一个定性图像：扩散的正向过程按频率从高到低淹没信号（高频系数能量小，先低于噪声地板），生成过程按频率从低到高恢复。自然图像的功率谱大致按 $`1/f^2`$ 衰减（经验规律），频率 $`f`$ 的系数被淹没的条件是 $`\alpha^2d^2/f^2\lesssim\sigma^2`$，即 $`f\gtrsim d\sqrt S`$。**同一个 $`S`$ 下，还没被淹没的频带宽度正比于 $`d`$**：边长 1024 的图在 $`S=0.111`$ 时保留着的频带，比边长 64 的图宽 16 倍。这也是 [08 章 §6.3](08-parameterization-weighting.md#63-推导泄漏量按维数放大)“终端 SNR 泄漏按维数放大”的同一个机制：那里取平均的范围是整张图，$`r^2`$ 换成了总维数 $`D`$。

### 1.4 代码

```python
import numpy as np

rng = np.random.default_rng(0)
d, r = 256, 4
alpha, sigma = 0.316, 0.949                       # S = α²/σ² = 0.111
c = (np.arange(d) + 0.5) / d
x0 = np.sin(2 * np.pi * 1.5 * c)[None, :] * np.cos(2 * np.pi * c)[:, None]   # 低频图像 x_0
eps = rng.standard_normal((d, d))                                            # ε
pool = lambda x: x.reshape(d // r, r, d // r, r).mean(axis=(1, 3))           # A_r
S_fine = alpha**2 * x0.var() / (sigma**2 * eps.var())
S_coarse = alpha**2 * pool(x0).var() / (sigma**2 * pool(eps).var())
print(pool(eps).var() * r**2, S_coarse / S_fine)   # 1.03, 15.5 ≈ r² = 16
```

`pool(eps).var() * r**2` 对应第二步的 $`\mathop{\mathrm{Var}}\nolimits(A_r\epsilon)=1/r^2`$，`S_coarse / S_fine` 对应 $`S_{\downarrow}/S=r^2`$（单次噪声实现，有百分之几的抽样误差）。

**推导起点：** 对 $`x_u=\alpha x_0+\sigma\epsilon`$ 的 $`r\times r`$ 个像素取平均。

## 2. 日程平移

### 2.1 推导：在 $`\ell`$ 上平移 $`2\log r`$

设基准分辨率 $`d_0`$ 上有一条调好的日程 $`\ell_{d_0}(u)`$：它把合适比例的时间花在“决定全局结构”的那段粗尺度信噪比上。现在要在 $`d=rd_0`$ 上训练。要求：**对每个 $`u`$，高分辨率模型在 $`d_0`$ 尺度上看到的信噪比，等于基准模型在同一 $`u`$ 的信噪比。**

由 §1.2，高分辨率模型名义 SNR 为 $`S_d(u)`$ 时，池化 $`r`$ 倍后的 SNR 是 $`r^2S_d(u)`$。令它等于 $`S_{d_0}(u)`$ 并取对数：

```math
r^2S_d(u)=S_{d_0}(u)\quad\Longrightarrow\quad \ell_d(u)=\ell_{d_0}(u)-2\log r=\ell_{d_0}(u)+2\log\frac{d_0}{d}.
```

simple diffusion（Hoogeboom et al., 2023）取 $`d_0=64`$ 和 cosine 日程 $`\ell_{64}(u)=-2\log\tan(\pi u/2)`$，得到

```math
\ell_d(u)=-2\log\tan\frac{\pi u}{2}+2\log\frac{64}{d}.
```

平移量：$`d=128,256,512,1024`$ 时分别是 $`-1.39,-2.77,-4.16,-5.55`$。日程形状不变，整条曲线向噪声端下移（§2.3 图左）。在 VP 路径上由 $`\ell`$ 还原系数用 $`\alpha^2=\mathrm{sigmoid}(\ell)`$、$`\sigma^2=\mathrm{sigmoid}(-\ell)`$；等价地，$`\sigma_u/\alpha_u=r\tan(\pi u/2)`$，噪声与信号的幅度比整体乘 $`r`$。

用像素总数写更通用：从 $`n_0`$ 个像素到 $`n`$ 个像素，$`r^2=n/n_0`$，平移量是 $`-\log(n/n_0)`$，这正是 [08 章 §6.5](08-parameterization-weighting.md#65-延伸分辨率越高日程越要向噪声端平移) 预告的式子。

### 2.2 推导：线性路径上的时间步平移（SD3）

flow 模型不直接写 $`\ell(u)`$，路径固定为线性：$`\alpha_u=1-u`$，$`\sigma_u=u`$。这时日程只能通过**改时间**来平移：给定基准时间 $`u`$，求高分辨率下该用的时间 $`u'`$，使 $`\ell(u')=\ell(u)-2\log r`$。

线性路径上 $`S(u)=(1-u)^2/u^2`$。把条件 $`r^2S(u')=S(u)`$ 开方（两边都为正）：

```math
r\,\frac{1-u'}{u'}=\frac{1-u}{u}\quad\Longleftrightarrow\quad \frac{u'}{1-u'}=r\,\frac{u}{1-u}.
```

右式说的是：**噪声与数据的幅度比 $`\sigma/\alpha=u/(1-u)`$ 乘以 $`r`$**。解出 $`u'`$：由 $`u'(1-u)=ru(1-u')`$ 得 $`u'(1-u+ru)=ru`$，

```math
u'=\frac{r\,u}{1+(r-1)\,u},\qquad r=\sqrt{n/n_0}.
```

这就是 SD3（Esser et al., 2024）的 resolution-dependent timestep shift（论文式 (23)，那里两种分辨率的像素数记作 $`n`$、$`m`$，平移系数 $`\sqrt{m/n}`$ 就是这里的 $`r`$）。SD3 论文的时间以 $`t=0`$ 为数据，和本书的扩散时间 $`u`$ 同向，公式逐字相同。换到本书的流时间 $`t=1-u`$（$`t=0`$ 是噪声）：

```math
t'=1-u'=\frac{1-u}{1+(r-1)u}=\frac{t}{r-(r-1)\,t}.
```

三个等价写法各有用处：

| 坐标 | 平移的形式 | 用处 |
| --- | --- | --- |
| $`\ell=\log S`$ | $`\ell'=\ell-2\log r`$ | 与任意路径的日程对比 |
| $`\mathrm{logit}(u)=\log\frac{u}{1-u}`$ | $`\mathrm{logit}(u')=\mathrm{logit}(u)+\log r`$ | 平移可叠加：先 $`r_1`$ 后 $`r_2`$ 等于 $`r_1r_2`$ |
| $`u`$ | $`u'=ru/(1+(r-1)u)`$ | 实现：调度器里的 `shift` 参数 |

SD3 原文的推导用的是常数图像：$`n`$ 个像素都等于 $`c`$，$`x_u=(1-u)c\mathbf 1+u\epsilon`$。对 $`n`$ 个像素取平均再除以 $`1-u`$ 得到 $`c`$ 的估计，噪声均值的标准差是 $`u/\sqrt n`$，所以估计的标准误差是 $`\frac{u}{1-u}\sqrt{1/n}`$；令两种分辨率下的标准误差相等，就得到上面的 $`u'`$。这是 §1.2 把池化范围取成整张图的特例，结论相同。

### 2.3 平移同时作用于训练分布和采样网格

日程在训练和采样两处起作用（08 章 §6.1），平移也要落到两处。

**训练。** SD3 按 logit-normal 抽时间：$`\mathrm{logit}(u)\sim\mathcal N(m,s^2)`$。把每个样本过一遍平移映射，由上表第二行，$`\mathrm{logit}(u')=\mathrm{logit}(u)+\log r`$，所以

```math
\mathrm{logit}(u')\sim\mathcal N(m+\log r,\ s^2),\qquad \ell'\sim\mathcal N\big(-2m-2\log r,\ 4s^2\big).
```

第二式用到线性路径上 $`\ell=-2\,\mathrm{logit}(u)`$。平移不改变采样密度的形状，只把它在 $`\ell`$ 轴上整体推向噪声端 $`2\log r`$（下图右）。

**采样。** 采样器原本在 $`u`$ 上取等距网格，现在把每个网格点过一遍 $`u\mapsto u'`$。$`r=3`$ 时 $`u=0.5\mapsto0.75`$：一半的步数花在 $`u'\in[0.75,1]`$ 这段高噪声区间里，用来定全局结构。

![三幅图。左图是 cosine 日程在像素边长 64、128、256、512、1024 下的名义 log S 随扩散时间的曲线，形状相同，边长每翻一倍整体下移 1.39，1024 的曲线比 64 的低 5.55。中图是线性路径上的时间平移映射 u 到 u'，平移系数 1 是对角线，系数 2、3、4、8 的曲线依次向上弯，u 等于 0.5 分别映到 0.667、0.75、0.8 和 0.889。右图是 logit-normal(0,1) 时间采样经平移后在 log S 轴上的密度，都是标准差为 2 的钟形，系数 1 时中心在 0，系数 2、3、4、8 时中心依次移到负 1.39、负 2.20、负 2.77、负 4.16](../assets/book13-schedule-shift.png)

### 2.4 代码

```python
import numpy as np

def shift_time(u, r):                              # u'/(1-u') = r·u/(1-u)
    return r * u / (1 + (r - 1) * u)

logsnr = lambda u: 2 * np.log((1 - u) / u)         # 线性路径的 ℓ(u)
u = np.linspace(0.05, 0.95, 7)
print(logsnr(shift_time(u, 3.0)) - logsnr(u))      # 每个 u 都是 -2.197 = -2 log 3

g = np.random.default_rng(0).standard_normal(200_000)        # logit(u) ~ N(0, 1)
u_shifted = shift_time(1 / (1 + np.exp(-g)), 3.0)
logit = np.log(u_shifted / (1 - u_shifted))
print(logit.mean(), logit.std())                   # 1.099 = log 3，1.00
```

第一处输出对应 $`\ell'=\ell-2\log r`$，第二处对应 $`\mathrm{logit}(u')\sim\mathcal N(m+\log r,s^2)`$。

### 2.5 设计取舍

**平移多少。** 公式给出 $`r=\sqrt{m/n}`$，前提是多出来的像素全是冗余（低频内容）。实际取值由实验确定，通常不超过理论值：

- simple diffusion（2023）在 ImageNet $`128^2`$、$`256^2`$ 上比较基准分辨率（论文 §5.1 表 2）。$`256^2`$ 的 FID（训练集参考）：不平移 7.65，以 128、64、32 为基准分别是 5.05、3.94、3.76。平移越多越好，64 与 32 接近；论文以 64 在训练早期略好为由推荐 64，$`512^2`$ 的模型直接沿用。它还给出一个把两条平移曲线按时间线性插值的变体（式 (6)）。
- SD3（2024）在 $`1024^2`$ 上用人评比较不同平移系数，训练和采样都取 3.0；系数超过 1.5 之后偏好明显提高，更大的值之间差别不大（论文 §5.3.2）。论文没有写出基准像素数；它的低分辨率预训练在 $`256^2`$ 上，按这个基准代公式是 $`r=4`$。
- FLUX 一类模型（2024，diffusers 实现的默认配置）让平移系数随 token 数变化：$`r=e^{\mu}`$，$`\mu`$ 在 256 个 token 时取 0.5、4096 个 token 时取 1.15，中间线性插值，对应 $`r`$ 从 1.65 到 3.16。代码里的写法 $`u'=e^\mu/(e^\mu+1/u-1)`$ 上下同乘 $`u`$ 就是 §2.2 的公式（$`r=e^\mu`$）。

潜空间里相邻元素的相关性比像素弱（VAE 已去掉一部分冗余），可用的平均增益小于 $`r^2`$，这是经验值偏小的一个原因。

**为什么不改网络输入的缩放。** Chen（2023）的做法是把输入写成 $`x_u=\sqrt{\gamma_u}\,b\,x_0+\sqrt{1-\gamma_u}\,\epsilon`$，$`b\lt 1`$ 缩小信号（论文在 $`256^2`$ 取 0.5，$`1024^2`$ 取 0.1）。SNR 变为 $`b^2\gamma_u/(1-\gamma_u)`$，等于把 $`\ell`$ 平移 $`2\log b`$，与本节是同一个操作（练习 1）。缩放后 $`x_u`$ 的方差不再是 1，Chen 在送入网络前再除以标准差；直接平移日程没有这一步。

**不平移会怎样。** 训练样本集中在全局结构已经确定的噪声水平上，网络主要学到“给定布局补细节”。采样时，决定布局的只有开头极少几步，生成的图局部质感好而整体构图差、物体重复或残缺。simple diffusion 的摘要列出四项发现，第一项就是日程要随分辨率调整。

**与零终端 SNR 的关系。** 平移把噪声端的 $`\ell`$ 也往下压，终端泄漏 $`S_TD`$（08 章 §6.3）随之减小。两个修正方向一致，来源相同：都是“对许多像素取平均后噪声被压低”。

**推导起点：** $`r^2S_d(u)=S_{d_0}(u)`$；线性路径上 $`\sqrt S=(1-u)/u`$。

## 3. 级联扩散与噪声条件增强

### 3.1 级联：把一个难问题拆成几个条件生成问题

设 $`x`$ 是高分辨率图像，$`c=A_rx`$ 是它的低分辨率版本。$`c`$ 由 $`x`$ 唯一确定，所以

```math
p(x)=p(x,c)=p(c)\,p(x\mid c).
```

级联扩散（cascaded diffusion）用两个独立的扩散模型分别拟合两个因子：**基础模型**生成 $`c`$，**超分模型**以 $`c`$ 为条件生成 $`x`$（把上采样后的 $`c`$ 与带噪的 $`x_u`$ 按通道拼接送入网络）。多级时继续拆，例如 Cascaded Diffusion Models（CDM，Ho et al., 2021）的 $`32\to64\to256`$，Imagen（Saharia et al., 2022）的 $`64\to256\to1024`$。

这样拆的收益：

- **全局结构在低分辨率上决定。** 基础模型的 token 少，可以放开用全局注意力和大网络，日程也不需要平移。
- **超分是局部问题。** 给定低分辨率图，高频细节主要取决于邻域，超分网络可以以卷积为主、在随机裁剪的小块上训练、推理时全卷积地作用到整图。
- **各级独立训练**，可以分别调参、并行开发。

代价是下面这个问题。

### 3.2 问题：训练时的条件来自数据，测试时来自模型

超分模型训练时拿到的是 $`(c,x)`$ 真实配对，$`c=A_rx`$ 精确成立。于是它学到的策略是完全信任 $`c`$：输出的低频部分照抄条件。测试时条件换成基础模型的样本 $`\hat c`$，它的分布 $`\hat q`$ 与真实低分辨率分布 $`q`$ 有差距（轻微的伪影、过平滑、统计量偏移）。超分模型没见过这样的输入，而且会把 $`\hat c`$ 的错误原样带进高分辨率输出，甚至放大。这是自回归模型里的曝光偏差（exposure bias）在级联结构中的版本，级数越多累积越严重。

### 3.3 推导：给条件加噪，缩小两种分布的差距

**做法（conditioning augmentation）。** 训练时不给超分模型干净的 $`c`$，而给加噪版本，并把噪声强度也作为条件告诉网络：

```math
c_s=c+\kappa\,\xi,\qquad \xi\sim\mathcal N(0,I).
```

（写成 VE 形式；VP 形式 $`\alpha_sc+\sigma_s\xi`$ 除以 $`\alpha_s`$ 后就是它，$`\kappa=\sigma_s/\alpha_s`$。）超分模型学习 $`p(x\mid c_s,\kappa)`$。测试时把基础模型的样本**同样加噪**后再送入：$`\hat c_s=\hat c+\kappa\xi`$。

**结论一：加噪后的两个分布更接近。** 记 $`q_s`$、$`\hat q_s`$ 为 $`c_s`$、$`\hat c_s`$ 的分布，则 $`\mathrm{KL}(\hat q_s\Vert q_s)\le\mathrm{KL}(\hat q\Vert q)`$。

证明用 KL 的链式法则，把联合分布 $`(c,c_s)`$ 的 KL 按两种顺序拆开。先按“$`c`$，再 $`c_s\mid c`$”拆：两边的加噪通道相同，条件分布的 KL 为零，

```math
\mathrm{KL}\big(\hat q(c,c_s)\,\Vert\,q(c,c_s)\big)=\mathrm{KL}(\hat q\Vert q)+0 .
```

再按“$`c_s`$，再 $`c\mid c_s`$”拆：

```math
\mathrm{KL}\big(\hat q(c,c_s)\,\Vert\,q(c,c_s)\big)=\mathrm{KL}(\hat q_s\Vert q_s)+\mathbb E_{\hat q_s}\,\mathrm{KL}\big(\hat q(c\mid c_s)\,\Vert\,q(c\mid c_s)\big)\ \ge\ \mathrm{KL}(\hat q_s\Vert q_s).
```

不等号用到 KL 非负。两式左边相同，结论成立。这就是数据处理不等式：两个分布过同一个噪声通道后不会更容易区分。$`\kappa`$ 越大差距越小，$`\kappa\to\infty`$ 时两者都成了纯噪声，差距为零。这和扩散模型自身“加噪后任何分布都趋于同一个高斯”是同一个事实。

**结论二：一个可以算到底的高斯例子。** 取一维的粗分量，真实分布 $`c\sim\mathcal N(0,1)`$。基础模型有偏差，输出 $`\hat c\sim\mathcal N(0,s_b^2)`$，$`s_b\ne1`$。超分模型是理想的：它学到了真实数据上的 $`p(x\mid c_s)`$，其中隐含着粗分量的后验 $`p(c\mid c_s)`$。

*后验。* 先验 $`\mathcal N(0,1)`$，似然 $`c_s\mid c\sim\mathcal N(c,\kappa^2)`$。高斯共轭：精度相加得 $`1+1/\kappa^2`$，均值是精度加权平均，

```math
p(c\mid c_s)=\mathcal N\Big(\frac{c_s}{1+\kappa^2},\ \frac{\kappa^2}{1+\kappa^2}\Big).
```

*测试时的输出。* 输入 $`\hat c_s=\hat c+\kappa\xi`$，方差 $`s_b^2+\kappa^2`$。超分输出的粗分量 $`c'`$ 从上面的后验采样，其方差等于“后验均值的方差”加“后验方差”（全方差公式）：

```math
\mathop{\mathrm{Var}}\nolimits(c')=\frac{s_b^2+\kappa^2}{(1+\kappa^2)^2}+\frac{\kappa^2}{1+\kappa^2}=\frac{s_b^2+\kappa^2+\kappa^2(1+\kappa^2)}{(1+\kappa^2)^2}=1+\frac{s_b^2-1}{(1+\kappa^2)^2}.
```

最后一步用 $`\kappa^2+\kappa^2(1+\kappa^2)=(1+\kappa^2)^2-1`$。

**读法：** 正确的方差是 1。$`\kappa=0`$（不增强）时超分照抄 $`\hat c`$，误差 $`s_b^2-1`$ 原样保留；加噪后误差乘上 $`(1+\kappa^2)^{-2}`$，$`\kappa=1`$ 时只剩四分之一。同样的计算给出：均值偏移按 $`(1+\kappa^2)^{-1}`$ 收缩（练习 3）。机制是：条件带噪时，理想的超分模型不再照抄条件，而是按数据先验对粗分量做一次后验采样，把输入往真实分布拉回去。

**代价**也在同一个式子里：输出粗分量的方差中有 $`\kappa^2/(1+\kappa^2)`$ 的比例是超分级自己生成的，与基础模型的样本无关。$`\kappa`$ 越大，超分级越接近一个无条件的高分辨率生成模型，任务越难，输出与低分辨率样本（以及它所遵循的文本条件）的一致性越弱。

![四幅图。前三幅是粗分量 c 与细节分量 h 的散点：真实数据是相关系数 0.8 的单位方差椭圆；不加噪增强的级联输出沿 c 方向明显拉长，粗分量方差 2.22；增强强度为 1 的级联输出接近真实数据，粗分量方差 1.29。第四幅是粗分量方差误差随增强强度的曲线：基础模型标准差为 1.5、1.2、0.7 时初始误差分别是 1.25、0.44、0.51，三条曲线都按一加强度平方的负二次方下降，强度为 1 时降到四分之一，强度为 2 时降到二十五分之一；虚线是超分级自己生成的粗分量方差占比，从 0 单调升到强度 3 处的 0.9](../assets/book13-cascade-mismatch.png)

图中 $`s_b=1.5`$：理论方差 $`\kappa=0`$ 时 2.25、$`\kappa=1`$ 时 1.31，4000 个样本的实测是 2.22 与 1.29。细节分量 $`h`$ 由超分模型按真实的条件分布 $`p(h\mid c')`$ 生成，所以粗分量对了，联合分布就对了。

### 3.4 代码

```python
import numpy as np

rng = np.random.default_rng(0)
n, s_b, kappa = 200_000, 1.5, 1.0
c_hat = s_b * rng.standard_normal(n)                       # 基础模型的样本 ĉ，方差偏大
c_s = c_hat + kappa * rng.standard_normal(n)               # 测试时同样加噪：ĉ_s = ĉ + κξ
mean, var = c_s / (1 + kappa**2), kappa**2 / (1 + kappa**2)        # 后验 p(c | c_s)
c_out = mean + np.sqrt(var) * rng.standard_normal(n)       # 理想超分输出的粗分量 c'
print(c_out.var(), 1 + (s_b**2 - 1) / (1 + kappa**2) ** 2)         # 约 1.31, 1.3125
```

### 3.5 两种实现：截断与不截断

CDM 在低分辨率级（$`32\to64`$）用高斯噪声增强，并区分两种用法：

- **截断（truncated）：** 基础模型的反向过程不跑到底，停在第 $`s`$ 步，把带噪的 $`z_s`$ 直接交给超分模型。超分模型训练时的条件就是真实低分辨率图的第 $`s`$ 步加噪版本。省掉基础模型的最后 $`s`$ 步。
- **不截断（non-truncated）：** 基础模型跑到底得到 $`\hat c`$，再用正向过程重新加噪到第 $`s`$ 步。超分模型以 $`s`$ 为条件、对所有 $`s`$ 摊销训练，因此 $`s`$ 可以在推理时搜索，不用重训。

两种用法训练出的是同一个超分模型，区别只在采样时带噪条件从哪里来。高分辨率级（$`128`$、$`256`$）上 CDM 改用高斯模糊做增强。Imagen（2022）把不截断的做法称为 noise conditioning augmentation，用在两级超分上：训练时增强强度 `aug_level` 在 $`[0,1]`$ 上随机抽取并作为条件输入，推理时扫描取最好的值。

### 3.6 设计取舍

- **增强强度：** 太小，失配留着；太大，超分级丢掉基础模型的信息。Imagen 的两级超分都用条件增强，论文称它对生成高保真图像是关键的（§2.4）。
- **级联对比潜空间扩散：** 两者都把“全局结构”放到低维空间里生成。区别在第二阶段：级联的超分是另一个扩散模型（多步、可生成细节），潜空间扩散的解码器是一次前向的确定性网络。潜空间路线的工程更简单，成为 2022 年之后的主流；级联在视频里仍然常见（[17 章](17-video-diffusion.md)的时间与空间超分）。
- **级联对比端到端高分辨率模型：** 级联有多个模型、多套采样超参，误差逐级传递。§2 的日程平移和 §4 的多尺度联合，目标都是用一个模型取代级联。

**推导起点：** $`p(x)=p(c)p(x\mid c)`$；高斯先验乘高斯似然；$`(c,c_s)`$ 联合 KL 的两种拆法。

## 4. 多尺度联合训练

### 4.1 推导：多尺度损失是按频带重新加权

simple diffusion 在平移日程之外，还加了一个多尺度损失（论文 §3.2，以 32 为最粗分辨率）。记 $`e=\epsilon-\epsilon_\theta\in\mathbb R^{d\times d}`$ 为噪声预测误差，$`D^{s}`$ 为把 $`d\times d`$ 平均池化到 $`s\times s`$ 的算子（池化倍数 $`k=d/s`$）。分辨率 $`s`$ 上的损失是池化后误差的逐像素均方：

```math
L^{s\times s}=\frac{1}{s^2}\big\Vert D^{s}e\big\Vert^2,\qquad \tilde L=\sum_{s\in\{32,64,\ldots,d\}}\frac{1}{s}\,L^{s\times s}.
```

**第一步：池化损失是一个正交投影的范数。** 记 $`P_s`$ 为“把每个 $`k\times k`$ 块替换成块均值”的算子，输出仍是 $`d\times d`$。它是到“块内取常数的图像”这个子空间 $`V_s`$ 的正交投影。$`P_se`$ 把 $`D^se`$ 的每个元素复制了 $`k^2`$ 份，所以 $`\Vert P_se\Vert^2=k^2\Vert D^se\Vert^2`$，

```math
L^{s\times s}=\frac{1}{s^2k^2}\Vert P_se\Vert^2=\frac{1}{d^2}\Vert P_se\Vert^2 .
```

**第二步：子空间嵌套，误差按频带正交分解。** 粗块内取常数的图像，在细块内也取常数，所以 $`V_{32}\subset V_{64}\subset\cdots\subset V_d=\mathbb R^{d\times d}`$。定义频带分量 $`e_{32}=P_{32}e`$，$`e_{b}=P_be-P_{b/2}e`$（$`b=64,\ldots,d`$）。嵌套子空间的相邻投影之差两两正交，于是

```math
\Vert P_se\Vert^2=\sum_{b\le s}\Vert e_b\Vert^2 .
```

（这是 Haar 小波的多分辨率分解，$`e_b`$ 是第 $`b`$ 层的细节系数。）

**第三步：交换求和顺序。**

```math
\tilde L=\frac{1}{d^2}\sum_{s}\frac{1}{s}\sum_{b\le s}\Vert e_b\Vert^2=\frac{1}{d^2}\sum_{b}\Big(\sum_{s\ge b}\frac{1}{s}\Big)\Vert e_b\Vert^2 .
```

**读法：** 频带 $`b`$ 的权重是所有不低于 $`b`$ 的分辨率的权重之和。最粗的频带出现在每一项里，权重最大。$`d=256`$ 时，四个频带（32 及以下、64、128、256）的权重是 $`\frac{15}{256}:\frac{7}{256}:\frac{3}{256}:\frac{1}{256}=15:7:3:1`$。普通的 $`\epsilon`$ 损失对各频带等权（只有 $`s=d`$ 一项）。

这是 08 章“损失权重”旋钮的空间频率版本：08 章按噪声水平加权，这里按频带加权。两者相关：低频误差主要出现在高噪声水平，所以多尺度损失的效果与“把权重移向高噪声”部分重叠。它与日程平移是两个可以叠加的旋钮，论文 §5.1 分别给出了消融：多尺度损失在 $`512^2`$ 上把 FID 从 4.85 降到 4.30，在 $`256^2`$ 上没有帮助（3.76 变为 4.00，表 6）。分辨率越高，$`\epsilon`$ 损失里低频占的份额越小，重新加权才越有用。

```python
import numpy as np

d, sizes = 16, [2, 4, 8, 16]
e = np.random.default_rng(0).standard_normal((d, d))                    # 误差 e
D = lambda e, s: e.reshape(s, d // s, s, d // s).mean(axis=(1, 3))      # 池化 D^s
P = lambda e, s: np.kron(D(e, s), np.ones((d // s, d // s)))            # 投影 P_s
lhs = sum((D(e, s) ** 2).mean() / s for s in sizes)                     # Σ_s L^{s×s}/s
bands = [P(e, 2)] + [P(e, b) - P(e, b // 2) for b in sizes[1:]]         # 频带 e_b
weights = [sum(1 / s for s in sizes if s >= b) for b in sizes]          # Σ_{s≥b} 1/s
rhs = sum(w * (eb**2).sum() for w, eb in zip(weights, bands)) / d**2
print(lhs, rhs)                                                         # 两者相等
```

### 4.2 Matryoshka：把各分辨率一起扩散

simple diffusion 只在损失里引入多尺度，网络的输入输出仍是单一分辨率。Matryoshka Diffusion Models（MDM，Gu et al., 2023）更进一步，把 $`R`$ 个分辨率的带噪图像作为一个整体来扩散：

```math
z_u=\big[z_u^1,\ldots,z_u^R\big],\qquad z_u^r=\alpha_u^r\,D^r(x)+\sigma_u^r\,\epsilon^r ,
```

其中 $`D^r`$ 是下采样到第 $`r`$ 级分辨率（$`D^R(x)=x`$；这里的上标 $`r`$ 是级别编号），每级有自己的日程 $`(\alpha_u^r,\sigma_u^r)`$，按分辨率平移（§2）；各级噪声独立采样。一个网络同时输入所有 $`z_u^r`$、同时输出各级的去噪结果，损失是各级去噪误差的加权和。

三个设计与前面各节一一对应：

- **各级日程按分辨率平移。** 由 §1.2，高分辨率流池化到低分辨率后的粗尺度 SNR 比名义值高；让高分辨率流的日程多平移一些，各级在同一 $`u`$ 上携带的粗尺度信息量才相当。
- **嵌套 U-Net（NestedUNet）。** 低分辨率的 U-Net 整个嵌在高分辨率 U-Net 的中间层里，共享特征；大部分参数和计算放在最内层处理 $`64\times64`$ 的那个 U-Net 里，自注意力集中在它内部 $`16\times16`$ 的特征图上。这与级联的算力分配相同：全局结构在低分辨率上算。
- **联合去噪没有曝光偏差。** 各级在每个时间步同时去噪，高分辨率流看到的始终是同一时刻的带噪低分辨率流，训练与采样时一致。这对应 §3 的问题：级联在阶段之间传递干净样本，MDM 在每一步交换带噪状态。

训练按分辨率渐进：先只训最低分辨率，再逐级加入更高的分辨率（progressive training）。MDM 用这套做法在像素空间训练到 $`1024^2`$ 的单一模型（2023）。

### 4.3 四条路线对照

| | 级联（§3） | 潜空间（11 章） | 平移日程的单模型（§2） | 多尺度联合（§4.2） |
| --- | --- | --- | --- | --- |
| 模型个数 | 每级一个 | 自编码器 + 一个扩散模型 | 一个 | 一个 |
| 全局结构在哪里决定 | 基础模型 | 低维潜空间 | 高噪声时段 | 低分辨率流 |
| 阶段间失配 | 有，靠条件增强缓解 | 解码器不引入采样失配，重建误差是上限 | 无 | 无 |
| 高分辨率算力 | 超分级以卷积为主 | 解码器一次前向 | 靠网络设计（见下） | 外层只放少量参数 |

simple diffusion 的网络设计是这张表最后一行的例子：网络第一步就把输入下采样（小波变换或带步长的卷积），最后一步再上采样，避开最高分辨率的特征图；加大模型时只加 $`16\times16`$ 这一级的层数，U-ViT 变体在这一级换成一个大 Transformer（论文 §3.3、§3.5）。这和“patch 化后在 token 上算”（12 章）是同一个想法。

**推导起点：** $`\Vert D^se\Vert^2=\Vert P_se\Vert^2/k^2`$；嵌套子空间的正交分解。

## 5. 分块生成与重叠融合

### 5.1 问题

手里有一个只在 $`w\times w`$（比如潜空间 $`64\times64`$）上训练过的模型，想生成更大的画布（比如 $`64\times576`$ 的全景图），不重新训练。最直接的办法是把画布切成不重叠的块各自生成，结果是块与块之间互不相干，接缝处不连续。让相邻块重叠可以传递信息，但重叠区域上每个块给出的去噪结果不同，需要一个规则把它们合成一个画布状态。

### 5.2 推导：融合步是最小二乘，解是逐像素平均

记画布在时间 $`u`$ 的状态为 $`J_u\in\mathbb R^{L}`$（展平后长度 $`L`$）。第 $`i`$ 个窗口用裁剪算子 $`R_i\in\{0,1\}^{w^2\times L}`$ 取出画布的一部分（每行只有一个 1）。对每个窗口独立地用参考模型走一步去噪，从 $`u`$ 到 $`u'\lt u`$：

```math
y_i=\Phi\big(R_iJ_u\big)\in\mathbb R^{w^2}.
```

要找新的画布 $`J_{u'}`$，使它在每个窗口里的内容尽量接近该窗口自己的去噪结果。MultiDiffusion（Bar-Tal et al., 2023）把这写成加权最小二乘：

```math
J_{u'}=\arg\min_J\ \sum_i\big(R_iJ-y_i\big)^\top\Omega_i\big(R_iJ-y_i\big),
```

$`\Omega_i`$ 是非负对角矩阵，对角元 $`\omega_i(p)`$ 是窗口 $`i`$ 在其内部位置上的权重。

**第一步：对 $`J`$ 求梯度并令其为零。** 目标是 $`J`$ 的二次函数，

```math
\sum_iR_i^\top\Omega_i\big(R_iJ-y_i\big)=0\quad\Longrightarrow\quad\Big(\sum_iR_i^\top\Omega_iR_i\Big)J=\sum_iR_i^\top\Omega_i\,y_i .
```

**第二步：左边的矩阵是对角的。** $`R_i`$ 只做坐标选取，$`R_i^\top\Omega_iR_i`$ 是 $`L\times L`$ 对角矩阵：画布位置 $`p`$ 落在窗口 $`i`$ 内时对角元为 $`\omega_i(p)`$，否则为 0。右边的 $`R_i^\top\Omega_iy_i`$ 是把加权后的 $`y_i`$ 贴回画布原位置。方程组按像素解耦：

```math
J_{u'}(p)=\frac{\sum_{i\ni p}\omega_i(p)\,y_i(p)}{\sum_{i\ni p}\omega_i(p)} .
```

$`i\ni p`$ 表示覆盖位置 $`p`$ 的窗口，$`y_i(p)`$ 是窗口 $`i`$ 的结果在该位置的值。权重全取 1 时，**融合后的画布是覆盖每个像素的各窗口结果的算术平均**。只被一个窗口覆盖的像素直接取该窗口的结果。

**融合步等价于什么。** DDIM 一步是 $`x_{u'}=\alpha_{u'}\hat x_0+\sigma_{u'}\hat\epsilon`$，其中 $`\hat\epsilon=(x_u-\alpha_u\hat x_0)/\sigma_u`$（[09 章](09-samplers.md)）。代入后它对当前状态和去噪估计都是线性的：$`y_i=a\,R_iJ_u+b\,\hat x_{0,i}`$，$`a=\sigma_{u'}/\sigma_u`$，$`b=\alpha_{u'}-\alpha_u\sigma_{u'}/\sigma_u`$，系数只依赖 $`(u,u')`$，对所有窗口相同。把它代入权重全为 1 的平均，并用 $`R_iJ_u`$ 在位置 $`p`$ 的值就是 $`J_u(p)`$：

```math
J_{u'}(p)=a\,J_u(p)+b\cdot\frac{1}{\lvert\{i\ni p\}\rvert}\sum_{i\ni p}\hat x_{0,i}(p).
```

所以融合步就是在整个画布上走一步 DDIM，其中去噪器换成了“各窗口去噪结果的逐像素平均”。MultiDiffusion 没有引入新的概率模型，它定义了一个由小模型拼出的大画布去噪器。

**随机采样器的一个陷阱：** 每步新加的噪声必须在画布上采一次、各窗口共享。若各窗口独立加噪再平均，被 $`k`$ 个窗口覆盖的像素上噪声方差只剩 $`1/k`$，结果发糊（练习 4）。

### 5.3 一维实验

把“图像”换成一维高斯过程样本（RBF 核，相关长度 5 个采样点），窗口长 32。这个数据分布的去噪器有闭式解，不需要训练：$`\hat x_0=\alpha K(\alpha^2K+\sigma^2I)^{-1}x_u`$，$`K`$ 是窗口上的核矩阵。在长度 96 的画布上用 50 步 DDIM 生成，比较三种窗口步长：

![三幅图。左图是三块不重叠窗口各自去噪生成的一维信号，在位置 32 和 64 两条虚线处出现明显的跳变。中图是步长 8 的重叠窗口每步逐像素平均生成的信号，整条曲线平滑，虚线处没有跳变。右图是 300 次采样的统计：相邻采样点差的平均绝对值，不重叠时在窗口边界处为 1.13、其余位置为 0.15；步长 16 时边界处 0.26、其余 0.16；步长 8 时边界处 0.17、其余 0.16](../assets/book13-multidiffusion.png)

不重叠时边界处的跳变是其他位置的 7.5 倍；步长 8 时两者几乎相同（0.169 与 0.160）。数字来自 `scripts/figures/book13_figures.py`（固定种子，300 次采样）。

### 5.4 代码

```python
import numpy as np

rng = np.random.default_rng(0)
L, w, stride = 12, 6, 3
starts = range(0, L - w + 1, stride)
y = {s: rng.standard_normal(w) for s in starts}              # y_i：各窗口自己的去噪结果
acc, cnt = np.zeros(L), np.zeros(L)
for s in starts:
    acc[s:s + w] += y[s]                                     # R_iᵀ y_i：贴回画布
    cnt[s:s + w] += 1                                        # R_iᵀ R_i 的对角元
J = acc / cnt                                                # 逐像素平均
loss = lambda J: sum(((J[s:s + w] - y[s]) ** 2).sum() for s in starts)
print(loss(J) < min(loss(J + 1e-3 * rng.standard_normal(L)) for _ in range(1000)))   # True
```

最后一行检查：对平均解做 1000 次随机扰动，目标值都更大。

### 5.5 设计取舍

- **适用条件：没有比窗口更大的结构。** 每个窗口的去噪器只看得到 $`w`$ 范围内的内容。全景风景、纹理、长条横幅没有超过窗口尺度的全局结构，分块融合效果好。把它用来生成 $`4\times`$ 边长的单个物体，会得到物体重复：每个窗口都想画一个完整的主体。要有全局结构，需要另给全局信息，例如先生成低分辨率图再分块细化（回到 §3 的级联思路，DemoFusion 一类方法）。
- **重叠越多越平滑，也越贵。** MultiDiffusion 的全景设置是 $`64\times64`$ 的潜变量窗口、步长 8（论文附录 B.1；$`512\times4608`$ 像素的全景见 §5.1）。$`64\times576`$ 的画布需要 $`(576-64)/8+1=65`$ 个窗口，而不重叠只要 9 个，每步计算量是 7 倍多。
- **平均会抹平差异。** 重叠区域里各窗口的预测若分歧很大，平均值是一个谁也不满意的模糊结果。分歧在高噪声阶段最大，但那时的去噪估计本来就模糊；随着共享的画布状态收敛，分歧减小。
- **权重的其他用法。** 把 $`\Omega_i`$ 取成区域掩码，各窗口换成“同一画布、不同文本提示”，同一个公式就给出按区域控制内容的生成（论文 §4.2）。

**推导起点：** $`\min_J\sum_i\Vert R_iJ-y_i\Vert^2`$，$`R_i^\top R_i`$ 是对角矩阵。

## 6. 注意力的平方成本与 FlashAttention

本节起 $`d`$ 表示网络宽度（各头宽度之和），$`d_h`$ 表示单头宽度，$`N`$ 是 token 数；像素边长不再用 $`d`$。

### 6.1 token 数与三种平方

图像边长 $`H`$，自编码器下采样倍数 $`F`$，patch 边长 $`P`$，token 数

```math
N=\Big(\frac{H}{FP}\Big)^2 .
```

一层 Transformer 的 FLOPs（一次乘加计 2）：注意力 $`F_{\mathrm{attn}}=4N^2d`$（分数矩阵 $`QK^\top`$ 与“权重矩阵乘 $`V`$”各 $`2N^2d`$），线性部分 $`F_{\mathrm{lin}}=24Nd^2`$（QKV 与输出投影 $`4d^2`$、4 倍宽 MLP $`8d^2`$，每个 token 乘 2）。这就是 [12 章 §5.2](12-architectures.md) 的 $`24Ld^2+4L^2d`$，那里 token 数记作 $`L`$。两者之比

```math
\frac{F_{\mathrm{attn}}}{F_{\mathrm{lin}}}=\frac{N}{6d}.
```

（理论分析，忽略归一化与 softmax。）$`N\lt 6d`$ 时注意力不是主要矛盾。下表把几个模型的 $`N`$ 与 $`d`$ 代进这个通用块（softmax 注意力、4 倍宽 MLP）；各模型的实际块与它有出入（Sana 用线性注意力，Wan 的 MLP 宽 13824、约 2.7 倍，并带交叉注意力），表只用来看量级：

| 设置 | $`N`$ | 宽度 $`d`$ | $`N/(6d)`$ | 注意力占一层 FLOPs |
| --- | --- | --- | --- | --- |
| $`1024^2`$，F32、P1（Sana-0.6B 的宽度） | 1024 | 1152 | 0.15 | 13% |
| $`1024^2`$，F8、P2，加 512 个文本 token（FLUX 的宽度） | 4608 | 3072 | 0.25 | 20% |
| $`4096^2`$，F8、P2 | 65,536 | 3072 | 3.6 | 78% |
| 视频：81 帧 $`720\times1280`$，时间压缩 4、空间 F8、P2（Wan 14B 的宽度） | 75,600 | 5120 | 2.5 | 71% |

视频一行的 token 数：时间上 $`1+80/4=21`$ 个潜帧，空间上 $`720/16\times1280/16=45\times80`$，$`21\times45\times80=75{,}600`$。

除了 FLOPs 的 $`N^2`$，还有两个 $`N^2`$：显式存下 $`N\times N`$ 分数矩阵的**内存**，以及读写它的**访存量**。$`4096^2`$、F8P2 时，单个头的分数矩阵是 $`65536^2\approx4.3\times10^9`$ 个元素，fp16 下 8 GiB，16 个头 128 GiB（下图左）。高分辨率下先撞上的是这两个，FlashAttention 解决的正是它们。

![三幅图。左图是 16 个头的 N 乘 N 分数矩阵以 fp16 存储所需的内存随图像边长的变化，双对数坐标：F8 潜空间 patch 2 在边长 1024 时 0.5 GiB、2048 时 8 GiB、4096 时 128 GiB，超过 80 GB 显存线；F32 patch 1 在 4096 时 8 GiB；F64 patch 1 在 4096 时 0.5 GiB。中图是头宽 64 时 HBM 读写元素个数随 token 数的变化：标准实现按 4 N 平方增长；分块实现在 SRAM 容量为一万个元素时与标准实现几乎重合，十万时低约 7 倍，一百万时低约 30 倍；虚线是只读写输入输出的下限 4Nd_h。右图是注意力占一层 FLOPs 的比例随 token 数的变化：宽度 1152、3072、5120 的 softmax 注意力曲线都是 S 形，在 token 数等于 6 倍宽度处过 0.5；线性注意力是一条约 0.14 的水平线；竖线标出 1024、4096 和 75600 三个 token 数](../assets/book13-attention-io.png)

### 6.2 硬件模型：慢的大内存，快的小缓存

GPU 有两级存储：HBM（显存）和片上 SRAM。FlashAttention 论文 §2.1 给的 A100 数字：HBM 40–80 GB、带宽 1.5–2.0 TB/s；SRAM 每个流处理器 192 KB（共 108 个）、带宽约 19 TB/s，快一个量级。计算发生在 SRAM 里的数据上；数据不在 SRAM 时要从 HBM 读，结果要写回 HBM。注意力这类算子的运行时间主要花在 HBM 读写上，矩阵乘本身不是瓶颈。于是优化目标从 FLOPs 换成 **HBM 访问的元素个数**。设 SRAM 能装 $`M`$ 个元素。

**标准实现**分三步，每步是一个独立的 kernel：

1. 读 $`Q,K`$，算分数矩阵 $`A=QK^\top/\sqrt{d_h}`$，把 $`N\times N`$ 的 $`A`$ **写回 HBM**；
2. 读 $`A`$，算注意力权重矩阵 $`\Pi=\mathrm{softmax}(A)`$（逐行），**写回 HBM**；
3. 读 $`\Pi,V`$，算 $`O=\Pi V`$，写回。

（论文把这两个矩阵记作 $`S`$、$`P`$；本书的 $`S`$ 是信噪比，所以改写成 $`A`$、$`\Pi`$。）$`A`$ 与 $`\Pi`$ 各写一次读一次，共 $`4N^2`$；$`Q,K,V,O`$ 各一次，共 $`4Nd_h`$。总量 $`\Theta(Nd_h+N^2)`$，同时占用 $`\Theta(N^2)`$ 的显存。

要消掉 $`N^2`$，就不能让 $`A`$ 和 $`\Pi`$ 离开 SRAM：把三步融合成一个 kernel，每次只处理 SRAM 装得下的一小块。障碍是 softmax 的分母要对整行求和，而一次只能看到一行里的一小段。

### 6.3 推导：online softmax 的精确递推

固定一个查询，分数 $`s_j=q\cdot k_j/\sqrt{d_h}`$，输出 $`o=\sum_je^{s_j}v_j\big/\sum_je^{s_j}`$。对已经处理过的 key 集合 $`T`$，维护三个量：

```math
m_T=\max_{j\in T}s_j,\qquad w_T=\sum_{j\in T}e^{s_j-m_T},\qquad \tilde o_T=\sum_{j\in T}e^{s_j-m_T}\,v_j .
```

（FlashAttention 论文把 $`w`$ 记作 $`\ell`$，本书的 $`\ell`$ 已用于对数信噪比。）比值 $`\tilde o_T/w_T`$ 中 $`e^{-m_T}`$ 约掉，正是只在 $`T`$ 上做 softmax 的输出。

读入新的一块 $`J`$。令 $`m'=\max\big(m_T,\max_{j\in J}s_j\big)`$。旧的和式里每一项的参考点要从 $`m_T`$ 换到 $`m'`$，用到的唯一事实是指数的加法性质：

```math
e^{s_j-m'}=e^{m_T-m'}\cdot e^{s_j-m_T}.
```

因子 $`e^{m_T-m'}`$ 与 $`j`$ 无关，可以提到求和号外面，所以

```math
w'=e^{m_T-m'}\,w_T+\sum_{j\in J}e^{s_j-m'},\qquad \tilde o'=e^{m_T-m'}\,\tilde o_T+\sum_{j\in J}e^{s_j-m'}\,v_j .
```

右边恰好等于在 $`T\cup J`$ 上按定义重算的 $`(w,\tilde o)`$。对块数归纳，处理完全部 key 后 $`o=\tilde o/w`$ 与一次性 softmax **完全相等**，只差浮点舍入。

两点直觉：

- **状态是充分统计量。** 一行 softmax 注意力的全部信息压在 $`(m,w,\tilde o)`$ 里，大小是 $`d_h+2`$，与 $`N`$ 无关。$`N^2`$ 大小的中间结果因此不必存在。
- **减去运行最大值是为了数值稳定。** 每个指数的自变量 $`s_j-m'\le0`$，不会上溢。

### 6.4 推导：HBM 访问量 $`\Theta(N^2d_h^2/M)`$

FlashAttention（Dao et al., 2022）的前向算法：把 $`K,V`$ 切成每块 $`B_c`$ 行，把 $`Q`$（以及输出 $`O`$ 和状态）切成每块 $`B_r`$ 行。外层循环遍历 $`K,V`$ 的块，内层循环遍历 $`Q`$ 的块；每对块在 SRAM 里算出 $`B_r\times B_c`$ 的分数、按 §6.3 更新该 $`Q`$ 块的状态并写回 HBM（论文 Algorithm 1）。记 HBM 访问的元素个数为 $`\mathcal A`$。下面的 $`\Theta`$ 结论是论文的定理 2，推导步骤与论文附录 C 相同；带具体常数的计数（$`2Nd_h`$、$`3Nd_h`$、$`4N^2`$）是本章按 Algorithm 0 与 Algorithm 1 的读写语句数出来的，论文没有给常数。

**第一步：数访问量。** $`K,V`$ 的每个元素只读一次，共 $`2Nd_h`$。外层每走一块，就要把整个 $`Q`$ 读一遍、把整个 $`O`$ 读出再写回，共 $`3Nd_h`$（状态 $`m,w`$ 只有 $`2N`$，忽略）。外层共 $`T_c=N/B_c`$ 块：

```math
\mathcal A\approx2Nd_h+3Nd_h\,T_c=\Theta\big(Nd_h\,T_c\big).
```

**第二步：块能取多大。** 一块 $`K_j,V_j`$ 要装进 SRAM：$`B_cd_h=O(M)`$。一块 $`Q_i,O_i`$ 同理：$`B_rd_h=O(M)`$。分数块也要装下：$`B_rB_c=O(M)`$。访问量只依赖 $`T_c`$，所以把 $`B_c`$ 取到最大，

```math
B_c=\Theta\Big(\frac{M}{d_h}\Big),\qquad B_r=\Theta\Big(\min\Big(\frac{M}{d_h},\frac{M}{B_c}\Big)\Big)=\Theta\big(\min(M/d_h,\ d_h)\big).
```

**第三步：代入。** $`T_c=N/B_c=\Theta(Nd_h/M)`$，

```math
\mathcal A=\Theta\Big(Nd_h\cdot\frac{Nd_h}{M}\Big)=\Theta\Big(\frac{N^2d_h^2}{M}\Big).
```

**读法：** 与标准实现的 $`\Theta(N^2)`$ 相比，比值是 $`d_h^2/M`$。访存量仍然是 $`N`$ 的平方，被压低的是常数：$`N^2`$ 大小的对象不再进出 HBM，剩下的流量是每处理一块 key 就重读一遍 $`Q`$ 和 $`O`$。用上面的计数和论文算法里的 $`B_c=\lceil M/(4d_h)\rceil`$，分块实现约为 $`12N^2d_h^2/M`$，标准实现约为 $`4N^2`$，节省倍数约 $`M/(3d_h^2)`$：$`d_h=64`$、$`M=10^5`$ 时约 8 倍（上图中，$`N=4096`$ 处的计数是 7.4 倍）；$`M=10^4`$ 时 $`M\lt 3d_h^2`$，分块没有访存优势。额外内存从 $`\Theta(N^2)`$ 降到 $`\Theta(N)`$。论文 §3.2 提到 $`M`$ 的典型大小约 100 KB。这个计数只数元素个数，不区分顺序读写与 kernel 启动开销，给出的是量级。

**下界。** 论文的命题 3 说明这个量级在 $`M\in[d_h,Nd_h]`$ 上不能被一致地改进：取 $`M=\Theta(Nd_h)`$，上式变为 $`\Theta(Nd_h)`$，而任何算法至少要把输入读一遍、把输出写一遍，这已经是 $`\Omega(Nd_h)`$。

**反向传播**需要 $`A`$ 和 $`\Pi`$，但它们没有存。做法是只存输出和 $`(m,w)`$，反向时在 SRAM 里按块重算 $`A,\Pi`$（论文 §3.1 的 Recomputation 一段与附录 B）。重算增加了 FLOPs，运行时间仍然下降，因为省下的 HBM 访问更贵。这正是“优化目标是访存量”的直接体现。

### 6.5 代码：分块实现与普通 softmax 注意力对照

```python
import numpy as np

def attention(Q, K, V):                               # 标准实现：显式的 N×N 矩阵
    A = Q @ K.T / np.sqrt(Q.shape[1])                 # 分数矩阵 A
    Pi = np.exp(A - A.max(axis=1, keepdims=True))
    return (Pi / Pi.sum(axis=1, keepdims=True)) @ V   # softmax(A) V

def tiled_attention(Q, K, V, block=16):
    N, dh = Q.shape
    m = np.full((N, 1), -np.inf)                      # 运行最大值 m
    w = np.zeros((N, 1))                              # 归一化和 w
    o = np.zeros((N, V.shape[1]))                     # 未归一化输出 õ
    for j in range(0, K.shape[0], block):             # 外层：K、V 的块
        A = Q @ K[j:j + block].T / np.sqrt(dh)        # 只有一块的分数 s_j
        m_new = np.maximum(m, A.max(axis=1, keepdims=True))          # m'
        scale = np.exp(m - m_new)                     # e^{m - m'}
        E = np.exp(A - m_new)                         # e^{s_j - m'}
        w = scale * w + E.sum(axis=1, keepdims=True)  # w' 的递推
        o = scale * o + E @ V[j:j + block]            # õ' 的递推
        m = m_new
    return o / w

rng = np.random.default_rng(0)
Q, K, V = (rng.standard_normal((100, 32)) for _ in range(3))
print(np.abs(tiled_attention(Q, K, V) - attention(Q, K, V)).max())   # 约 6e-16
```

float64 下两者相差 $`10^{-15}`$ 量级。把 $`Q`$ 放大 300 倍（分数最大约 1100，$`e^{s}`$ 直接计算会上溢），分块结果仍然有限，与标准实现的差仍在 $`10^{-15}`$ 量级。旧实验章的 PyTorch 版本在 float32 下的实测差是 $`1.19\times10^{-6}`$（2026-12-02，macOS arm64，torch 2.6.0 CPU，`python -m genai_study.efficient_attention`，[记录](../chapters/11-efficient-attention.md)）。那一章接着做了块稀疏、离线校准掩码和窗口注意力的 CPU 实验，是本节的动手入口。

### 6.6 FlashAttention 改了什么，没改什么

- **没改 FLOPs。** 仍是 $`4N^2d`$。论文附录 E.5 在 A100 上测到注意力算子相对标准实现快 2–4 倍（batch 8、头宽 64、12 个头），摘要报告 GPT-2 端到端训练快 3 倍；加速来自访存，不来自少算。$`N`$ 再大，平方项还是会成为瓶颈。
- **没改结果。** 精确算法，不是近似；可以无条件替换。这是它成为默认实现的原因：PyTorch 的 `scaled_dot_product_attention` 在 GPU 上走的就是这类融合 kernel。
- **后续版本改的是并行划分。** FlashAttention-2（2023）把前向的循环顺序换成外层遍历 $`Q`$ 块，各 $`Q`$ 块互相独立、可并行，输出只写一次，并减少非矩阵乘的运算；FlashAttention-3（2024）针对 Hopper 架构做异步与低精度。
- **稀疏的入口。** 递推的状态只依赖“访问过哪些块”，与顺序无关。跳过一块，得到的是只在其余 key 上做 softmax 的精确结果。块稀疏注意力因此只需给每个 $`Q`$ 块一张要访问的 $`K`$ 块列表，旧实验章 §3–§7 展开了这条线。

**推导起点：** $`e^{s_j-m'}=e^{m_T-m'}e^{s_j-m_T}`$；每块 $`K`$ 重读一遍 $`Q,O`$，块大小受 $`M`$ 限制。

## 7. 换掉 $`N^2`$，减小 $`N`$：线性注意力与高压缩潜空间

FlashAttention 之后，FLOPs 的 $`4N^2d`$ 还在。剩下两个办法：把注意力换成对 $`N`$ 线性的算子，或者直接减小 $`N`$。Sana（Xie et al., 2024）两个都用了。

### 7.1 推导：线性注意力

把 softmax 注意力写成一般的相似度加权平均：

```math
o_i=\frac{\sum_j\mathrm{sim}(q_i,k_j)\,v_j}{\sum_j\mathrm{sim}(q_i,k_j)},\qquad \mathrm{sim}_{\mathrm{softmax}}(q,k)=e^{q\cdot k/\sqrt{d_h}}.
```

若相似度能写成特征的内积 $`\mathrm{sim}(q,k)=\phi(q)^\top\phi(k)`$，内积对第二个变量线性，可以把 $`\phi(q_i)`$ 提到对 $`j`$ 的求和之外：

```math
o_i=\frac{\phi(q_i)^\top\big(\sum_j\phi(k_j)\,v_j^\top\big)}{\phi(q_i)^\top\big(\sum_j\phi(k_j)\big)} .
```

括号里的两个和与 $`i`$ 无关，只算一次：$`\sum_j\phi(k_j)v_j^\top`$ 是 $`d_h\times d_h`$ 矩阵，花 $`O(Nd_h^2)`$；然后每个查询做一次矩阵-向量乘，共 $`O(Nd_h^2)`$。总成本从 $`O(N^2d_h)`$ 变为 $`O(Nd_h^2)`$，$`N\gt d_h`$ 时更省，而且不产生任何 $`N\times N`$ 的对象。这只是矩阵乘法的结合律：先算 $`\phi(Q)\phi(K)^\top`$ 再乘 $`V`$，还是先算 $`\phi(K)^\top V`$ 再左乘 $`\phi(Q)`$。

Sana 取 $`\phi=\mathrm{ReLU}`$（沿用 EfficientViT）。ReLU 保证相似度非负，权重仍是合法的凸组合系数。

```python
import numpy as np

rng = np.random.default_rng(0)
N, dh = 500, 16
Q, K, V = (rng.standard_normal((N, dh)) for _ in range(3))
phiQ, phiK = np.maximum(Q, 0), np.maximum(K, 0)            # φ = ReLU
A = phiQ @ phiK.T                                          # N×N 相似度，O(N²d)
out_quadratic = (A @ V) / A.sum(axis=1, keepdims=True)
KV = phiK.T @ V                                            # Σ_j φ(k_j) v_jᵀ，d×d，O(Nd²)
ksum = phiK.sum(axis=0)                                    # Σ_j φ(k_j)
out_linear = (phiQ @ KV) / (phiQ @ ksum)[:, None]
print(np.abs(out_quadratic - out_linear).max(), np.linalg.matrix_rank(A))   # 约 6e-16, 16
```

**代价：注意力矩阵的秩不超过 $`d_h`$。** 上面最后一个输出是 16：$`500\times500`$ 的相似度矩阵 $`\phi(Q)\phi(K)^\top`$ 是两个 $`N\times d_h`$ 矩阵的乘积。softmax 的指数核对应无穷维特征，可以让一个查询把几乎全部权重放在单个 key 上；低秩的线性核做不到这么尖锐，注意力分布更平，局部细节的选择性更弱。Sana 的补救是把 MLP 换成带 $`3\times3`$ 深度卷积的 Mix-FFN，由卷积提供局部性；全局信息交换交给线性注意力。这是一个分工：softmax 注意力同时负责“全局混合”和“精确选择”，线性注意力只保留前者。

### 7.2 高压缩潜空间：直接减小 $`N`$

$`N=(H/(FP))^2`$。常见配置 F8、P2 的总下采样是 16；Sana 用 DC-AE 把自编码器做到 F32、通道数 32，patch 取 1，总下采样 32，token 数是前者的四分之一：

| 分辨率 | F8、P2 | F32、P1 |
| --- | --- | --- |
| $`1024^2`$ | 4096 | 1024 |
| $`4096^2`$ | 65,536 | 16,384 |

对 softmax 注意力，$`N`$ 减到四分之一，$`N^2`$ 项减到十六分之一。

**为什么让自编码器压缩，而不是加大 patch。** F8P4 与 F32P1 的 token 数相同。区别在谁来做这 4 倍压缩：patch 化是一层线性投影，把 $`4\times4`$ 个潜变量硬塞进一个 token，扩散模型要自己学会在 token 内部建模这些元素；自编码器是一个深层非线性网络，专门训练来做压缩。Sana 在 $`1024^2`$ 上比较了 token 数相同的三种组合 F8C16P4、F16C32P2、F32C32P1：重建 rFID 是 F8 最好，生成 FID 却是 F32P1 最好，结论是压缩全部交给自编码器、扩散模型只管去噪（论文 §2.1 的自编码器消融，图 3）。代价在重建质量：F32C32 的重建 PSNR 为 29.29，SDXL 的 F8C4 为 31.41（Sana 表 1），细小文字和纹理的上限更低。压缩率与重建、可生成性的关系见 [11 章](11-latent-tokenizers.md)。

**通道数换空间分辨率。** F8C4 的潜变量有 $`HW\cdot4/64=HW/16`$ 个元素，F32C32 有 $`HW\cdot32/1024=HW/32`$ 个：总维数只少一半，token 数少到四分之一，每个 token 携带的通道多了 8 倍。Transformer 的成本由 token 数决定，与每个 token 的输入通道数几乎无关，所以这个交换很划算。

### 7.3 合起来的效果与取舍

Sana（2024）把高压缩潜空间、线性注意力、Mix-FFN、小型解码器式语言模型做文本编码器、flow matching 加 DPM-Solver 式求解器（14–20 步）组合起来。论文报告（A100，batch 1）：0.6B 参数的模型生成 $`1024^2`$ 图像的延迟是 0.9 秒，FLUX-dev 是 23.0 秒（表 7）；$`4096^2`$ 上 Sana 自己的各项优化把延迟从 469 秒降到 9.6 秒（图 2）。按 §6.1 的表，$`4096^2`$ 时 F8P2 的 softmax 注意力占一层 FLOPs 的 78%，这两项改动针对的正是这一部分。

取舍：

- 线性注意力在 $`N\lesssim6d`$ 的范围内省不了多少（§6.1 图右，softmax 注意力本来只占一两成），它的收益在 4K 图像和视频的 token 数上才明显。
- 高压缩潜空间的上限由自编码器重建决定，扩散模型再好也补不回来。
- 两者都改变了模型的归纳偏置，需要重新训练；FlashAttention 不需要。

token 数还可以从别的方向减：只对 K/V 下采样、合并相似 token、粗到细地逐步增加 token。视频把 $`N`$ 再乘上帧数（§6.1 表最后一行），这些方法在 [17](17-video-diffusion.md)、[18](18-video-dit.md) 章成为必需。

**推导起点：** $`\mathrm{sim}(q,k)=\phi(q)^\top\phi(k)`$，把 $`\phi(q_i)`$ 提出对 $`j`$ 的求和。

## 8. 小结：六条路线各自改了什么

| 路线 | 核心式子 | 改动的位置 | 需要重新训练 | 主要代价 |
| --- | --- | --- | --- | --- |
| 日程平移 | $`\ell'=\ell-2\log r`$ | 噪声日程 | 是（采样网格的平移可单独做） | 平移量靠实验 |
| 级联 + 条件增强 | $`p(x)=p(c)\,p(x\mid c_s)`$ | 分解生成问题 | 每级各训一个 | 多模型、误差传递 |
| 多尺度联合 | 频带权重 $`\sum_{s\ge b}1/s`$ | 损失与网络结构 | 是 | 网络设计更复杂 |
| 分块融合 | $`J(p)=\mathrm{mean}_{i\ni p}\,y_i(p)`$ | 采样过程 | 否 | 无全局结构、计算量随重叠增加 |
| FlashAttention | $`\Theta(N^2)\to\Theta(N^2d_h^2/M)`$ 访存 | 算子实现 | 否 | FLOPs 不变 |
| 线性注意力 / 高压缩潜空间 | $`O(N^2d_h)\to O(Nd_h^2)`$；$`N\to N/4`$ | 网络算子 / 表示空间 | 是 | 注意力低秩 / 重建上限 |

读一篇高分辨率生成论文时问四个问题：全局结构在哪里、以多少 token 决定？日程按分辨率平移了多少？阶段之间（级联、自编码器、分块）有没有训练与测试的失配，怎么处理？注意力的 $`N`$ 是多少，占总成本的几成？

## 9. 论文谱系与阅读指引

### 9.1 谱系

| 年份 | 论文 | 面对的问题 | 关键想法 | 关键公式 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2021 | SR3（了解） | 扩散模型做超分 | 把低分辨率图上采样后与带噪图拼接作为条件 | $`p(x\mid c)`$ 的条件扩散 | 级联时条件来自模型，分布失配 |
| 2021 | **Cascaded Diffusion Models**（必读） | 像素扩散做不到高分辨率、高保真 | 级联 + 条件增强 | $`p(x\mid c_s)`$，截断与不截断 | 多个模型；增强强度要搜索 |
| 2022 | Imagen（应读） | 文生图的级联 | 条件增强强度作为网络输入，推理时扫描；高效的超分 U-Net | `aug_level` 条件 | 三个模型的系统复杂度 |
| 2022 | **FlashAttention**（必读） | 注意力的显存与访存是 $`N^2`$ | 分块 + online softmax + 反向重算 | $`\Theta(N^2d_h^2/M)`$ | FLOPs 仍是 $`N^2`$ |
| 2023 | **simple diffusion**（必读） | 单个像素扩散模型到 $`512^2`$ 以上 | 日程按分辨率平移；多尺度损失；计算放在低分辨率特征图 | $`\ell_d=\ell_{64}+2\log(64/d)`$ | 像素空间的算力仍高 |
| 2023 | On the Importance of Noise Scheduling（了解） | 同上 | 缩小输入幅度，等价于平移 | $`\ell\to\ell+2\log b`$ | 同上 |
| 2023 | MultiDiffusion（应读） | 不重训生成任意尺寸、按区域控制 | 重叠窗口 + 最小二乘融合 | 逐像素加权平均 | 无全局结构 |
| 2023 | Matryoshka Diffusion（应读） | 级联的失配、潜空间的重建上限 | 多分辨率联合扩散、嵌套 U-Net、渐进训练 | $`z_u=[z_u^1,\ldots,z_u^R]`$ | 像素空间训练成本 |
| 2024 | SD3（08 章应读） | flow 模型的高分辨率日程 | 时间步平移 | $`u'=ru/(1+(r-1)u)`$ | 平移系数经验确定 |
| 2024 | DC-AE（了解）、Sana（应读） | 4K 生成的 token 数 | F32 自编码器 + 线性注意力 + Mix-FFN | $`O(Nd_h^2)`$ | 重建上限、注意力低秩 |
| 2024 | Simpler Diffusion / SiD2（了解） | 像素扩散对潜空间扩散 | 沿 simple diffusion 继续简化像素空间配方 | 见论文 | 仍在演进 |

接下来的线索：视频把 token 数乘上帧数，本章的平移、级联、分块和注意力优化全部重新出现（[17](17-video-diffusion.md)、[18](18-video-dit.md) 章）；少步蒸馏从另一个方向降低成本（[15](15-trajectory-distillation.md)、[16](16-distribution-matching.md) 章）。

### 9.2 必读论文的阅读指引

**simple diffusion：Hoogeboom, Heek, Salimans, *simple diffusion: End-to-end diffusion for high resolution images*，[arXiv:2301.11093](https://arxiv.org/abs/2301.11093)。**

- **先读：** §3.1（Adjusting Noise Schedules）。式 (4) 是平均池化后的 SNR $`\mathrm{SNR}^{d/s\times d/s}=\mathrm{SNR}^{d\times d}\cdot s^2`$，对应本章 §1.2；式 (5) 是以 64 为基准的平移日程，写成 SNR 乘 $`(64/d)^2`$，紧接的正文给出对数形式 $`2\log(64/d)`$，对应 §2.1；式 (6) 是插值日程。
- **再读：** §3.2（多尺度损失，公式未编号，对应本章 §4.1）；§3.3（Scaling the Architecture，含避开高分辨率特征图的一段）与 §3.5（U-ViT），对应 §4.3 的最后一段；§5.1 的消融表 2–6（日程、dropout、加深哪一级、下采样、多尺度损失），看每项改动各贡献多少。
- **先跳过：** §3.4（dropout）、§3.6（文生图）。
- **符号对照：**

| simple diffusion | 本章 |
| --- | --- |
| 时间 $`t`$（$`t=0`$ 数据） | 扩散时间 $`u`$ |
| $`\log\mathrm{SNR}(t)`$ | $`\ell(u)`$ |
| 池化倍数 $`s`$ | $`r`$ |
| $`\mathrm{SNR}_{\mathrm{shift}\,64}^{d\times d}`$ | $`S_d`$，$`d_0=64`$ |
| 多尺度损失里的分辨率 $`s`$ | §4.1 的 $`s`$ |

**Cascaded Diffusion Models：Ho, Saharia, Chan, Fleet, Norouzi, Salimans, *Cascaded Diffusion Models for High Fidelity Image Generation*，[arXiv:2106.15282](https://arxiv.org/abs/2106.15282)。**

- **先读：** §3（Conditioning Augmentation in Cascaded Diffusion Models）全节。§3.1 模糊增强，§3.2 截断增强（式 (2) 是截断后的模型，式 (3) 是合并的 ELBO），§3.3 不截断增强。Algorithm 1 是带高斯增强的两级训练，Algorithm 2 是采样，里面同时写了截断和不截断两个分支，对应本章 §3.5。
- **再读：** §4.3（到 $`64\times64`$ 的增强实验）：看指标随截断步 $`s`$ 的变化，体会“太小失配、太大丢信息”的折中；§4.1 的主结果表。
- **先跳过：** §2.3（网络结构）、§4.5（LSUN）。
- **符号对照：**

| CDM | 本章 |
| --- | --- |
| 低分辨率图 $`z`$，高分辨率图 $`x`$ | $`c`$，$`x`$ |
| 截断步 $`s`$，带噪低分辨率 $`z_s`$ | 增强强度 $`\kappa=\sigma_s/\alpha_s`$，$`c_s`$ |
| 超分模型 $`p_\theta(x\mid z_s)`$ | $`p(x\mid c_s,\kappa)`$ |

论文的论证是实验性的；本章 §3.3 的数据处理不等式与高斯算例是为说明机制补的推导。

**FlashAttention：Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*，[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)。**

- **先读：** §2.1（硬件层级，HBM 与 SRAM 的容量和带宽）与 §2.2（Algorithm 0，标准实现）。然后 §3.1：Tiling 一段的 softmax 分解（公式未编号）对应本章 §6.3，Recomputation 一段讲反向重算；Algorithm 1 是分块前向，块大小 $`B_c=\lceil M/(4d)\rceil`$、$`B_r=\min(\lceil M/(4d)\rceil,d)`$。
- **再读：** §3.2：定理 2（标准 $`\Theta(Nd+N^2)`$，分块 $`\Theta(N^2d^2M^{-1})`$）与命题 3（下界）。证明在附录 C，步骤与本章 §6.4 相同；本章 §6.4 的常数 $`4N^2`$、$`12N^2d_h^2/M`$ 论文里没有。附录 B 是反向传播的重算推导，附录 E.5 是 A100 上的算子级测速。
- **先跳过：** §3.3（块稀疏扩展，可在读[高效注意力实验章](../chapters/11-efficient-attention.md)时回来）、§4 的语言模型实验。
- **符号对照：**

| FlashAttention | 本章 |
| --- | --- |
| 头宽 $`d`$ | $`d_h`$ |
| $`S`$，$`P`$ | $`A`$，$`\Pi`$（$`S`$ 在本书是信噪比） |
| $`m(x)`$，$`\ell(x)`$ | $`m`$，$`w`$（$`\ell`$ 在本书是对数信噪比） |
| $`f(x)=[e^{x_i-m(x)}]`$ | $`e^{s_j-m}`$ |
| SRAM 大小 $`M`$，$`T_c=\lceil N/B_c\rceil`$ | 同 |

### 9.3 应读论文的定位

- **Imagen**（Saharia et al., 2022，[arXiv:2205.11487](https://arxiv.org/abs/2205.11487)）：读 §2.4（Robust cascaded diffusion models）和 §2.5 里超分网络的部分。与 CDM 的差别：增强强度是连续的条件输入；文本条件贯穿各级。§2.3 的动态阈值属于 [10 章](10-conditioning-guidance.md)。
- **Matryoshka Diffusion**（Gu et al., 2023，[arXiv:2310.15111](https://arxiv.org/abs/2310.15111)）：读 §3.1（Diffusion Models in Extended Space，式 (2) 是各级的加噪分布）、§3.2（NestedUNet）、§3.3（Learning：损失式 (3) 与渐进训练）。把它放在“级联”和“单模型”之间看：结构上像把级联的各级塞进一个网络，训练上是端到端的。
- **MultiDiffusion**（Bar-Tal et al., 2023，[arXiv:2302.08113](https://arxiv.org/abs/2302.08113)）：读 §3 的优化问题（式 (3)、(4)）和闭式解（式 (5)），以及 §4.1 的全景写法与 §4.2 的按区域生成；窗口大小和步长在附录 B.1。论文的 $`F_i`$、$`W_i`$、$`\Phi`$ 对应本章的 $`R_i`$、$`\Omega_i`$ 和单窗口去噪步。
- **Sana**（Xie et al., 2024，[arXiv:2410.10629](https://arxiv.org/abs/2410.10629)）：读 §2.1（自编码器压缩率与 patch 的对比，表 1 与图 3）、§2.2（线性注意力，式 (1)，与 Mix-FFN）。配合 DC-AE（[arXiv:2410.10733](https://arxiv.org/abs/2410.10733)）看 F32 以上的自编码器怎样训练。
- **SD3**（Esser et al., 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)）：§5.3.2 的 “Resolution-dependent shifting of timestep schedules” 一段，式 (23) 是时间平移，式 (24)–(25) 写出它等价于把 log-SNR 减去 $`\log(m/n)`$（$`n`$、$`m`$ 是两种分辨率的像素数）。

## 10. 练习

**练习 1（推导）：缩放输入等于平移日程。** Chen（2023）把加噪写成 $`x_u=\sqrt{\gamma_u}\,b\,x_0+\sqrt{1-\gamma_u}\,\epsilon`$，$`b`$ 是常数。求它的 $`\ell`$ 与 $`b=1`$ 时相差多少。$`256^2`$ 相对 $`64^2`$ 该取多大的 $`b`$？

<details><summary>提示与答案</summary>

提示：直接写 SNR。

信号系数是 $`\sqrt{\gamma_u}\,b`$，噪声系数是 $`\sqrt{1-\gamma_u}`$，所以 $`S=b^2\gamma_u/(1-\gamma_u)`$，$`\ell=\ell_{b=1}+2\log b`$。

$`256^2`$ 相对 $`64^2`$ 的平移是 $`-2\log4`$，所以 $`b=1/4`$。这种写法下 $`x_u`$ 的方差不再是 1（信号方差变成 $`b^2\gamma_u`$），需要在送入网络前重新归一化；直接平移 $`\ell`$ 再用 $`\alpha^2=\mathrm{sigmoid}(\ell)`$ 没有这个问题。

</details>

**练习 2（推导）：平移的叠加。** 证明先用系数 $`r_1`$ 平移、再用 $`r_2`$ 平移，等于用 $`r_1r_2`$ 平移一次。一个在 $`256^2`$ 上用 $`r=1`$ 训练的 flow 模型，要在 $`512^2`$ 和 $`1024^2`$ 上微调，按公式各取多少？

<details><summary>提示与答案</summary>

提示：用 logit 坐标。

$`\mathrm{logit}(u')=\mathrm{logit}(u)+\log r_1`$，再平移一次得 $`\mathrm{logit}(u'')=\mathrm{logit}(u)+\log r_1+\log r_2=\mathrm{logit}(u)+\log(r_1r_2)`$。

像素数之比是 4 和 16，$`r=\sqrt{n/n_0}`$ 分别是 2 和 4。从 $`512^2`$ 到 $`1024^2`$ 是 2，$`2\times2=4`$，与直接算一致。SD3 在 $`1024^2`$ 上实际取 3.0，小于 4。

</details>

**练习 3（推导与反事实）：均值偏移与 $`\kappa\to\infty`$。** 在 §3.3 的高斯例子里，设基础模型输出 $`\hat c\sim\mathcal N(\mu_b,1)`$（方差正确，均值偏了 $`\mu_b`$）。求级联输出粗分量的均值。再回答：既然 $`\kappa`$ 越大误差越小，为什么不取 $`\kappa\to\infty`$？

<details><summary>提示与答案</summary>

提示：后验均值对 $`c_s`$ 线性。

$`\mathbb E[c']=\mathbb E[c_s]/(1+\kappa^2)=\mu_b/(1+\kappa^2)`$。均值偏移按 $`(1+\kappa^2)^{-1}`$ 收缩，方差误差按其平方收缩。

$`\kappa\to\infty`$ 时后验 $`p(c\mid c_s)`$ 退化为先验 $`\mathcal N(0,1)`$：超分模型完全忽略条件，自己从头生成整张高分辨率图。这时分布误差确实为零（假设超分模型完美），但级联的意义没有了：超分模型要独自解决完整的高分辨率生成问题，基础模型算出的全局结构、文本对齐都被丢掉。实际的超分模型容量有限，它生成全局结构的能力比基础模型差，所以存在一个最优的中间值，CDM §4.3 的实验就是在扫这个折中。

</details>

**练习 4（诊断）：分块生成发糊。** 某人实现 MultiDiffusion 时用了祖先采样，每个窗口独立调用采样器的 `step`（内部各自加噪），再对结果取平均。画面比单窗口生成明显模糊，重叠越多越糊。原因是什么，怎么改？

<details><summary>提示与答案</summary>

提示：$`k`$ 个独立噪声的平均方差是多少。

祖先采样的一步是 $`y_i=\mu_i+\sigma_{\mathrm{step}}z_i`$，$`z_i`$ 各窗口独立。被 $`k`$ 个窗口覆盖的像素取平均后，噪声项是 $`\sigma_{\mathrm{step}}\cdot\frac1k\sum z_i`$，方差 $`\sigma_{\mathrm{step}}^2/k`$，只有应加噪声的 $`1/k`$。采样器的后续步骤假设状态里有足量噪声，噪声不足时去噪器把输入当作更干净的图像处理，输出偏向平滑的均值，高频细节无法生成。重叠越多 $`k`$ 越大，越糊。

改法：只对各窗口的确定性部分 $`\mu_i`$（或 $`\hat x_0`$）取平均，然后在画布上采一次噪声加回去；或者改用确定性的 DDIM。

</details>

**练习 5（推导）：分块什么时候不划算。** 用 §6.4 的计数模型（标准 $`4N^2+4Nd_h`$，分块 $`2Nd_h+3Nd_hT_c`$，$`B_c=M/(4d_h)`$），求分块实现的访存量低于标准实现的条件。$`d_h=128`$ 时 $`M`$ 至少要多大？

<details><summary>提示与答案</summary>

提示：$`N`$ 很大时只比较 $`N^2`$ 项。

$`T_c=N/B_c=4Nd_h/M`$，分块的主项是 $`12N^2d_h^2/M`$，标准的主项是 $`4N^2`$。条件是 $`12d_h^2/M\lt 4`$，即 $`M\gt 3d_h^2`$。

$`d_h=128`$ 时 $`M\gt 49152`$ 个元素。头越宽，一块里能放的 key 越少，重读 $`Q`$ 的次数越多。这也是 $`B_r`$ 的上限取 $`d_h`$ 的来源：分数块 $`B_r\times B_c`$ 要装进 $`M`$，而 $`B_c\approx M/d_h`$。即使访存量相当，分块实现仍然把额外显存从 $`N^2`$ 降到 $`N`$。

</details>

**练习 6（诊断）：$`2048^2`$ 的方案选择。** 要生成 $`2048^2`$ 的图像。方案 A：F8 潜空间、patch 2、宽度 3072 的 softmax 注意力 DiT。方案 B：F32 潜空间、patch 1、宽度 1152。分别计算 token 数、注意力占一层 FLOPs 的比例、16 个头的分数矩阵（fp16）大小。方案 A 的瓶颈是什么，本章哪些方法能缓解？

<details><summary>提示与答案</summary>

A：$`N=(2048/16)^2=16384`$，$`N/(6d)=0.89`$，注意力占 47%；分数矩阵 $`16384^2\times2`$ 字节 $`=0.5`$ GiB 每头，16 头 8 GiB。B：$`N=(2048/32)^2=4096`$，$`N/(6d)=0.59`$，占 37%；每头 0.031 GiB，16 头 0.5 GiB。

方案 A 的显存瓶颈（每层 8 GiB 的分数矩阵，乘 batch）由 FlashAttention 完全解决，不改结果。FLOPs 上注意力与线性层各占一半，换线性注意力最多省一半，还要重训；减小 $`N`$（方案 B）同时降低两部分，代价是自编码器的重建上限。日程方面，两个方案都要按 token 数平移。

</details>

**练习 7（推导）：多尺度损失的频带权重。** $`d=512`$，多尺度损失取 $`s\in\{32,64,128,256,512\}`$、权重 $`1/s`$。求五个频带的权重之比。若把权重改成与 $`s`$ 无关的常数，比值是多少？

<details><summary>提示与答案</summary>

频带 $`b`$ 的权重是 $`\sum_{s\ge b}1/s`$：$`b=512`$ 为 $`1/512`$；$`256`$ 为 $`3/512`$；$`128`$ 为 $`7/512`$；$`64`$ 为 $`15/512`$；$`32`$ 为 $`31/512`$。比值 $`31:15:7:3:1`$。

权重为常数时，频带 $`b`$ 的权重正比于“不低于 $`b`$ 的分辨率个数”：$`5:4:3:2:1`$，对低频的偏重弱得多。$`1/s`$ 的选择让相邻频带的权重大约差一倍。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| 对 $`x_u=\alpha x_0+\sigma\epsilon`$ 的 $`r\times r`$ 个像素取平均；独立变量的方差相加 | $`A_rx_u=\alpha x_0^{\downarrow}+(\sigma/r)\epsilon'`$，粗尺度 SNR 为 $`r^2S`$ |
| 要求 $`r^2S_d(u)=S_{d_0}(u)`$ | $`\ell_d=\ell_{d_0}+2\log(d_0/d)`$；cosine 日程加 $`2\log(64/d)`$ |
| 线性路径 $`\sqrt S=(1-u)/u`$，同一条件 | $`u'/(1-u')=r\,u/(1-u)`$，$`u'=ru/(1+(r-1)u)`$；logit-normal 的均值加 $`\log r`$；流时间下 $`t'=t/(r-(r-1)t)`$ |
| $`p(x)=p(c)p(x\mid c)`$；$`(c,c_s)`$ 联合 KL 的两种拆法；高斯先验乘高斯似然 | 加噪后 $`\mathrm{KL}(\hat q_s\Vert q_s)\le\mathrm{KL}(\hat q\Vert q)`$；$`\mathop{\mathrm{Var}}\nolimits(c')=1+(s_b^2-1)/(1+\kappa^2)^2`$；代价是超分级自己生成 $`\kappa^2/(1+\kappa^2)`$ |
| $`\Vert D^se\Vert^2=\Vert P_se\Vert^2/k^2`$；嵌套子空间的正交分解 | 多尺度损失 $`=\frac{1}{d^2}\sum_b\big(\sum_{s\ge b}\frac1s\big)\Vert e_b\Vert^2`$ |
| $`\min_J\sum_i\Vert R_iJ-y_i\Vert^2`$，$`R_i^\top R_i`$ 对角 | 逐像素平均；等于用平均去噪器走一步 DDIM；噪声要在画布上共享 |
| $`e^{s_j-m'}=e^{m_T-m'}e^{s_j-m_T}`$ | 状态 $`(m,w,\tilde o)`$ 的递推，精确等于整行 softmax |
| 每处理一块 $`K`$ 重读一遍 $`Q,O`$；$`B_cd_h\le M`$，$`B_rB_c\le M`$ | HBM 访问 $`\Theta(N^2d_h^2/M)`$，标准实现 $`\Theta(N^2)`$；额外内存 $`\Theta(N)`$ |
| $`\mathrm{sim}(q,k)=\phi(q)^\top\phi(k)`$ | 先算 $`\sum_j\phi(k_j)v_j^\top`$，成本 $`O(Nd_h^2)`$；注意力矩阵秩不超过 $`d_h`$ |

## 一段话总结

分辨率升高带来两类问题。第一类与算力无关：对 $`r\times r`$ 个像素取平均会把独立噪声的方差压低 $`r^2`$ 倍而保留低频信号，所以同一条日程在高分辨率下粗尺度信噪比高出 $`r^2`$，决定全局结构的时段被挤到极高的噪声水平；修正方法是把日程在 $`\log S`$ 上平移 $`2\log r`$，线性路径上就是 SD3 的时间步平移 $`u'=ru/(1+(r-1)u)`$。第二类是成本：级联把生成拆成低分辨率先验与条件超分，并用条件加噪来吸收“训练用真实低分辨率图、测试用模型样本”的失配；多尺度损失与 Matryoshka 把多个分辨率放进一个模型，其损失等价于按频带加权；分块融合不重训就能扩大画布，融合步是最小二乘意义下的逐像素平均。网络内部，注意力的 FLOPs、显存和访存都是 $`N^2`$：FlashAttention 靠 online softmax 的精确递推让 $`N\times N`$ 矩阵不出片上缓存，访存降到 $`\Theta(N^2d_h^2/M)`$、显存降到线性；线性注意力用结合律把 FLOPs 降到 $`O(Nd_h^2)`$，代价是注意力矩阵低秩；高压缩潜空间直接减小 $`N`$，代价是重建上限。视频会把 $`N`$ 再乘上帧数，这些工具在后面的章节全部重新出场。

## 来源

- Ho, Saharia, Chan, Fleet, Norouzi & Salimans, *Cascaded Diffusion Models for High Fidelity Image Generation*, JMLR 2022，[arXiv:2106.15282](https://arxiv.org/abs/2106.15282)。
- Hoogeboom, Heek & Salimans, *simple diffusion: End-to-end diffusion for high resolution images*, ICML 2023，[arXiv:2301.11093](https://arxiv.org/abs/2301.11093)。
- Dao, Fu, Ermon, Rudra & Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, NeurIPS 2022，[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)；Dao, *FlashAttention-2*，[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)；Shah et al., *FlashAttention-3*，[arXiv:2407.08608](https://arxiv.org/abs/2407.08608)。
- Saharia et al., *Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding*（Imagen）, NeurIPS 2022，[arXiv:2205.11487](https://arxiv.org/abs/2205.11487)。
- Gu, Zhai, Zhang, Susskind & Jaitly, *Matryoshka Diffusion Models*, ICLR 2024，[arXiv:2310.15111](https://arxiv.org/abs/2310.15111)。
- Bar-Tal, Yariv, Lipman & Dekel, *MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation*, ICML 2023，[arXiv:2302.08113](https://arxiv.org/abs/2302.08113)。
- Xie et al., *SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers*, ICLR 2025，[arXiv:2410.10629](https://arxiv.org/abs/2410.10629)；Chen et al., *Deep Compression Autoencoder for Efficient High-Resolution Diffusion Models*（DC-AE），[arXiv:2410.10733](https://arxiv.org/abs/2410.10733)；Cai et al., *EfficientViT: Multi-Scale Linear Attention for High-Resolution Dense Prediction*，[arXiv:2205.14756](https://arxiv.org/abs/2205.14756)。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*（SD3）, ICML 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)。
- Chen, *On the Importance of Noise Scheduling for Diffusion Models*，[arXiv:2301.10972](https://arxiv.org/abs/2301.10972)；Saharia et al., *Image Super-Resolution via Iterative Refinement*（SR3），[arXiv:2104.07636](https://arxiv.org/abs/2104.07636)；Du et al., *DemoFusion*，[arXiv:2311.16973](https://arxiv.org/abs/2311.16973)；Hoogeboom et al., *Simpler Diffusion (SiD2)*，[arXiv:2410.19324](https://arxiv.org/abs/2410.19324)。
- Wan Team, *Wan: Open and Advanced Large-Scale Video Generative Models*，[arXiv:2503.20314](https://arxiv.org/abs/2503.20314)：§4.1–§4.2 的 VAE 压缩倍数与 patch；§6.1 表里的宽度 5120（Wan 14B）与 3072（FLUX.1-dev）取自两个模型官方代码库的配置，FLUX 的动态平移参数取自 diffusers 的 `FluxPipeline`。
- 图与正文中的数字由 `scripts/figures/book13_figures.py` 生成（固定种子，CPU 约 5 秒，从仓库根目录运行）；§6.1 的 FLOPs 模型见 [12 章 §5.2](12-architectures.md)，§6.5 的 float32 实测来自[高效注意力实验章](../chapters/11-efficient-attention.md)。
- 动手入口：[高效注意力：精确分块、块稀疏、校准 mask 与窗口](../chapters/11-efficient-attention.md)（CPU 实验，`python -m genai_study.efficient_attention`）。

下一章：[14 · 评价](14-evaluation.md)。
