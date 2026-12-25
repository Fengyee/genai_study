# 12 · 网络架构：U-Net 到 DiT

**先修：** 训练目标是对 $`\epsilon`$、$`x_0`$ 或 $`v`$ 的回归，网络输入输出的尺度约定（[08 参数化与加权](08-parameterization-weighting.md) §2、§5）；条件为什么要注入、有哪几类接口（[10 条件生成与引导](10-conditioning-guidance.md)）；潜空间与 VAE 的下采样倍数（[11 潜空间与 tokenizer](11-latent-tokenizers.md)）。卷积、残差连接、多头注意力默认已知，用到的公式会就地写出。符号见[符号表](../notation.md)。

**本章的记号。** 本章不关心时间方向：网络收到的噪声水平标量统一写 $`\tau`$（本章的局部记号），它可以是离散步 $`t`$、扩散时间 $`u`$、流时间 $`t`$ 或 EDM 的 $`c_{\mathrm{noise}}(\bar\sigma)`$；带噪输入相应写 $`x_\tau`$。其余记号本章新引入，全章固定：

| 符号 | 含义 |
| --- | --- |
| $`H,W,C`$ | 网络输入（像素或潜变量）的高、宽、通道数 |
| $`p`$ | patch 边长 |
| $`L`$ | token 数，$`L=(H/p)(W/p)`$；文本与图像并存时写 $`L_c`$、$`L_x`$ |
| $`d`$ | token 宽度（hidden size）；$`n_h`$ 个注意力头，每头 $`d_h=d/n_h`$ 维 |
| $`h`$ | 残差流上的特征：U-Net 里是特征图，Transformer 里是 token 序列 $`h\in\mathbb R^{L\times d}`$ |
| $`N`$ | 块的个数（深度） |
| $`r`$ | VAE 的空间下采样倍数（§5.5 起，与 11 章同；论文常写 $`f`$，如“f8”） |
| $`\psi(\tau)`$，$`e`$ | 正弦嵌入函数（§2.3）；条件向量 $`e\in\mathbb R^{d}`$：时间嵌入与类别或池化文本嵌入之和 |
| $`\gamma,\beta,\alpha`$ | adaLN 的缩放、平移与残差门控（只在 §3、§4 使用；这里的 $`\alpha`$ 与噪声日程的 $`\alpha_u`$ 无关，本章不出现后者） |
| $`\rho`$ | 反向传播中从下游传回来的梯度 $`\partial\mathcal L/\partial(\text{输出})`$（§3.3，与 10 章 §9.3 同） |

结构图里的时间写作 $`t`$，就是正文的 $`\tau`$。文中的 **FID** 是生成图与真实图在特征空间里的分布距离，越低越好（[14 章](14-evaluation.md) §2）；**Gflops** 是一次前向的运算量，单位十亿次（§5.2 给出计数口径）。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 去噪的最优线性增益 $`G(f)=P(f)/(P(f)+\bar\sigma^2)`$ 是一个截止频率随噪声移动的低通；它说明网络为什么要多尺度、为什么要一条近似恒等的高频通路（跳连） | [13 高分辨率](13-high-resolution-efficiency.md)的分辨率与噪声日程；[17 视频扩散](17-video-diffusion.md)的时空 U-Net |
| 正弦时间嵌入的内积只依赖时间差；时间通过 scale/shift 调制归一化层进入每个块 | 所有扩散与 flow 网络；[15](15-trajectory-distillation.md) 章给网络加第二个时间输入 |
| DiT 的三步：patchify 得 $`L=(H/p)(W/p)`$ 个 token，$`N`$ 个相同的块，unpatchify；adaLN-Zero 让每个块在初始化时是恒等映射，而梯度仍能逐层“解锁” | [10 章](10-conditioning-guidance.md) ControlNet 的零卷积是同一个技巧；[18 视频 DiT](18-video-dit.md) 把 patch 换成三维 |
| MMDiT：文本和图像各用一套权重，在一次注意力里双向交换信息；参数翻倍，算力不变 | 读 SD3 之后的文生图、文生视频模型（[18 章](18-video-dit.md)） |
| 一个 Transformer 块有 $`12d^2`$ 个参数，前向 $`24Ld^2+4L^2d`$ FLOPs；注意力矩阵项占比 $`L/(L+6d)`$；DiT 的结论是 FID 跟着 Gflops 走 | [13 章](13-high-resolution-efficiency.md)注意力的平方复杂度；估算任何一个 DiT 类模型的训练与采样成本 |

每节末尾给出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

去噪网络像在修一张蒙着雪花的照片。雪花很厚时，只看得出大块明暗，要退后一步看整张图，猜这里画的是什么。雪花很薄时，画面已经清楚，要凑近逐点修，其余照抄。两种活由同一个网络干，所以它必须知道雪花有多厚。

第一代答案是 U-Net：一条路把图逐级缩小，在小图上看全局，再逐级放大；旁边另有近道，把细节直接递过去。

第二代答案是 DiT：把图切成小方块排成一队，每一层让所有方块互相看一眼，再各自加工，同样的层叠几十次。“雪花多厚、画哪一类”变成每一层的一排音量旋钮。控制“这一层改动多少”的旋钮起初都在零位，网络从“什么都不改”出发慢慢学。一句话的内容太多，旋钮装不下，就把每个词也排进队伍。

最后算账：这样的网络有多少参数、算一次要多少运算，以及为什么在 DiT 的实验里，画得好不好主要跟着运算量走。

## 1. 动机：回归目标定了，函数族还没定

04–09 章把生成问题化成了一个回归问题：给定带噪样本 $`x_\tau`$、噪声水平 $`\tau`$ 和条件 $`c`$，输出 $`\epsilon`$、$`x_0`$ 或 $`v`$ 的条件期望。08 章还定了尺度：经过预条件化，网络的输入和回归目标都是单位量级。到这里为止，“网络”一直是一个黑箱 $`F_\theta(x_\tau,\tau,c)`$。在主线图里，本章填的是“怎么学”那一格里的函数族：这个黑箱里面是什么。

这个回归问题对函数族提了五个要求：

1. **输出与输入同形。** 输出是一张与 $`x_\tau`$ 同分辨率的图，每个位置都要有精确的数值。分类网络可以一路降采样到一个向量，这里不行。
2. **既要全局，也要局部。** 高噪声时要靠整张图的上下文决定“画什么”，低噪声时要逐像素地修细节。
3. **以噪声水平为条件，且跨度极大。** 同一组权重要在信噪比相差几个数量级的输入上工作，不同噪声水平需要的运算几乎是不同的滤波器（§2.2）。
4. **以条件 $`c`$ 为条件。** 类别是一个向量，文本是一串 token，接口不同（10 章讲了为什么注入，本章讲块怎么设计）。
5. **能放大。** 加参数、加算力要能稳定换来质量。

本章按时间顺序看两代答案。U-Net（2020–2022）用卷积的多尺度结构满足前两条，把时间和条件塞进每个残差块。DiT（2022 起）把图像切成 token，用一摞相同的 Transformer 块，靠注意力满足第二条，靠 adaLN 满足第三、四条，并在第五条上给出了最干净的实验。然后回答 U-Net 为什么让位，以及它留下了什么。

## 2. 扩散 U-Net

### 2.1 结构

![左：U 形结构。编码器从 64×64 逐级降采样到 8×8，通道数逐级增加；解码器对称地升采样；同一分辨率的编码器特征通过跳连拼接到解码器输入；16×16 和 8×8 两级带自注意力；时间嵌入进入每个残差块。右：一个残差块，GroupNorm、SiLU、卷积之后是第二个 GroupNorm，其输出被时间嵌入给出的 scale 和 shift 调制，再经零初始化的卷积加回恒等支路](../assets/book12-unet.png)

DDPM（2020）的网络是一个 U-Net（Ronneberger et al., 2015；经 PixelCNN++ 的 Wide ResNet 版本改造而来）。它由四种部件拼成：

- **残差块**（右图）：两次“GroupNorm → SiLU → 3×3 卷积”，外加一条恒等支路。这是网络的主体。
- **降采样与升采样**：编码器每降一级，边长减半、通道数增加；解码器对称地升回去。
- **跳连**（skip connection）：编码器在每个分辨率的输出，拼接（concatenate）到解码器同一分辨率的输入上。
- **自注意力**：只放在低分辨率的几级（§2.5）。

噪声水平 $`\tau`$ 先变成一个向量 $`e(\tau)`$（§2.3），送进**每一个**残差块（§2.4）。

ADM（Dhariwal & Nichol, 2021）在同一骨架上做了一轮系统的消融，定下了此后两年的标准配置。

| 部件 | DDPM（2020） | ADM（2021） |
| --- | --- | --- |
| 注意力所在分辨率 | 16×16 | 32×32、16×16、8×8 |
| 注意力头 | 单头（ADM §3 对 DDPM 网络的描述） | 多头，每头 64 通道 |
| 升降采样 | 卷积降采样 / 插值升采样 | BigGAN 式残差块 |
| 时间与类别进入残差块的方式 | 加到特征上 | 调制 GroupNorm 的 scale 与 shift（AdaGN） |
| 每级残差块数 | 2 | 2，宽度随分辨率可变 |

### 2.2 为什么是多尺度加跳连

**问题。** 要求 2 说网络既要全局又要局部。能不能更具体：在噪声水平 $`\bar\sigma`$ 下，去噪器对每个空间频率应该做什么？

**设定。** 用 VE 坐标（08 章 §5.1，09 章 §3）：带噪图像是 $`\bar x=x_0+\bar\sigma\epsilon`$，噪声水平就是 $`\bar\sigma`$。把图像做傅里叶变换，拆成不同粗细的条纹。$`f`$ 是空间频率（本节局部记号），单位是“每幅图几个周期”：$`f=1`$ 是横跨整张图的一次明暗起伏，$`f=100`$ 是细纹理。$`P(f)`$ 是功率谱，即图像在频率 $`f`$ 上的平均能量。

自然图像的功率谱大致按 $`P(f)\propto f^{-2}`$ 衰减（Field 1987 对自然图像的测量：振幅谱约按 $`1/f`$、功率谱约按 $`1/f^2`$ 下降）：低频能量大，高频能量小。下面取 $`P(f)=f^{-2}`$，即把图像幅度归一化到 $`f=1`$ 处功率为 1。白噪声在每个频率上的功率都是 $`\bar\sigma^2`$。

**推导：最优线性去噪器。** 要求的是：每个频率该保留多少。做法是在频率 $`f`$ 上找一个标量增益 $`G`$（把输入乘多少倍），使 $`\hat x_0(f)=G\,\bar x(f)`$ 的均方误差最小。代入 $`\bar x=x_0+\bar\sigma\epsilon`$，利用 $`x_0`$ 与 $`\epsilon`$ 独立（交叉项期望为零）、$`\mathbb E\lvert x_0(f)\rvert^2=P(f)`$、$`\mathbb E\lvert\epsilon(f)\rvert^2=1`$：

```math
\mathbb E\big\lvert G\bar x-x_0\big\rvert^2=\mathbb E\big\lvert (G-1)x_0+G\bar\sigma\epsilon\big\rvert^2=(G-1)^2P(f)+G^2\bar\sigma^2 .
```

这是 $`G`$ 的开口向上的二次函数。对 $`G`$ 求导并令其为零，$`2(G-1)P+2G\bar\sigma^2=0`$，解得

```math
G(f)=\frac{P(f)}{P(f)+\bar\sigma^2}.
```

这就是 Wiener 滤波。信号强于噪声的频率（$`P\gg\bar\sigma^2`$）原样保留，$`G\approx1`$；噪声强于信号的频率被压掉，$`G\approx0`$。分界（截止频率）定在两者相等处 $`P(f_c)=\bar\sigma^2`$，那里 $`G=1/2`$；对 $`P=f^{-2}`$ 就是 $`f_c=1/\bar\sigma`$。

**代入数字。** 噪声大（$`\bar\sigma=0.3`$，$`\bar\sigma^2=0.09`$）与噪声小（$`\bar\sigma=0.01`$，$`\bar\sigma^2=0.0001`$）各算三个频率：

| $`f`$ | $`P=f^{-2}`$ | $`G`$，$`\bar\sigma=0.3`$ | $`G`$，$`\bar\sigma=0.01`$ |
| --- | --- | --- | --- |
| 1 | 1 | $`1/1.09=0.92`$ | 1.00 |
| 10 | 0.01 | $`0.01/0.10=0.10`$ | $`0.01/0.0101=0.99`$ |
| 100 | 0.0001 | 0.001 | $`0.0001/0.0002=0.50`$ |

同样是 $`f=10`$ 的条纹，噪声大时要压到十分之一，噪声小时几乎不动。截止频率分别是 $`1/0.3\approx3.3`$ 与 $`1/0.01=100`$。

![左：对数坐标下图像功率谱是一条斜率为 −2 的直线，四个噪声水平是四条水平线，交点频率等于噪声标准差的倒数。中：x0 估计的最优增益是低通曲线，噪声越大截止频率越低。右：噪声估计的增益是互补的高通曲线，截止频率以上增益为 1](../assets/book12-skip-spectrum.png)

**读图。**

- **中图：不同噪声水平需要不同的滤波器。** $`\bar\sigma=0.3`$ 时只有最低的几个频率可信，去噪器要做的是从大尺度结构推断内容，需要覆盖全图的感受野；$`\bar\sigma=0.01`$ 时几乎全频段可信，去噪器只动最高频。降采样正是为前者准备的：在 8×8 的特征图上，一个 3×3 卷积就看到了原图八分之三的边长。这是要求 2 和要求 3 的定量版本。
- **右图：高频要原样穿过网络。** 网络若预测噪声，由 $`\bar x=x_0+\bar\sigma\epsilon`$ 得 $`\bar\sigma\hat\epsilon=\bar x-\hat x_0=(1-G)\,\bar x`$，增益是 $`1-G`$。在 $`f\gg f_c`$ 的频段它接近 1（上表 $`\bar\sigma=0.3`$、$`f=100`$ 处是 0.999）：那里的输入几乎全是噪声，输出照抄输入就对了。噪声越大，$`f_c`$ 越低，要原样抄过去的频段越宽。网络若预测 $`x_0`$，情形对称：低噪声时 $`G\approx1`$，几乎全频段照抄。
- **瓶颈难以携带高频。** 表示一个周期至少要两个采样点，所以 8×8 特征图的每个通道最多表示每幅图 4 个周期。更高的频率要么丢掉，要么挤占大量通道去编码。跳连给高频一条不经过瓶颈、接近恒等的通路。U 形结构因此有明确分工：瓶颈路径负责 $`f\lt f_c`$ 的内容推断，跳连负责 $`f>f_c`$ 的直通。

以上是线性、平稳高斯信号下的精确结论；真实去噪器是非线性的（它在边缘处不模糊），但“截止频率随噪声移动”和“高频需要直通”这两点保持不变。08 章 §5.3 的 $`c_{\mathrm{skip}}`$ 是同一件事在整个网络外面做了一次：先用一个线性去噪器，网络只学剩下的残差。

**与神经场的类比。** 多分辨率哈希网格（Instant-NGP）把粗层和细层的特征拼起来再解码，粗层管整体形状，细层管细节。U-Net 的跳连是同一种“多分辨率特征拼接”，区别只是各层贡献多少由噪声水平决定。

**推导起点：** 逐频率的标量回归 $`\min_G\mathbb E\lvert G\bar x-x_0\rvert^2`$，$`\bar x=x_0+\bar\sigma\epsilon`$。

### 2.3 时间嵌入

**问题。** 网络要以标量 $`\tau`$ 为条件。直接把 $`\tau`$ 当一个数喂进去有两个毛病：相邻时间步的输入几乎相同（1000 步的离散模型里，第 500 步与第 501 步归一化后只差 0.001），而 MLP 对低维输入有频谱偏置（先学会缓慢变化的函数），很难学出随 $`\tau`$ 快速变化的函数。这与 NeRF 给坐标加位置编码是同一个问题，解法也相同。

**做法。** 取一组按几何级数排开的频率，把 $`\tau`$ 变成 $`d_e`$ 维向量：

```math
\psi(\tau)=\big[\cos(\omega_0\tau),\ldots,\cos(\omega_{d_e/2-1}\tau),\ \sin(\omega_0\tau),\ldots,\sin(\omega_{d_e/2-1}\tau)\big],\qquad \omega_i=10000^{-i/(d_e/2)} .
```

频率从 $`\omega_0=1`$ 降到约 $`10^{-4}`$，波长从 $`2\pi`$ 到约 $`6\times10^4`$。可以把它想成一只有很多根针的表：高频维度是秒针，相邻时间步就能看出差别；低频维度是时针，指出大致在哪一段。$`\psi(\tau)`$ 再过一个两层 MLP 得到时间嵌入 $`e(\tau)`$，全网络共用。

**推导：内积只依赖时间差。** 想知道的是：两个时刻的嵌入有多像，由什么决定。把内积按频率配对，用 $`\cos a\cos b+\sin a\sin b=\cos(a-b)`$：

```math
\psi(\tau)\cdot\psi(\tau')=\sum_i\big[\cos(\omega_i\tau)\cos(\omega_i\tau')+\sin(\omega_i\tau)\sin(\omega_i\tau')\big]=\sum_i\cos\big(\omega_i(\tau-\tau')\big).
```

右边没有 $`\tau`$ 本身，只有差 $`\tau-\tau'`$。所以这个嵌入诱导的相似度是平移不变的核：$`\tau=100`$ 与 $`130`$ 的相似度，等于 $`\tau=900`$ 与 $`930`$ 的相似度。

**代入数字。** 取最小的例子 $`d_e=4`$，只有两个频率 $`\omega_0=1`$、$`\omega_1=10000^{-1/2}=0.01`$。时间差 30 时内积是 $`\cos30+\cos0.3=0.154+0.955=1.11`$（弧度），无论从 100 还是 900 出发。时间差 1 时是 $`\cos1+\cos0.01=0.54+1.00=1.54`$，而自己与自己的内积是 2：下降全部来自“秒针”$`\omega_0`$，“时针”$`\omega_1`$ 几乎没动。

![左：嵌入的 sin 分量热图，横轴时间步，纵轴频率序号，低序号快速振荡，高序号缓慢变化。中：三个不同基准时间的归一化内积随时间差变化的曲线完全重合，零点处为 1，向两侧衰减。右：对数坐标下，标量输入的差随时间差线性增长，而除以根号维数之后的嵌入距离在时间差为 1 时已达到 0.17](../assets/book12-time-embedding.png)

```python
import math, torch

def time_embedding(tau, dim=256, max_period=10000.0):
    half = dim // 2
    omega = torch.exp(-math.log(max_period) * torch.arange(half) / half)   # ω_i
    angle = tau[:, None].float() * omega[None]                            # ω_i · τ
    return torch.cat([angle.cos(), angle.sin()], dim=-1)                  # ψ(τ)

emb = time_embedding(torch.tensor([100.0, 130.0, 900.0, 930.0]))
print(emb[0] @ emb[1], emb[2] @ emb[3])   # 72.0219  72.0218：只依赖差 30
```

**适用条件。** 这组频率是为 $`\tau\in[0,1000]`$ 量级设计的。连续时间模型的 $`u`$ 或流时间 $`t`$ 取值在 $`[0,1]`$，要先乘 1000 再嵌入，否则最高频 $`\omega_0=1`$ 在整个区间上只转过 1 弧度，各维几乎是常数（练习 4）。EDM 的 $`c_{\mathrm{noise}}=\tfrac14\ln\bar\sigma`$（08 章 §5.2）处理的是另一件事：$`\bar\sigma`$ 从 0.002 到 80 跨四个多数量级，取对数后，同样的倍数变化对应同样大小的输入变化。它的取值只在约 $`-1.6`$ 到 $`1.1`$ 之间，要分得细就得配更高的频率，例如随机傅里叶特征。

**推导起点：** $`\psi(\tau)\cdot\psi(\tau')`$ 按频率配对，用余弦差角公式。

### 2.4 时间怎样进入残差块

**两种做法。** 设残差块第一个卷积之后的特征是 $`h_{\mathrm{mid}}\in\mathbb R^{C\times H\times W}`$。

- **相加**（DDPM）：$`h_{\mathrm{mid}}\leftarrow h_{\mathrm{mid}}+W_ee`$，$`W_e`$ 是线性层，$`W_ee\in\mathbb R^{C}`$ 在空间上广播。时间只能给每个通道加一个偏置。
- **scale/shift**（ADM 的 AdaGN，源自 FiLM）：把 $`e`$ 线性映射成每通道一个缩放 $`y_s`$ 和一个平移 $`y_b`$，合起来 $`(y_s,y_b)\in\mathbb R^{2C}`$，作用在归一化层的输出上。这种“由条件算出缩放和平移”的操作就叫**调制**（modulation）：

```math
\mathrm{AdaGN}(h_{\mathrm{mid}},e)=y_s\odot\mathrm{GroupNorm}(h_{\mathrm{mid}})+y_b .
```

**为什么乘法重要。** §2.2 说不同噪声水平需要不同的增益 $`G(f)`$。把通道理解成不同的特征检测器（不同频带、不同方向），$`y_s`$ 就是按噪声水平给每个通道乘一个增益，可以把某些通道整个关掉或放大。

举一个通道、四个位置的例子，归一化后的特征是 $`[1,-1,1,-1]`$。加偏置 0.5 得 $`[1.5,-0.5,1.5,-0.5]`$，起伏的幅度仍是 2，条纹还在；乘 $`y_s=0.1`$ 得 $`[0.1,-0.1,0.1,-0.1]`$，条纹被压到十分之一。偏置要靠后面的非线性才能间接做到这件事。

GroupNorm 先把特征标准化，$`y_s,y_b`$ 再重新定它的尺度和中心，所以调制的效果不受上游特征幅度的影响。ADM 表 3 的消融（70 万步）：AdaGN 的 FID 为 13.06，相加再 GroupNorm 为 15.08。

类别条件走同一条路：类别嵌入加到 $`e`$ 上，一起调制。这是“全局条件”的标准接口，§3 的 adaLN 是它在 Transformer 里的对应物。

```python
class ResBlock(nn.Module):
    def __init__(self, ch, emb_dim, groups=8):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(groups, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(groups, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * ch)              # e -> (y_s, y_b)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)

    def forward(self, h, e):
        mid = self.conv1(F.silu(self.norm1(h)))            # h_mid
        y_s, y_b = self.emb(e)[:, :, None, None].chunk(2, dim=1)
        mid = (1 + y_s) * self.norm2(mid) + y_b            # AdaGN
        return h + self.conv2(F.silu(mid))                 # 初始化时输出等于 h
```

实现里把缩放写成 $`1+y_s`$，使 $`y_s=0`$ 对应“不调制”。最后一个卷积零初始化，整个块在初始化时是恒等映射；§3.3 会把这个技巧讲透。

### 2.5 注意力为什么只放在低分辨率

卷积的感受野靠堆叠和降采样慢慢扩大；自注意力一层就让每个位置看到所有位置。U-Net 在特征图上做自注意力时，每个空间位置是一个 token，$`L=HW`$，宽度是通道数 $`C`$。

**成本对比。** 一个 $`k\times k`$ 卷积在每个输出位置、每个输出通道上做 $`k^2C`$ 次乘加，共 $`HW\cdot k^2C^2`$ 次。一个残差块有两个 3×3 卷积，共 $`18LC^2`$ 次乘加。自注意力先算 $`L\times L`$ 的分数矩阵，每个元素是两个 $`C`$ 维向量的内积，共 $`L^2C`$ 次乘加；再用它对 $`L`$ 个 $`C`$ 维向量加权求和，又是 $`L^2C`$ 次。这两步与一个残差块之比为

```math
\frac{2L^2C}{18LC^2}=\frac{L}{9C}.
```

在 256×256、$`C=256`$ 的最高一级，$`L=65536`$，这个比值是 28：一层注意力抵 28 个残差块，每个头的注意力矩阵有 $`L^2\approx4.3\times10^9`$ 个元素。在 32×32、$`C=768`$ 的一级，$`L=1024`$，比值是 0.15。所以注意力只放在 32×32 及以下，那里 token 少，而且低分辨率特征恰好承担 §2.2 里的全局内容推断。

**推导起点：** 卷积每个输出元素 $`k^2C`$ 次乘加；注意力矩阵 $`L\times L`$。

### 2.6 U-Net 留下的问题

- **贵。** 像素空间的 ADM 在 256×256 上一次前向是 1120 Gflops（DiT 论文表 6 的口径）。Latent Diffusion（11 章）把 U-Net 搬到下采样后的潜空间，LDM-4 降到 104 Gflops。
- **超参数多且互相纠缠。** 每级的通道倍数、每级的块数、哪几级放注意力、头数、升降采样方式，都要随分辨率和数据集重调。放大模型没有一个单一的旋钮。
- **潜空间改变了前提。** 256×256 的图像经 8 倍下采样在潜空间只有 32×32。§2.5 的算术说明，在这个尺寸上对**所有**位置做全局注意力是负担得起的。卷积的多尺度结构原本是为了绕开高分辨率下的平方成本，现在这个约束松了。

这三点引出下一节的问题：既然网格只有 32×32，能不能整个网络都用注意力？

## 3. DiT：把去噪网络换成标准 Transformer

DiT（Peebles & Xie, 2022）的做法是尽量照搬 ViT：把潜变量切成 token，过 $`N`$ 个相同的 Transformer 块，再拼回潜变量。它只在两处为扩散做了改动：条件怎样进入块（§3.2–§3.3），以及输出层（§3.1 末）。

![左：DiT 的数据流。带噪潜变量经 patchify 与线性层变成 L 个 d 维 token，加二维正弦位置编码，经过 N 个 DiT 块，最后经 adaLN 与零初始化的线性层输出每个 token 的 p²·2C 维向量，再 unpatchify 回潜变量形状；时间与类别嵌入之和 e 送入每个块与输出层。右：adaLN-Zero 块。注意力支路与 MLP 支路各自先过无参数的 LayerNorm，被 (1+γ) 缩放、β 平移，支路输出乘以初始为零的 α 后加回恒等支路；六个向量由 e 经零初始化的线性层给出](../assets/book12-dit.png)

### 3.1 Patchify：从网格到 token

**做法。** 带噪潜变量 $`z_\tau\in\mathbb R^{C\times H\times W}`$ 切成不重叠的 $`p\times p`$ 小块，每块的 $`p^2C`$ 个数排成一个向量，过一个线性层映到 $`d`$ 维。token 数为

```math
L=\frac{H}{p}\cdot\frac{W}{p}.
```

256×256 的图像经 8 倍 VAE 得到 32×32×4 的潜变量，$`p=2`$ 时 $`L=256`$，每个 token 最初是 $`2\cdot2\cdot4=16`$ 个数。输出端反过来：最后一层把每个 token 从 $`d`$ 维线性映到 $`p^2C_{\mathrm{out}}`$ 维，再按位置拼回 $`C_{\mathrm{out}}\times H\times W`$（unpatchify）。DiT 沿用 Improved DDPM 的可学方差，$`C_{\mathrm{out}}=2C`$，一半是 $`\epsilon_\theta`$，一半是 $`\Sigma_\theta`$；flow matching 模型只输出速度，$`C_{\mathrm{out}}=C`$。

最小的例子：一张 $`4\times4`$ 的单通道图，$`p=2`$，像素按行编号 0 到 15。它切成 $`L=2\cdot2=4`$ 个 token，每个 4 个数：左上 $`[0,1,4,5]`$、右上 $`[2,3,6,7]`$、左下 $`[8,9,12,13]`$、右下 $`[10,11,14,15]`$。没有任何信息丢失，只是换了排法。

```python
def patchify(z, p):                                        # z: [B, C, H, W]
    B, C, H, W = z.shape
    z = z.reshape(B, C, H // p, p, W // p, p)
    return z.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)

def unpatchify(tok, p, H, W):                              # tok: [B, L, p*p*C]
    B, L, m = tok.shape
    C = m // (p * p)
    tok = tok.reshape(B, H // p, W // p, p, p, C)
    return tok.permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)

z = torch.randn(2, 4, 32, 32)
tok = patchify(z, 2)                   # [2, 256, 16]：L = 256，每个 token 16 维
assert torch.equal(unpatchify(tok, 2, 32, 32), z)
```

patchify 加线性层等价于一个核与步长都是 $`p`$ 的卷积。维度顺序的细节和这个等价性的数值检查见阅读卡[从空间网格到 Transformer](../readings/spatial-tokens-and-position.md)。

**$`p`$ 是算力旋钮。** $`p`$ 减半，$`L`$ 变 4 倍，算力至少变 4 倍（§5.5），而参数量几乎不变：$`p`$ 只影响首尾两个线性层。所以同一个模型可以在“token 少、每个 token 粗”和“token 多、每个 token 细”之间滑动。DiT 论文的结论是细的好得多：DiT-XL 在 40 万步时，$`p=8,4,2`$ 的 FID 分别为 106.41、43.01、19.47。原因有两层：小 patch 让注意力在更细的粒度上建模空间关系；大 patch 要求最后一个线性层从一个 $`d`$ 维向量解码出 $`p^2C_{\mathrm{out}}`$ 个互相关联的数，$`p=8`$ 时是 512 个。

**位置编码。** 自注意力对 token 的排列是等变的：打乱输入顺序，输出按同样方式打乱，网络不知道哪个 token 在图像的哪里。DiT 给每个 token 加上固定的二维正弦位置编码（§2.3 的嵌入函数分别用于行、列坐标再拼接）。之后的模型在这里有不少变化：SD3 为可变宽高比调整了位置网格的取法，2024 年起的模型多用旋转位置编码（RoPE）。等变性的反例与二维编码的构造见同一张阅读卡。

**推导起点：** $`C\times H\times W`$ 按 $`p\times p`$ 不重叠地切，数一数有几块、每块几个数。

### 3.2 条件怎样进入块：四种方案

类别条件的 DiT 要把时间 $`\tau`$ 和类别 $`y`$ 送进网络。两者先各自变成 $`d`$ 维向量（$`\tau`$ 经 §2.3 的正弦嵌入加两层 MLP，$`y`$ 查嵌入表），相加得到 $`e`$。DiT 比较了四种把它接进块的方式：

| 方案 | 做法 | 每块参数 | Gflops | FID-50K（40 万步） |
| --- | --- | --- | --- | --- |
| In-context | 把 $`\tau`$、$`y`$ 当成两个额外 token 拼到序列里，块不改 | $`12d^2`$ | 119.37 | 35.24 |
| Cross-attention | 块里加一层交叉注意力，query 是图像 token，key/value 是 $`\tau`$、$`y`$ 两个 token | $`16d^2`$ | 137.62 | 26.14 |
| adaLN | 用 $`e`$ 回归每个 LayerNorm 的 $`\gamma,\beta`$ | $`16d^2`$ | 118.56 | 25.21 |
| adaLN-Zero | 再回归残差门控 $`\alpha`$，并把回归层零初始化 | $`18d^2`$ | 118.64 | 19.47 |

Gflops 与 FID 来自 DiT 论文表 4（DiT-XL/2，$`d=1152`$，$`N=28`$）。“每块参数”只数权重：一个 $`d\to d`$ 的线性层是 $`d^2`$，注意力有四个（$`4d^2`$），MLP 是 $`d\to4d\to d`$（$`8d^2`$），合计 $`12d^2`$（§5.1 细数）。交叉注意力再加四个投影；adaLN 要从 $`e`$ 算出 $`\gamma_1,\beta_1,\gamma_2,\beta_2`$ 四个向量，是 $`d\to4d`$；adaLN-Zero 多两个门控，是 $`d\to6d`$。乘以 $`N`$ 得 446M、595M、595M、669M，对应表 4 的 449M、598M、600M、675M。

读这张表：

- **adaLN 的算力开销可以忽略。** 调制向量每张图只算一次、对所有 token 共用，而交叉注意力要对每个 token 做投影，多出约 16% 的 Gflops（练习 1）。
- **同样的信息，接法不同，FID 从 35.24 到 19.47。** In-context 让条件与 256 个图像 token 平等竞争注意力；adaLN 把条件直接乘到每个 token 的每个通道上。对“噪声水平”这种要改变整个网络行为的全局条件（§2.2），乘性调制是更直接的接口，这与 §2.4 的结论一致。
- **adaLN 与 adaLN-Zero 的差别只在初始化和一个门控**，FID 从 25.21 降到 19.47。下一小节专讲它。

### 3.3 adaLN-Zero：每个块从恒等映射出发

**定义。** 一个标准的 pre-LN（归一化放在支路入口）Transformer 块是 $`h\leftarrow h+\mathrm{Attn}(\mathrm{LN}(h))`$，$`h\leftarrow h+\mathrm{MLP}(\mathrm{LN}(h))`$。$`\mathrm{LN}`$ 把每个 token 的 $`d`$ 个数标准化到均值 0、方差 1，通常再乘一个可学缩放、加一个可学偏置。adaLN-Zero 去掉这两个可学参数，换成由条件向量 $`e`$ 回归出来的六个 $`d`$ 维向量：

```math
(\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)=W_{\mathrm{mod}}\,\mathrm{SiLU}(e)+b_{\mathrm{mod}},\qquad W_{\mathrm{mod}}\in\mathbb R^{6d\times d},
```

```math
h\leftarrow h+\alpha_1\odot\mathrm{Attn}\big((1+\gamma_1)\odot\mathrm{LN}(h)+\beta_1\big),\qquad h\leftarrow h+\alpha_2\odot\mathrm{MLP}\big((1+\gamma_2)\odot\mathrm{LN}(h)+\beta_2\big).
```

$`\gamma,\beta`$ 调制支路的输入，$`\alpha`$ 是支路输出加回残差流之前的逐通道门控：某个通道的 $`\alpha=0`$，支路就完全改不动它。$`h`$ 每行是一个 token，六个向量对所有行相同。**Zero** 指 $`W_{\mathrm{mod}}`$ 与 $`b_{\mathrm{mod}}`$ 初始化为零。

**推导一：初始化时每个块是恒等映射。** 先看第 0 步网络输出什么。$`W_{\mathrm{mod}}=0,\ b_{\mathrm{mod}}=0`$ 时，对任何 $`e`$ 都有 $`\alpha_1=\alpha_2=0`$。代入上式，两条支路的输出都乘以零：

```math
h\leftarrow h+0\odot\mathrm{Attn}(\cdots)=h .
```

每个块原样输出输入，$`N`$ 个块叠起来还是恒等：$`h_N=h_0`$，与块内部的注意力和 MLP 权重无关。DiT 还把输出层的线性层零初始化（论文 §4 的训练设置），所以整个网络在初始化时输出恒为零。对 $`\epsilon`$ 预测，这意味着第一步的损失是 $`\mathbb E\Vert\epsilon\Vert^2/D=1`$（$`D`$ 是输出维数），即“预测目标均值”的基线，可以当作一项检查。

**推导二：零初始化不会卡住梯度。** 输出全是零，网络还学得动吗？先看一个标量例子：支路是 $`F=wh`$，$`h'=h+\alpha\,w\,h`$，取 $`h=1`$、$`w=0.5`$、$`\alpha=0`$，目标是 2，损失 $`\tfrac12(h'-2)^2`$，学习率 1。

| 步 | $`h'`$ | $`\rho=h'-2`$ | $`\alpha`$ 的梯度 $`\rho\,wh`$ | $`w`$ 的梯度 $`\rho\,\alpha h`$ |
| --- | --- | --- | --- | --- |
| 0（$`\alpha=0`$） | 1 | $`-1`$ | $`-0.5`$ | 0 |
| 1（$`\alpha=0.5`$） | 1.25 | $`-0.75`$ | $`-0.375`$ | $`-0.375`$ |

第 0 步只有 $`\alpha`$ 能动；它一离开零，$`w`$ 也开始动。若 $`w`$ 起初也是 0，两个梯度就永远是 0。

这是 [10 章 §9.3](10-conditioning-guidance.md) 的一般原则：支路输出是两个因子的乘积时，每个因子的梯度正比于另一个因子，所以**只把一个因子置零**，函数值为零，被置零的那个因子梯度非零。下面写成向量形式，再看多层网络里的后果。

把一条支路写成 $`h'=h+\alpha\odot F_\phi(h)`$，$`\phi`$ 是支路内部的权重，损失记为 $`\mathcal L`$，$`\rho=\partial\mathcal L/\partial h'`$ 是从下游传回来的梯度。两个因子是门控 $`\alpha`$ 与支路输出 $`F_\phi(h)`$。为了少写求和，下式只看一个 token（多个 token 时把各自的贡献相加）；$`\partial F_\phi/\partial\phi`$ 是支路输出对其权重的 Jacobian。对两组参数用链式法则：

```math
\frac{\partial\mathcal L}{\partial\alpha}=\rho\odot F_\phi(h),\qquad \frac{\partial\mathcal L}{\partial\phi}=\Big(\frac{\partial F_\phi}{\partial\phi}\Big)^{\!\top}(\alpha\odot\rho).
```

在 $`\alpha=0`$ 处：

- $`\partial\mathcal L/\partial\phi=0`$。支路内部的权重暂时收不到梯度。
- $`\partial\mathcal L/\partial\alpha=\rho\odot F_\phi(h)`$，不为零：$`F_\phi`$ 是随机初始化的，输出非零。再往前一步，$`\alpha`$ 是 $`W_{\mathrm{mod}}\,\mathrm{SiLU}(e)+b_{\mathrm{mod}}`$ 的一段，这一层本身又是“零权重乘非零输入”，所以 $`\partial\mathcal L/\partial W_{\mathrm{mod}}=(\partial\mathcal L/\partial\alpha)\,\mathrm{SiLU}(e)^\top`$ 也不为零。
- 残差流上 $`\partial h'/\partial h=I+\partial(\alpha\odot F_\phi)/\partial h=I`$，梯度 $`\rho`$ 原封不动地传给前面每一个块，没有被 $`N`$ 层随机变换扭曲。

于是训练是逐级“解锁”的：门控先离开零，支路内部的权重随后开始收到梯度。DiT 的输出层也是零初始化，所以再多一拍：

1. **第 0 步：只有输出层动。** 输出是 $`h_NW_{\mathrm{out}}`$，传回 $`h_N`$ 的梯度要乘 $`W_{\mathrm{out}}^\top=0`$，所以块里的 $`\rho=0`$；$`W_{\mathrm{out}}`$ 自己的梯度正比于 $`h_N\ne0`$。
2. **第 1 步：调制层加入。** $`W_{\mathrm{out}}\ne0`$，$`\rho`$ 不再为零，但 $`\alpha`$ 仍是零，只有 $`W_{\mathrm{mod}}`$ 收到梯度。
3. **第 2 步起：注意力与 MLP 加入。** $`\alpha\ne0`$，$`\phi`$ 的梯度里的因子 $`\alpha\odot\rho`$ 不再为零。

![左：初始化时残差流相对输入的偏离。默认初始化的 adaLN 经过 12 个块后偏离约为输入范数的 3 倍，adaLN-Zero 恒为 0。中：adaLN-Zero 前四个优化步里四组参数的梯度范数（对数坐标）。第 0 步只有输出层，第 1 步多了调制层，第 2 步起注意力与 MLP 也有梯度。右：玩具任务上两种初始化的训练损失，各三个种子，adaLN-Zero 下降更快](../assets/book12-adaln-zero.png)

图是一个小实验（实际测量：16×16 单通道圆与方块图像，$`p=4`$，$`d=48`$，$`N=12`$，rectified flow 速度损失，AdamW 学习率 $`10^{-3}`$，batch 64，300 步，各 3 个种子；`scripts/figures/book12_adaln_zero.py`，CPU 约一分半钟）。左图：不带门控的 adaLN 在初始化时，12 个块把残差流改动到输入范数的 3 倍，输出是输入的一个深层随机函数；adaLN-Zero 的偏离恒为零。中图的梯度范数与推导二的三拍一致。右图：第 90–110 步的平均损失是 0.94 对 1.24，第 280–300 步是 0.41 对 0.51。这个玩具只用来看机制；大模型上的证据是 §3.2 表里的 19.47 对 25.21。

```python
class DiTBlock(nn.Module):
    def __init__(self, d, heads, zero=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = Attention(d, heads)                                  # 定义见 §5.3
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))         # W_mod, b_mod
        if zero:
            nn.init.zeros_(self.mod[1].weight); nn.init.zeros_(self.mod[1].bias)

    def forward(self, h, e):                                             # h: [B, L, d], e: [B, d]
        g1, b1, a1, g2, b2, a2 = self.mod(e)[:, None].chunk(6, dim=-1)   # γ1 β1 α1 γ2 β2 α2
        h = h + a1 * self.attn((1 + g1) * self.norm1(h) + b1)
        return h + a2 * self.mlp((1 + g2) * self.norm2(h) + b2)

blk, h, e = DiTBlock(64, 4), torch.randn(2, 16, 64), torch.randn(2, 64)
out = blk(h, e)
assert torch.equal(out, h)                       # 推导一：恒等
out.pow(2).sum().backward()                      # 推导二：W_mod 的梯度范数 122.96，
                                                 # attn.qkv 与 mlp 第一层的梯度范数 0.00
```

**为什么恒等初始化有好处。**

- **深网络从浅网络出发。** 初始化时 $`N`$ 层网络的行为等于零层，信号的尺度不随深度变化，前几步的更新不需要先纠正随机初始化造成的输出。
- **每个块只需学“增量”。** 训练过程中，一个块对残差流的贡献从零连续长出来，块之间的配合不必一开始就对。

**这个技巧的谱系。** 同一个想法反复出现：

- ResNet 的大批量训练（Goyal et al., 2017）：把每个残差块最后一个 BatchNorm 的缩放系数初始化为零，块在初始化时是恒等。DiT 论文引的就是这一条。
- Fixup（2019）与 ReZero（2020）：不用归一化层，靠把残差支路初始化为零（或乘一个初值为零的可学标量）训练很深的网络。adaLN-Zero 的 $`\alpha`$ 就是一个由条件决定的、逐通道的 ReZero 门控。
- 扩散 U-Net：每个残差块最后一个卷积零初始化（§2.4 的代码）。
- ControlNet（[10 章 §9](10-conditioning-guidance.md)）：控制分支通过零初始化的 1×1 卷积接入冻结的主干，置零的因子是连接层，非零的因子是预训练副本的输出。

**一个要避开的初始化。** 推导二依赖“$`\alpha=0`$ 但 $`F_\phi(h)\ne0`$”。若把支路的最后一层也零初始化，$`\alpha`$ 与 $`F_\phi`$ 同时为零，两边的梯度都含对方这个零因子，参数永远不动（练习 3；10 章 §9.3 表的第三行）。乘积的两个因子只置零一个。

**推导起点：** $`h'=h+\alpha\odot F_\phi(h)`$ 在 $`\alpha=0`$ 处对 $`\alpha`$ 与 $`\phi`$ 分别求导。

### 3.4 设计取舍

- **adaLN 只能表达全局条件。** $`\gamma,\beta,\alpha`$ 对所有 token 相同，它能告诉网络“现在是什么噪声水平、画哪一类”，不能告诉网络“左上角画什么”。类别和时间够用；一段文本有几十个 token，各自对应图像的不同部分，要另一种接口（§4）。
- **调制层占三分之一参数。** 每块 $`6d^2`$，而注意力加 MLP 是 $`12d^2`$。条件只有时间时，28 个块各自从同一个 $`e`$ 回归调制向量是冗余的。PixArt-α（2023）改成 adaLN-single：全网络共用一个 MLP 算出一组调制向量，每块只加一个可学的偏移。它的块里另有一层交叉注意力（$`4d^2`$），所以每块从 $`22d^2`$ 降到 $`16d^2`$；$`28\times6\times1152^2=223`$M，对上论文报告的 833M 降到 611M。
- **U 形结构不是必需的。** DiT 没有降采样、没有长跳连，$`N`$ 个块都在同一分辨率上工作，ImageNet 上仍然超过了 U-Net。§2.2 要求的“高频直通”由逐块的残差连接承担：每个 token 的信息沿残差流一路传到输出，恒等初始化正好让这条通路从一开始就畅通。它也没有 U-Net 那样的瓶颈：$`p=2`$ 时一个 token 只装 16 个数，宽度却有 1152。
- **长跳连仍是可选项。** 同期的 U-ViT（2022）走了另一条路：也用 ViT，但把时间和条件都当 token，并在浅层与深层之间保留长跳连，消融显示长跳连有帮助。两种设计都能工作，后来的大模型多数沿用 DiT 的无跳连形式，换来结构的一致。

## 4. 文本条件：从交叉注意力到 MMDiT

### 4.1 三种接法

文本提示先由冻结的文本编码器变成一串 token $`c\in\mathbb R^{L_c\times d}`$（编码器输出经线性层映到宽度 $`d`$）。把它接进 Transformer 有三种方式：

| 接法 | 文本 token 的权重 | 文本 token 是否被更新 | 图像与文本的交互 | 代表 |
| --- | --- | --- | --- | --- |
| 交叉注意力 | 只有 K、V 投影 | 否，每一层用同一份编码器输出 | 单向：图像读文本 | Stable Diffusion 的 U-Net，PixArt-α |
| In-context（单流） | 与图像共用全部权重 | 是 | 双向，同一次注意力 | U-ViT |
| 联合注意力（双流） | 文本有自己的一整套权重 | 是 | 双向，同一次注意力 | SD3 的 MMDiT |

交叉注意力里 query、key、value 各来自哪里、mask 怎么加、形状怎么对，见阅读卡[条件怎样进入生成网络](../readings/conditioning-attention.md)；为什么文本要用 token 级的接口见 10 章。本节讲第三种。

### 4.2 MMDiT 块

**动机。** SD3（Esser et al., 2024）的出发点是：文本嵌入和图像潜变量是两种差别很大的表示。让它们共用一套权重（单流），同一个线性层要同时适应两种输入；只用交叉注意力，文本表示在整个网络里不变，无法根据图像当前的状态调整。MMDiT（Multimodal DiT）让两种模态各走各的权重，只在注意力运算里相遇。

![MMDiT 块。左列是文本流，右列是图像流。两条流各自先经自己的 adaLN 调制与自己的 Q、K、V 投影；然后把两条流的 token 拼成一个长为 Lc+Lx 的序列做一次多头注意力，再按模态拆开；之后各自经输出投影、门控残差、adaLN 调制、MLP 与门控残差。时间与池化文本向量组成的条件向量 e 同时调制两条流](../assets/book12-mmdit.png)

**定义。** 每条流有自己的 adaLN 调制、自己的 $`W_Q,W_K,W_V,W_O`$ 和自己的 MLP。记调制后的两条流为 $`\tilde c`$、$`\tilde h`$（各自按 §3.3 的 $`(1+\gamma)\odot\mathrm{LN}(\cdot)+\beta`$ 计算），每行一个 token。上标 $`c`$、$`x`$ 表示这组权重属于文本流还是图像流。联合注意力先各自投影，再上下叠起来（沿序列维拼接）：

```math
Q=\begin{bmatrix}\tilde c\,W_Q^{c}\\ \tilde h\,W_Q^{x}\end{bmatrix},\quad K=\begin{bmatrix}\tilde c\,W_K^{c}\\ \tilde h\,W_K^{x}\end{bmatrix},\quad V=\begin{bmatrix}\tilde c\,W_V^{c}\\ \tilde h\,W_V^{x}\end{bmatrix}\in\mathbb R^{(L_c+L_x)\times d},
```

```math
A=\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_h}}\Big)\in\mathbb R^{(L_c+L_x)\times(L_c+L_x)},\qquad \begin{bmatrix}y^{c}\\ y^{x}\end{bmatrix}=AV .
```

（多头时对每个头分别做，这里写单头的形式。）输出按模态拆开，各自过输出投影、乘门控、加回各自的残差流：$`c\leftarrow c+\alpha_1^{c}\odot y^{c}W_O^{c}`$，$`h\leftarrow h+\alpha_1^{x}\odot y^{x}W_O^{x}`$。之后两条流各自过自己的 MLP。

**一次注意力里有四种交互。** $`A`$ 的第 $`i`$ 行是第 $`i`$ 个 token 分给所有 token 的注意力权重。把行和列都按模态分开，箭头指向“读”的一方：

```math
A=\begin{bmatrix}A_{c\leftarrow c}&A_{c\leftarrow x}\\ A_{x\leftarrow c}&A_{x\leftarrow x}\end{bmatrix}.
```

$`A_{x\leftarrow x}`$ 是图像自注意力，$`A_{x\leftarrow c}`$ 是图像读文本（交叉注意力做的事），$`A_{c\leftarrow x}`$ 是文本读图像，$`A_{c\leftarrow c}`$ 是文本自注意力。四块在同一个 softmax 里归一化：一个图像 token 的注意力总量为 1，在“看别的图像位置”与“看文本”之间分配。

**代入数字。** 设 $`L_c=1`$、$`L_x=2`$，某个图像 token 对两个图像 token 的分数都是 0。它对文本 token 的分数是 1 时，权重为 $`\exp(1)/(\exp(1)+1+1)=0.58`$，两个图像 token 各 0.21；分数是 $`-2`$ 时，文本的权重降到 0.06，图像各 0.47。也就是说，这个位置可以自己决定“这一层基本不看文本”。换成独立的交叉注意力层，softmax 里只有这一个文本 token，权重恒为 1，读多少只能靠别的机制调节。

U-Net 里自注意力和交叉注意力正是两个独立的层，各自归一化、各加一次残差。MMDiT 把它们合成一步，并且多出 $`A_{c\leftarrow x}`$：文本表示逐层被图像更新。

```python
class JointAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv_x, self.out_x = nn.Linear(d, 3 * d), nn.Linear(d, d)   # 图像流：W_Q^x W_K^x W_V^x, W_O^x
        self.qkv_c, self.out_c = nn.Linear(d, 3 * d), nn.Linear(d, d)   # 文本流：W_Q^c W_K^c W_V^c, W_O^c

    def forward(self, x, c):                                            # x: [B, Lx, d], c: [B, Lc, d]
        B, Lx, d = x.shape
        qkv = torch.cat([self.qkv_c(c), self.qkv_x(x)], dim=1)          # 拼成 Lc + Lx
        q, k, v = qkv.view(B, -1, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, d)
        return self.out_x(y[:, -Lx:]), self.out_c(y[:, :-Lx])           # 拆开，各用各的 W_O
```

**全局条件仍走 adaLN。** SD3 用三个文本编码器（两个 CLIP 加一个 T5），输出分两路进入网络：

- **整句摘要走调制。** 两个 CLIP 的池化输出（每句话一个向量）拼成 2048 维，与时间嵌入一起组成 $`e`$，调制两条流。
- **逐词内容走注意力。** 两个 CLIP 的逐 token 隐状态拼成 77×2048，补零到 77×4096；再与 T5 的 77×4096 沿序列拼接，得到 $`L_c=77+77=154`$ 个文本 token。

图像一侧是 16 通道、8 倍下采样的潜变量，$`p=2`$。

### 4.3 设计取舍

- **参数翻倍，算力不变。** 双流块的权重是单流的两倍，但每个 token 只经过自己那一套权重，运算量与把 $`L_c+L_x`$ 个 token 送进一个单流块相同（练习 5）。多出来的参数是“每种模态专用”的容量。
- **SD3 的对比实验**（论文 §5.2.3 与图 4，CC12M）：同一训练设置下，普通 DiT（文本与图像 token 拼接、共用权重）不如 UViT；带交叉注意力的 DiT（CrossDiT，即 PixArt-α 的块）好于 UViT；MMDiT 明显好于两者。这里的 UViT 是 Hoogeboom et al.（2023，simple diffusion）的 U-Net 与 Transformer 混合结构，不是 §3.4 提到的 Bao et al. 的 U-ViT。给 CLIP 和 T5 再分开用第三套权重只有很小的增益，所以定为两套。
- **按一个数放大。** SD3 用块数 $`N`$ 参数化整个模型：$`d=64N`$，头数等于 $`N`$。最大的模型 $`N=38`$，$`d=2432`$。每块两条流各有 $`12d^2`$ 的注意力加 MLP 与 $`6d^2`$ 的调制层，$`38\times36\times2432^2\approx8.1\times10^9`$，与论文所说的 8B 相符（理论估算，忽略偏置与首尾层）。
- **高分辨率下的稳定性。** 模型放大、分辨率升高后，注意力分数 $`QK^\top`$ 会随训练不断变大，导致混合精度训练不稳定。SD3 在做内积之前对 $`Q`$ 和 $`K`$ 各加一个带可学缩放的 RMSNorm（除以向量的均方根），分数的大小就不再随权重一起膨胀（论文 §5.3.2 的 QK-normalization）。
- **之后的变化（前沿，2024–2025）。** FLUX.1（2024）在 19 个双流块之后把两种 token 拼成一个序列，改用 38 个共享权重的单流块（官方仓库的模型配置）；视频模型里交叉注意力（如 Wan，2025，文本经 umT5 编码后由每个块的交叉注意力读入）与联合注意力两种接法并存，见 [18 视频 DiT](18-video-dit.md)。

**推导起点：** 两条流各自投影成 $`Q,K,V`$，沿序列拼接，做一次注意力，把 $`A`$ 按模态分成四块。

## 5. 参数量与 FLOPs

估算一个模型多大、多贵，不需要跑代码。本节对一个标准的 pre-LN Transformer 块（多头自注意力加 MLP，MLP 隐层宽度 $`4d`$）数参数和运算，再用它复算 DiT 论文的表。

### 5.1 参数量：每块 $`12d^2`$

一个 $`d_{\mathrm{in}}\to d_{\mathrm{out}}`$ 的线性层有 $`d_{\mathrm{in}}d_{\mathrm{out}}`$ 个权重和 $`d_{\mathrm{out}}`$ 个偏置。

| 部件 | 线性层 | 权重 | 偏置等 |
| --- | --- | --- | --- |
| 注意力的 $`W_Q,W_K,W_V`$ | 三个 $`d\to d`$ | $`3d^2`$ | $`3d`$ |
| 注意力的输出投影 $`W_O`$ | $`d\to d`$ | $`d^2`$ | $`d`$ |
| MLP 第一层 | $`d\to4d`$ | $`4d^2`$ | $`4d`$ |
| MLP 第二层 | $`4d\to d`$ | $`4d^2`$ | $`d`$ |
| 两个 LayerNorm | — | — | $`4d`$ |
| **合计** | | $`12d^2`$ | $`13d`$ |

头数 $`n_h`$ 不出现：多头只是把 $`d`$ 维切成 $`n_h`$ 段分别做内积，不改变投影矩阵的形状。token 数 $`L`$ 也不出现：所有 token 共用同一组权重。主项 $`12d^2`$ 里，注意力占三分之一，MLP 占三分之二。

带条件的变体在此基础上加：adaLN-Zero 的调制层 $`d\to6d`$ 是 $`6d^2`$（共 $`18d^2`$）；一层交叉注意力是 $`4d^2`$；MMDiT 两条流是 $`2\times18d^2`$。整个模型约为 $`N`$ 乘以每块参数，首尾的嵌入层与输出层在 $`d`$ 较大时可以忽略。

### 5.2 FLOPs：每块 $`24Ld^2+4L^2d`$

**计数规则。** 目标是把一个块拆成几次矩阵乘法，逐个数。$`m\times n`$ 的矩阵乘 $`n\times k`$，结果有 $`mk`$ 个元素，每个是 $`n`$ 项乘积之和，共 $`mnk`$ 次乘法和约 $`mnk`$ 次加法。把一次“乘再加”（multiply-accumulate，MAC）记为 2 FLOPs，矩阵乘法是 $`2mnk`$ FLOPs。例如 $`2\times3`$ 乘 $`3\times4`$：8 个元素，每个 3 次乘加，共 24 次乘加、48 FLOPs。$`L`$ 个 token 过一个 $`d_{\mathrm{in}}\to d_{\mathrm{out}}`$ 的线性层，是 $`L\times d_{\mathrm{in}}`$ 乘 $`d_{\mathrm{in}}\times d_{\mathrm{out}}`$，共 $`2Ld_{\mathrm{in}}d_{\mathrm{out}}`$ FLOPs。

| 步骤 | 矩阵乘法的形状 | FLOPs |
| --- | --- | --- |
| $`Q,K,V`$ 投影 | 三次 $`(L\times d)(d\times d)`$ | $`6Ld^2`$ |
| 注意力分数 $`QK^\top`$ | 每个头 $`(L\times d_h)(d_h\times L)`$，共 $`n_h`$ 个头 | $`2L^2d_h\cdot n_h=2L^2d`$ |
| 加权求和 $`AV`$ | 每个头 $`(L\times L)(L\times d_h)`$，共 $`n_h`$ 个头 | $`2L^2d`$ |
| 输出投影 $`W_O`$ | $`(L\times d)(d\times d)`$ | $`2Ld^2`$ |
| MLP 第一层 | $`(L\times d)(d\times4d)`$ | $`8Ld^2`$ |
| MLP 第二层 | $`(L\times4d)(4d\times d)`$ | $`8Ld^2`$ |
| **合计** | | $`24Ld^2+4L^2d`$ |

第二、三行用到 $`n_h\,d_h=d`$：头数在这里也消掉了。没有计入的运算（LayerNorm、softmax、GELU、偏置、残差相加）是 $`O(Ld)`$ 或 $`O(n_hL^2)`$，与主项之比约为 $`1/d`$ 或 $`1/d_h`$。

**两项各自的含义。**

- $`24Ld^2`$：对每个 token 独立做的线性变换，与 token 数成正比。其中 MLP 占 $`16Ld^2`$，是注意力四个投影的两倍。
- $`4L^2d`$：token 两两之间的交互，与 token 数的平方成正比。这是注意力独有的，也是唯一让 token 互相看见的地方。

**训练成本。** 反向传播约为前向的两倍，一个训练步约 3 倍前向。DiT 论文用“模型 Gflops × batch × 步数 × 3”估算训练总算力。

**一个单位陷阱。** DiT 论文表里的“Gflops”把一次乘加记为 1（§5.4 的复算确认了这一点），是上式的一半：$`12Ld^2+2L^2d`$。PyTorch 自带的 `FlopCounterMode` 记为 2。比较两个来源的数字前先核对口径。

### 5.3 代码：算式对上 PyTorch

```python
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)).softmax(dim=-1)   # A: [B, h, L, L]
        return self.out((attn @ v).transpose(1, 2).reshape(B, L, d))

class Block(nn.Module):                                    # 标准 pre-LN 块
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

def block_params(d):    return 12 * d**2 + 13 * d              # §5.1
def block_flops(L, d):  return 24 * L * d**2 + 4 * L**2 * d    # §5.2，一次乘加 = 2 FLOPs

d, heads, L = 64, 4, 50
block = Block(d, heads)
with torch.utils.flop_counter.FlopCounterMode(display=False) as counter:
    block(torch.randn(1, L, d))
print(sum(p.numel() for p in block.parameters()), block_params(d))   # 49984    49984
print(counter.get_total_flops(), block_flops(L, d))                  # 5555200  5555200
```

参数量逐个对上（含偏置与 LayerNorm）。`FlopCounterMode` 只统计矩阵乘法，结果与 $`24Ld^2+4L^2d`$ 完全相等：$`24\times50\times64^2=4{,}915{,}200`$，$`4\times50^2\times64=640{,}000`$（PyTorch 2.6，CPU；`scripts/figures/book12_snippets.py`）。

### 5.4 复算 DiT 论文的表

DiT 的四个尺寸是 S（$`N=12,d=384`$）、B（$`12,768`$）、L（$`24,1024`$）、XL（$`28,1152`$），记作 DiT-XL/2 时斜杠后面是 $`p`$。256×256 图像的潜变量是 32×32，$`L=(32/p)^2`$。用 $`N(12Ld^2+2L^2d)`$（论文的乘加口径）和 $`18Nd^2`$ 算。

先手算一行 DiT-XL/2，$`d^2=1152^2\approx1.327\times10^6`$：

- 线性项 $`12Ld^2=12\times256\times1.327\times10^6\approx4.08\times10^9`$；
- 平方项 $`2L^2d=2\times65536\times1152\approx0.15\times10^9`$；
- 每块约 $`4.23\times10^9`$，乘 28 块得 118.4 Gflops；平方项占 $`0.15/4.23\approx3.6\%`$。

其余各行同样计算：

| 模型 | $`L`$ | Gflops 算式 | Gflops 论文 | 参数算式 | 参数论文 | $`L^2`$ 项占比 |
| --- | --- | --- | --- | --- | --- | --- |
| DiT-S/2 | 256 | 6.04 | 6.06 | 31.9M | 33M | 10.0% |
| DiT-B/2 | 256 | 22.95 | 23.01 | 127.4M | 130M | 5.3% |
| DiT-L/2 | 256 | 80.53 | 80.71 | 453.0M | 458M | 4.0% |
| DiT-XL/2 | 256 | 118.38 | 118.64 | 668.9M | 675M | 3.6% |
| DiT-XL/4 | 64 | 28.80 | 29.05 | 668.9M | 675M | 0.9% |
| DiT-XL/8 | 16 | 7.15 | 7.39 | 668.9M | 676M | 0.2% |
| DiT-XL/2，512×512 | 1024 | 524.3 | 524.60 | 668.9M | 675M | 12.9% |

两个算式的误差都在 4% 以内；差的部分是嵌入层、输出层和偏置。最后一列说明一件容易想错的事：**在 256×256 上，DiT 的算力几乎全花在逐 token 的线性层上，注意力矩阵只占 4%。** “Transformer 的成本是平方的”在这个尺寸还没有生效。

### 5.5 随分辨率与 patch 的扩展

**推导：注意力矩阵项的占比。** 两项之比为

```math
\frac{4L^2d}{24Ld^2}=\frac{L}{6d},\qquad\text{占比}=\frac{4L^2d}{24Ld^2+4L^2d}=\frac{L}{L+6d}.
```

$`L=6d`$ 时两项相等。$`L\ll6d`$ 时算力与 $`L`$ 成正比；$`L\gg6d`$ 时与 $`L^2`$ 成正比。

**换成图像尺寸。** 图像边长 $`s`$ 像素，VAE 下采样 $`r`$ 倍后潜变量边长 $`s/r`$，再按 $`p`$ 切块，$`L=(s/(rp))^2`$。$`r`$ 固定时：

- 线性区：算力 $`\propto s^2/p^2`$。边长翻倍或 $`p`$ 减半，算力变 4 倍。
- 平方区：算力 $`\propto s^4/p^4`$。边长翻倍，算力变 16 倍。

![左：DiT-XL 的前向 GFLOPs 随图像边长的变化，四条线对应 patch 边长 1、2、4、8，对数坐标下低分辨率段斜率为 2，高分辨率段趋向斜率 4。中：注意力矩阵项占比随 token 数的变化，三条 S 形曲线对应宽度 384、1152、2432，各自在 L=6d 处过 0.5，三条竖线标出 256 像素图像、1024 像素图像与一段 81 帧视频的 token 数。右：DiT 论文 12 个模型的 Gflops 与 FID 散点图，对数坐标下近似一条直线](../assets/book12-flops.png)

对 DiT-XL（$`d=1152`$），$`6d=6912`$，相当于 $`r=8`$、$`p=2`$ 时 1330 像素见方的图像（$`\sqrt{6912}\times16\approx1330`$）。几个典型位置（中图的三条竖线）：

| 场景 | $`L`$ | $`L/(L+6d)`$，$`d=1152`$ |
| --- | --- | --- |
| 256×256 图像，$`r=8,p=2`$ | 256 | 3.6% |
| 1024×1024 图像，$`r=8,p=2`$ | 4096 | 37% |
| 81 帧 480×832 视频，时间 4 倍、空间 8 倍压缩，patch $`1\times2\times2`$ | 32760 | 83% |

（理论分析，按 §5.2 的算式；视频的 token 数算例见阅读卡 [Wan](../readings/wan-video-2025.md)。）SD3 最大的模型 $`d=2432`$，在 1024×1024 上 $`L_x+L_c=4250`$，占比 23%，每次前向约 $`3.0\times10^{13}`$ FLOPs。

所以平方项是从高分辨率图像开始显著、到视频成为主导的。对付它有三条路：减少 token（更高压缩率的潜空间与更大的 patch，[11](11-latent-tokenizers.md)、[13](13-high-resolution-efficiency.md) 章）；让平方项算得更快、不占内存（FlashAttention，13 章）；把平方换成线性（线性注意力，13 章）。视频的三维 patch $`L=(F'/p_t)(H/p)(W/p)`$（$`F'`$ 是潜变量帧数，$`p_t`$ 是时间方向的 patch 长度）见 [18 章](18-video-dit.md)。

**推导起点：** 矩阵乘法 $`(m\times n)(n\times k)`$ 是 $`2mnk`$ FLOPs；把一个块拆成六次矩阵乘法逐个数。

## 6. 扩展规律：FID 跟着 Gflops 走

DiT 论文最重要的实验不是某个 FID 数字，而是一个 $`4\times3`$ 的网格：四个模型尺寸乘以三个 patch 边长，12 个模型在相同设置下各训练 40 万步（§5.5 图的右图，数据来自论文表 4）。

**发现一：加深加宽、减小 patch，都稳定地降低 FID。** 固定 $`p=2`$，S、B、L、XL 的 FID 是 68.40、43.47、23.33、19.47；固定 XL，$`p=8,4,2`$ 是 106.41、43.01、19.47。

**发现二：决定质量的是 Gflops，不是参数量。** 两组对照：

- 参数相同、算力不同：DiT-S/8、S/4、S/2 都是 33M 参数，FID 从 153.60 降到 68.40。
- 参数不同、算力相近：DiT-S/2（33M，6.06 Gflops）与 DiT-B/4（130M，5.56 Gflops）的 FID 是 68.40 与 68.38。反过来，DiT-XL/8 有 676M 参数但只有 7.39 Gflops，FID 106.41，远不如 130M 参数、23.01 Gflops 的 DiT-B/2（43.47）。

论文正文的说法是“强负相关”，图 8 里标注的相关系数是 $`-0.93`$。本章对表 4 的这 12 个点做对数–对数最小二乘回归，得到 $`\mathrm{FID}\propto\mathrm{Gflops}^{-0.365}`$，$`\log\mathrm{FID}`$ 与 $`\log\mathrm{Gflops}`$ 的相关系数是 $`-0.94`$（`scripts/figures/book12_figures.py` 的输出；只描述 40 万步这一个训练阶段）。按这条线，算力翻倍，FID 降到原来的 $`2^{-0.365}\approx78\%`$。用一对点检验：从 S/2 到 B/2，算力是 $`23.01/6.06\approx3.8`$ 倍，直线预测 FID 乘 $`3.8^{-0.365}\approx0.61`$，实际是 $`43.47/68.40\approx0.64`$。

**为什么是算力而不是参数。** 参数量衡量“模型能存多少”，Gflops 衡量“模型对每个输入做了多少次运算”。减小 patch 不加参数，但让同一组权重在更多、更细的 token 上被调用，并且让注意力在更细的粒度上工作。去噪任务的难度在于逐位置地给出精确数值（§1 的要求 1），在这组实验的范围内，瓶颈是每个输入上的计算量，不是权重的个数。

**发现三：采样时多走几步，补不回模型算力。** 论文 §5.2 与图 10 比较了小模型多步采样与大模型少步采样：采样总算力相同甚至更多时，小模型的 FID 仍然不如大模型。模型本身的容量决定了它学到的 score 有多准，采样器（09 章）只能减小离散化误差。

**与 U-Net 的比较。** DiT-XL/2 在 256×256 上用 118.6 Gflops 取得 FID 2.27（带 classifier-free guidance，训练 700 万步），此前最好的潜空间 U-Net 是 LDM-4 的 3.60（104 Gflops），像素空间 ADM 一次前向是 1120 Gflops。同样的算力量级，更好的 FID。

**这条规律延续到了文生图。** SD3 把 MMDiT 从 $`N=15`$ 放大到 $`N=38`$，验证损失随模型增大而下降，并且与 GenEval（自动检查物体、数量、颜色是否符合提示词）、人工偏好等指标高度相关（论文 §5.3.3 与图 8，2024）。这给了大模型训练一个便宜的监控量：看验证损失就能预判最终质量。

## 7. 为什么从 U-Net 走向 Transformer

把前面几节合起来回答本章的核心问题。

| | 扩散 U-Net | DiT / MMDiT |
| --- | --- | --- |
| 全局交互 | 低分辨率几级的注意力，加逐级扩大的卷积感受野 | 每一层、全分辨率 |
| 局部细节 | 高分辨率卷积与跳连 | 小 patch 加逐块残差 |
| 时间与全局条件 | AdaGN：调制 GroupNorm | adaLN-Zero：调制 LayerNorm，加残差门控 |
| 文本 | 交叉注意力层 | 交叉注意力，或与图像 token 做联合注意力 |
| 放大方式 | 通道倍数、每级块数、注意力位置，逐分辨率调 | $`N`$、$`d`$、$`p`$ 三个数（SD3 只用 $`N`$ 一个数） |
| 成本结构 | 高分辨率几级的卷积占大头 | $`24Ld^2+4L^2d`$，token 少时线性项占大头 |

转向 Transformer 的理由：

1. **可预测地放大。** 结构只有一种块，放大只动两三个数，质量随 Gflops 平滑提高（§6）。这让“投入多少算力换来多少质量”变成可以规划的事。
2. **潜空间拿掉了平方成本的障碍。** 在 32×32 到 128×128 的潜变量网格上，全局注意力是负担得起的（§2.6、§5.5），U-Net 为了绕开它而设计的多尺度结构不再必需。
3. **token 是通用接口。** 文本、图像、视频帧、参考图、相机位姿都可以变成 token 放进同一个序列。MMDiT 的联合注意力（§4）、视频的三维 patch（18 章）、把参考图拼进序列做编辑（10 章的 FLUX.1 Kontext）都是这一点的直接用法。U-Net 每加一种条件就要加一种专用的层。
4. **共享基础设施。** 与语言模型用同一种块，直接受益于为它们开发的注意力实现、混合精度与并行训练工具（13 章）。

**卷积的归纳偏置去哪了。** 卷积内置了局部性和平移等变，数据少时这是帮助。DiT 的结果说明，在 ImageNet 及更大的数据规模上，这些性质可以从数据里学到，不必写进结构；位置信息由位置编码显式给出。

**U-Net 留下了什么。** 多尺度的想法没有消失，它从“网络内部的结构”移到了别处：VAE 承担了最高频的细节（11 章），级联与多分辨率训练承担了分辨率之间的分工（13 章）。在需要直接处理高分辨率网格的场合，带长跳连的 Transformer（U-ViT）与先降采样再升采样的变体仍在使用；卷积 U-Net 本身经过系统的重新设计后在 ImageNet 上依然有竞争力（EDM2，2023）。架构的选择最终由 §5 的账单决定：在给定的 token 数下，哪种结构把算力花得最有效。

## 8. 论文谱系与阅读指引

### 8.1 谱系

| 时间 | 论文 | 分级 | 面对的问题 | 关键想法 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2015-05 | Ronneberger et al., *U-Net*（[1505.04597](https://arxiv.org/abs/1505.04597)） | 了解 | 分割需要同分辨率的逐像素输出 | 编码器–解码器加同分辨率跳连 | — |
| 2017-09 | Perez et al., *FiLM*（[1709.07871](https://arxiv.org/abs/1709.07871)） | 了解 | 怎样让条件改变网络的计算 | 用条件回归每个特征通道的 scale 与 shift | — |
| 2020-06 | Ho et al., *DDPM*（[2006.11239](https://arxiv.org/abs/2006.11239)） | 应读（附录 B） | 去噪网络用什么结构 | PixelCNN++ 式 U-Net，GroupNorm，16×16 自注意力，正弦时间嵌入加进每个残差块 | 结构没有系统调过 |
| 2021-05 | Dhariwal & Nichol, *Diffusion Models Beat GANs*（ADM，[2105.05233](https://arxiv.org/abs/2105.05233)） | 应读（§3） | 扩散模型的 FID 不如 GAN | 架构消融：多分辨率多头注意力、BigGAN 残差块、AdaGN | 像素空间 U-Net 极贵 |
| 2021-12 | Rombach et al., *Latent Diffusion*（[2112.10752](https://arxiv.org/abs/2112.10752)） | 11 章必读 | 像素空间太贵；怎样接文本 | U-Net 搬进潜空间；交叉注意力接文本 | 潜空间里还需要 U-Net 吗 |
| 2022-09 | Bao et al., *All are Worth Words*（U-ViT，[2209.12152](https://arxiv.org/abs/2209.12152)） | 应读 | 能否用 ViT 做扩散骨干 | 时间、条件、图像 patch 全部当 token；保留长跳连 | 条件接口与放大规律没有系统研究 |
| 2022-12 | Peebles & Xie, *Scalable Diffusion Models with Transformers*（DiT，[2212.09748](https://arxiv.org/abs/2212.09748)） | **必读** | U-Net 的归纳偏置是否必需；怎样放大 | 潜空间 ViT；adaLN-Zero；FID 与 Gflops 强相关 | 只有类别条件；固定分辨率 |
| 2023-10 | Chen et al., *PixArt-α*（[2310.00426](https://arxiv.org/abs/2310.00426)） | 应读 | 文生图 DiT 的训练成本 | DiT 加零初始化的交叉注意力；adaLN-single；从 ImageNet 权重出发分三阶段训练 | 文本只能单向注入 |
| 2024-03 | Esser et al., *Scaling Rectified Flow Transformers*（SD3，[2403.03206](https://arxiv.org/abs/2403.03206)） | **必读** | 文生图 Transformer 怎样接文本、怎样放大 | MMDiT 双流联合注意力；按 $`N`$ 放大到 8B；QK 归一化 | token 数随分辨率与时长增长，平方项成为瓶颈（13、18 章） |

**零初始化的支线（了解）。** Goyal et al.（2017）→ Fixup（2019）→ ReZero（2020）→ adaLN-Zero 与 ControlNet 的零卷积，各篇做了什么见 §3.3，链接见文末来源。

**相邻的工作（了解）。** ViT（[2010.11929](https://arxiv.org/abs/2010.11929)）是 DiT 照搬的骨架。SiT（2024，[2401.08740](https://arxiv.org/abs/2401.08740)）保持 DiT 结构不动，只换成 flow matching 的训练目标，把“架构”与“训练目标”两个因素分开（07、08 章）。EDM2（2023，[2312.02696](https://arxiv.org/abs/2312.02696)）重新设计 U-Net 的归一化与权重幅度控制。RoPE（[2104.09864](https://arxiv.org/abs/2104.09864)）是 2024 年起图像与视频 DiT 常用的位置编码。

### 8.2 必读：DiT（2212.09748）

**记号对照。**

| 论文 | 本章 |
| --- | --- |
| $`I`$（潜变量边长），$`C`$ | $`H=W=I`$，$`C`$ |
| $`T=(I/p)^2`$（token 数） | $`L`$（本书 $`T`$ 留给离散步总数） |
| $`N`$，$`d`$ | 相同 |
| $`\gamma,\beta,\alpha`$ | 相同 |
| Gflops | 乘加次数，等于本章 FLOPs 的一半 |

论文没有编号公式，按节和图表读。

1. **§3.2 Diffusion Transformer Design Space**（全文核心，两页）。按四个小标题读：*Patchify*（配图 4，对应本章 §3.1）、*DiT block design*（配图 3，四种条件方案，对应 §3.2–§3.3；adaLN-Zero 的动机只有一段，引 Goyal et al. 的那句是关键）、*Model size*（表 1）、*Transformer decoder*（输出层）。
2. **§5 开头到 “DiT Gflops are critical”**：图 5 是四种条件方案的训练曲线；图 6 是放大模型与减小 patch 的曲线；图 8 是 Gflops 对 FID 的散点图（图内标注相关系数 −0.93），本章 §6 的依据。
3. **附录 A 的表 4**：12 个模型加四种块的 Gflops、参数量、FID。用本章 §5.4 的算式自己复算一遍。
4. **§5.2 Scaling Model vs. Sampling Compute**（图 10）：采样算力补不回模型算力。
5. **§5.1**：表 2、表 3 两张与已有方法比较的表，知道 256×256 的 2.27 与 512×512 的 3.04 即可。

**可以先跳过：** §3.1（DDPM、CFG、LDM 的复述，05、10、11 章已讲）；附录 D（VAE 解码器的消融）；样本图。

**读的时候带着的问题。** 论文的扩散设置沿用 ADM（噪声日程、可学方差、$`\epsilon`$ 预测），只换了骨干。所以它的结论是关于**架构**的；训练目标的改进是 SiT 与 SD3 的事。

### 8.3 必读：SD3（2403.03206）

这篇论文有两条线：训练目标（rectified flow 与时间步采样，08 章 §7 已讲）与架构。本章只读架构这条线。

**记号对照。** 论文的时间是 $`z_t=(1-t)x_0+t\epsilon`$，$`t=1`$ 是噪声，对应本书的扩散时间 $`u`$。论文用 $`d`$ 表示**块数**（本章的 $`N`$），宽度是 $`64d`$；在 §5.2.1 里 $`d`$ 又表示潜变量通道数。$`c_{\mathrm{vec}}`$ 是池化文本向量（进入本章的 $`e`$），$`c_{\mathrm{ctxt}}`$ 是文本 token 序列（本章的 $`c`$）。

1. **§4 Text-to-Image Architecture 与图 2**：先看图 2(a) 的整体数据流和 2(b) 的一个 MM-DiT 块，再读正文。对应本章 §4.2。模型尺寸的参数化（宽度 $`64d`$、头数 $`d`$）也在这一节。
2. **附录 B.2**：三个文本编码器的输出怎样拼成 $`c_{\mathrm{vec}}\in\mathbb R^{2048}`$ 与 154×4096 的 $`c_{\mathrm{ctxt}}`$。
3. **§5.2.3 Improved Text-to-Image Backbones 与图 4**：DiT、CrossDiT、UViT（Hoogeboom et al. 的版本）、MMDiT（两套与三套权重）的对比。对应本章 §4.3。
4. **§5.3.2 Finetuning on High Resolutions**：三个小标题。*QK-Normalization*（图 5）；*Positional Encodings for Varying Aspect Ratios*；*Resolution-dependent shifting of timestep schedules*（式 23，属于 13 章）。
5. **§5.3.3 与图 8**：放大规律，验证损失与指标的相关性。

**可以先跳过（就本章而言）：** §2–§3 与 §5.1（训练目标，回到 08 章对照着读）；§5.2.1（自编码器通道数，11 章）；§5.2.2（合成字幕）；附录 C–E。

### 8.4 应读论文怎么读

- **ADM（2105.05233）§3。** 两页。§3 的列表是五项架构改动，表 1 是逐项消融，表 2 是注意力头的配置；§3.1 定义 AdaGN，表 3 是它与相加的对比。§4 的 classifier guidance 属于 10 章。
- **U-ViT（2209.12152）§3。** 图 1 是结构。§3.1 的五组消融（图 2）值得逐个看：长跳连的合并方式（拼接后线性投影最好）、时间的输入方式（在它的设置下，当 token 好于 adaLN，与 DiT 的结论相反；两篇论文的 adaLN 实现与训练设置不同）、输出前加不加 3×3 卷积、patch 嵌入、位置编码。
- **PixArt-α（2310.00426）§2.3。** *Efficient T2I Transformer* 一节与图 4：交叉注意力层的位置与零初始化、adaLN-single、为了加载 ImageNet 预训练 DiT 权重所做的重参数化。§2.2 的三阶段训练分解是这篇论文省钱的主要来源，与架构无关。
- **DDPM（2006.11239）附录 B。** 一段话写完了整个网络。读它是为了知道后面所有 U-Net 的起点。

## 9. 练习

**练习 1（推导：交叉注意力的账单）。** 在一个标准块里加一层交叉注意力：query 来自 $`L`$ 个图像 token，key 与 value 来自 $`L_c`$ 个条件 token，宽度都是 $`d`$。求新增的参数量与 FLOPs。DiT 的交叉注意力方案里条件只有 $`\tau`$ 与 $`y`$ 两个 token，表 4 显示它比 adaLN 多出约 16% 的 Gflops，核对这个数。

<details><summary>提示与答案</summary>

提示：逐个数四个投影和两次矩阵乘法，注意 K、V 投影作用在 $`L_c`$ 个 token 上。

答案：参数是四个 $`d\to d`$ 的线性层，$`4d^2`$。FLOPs：

Q 投影 $`2Ld^2`$，K 与 V 投影 $`4L_cd^2`$，分数矩阵 $`(L\times d_h)(d_h\times L_c)`$ 乘 $`n_h`$ 个头得 $`2LL_cd`$，加权求和同样 $`2LL_cd`$，输出投影 $`2Ld^2`$。

合计 $`4Ld^2+4L_cd^2+4LL_cd`$。

对 DiT-XL/2，$`L=256`$、$`L_c=2`$、$`d=1152`$，主项是 $`4Ld^2`$，与原块的 $`24Ld^2+4L^2d`$ 之比为 $`4/(24+4L/d)=4/24.9\approx16\%`$，与表 4 的 137.62/118.56 = 1.16 相符。交互项 $`4LL_cd`$ 在 $`L_c`$ 只有几个到几十个时很小：文本交叉注意力贵在投影，不在注意力矩阵。

</details>

**练习 2（推导与反事实：patch 与分辨率）。** (a) DiT-XL/4 在 512×512 上的 token 数与 Gflops 是多少？与 DiT-XL/2 在 256×256 上比较。(b) 有人为了在 1024×1024 上省算力，把 $`p`$ 从 2 改到 4。按 §5 的算式算力降到多少？按 DiT 的实验，质量会怎样？有什么不动 $`p`$ 的替代办法？

<details><summary>提示与答案</summary>

提示：$`L=(s/(rp))^2`$，$`r=8`$。

答案：(a) 512×512 的潜变量是 64×64，$`p=4`$ 时 $`L=256`$，与 256×256、$`p=2`$ 相同，每块的运算完全一样，都是约 118.4 Gflops（论文口径）。算力只由 $`L`$ 与 $`d`$ 决定，与这些 token 覆盖多大的图像无关。

(b) $`p=2`$ 时 $`L=4096`$，$`p=4`$ 时 $`L=1024`$。DiT-XL 每块的 FLOPs 从

$`24\cdot4096\cdot1152^2+4\cdot4096^2\cdot1152\approx2.08\times10^{11}`$

降到 $`3.74\times10^{10}`$，约为原来的 18%（不是 25%，因为平方项降到了 1/16）。质量上，DiT 在 256×256 的实验里 $`p`$ 从 2 到 4 使 FID 从 19.47 升到 43.01：每个 token 要表示 $`4\times4\times C`$ 个数，输出层要从一个向量解码出它们。替代办法是把压缩交给自编码器：用下采样倍数更高、通道更多的潜空间配小 patch（11、13 章的 DC-AE 与 Sana），token 数同样减少，但“压缩”由一个专门训练的解码器完成。

</details>

**练习 3（诊断：两个零）。** 有人觉得“零初始化越多越稳”，在 adaLN-Zero 的基础上把每个 MLP 的第二层和注意力的输出投影 $`W_O`$ 也零初始化。训练时损失很快停住不降。解释原因。

<details><summary>提示与答案</summary>

提示：对 $`y=a\cdot b`$ 在 $`a=b=0`$ 处分别对 $`a`$、$`b`$ 求导。

答案：支路输出是 $`\alpha\odot F_\phi(h)`$。现在 $`F_\phi(h)=0`$（最后一层权重与偏置为零）且 $`\alpha=0`$。

对 $`\alpha`$ 的梯度是 $`\rho\odot F_\phi(h)=0`$；

对支路最后一层权重的梯度含因子 $`\alpha=0`$，也是零；支路里更靠前的权重同样含因子 $`\alpha`$。

两个因子互相把对方的梯度乘成零，这一点是鞍点，梯度下降不会离开。输出层能学（它的输入 $`h_N=h_0`$ 非零），所以损失会先降到“输出层对 $`h_0`$ 的线性回归”能达到的水平，然后停住。规则是 10 章 §9.3 的那一条：乘积的两个因子只置零一个。DiT 置零的是 $`\alpha`$（调制层）与输出层；扩散 U-Net 置零的是残差块最后一个卷积；ControlNet 置零的是接入主干的 1×1 卷积。

</details>

**练习 4（诊断：时间嵌入）。** 一个 flow matching 模型的流时间 $`t\in[0,1]`$ 被直接当作 $`\tau`$ 送进 §2.3 的 `time_embedding`（没有乘 1000）。训练能跑，但模型在不同噪声水平上的行为区分不开，样本模糊。用嵌入的公式解释，并给出两种修法。

<details><summary>提示与答案</summary>

提示：看最高频 $`\omega_0=1`$ 在 $`\tau\in[0,1]`$ 上转过多少弧度。

答案：角度 $`\omega_it\le\omega_0\cdot1=1`$ 弧度。最高频的一维 $`\cos(t)`$ 在整个区间上只从 1 变到 0.54，

其余各维的频率依次更低，绝大多数满足 $`\omega_it\ll1`$，于是 $`\cos(\omega_it)\approx1`$、$`\sin(\omega_it)\approx\omega_it`$，几乎是 $`t`$ 的线性函数。

256 维的嵌入实际上接近退化成“一个标量 $`t`$ 加一堆常数”，§2.3 开头说的频谱偏置问题原样回来：后面的 MLP 很难把 $`t=0.50`$ 与 $`t=0.51`$ 映成明显不同的调制向量。修法一：先把 $`t`$ 乘 1000，使它落在这组频率设计的范围里。修法二：换一组更高的频率，例如对 $`t`$ 或 $`\ln\bar\sigma`$ 用随机傅里叶特征。判断标准是 §2.3 右图那条曲线：相邻的两个训练时间，嵌入之间要有明显的相对距离。

</details>

**练习 5（推导：双流与单流）。** 比较三种处理 $`L_c`$ 个文本 token 与 $`L_x`$ 个图像 token 的块：(a) 单流，所有 token 共用一套权重；(b) MMDiT 双流；(c) 图像自注意力加一层图像读文本的交叉注意力。各自的参数量（不计调制层）与 FLOPs 是多少？

<details><summary>提示与答案</summary>

提示：FLOPs 只看“多少个 token 经过了多大的矩阵”，与这些矩阵是否共享无关。

答案：记 $`L=L_c+L_x`$。

(a) 参数 $`12d^2`$，FLOPs $`24Ld^2+4L^2d`$。

(b) 参数 $`24d^2`$。每个 token 仍然只经过一组 Q、K、V、O 与一个 MLP，注意力矩阵仍是 $`L\times L`$，FLOPs 也是 $`24Ld^2+4L^2d`$。双流只多参数，不多算力。

(c) 参数 $`16d^2`$。FLOPs 是图像块的 $`24L_xd^2+4L_x^2d`$ 加练习 1 的 $`4L_xd^2+4L_cd^2+4L_xL_cd`$。

$`L_c\ll L_x`$ 时，(c) 比 (a)、(b) 多出约 $`4L_xd^2`$（多一组投影），少了文本 token 过 MLP 与自注意力的 $`24L_cd^2`$ 等项，三种方案的算力在同一量级。区别在信息流向：(c) 的文本不被更新，(a)(b) 的文本逐层被图像更新；(b) 比 (a) 多一倍参数专门给文本用。

</details>

**练习 6（推导：U-Net 的注意力放在哪）。** U-Net 某一级的特征图有 $`L=HW`$ 个位置、$`C`$ 个通道。一层自注意力的 $`L^2`$ 项在什么条件下不超过一个残差块（两个 3×3 卷积）的运算量？对 $`C=512`$ 算出最大的正方形特征图边长。再用 §2.2 说明：即使算力允许，最高分辨率那一级也不是最需要注意力的地方。

<details><summary>提示与答案</summary>

提示：§2.5 已给出两者之比。

答案：比值是 $`L/(9C)`$，不超过 1 即 $`L\le9C`$。

$`C=512`$ 时 $`L\le4608`$，边长不超过 67，即 64×64 及以下。实际的 U-Net 更保守（32×32 及以下），因为注意力矩阵的内存是 $`n_hL^2`$，比运算量先成为瓶颈。

按 §2.2，最高分辨率一级处理的是 $`f>f_c`$ 的高频，这部分的最优运算接近“原样通过”，是局部的；需要全局上下文的是低于 $`f_c`$ 的内容推断，它在低分辨率特征上进行。所以把注意力放在低分辨率既便宜，也正是它该在的地方。DiT 在全分辨率做注意力，是因为潜空间的“全分辨率”已经只有 32×32。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次十分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| 逐频率 $`\min_G\mathbb E\lvert G\bar x-x_0\rvert^2`$，$`\bar x=x_0+\bar\sigma\epsilon`$，$`P(f)\propto f^{-2}`$ | $`G=P/(P+\bar\sigma^2)`$，截止频率 $`f_c=1/\bar\sigma`$；$`\hat\epsilon`$ 的增益是 $`1-G`$ ⇒ 高频要直通（跳连），低频要全局感受野（降采样） |
| $`\psi(\tau)\cdot\psi(\tau')`$ 按频率配对 | $`\sum_i\cos(\omega_i(\tau-\tau'))`$，只依赖差 $`\tau-\tau'`$；取值在 $`[0,1]`$ 的时间要先乘 1000 |
| 时间嵌入 $`e`$ 怎样改变一个残差块 | 相加只给偏置；AdaGN $`y_s\odot\mathrm{GN}(h_{\mathrm{mid}})+y_b`$ 给每个通道一个随噪声变化的增益 |
| 一层自注意力对一个残差块：$`2L^2C`$ 对 $`18LC^2`$ | 比值 $`L/(9C)`$ ⇒ 注意力只放在 32×32 及以下 |
| $`C\times H\times W`$ 切成 $`p\times p`$ 的块 | $`L=(H/p)(W/p)`$，每 token $`p^2C`$ 维；$`p`$ 减半算力至少 4 倍，参数不变 |
| $`h'=h+\alpha\odot F_\phi(h)`$，$`\alpha=W_{\mathrm{mod}}\mathrm{SiLU}(e)+b_{\mathrm{mod}}`$，$`W_{\mathrm{mod}}=b_{\mathrm{mod}}=0`$ | 每块恒等；$`\partial\mathcal L/\partial\alpha=\rho\odot F_\phi\ne0`$，$`\partial\mathcal L/\partial\phi=0`$ ⇒ 逐层解锁；与 ControlNet 零卷积同一个原则（乘积的两个因子只置零一个） |
| 两条流各自投影成 $`Q,K,V`$，拼接后做一次注意力 | $`A`$ 分四块：$`x\leftarrow x`$、$`x\leftarrow c`$、$`c\leftarrow x`$、$`c\leftarrow c`$；参数 $`2\times`$，FLOPs 不变 |
| 线性层 $`d_{\mathrm{in}}d_{\mathrm{out}}`$ 个权重；矩阵乘法 $`(m\times n)(n\times k)`$ 是 $`2mnk`$ FLOPs | 每块 $`12d^2`$ 参数（注意力 4、MLP 8），$`24Ld^2+4L^2d`$ FLOPs；adaLN-Zero 再加 $`6d^2`$ |
| 两项之比 | $`L/(6d)`$；占比 $`L/(L+6d)`$：256² 图像 4%，1024² 图像 37%，视频 80% 以上 |
| DiT 的 $`4\times3`$ 网格 | FID 跟着 Gflops 走，不跟参数量走；采样步数补不回模型算力 |

## 一段话总结

去噪网络要输出与输入同形的精确数值，并在相差几个数量级的噪声水平上工作。逐频率的最优线性去噪器 $`G=P/(P+\bar\sigma^2)`$ 说明了它要做什么：噪声大时只有低频可信，需要全局上下文推断内容；截止频率以上的成分近似原样通过。扩散 U-Net 用降采样路径承担前者，用跳连承担后者；时间经正弦嵌入变成向量，通过归一化层的 scale 与 shift 进入每个残差块；注意力因为平方成本只放在低分辨率。潜空间把网格缩小到 32×32 之后，全局注意力处处负担得起，DiT 于是换成标准 Transformer：切成 $`L=(H/p)(W/p)`$ 个 token，过 $`N`$ 个相同的块，条件经 adaLN-Zero 进入。零初始化使每个块从恒等映射出发；乘积里只有门控一个因子被置零，它的梯度正比于非零的支路输出，所以训练照常进行。文本这类逐 token 的条件靠注意力注入，MMDiT 让文本与图像各用一套权重，在一次联合注意力里双向交换信息，参数翻倍而算力不变。一个块有 $`12d^2`$ 个参数、$`24Ld^2+4L^2d`$ FLOPs，注意力矩阵项占比 $`L/(L+6d)`$，在 256×256 图像上只有 4%，到高分辨率图像和视频才成为主导。DiT 的核心实验结论是 FID 跟着 Gflops 走。结构统一、放大可预测、token 作为通用接口，是这个领域从 U-Net 走向 Transformer 的原因。

## 来源

- Peebles, Xie, *Scalable Diffusion Models with Transformers*, ICCV 2023，[arXiv:2212.09748](https://arxiv.org/abs/2212.09748)：§3.2（patchify、四种块、adaLN-Zero、输出层），§4（训练设置，含输出层零初始化），§5 与图 5、6、8，§5.1，§5.2 与图 10，表 1，附录 A 的表 4，表 6。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)：§4 与图 2（MM-DiT），§5.2.3 与图 4，§5.3.2（QK-normalization、位置编码、式 23），§5.3.3 与图 8，附录 B.2。
- Dhariwal, Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021，[arXiv:2105.05233](https://arxiv.org/abs/2105.05233)：§3、§3.1，表 1–3。
- Bao et al., *All are Worth Words: A ViT Backbone for Diffusion Models*, CVPR 2023，[arXiv:2209.12152](https://arxiv.org/abs/2209.12152)：§3.1 与图 1、2。
- Chen et al., *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis*, ICLR 2024，[arXiv:2310.00426](https://arxiv.org/abs/2310.00426)：§2.3 与图 4，§3.3（参数量）。
- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)：§4 开头，附录 B。
- Ronneberger, Fischer, Brox, *U-Net*, MICCAI 2015，[arXiv:1505.04597](https://arxiv.org/abs/1505.04597)。Perez et al., *FiLM*, AAAI 2018，[arXiv:1709.07871](https://arxiv.org/abs/1709.07871)。Vaswani et al., *Attention Is All You Need*, NeurIPS 2017，[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)（正弦位置编码）。Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021，[arXiv:2010.11929](https://arxiv.org/abs/2010.11929)。
- Goyal et al., *Accurate, Large Minibatch SGD*, 2017，[arXiv:1706.02677](https://arxiv.org/abs/1706.02677)。Zhang, Dauphin, Ma, *Fixup Initialization*, ICLR 2019，[arXiv:1901.09321](https://arxiv.org/abs/1901.09321)。Bachlechner et al., *ReZero is All You Need*, 2020，[arXiv:2003.04887](https://arxiv.org/abs/2003.04887)。
- Nichol, Dhariwal, *Improved DDPM*, ICML 2021，[arXiv:2102.09672](https://arxiv.org/abs/2102.09672)（可学方差）。Rombach et al., *Latent Diffusion*, CVPR 2022，[arXiv:2112.10752](https://arxiv.org/abs/2112.10752)。Ma et al., *SiT*, ECCV 2024，[arXiv:2401.08740](https://arxiv.org/abs/2401.08740)。Karras et al., *Analyzing and Improving the Training Dynamics of Diffusion Models*（EDM2），CVPR 2024，[arXiv:2312.02696](https://arxiv.org/abs/2312.02696)。Su et al., *RoFormer*, 2021，[arXiv:2104.09864](https://arxiv.org/abs/2104.09864)。
- Field, *Relations between the statistics of natural images and the response properties of cortical cells*, J. Opt. Soc. Am. A 4(12), 2379–2394, 1987，[doi:10.1364/JOSAA.4.002379](https://doi.org/10.1364/JOSAA.4.002379)（图 8：自然图像功率谱约按 $`1/f^2`$ 下降）。
- Hoogeboom, Heek, Salimans, *simple diffusion*, ICML 2023，[arXiv:2301.11093](https://arxiv.org/abs/2301.11093)（SD3 对比实验里的 UViT）。FLUX.1 的块数取自官方仓库 black-forest-labs/flux 的 `src/flux/util.py` 与 `model.py`（2024）。Wan，[arXiv:2503.20314](https://arxiv.org/abs/2503.20314)（2025，§4.2 的文本交叉注意力）。

图与数字：`scripts/figures/book12_figures.py`（结构示意图与解析图；§6 的散点取自 DiT 表 4）、`scripts/figures/book12_adaln_zero.py`（§3.3 的玩具实验，固定种子）、`scripts/figures/book12_snippets.py`（正文代码块及其引用的数字，CPU 数秒）。动手实验：小型卷积 U-Net 上的条件 flow matching 见[实践章节 07](../chapters/07-image-flow-lab.md)，其中时间与类别以拼接通道的方式输入，可以对照 §2.4 改成 scale/shift 调制。形状级的细节见阅读卡[从空间网格到 Transformer](../readings/spatial-tokens-and-position.md)与[条件怎样进入生成网络](../readings/conditioning-attention.md)。

上一章：[11 潜空间与 tokenizer](11-latent-tokenizers.md)。下一章：[13 高分辨率生成与效率](13-high-resolution-efficiency.md)。
