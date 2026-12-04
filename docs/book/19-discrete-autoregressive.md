# 19 · 自回归、掩码与离散生成

> **未完成草稿**：本章尚在编写中，以下内容未经审稿。

**先修：** 链式分解、teacher forcing、因果掩码与输入移位（[02 似然模型 §1](02-likelihood-models.md)）；VQ 码本、直通估计与两阶段模型的 ELBO（[11 潜空间与 tokenizer §2、§4](11-latent-tokenizers.md)）；DDPM 的 ELBO 与 $`L_{\mathrm{simple}}`$（[05 DDPM §5–§6](05-ddpm.md)）；classifier-free guidance（[10 条件与引导 §3](10-conditioning-guidance.md)）。用到时会就地复述结论。

**本章的记号。** 一张图像被 tokenizer 变成长度 $`L`$ 的 token 序列 $`x=(x_1,\ldots,x_L)`$，每个 $`x_i\in\{1,\ldots,K\}`$，$`K`$ 是码本大小（11 章的 $`e_1,\ldots,e_K`$）。$`[\mathrm M]`$ 是词表之外的掩码符号。$`\mathcal H(\cdot)`$ 是熵，单位 nat。并行解码的步编号是 $`s=1,\ldots,S`$，进度 $`\rho=s/S`$，掩码日程是 $`\gamma(\rho)`$，第 $`s`$ 步之后还剩 $`n_s`$ 个掩码。VAR 的尺度编号是 $`m=1,\ldots,M`$，第 $`m`$ 个尺度的 token 图记作 $`x^{(m)}`$，边长 $`h_m`$。MAR 小节里 token 是连续向量 $`x_i\in\mathbb R^d`$，主干网络给每个位置输出条件向量 $`z_i`$。离散扩散小节用扩散时间 $`u\in[0,1]`$（$`u=0`$ 是数据），$`\alpha_u`$ 是一个 token **尚未被掩码**的概率。引导强度沿用 10 章的 $`w`$（$`w=1`$ 不引导）。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| token 上的自回归似然与像素 bits/dim 的换算：$`b`$ bit/token、下采样 $`r`$ 倍时，token 部分只占 $`b/(3r^2)`$ bits/dim | 读任何离散生成论文的 NLL、困惑度数字；[14 评价](14-evaluation.md) |
| 并行解码假设同一步里的 token 条件独立，误差等于这些 token 的全相关（total correlation）；余弦日程第 $`s`$ 步固定 $`2L\sin\frac{\pi(2s-1)}{4S}\sin\frac{\pi}{4S}`$ 个 token，先少后多 | MaskGIT、MAR、VAR、掩码扩散的共同结构；[18 视频 DiT](18-video-dit.md)里的掩码视频模型 |
| VAR 把“下一个 token”换成“下一个尺度”：多尺度残差量化、块因果掩码，顺序步数 $`M=O(\log n)`$ 而 token 数 $`O(n^2)`$ | 多尺度、粗到细生成的各种变体 |
| 自回归只需要每个位置上一个能算损失、能采样的条件分布；扩散损失是 $`-\log p(x_i\mid z_i)`$ 的加权上界，可以替换交叉熵，从而去掉 VQ | 连续 token 的自回归与多模态统一模型 |
| 吸收态离散扩散的 ELBO 等于 $`\int_0^1\frac{-\alpha_u'}{1-\alpha_u}\,\mathbb E\big[\sum_{i:\text{掩码}}-\log x_\theta^i\big]\mathrm du`$：一个带权的掩码语言模型损失 | 把 MaskGIT、MDLM、任意顺序自回归放进同一个式子 |

每节末尾给出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 1. 动机：状态空间离散之后，变了什么

全书主线是把一个简单分布沿概率路径运输到数据分布。04–10 章的状态是连续向量：路径由加噪定义，网络学 score 或速度，生成是解 SDE 或 ODE。[11 章](11-latent-tokenizers.md)结尾留了另一条路：把图像量化成整数序列，在序列上建模。本章走这条路，贯穿的问题是**状态空间换成一串类别变量之后，运输的每一块变成了什么**。

| 连续扩散（04–10 章） | 离散序列（本章） |
| --- | --- |
| 状态 $`x_u\in\mathbb R^D`$ | 状态是部分揭示的序列，每个位置要么是某个 token，要么是 $`[\mathrm M]`$ |
| 简单端：$`\mathcal N(0,I)`$ | 简单端：全是 $`[\mathrm M]`$ 的序列（一个点质量） |
| 路径：逐渐去噪，所有维度同时、一点点地变 | 路径：逐步揭示，每个位置只变一次，从 $`[\mathrm M]`$ 跳到最终值 |
| 网络输出 score 或速度（对位置的梯度） | 没有梯度可言，网络输出**条件类别分布** $`p_\theta(x_i\mid\text{已揭示的 token})`$ |
| 采样器的选择：步数、阶数、随机性 | 采样器的选择：**按什么顺序揭示、每步揭示几个** |

右列最后一行是本章各方法的全部区别。下图用一个 $`8\times8`$ 的 token 网格画出三种揭示方式，颜色是 token 被生成的步编号。

![三幅图。左：光栅自回归，64 个 token 按从左到右、从上到下的顺序逐个生成，共 64 步。中：掩码并行解码，余弦日程下 6 步生成 64 个 token，格子里的数字是被固定的步编号，第 1 步只固定 2 个，最后一步固定十几个。右：next-scale 预测，依次生成 1×1、2×2、4×4、8×8 四张 token 图，共 85 个 token、4 步](../assets/book19-orders.png)

- **光栅自回归**（§2）：一步一个，$`L`$ 步。似然精确，采样慢。
- **掩码并行解码**（§3，MaskGIT）：一步多个，$`S\approx10`$ 步。代价是同一步里的 token 被当成条件独立。
- **next-scale 预测**（§4，VAR）：一步一整张低分辨率 token 图，$`M\approx10`$ 步。
- **连续 token 的自回归**（§5，MAR）：揭示顺序同 MaskGIT，但每个位置的条件分布换成一个小扩散模型，不再需要量化。
- **吸收态离散扩散**（§6，D3PM、MDLM）：把“逐步揭示”写成扩散过程，它的 ELBO 恰好把前面几种训练目标统一起来。

## 2. token 上的自回归

### 2.1 模型：把 02 章的像素换成 token

[02 章 §1.1](02-likelihood-models.md) 的链式分解对任何离散序列成立。对 token 序列，

```math
p_\theta(x)=\prod_{i=1}^{L}p_\theta(x_i\mid x_{\lt i}),\qquad
-\log p_\theta(x)=-\sum_{i=1}^{L}\log p_\theta(x_i\mid x_{\lt i}).
```

每个因子是 $`K`$ 类 softmax，训练损失是 teacher forcing 下的交叉熵，网络是带因果掩码和输入移位的 Transformer。这三件事在 [02 章 §1.2–§1.3](02-likelihood-models.md) 已经推过，这里只换了两个数：序列长度从 $`D=3HW`$ 个子像素降到 $`L=HW/r^2`$ 个 token（$`r`$ 是 tokenizer 每边的下采样倍数），词表从 256 变成 $`K`$。$`256\times256`$ 的图像在 $`r=16`$ 时只有 256 个 token，而像素自回归要 196608 步，这是 token 化让自回归可行的原因。

条件生成把条件放在序列最前面：类别是一个起始 token；文本是一段前缀（DALL·E 把 256 个文本 token 和 1024 个图像 token 接成一个序列，Parti 用编码器–解码器，图像 token 通过交叉注意力读文本）。

### 2.2 推导：bit/token 与 bits/dim 的换算

**问题。** 像素似然模型报告 bits/dim（[02 章 §3.5](02-likelihood-models.md)），ImageNet 上是 3 到 4。token 自回归模型报告每 token 的交叉熵或困惑度。两个数怎么换算，能不能比？

**推导。** 把图像写作 $`y\in\{0,\ldots,255\}^{D}`$，$`D=3HW`$，tokenizer 的编码是确定性的，$`x=\mathrm{enc}(y)`$。两阶段模型对图像的分布是 $`p_\theta(y)=\sum_{x}p_\theta(x)\,p(y\mid x)`$，$`p(y\mid x)`$ 是解码器对应的条件分布。求和里每一项非负，只保留 $`x=\mathrm{enc}(y)`$ 这一项得到一个下界，取负对数：

```math
-\log p_\theta(y)\ \le\ \underbrace{-\log p_\theta\big(\mathrm{enc}(y)\big)}_{\text{token 的 NLL}}\ \underbrace{-\log p\big(y\mid\mathrm{enc}(y)\big)}_{\text{解码器补上细节的代价}} .
```

这是 [11 章 §2.1](11-latent-tokenizers.md) 的 ELBO 在后验为 one-hot 时的特例：第一项是码率加先验匹配，第二项是失真。设模型在 token 上的平均交叉熵是每 token $`b`$ bit（$`b`$ 等于以 nat 计的交叉熵除以 $`\log2`$，困惑度是 $`2^{b}`$）。第一项共 $`L\,b`$ bit，摊到 $`D`$ 个子像素上：

```math
\boxed{\ \text{token 部分的 bits/dim}=\frac{L\,b}{D}=\frac{(HW/r^2)\,b}{3HW}=\frac{b}{3r^2},\qquad b\le\log_2K\ }
```

最后的不等式是因为均匀分布已经能做到 $`\log_2K`$ bit/token。

```python
import math
H = W = 256; r = 16; K = 16384                 # LlamaGen 的 tokenizer：下采样 16 倍，码本 16384
L, D = (H // r) * (W // r), 3 * H * W          # 256 个 token，196608 个子像素
print(L * math.log2(K), L * math.log2(K) / D)  # 3584 bit，0.0182 bits/dim：b = log2 K 时的上限
```

**读这个数。** 一张 $`256\times256`$ 的图在这个 tokenizer 下最多 3584 bit（448 字节），即至多 0.018 bits/dim；像素似然模型要 3 bits/dim 以上。token 序列承载的信息不到像素的百分之一，其余由解码器从训练中学到的图像统计“补”出来，这与 [11 章 §1](11-latent-tokenizers.md) 率失真的结论一致：决定语义的比特只占码率的零头。

由此得到两条使用规则。**token 的 NLL 只在同一个 tokenizer 下可比**：换一个码本，$`x`$ 的含义和 $`L`$、$`K`$ 都变了，交叉熵之间没有换算关系。**token 模型给不出可比的像素 bits/dim**：第二项需要解码器是一个带似然的概率模型，而 VQGAN 的解码器用感知损失和对抗损失训练，$`p(y\mid x)`$ 没有定义。所以离散生成论文用 FID 之类的样本指标比较，NLL 只作训练诊断。

### 2.3 tokenizer 的码本：VQ、FSQ、LFQ

自回归先验的上限由 tokenizer 决定。[11 章 §4](11-latent-tokenizers.md) 讲了 VQ 的训练和码本坍缩，把去掉可学码本的两种做法留到这里。

**FSQ（finite scalar quantization，2023）。** 编码器输出降到很低的维数 $`d`$（3 到 6），第 $`j`$ 维先用 $`\tanh`$ 压到有界区间，再舍入到 $`n_j`$ 个整数档位。码本是档位的笛卡尔积，大小 $`K=\prod_jn_j`$，例如 $`(8,5,5,5)`$ 给出 1000 个码。舍入处用直通估计传梯度。

```python
import torch
def fsq(z, levels):                                   # z: [..., d]；levels: 每维档位数 n_j（这里取奇数）
    n = torch.tensor(levels)
    half = (n - 1) / 2
    bounded = half * torch.tanh(z)                    # 每维压到 (-half_j, half_j)
    q = bounded + (bounded.round() - bounded).detach()   # 前向是整数档位，反向梯度按恒等传回
    digits = (q + half).long()                        # 每维的档位编号 0..n_j-1
    basis = torch.cumprod(torch.cat([torch.ones(1), n[:-1]]), 0).long()
    return q / half, (digits * basis).sum(-1) + 1     # 归一化后的码向量；token 编号 1..K，K = Π n_j
```

**LFQ（lookup-free quantization，MAGVIT-v2，2023）。** FSQ 取 $`n_j=2`$ 的极端情形：每维只取符号 $`\pm1`$，$`K=2^d`$，token 编号就是 $`d`$ 位二进制数。MAGVIT-v2 用 $`d=18`$，码本 $`2^{18}\approx26`$ 万。

**为什么这样做。** VQ 的码是可学向量，只有被最近邻选中的码收到梯度，没被选中的码永远不动（11 章 §4.6 的死码）。FSQ 与 LFQ 的码是固定网格，量化只是逐维舍入，不存在“没被选中”：三项 VQ 损失里的码本项和承诺项都不需要，码本可以放大而利用率不掉。代价有两处。码向量维数很低，每个 token 的信息必须挤进几个标量；LFQ 另加一项熵正则（单个样本的码分布熵要小、整批的平均码分布熵要大）来保证码被均匀使用。$`K`$ 到 $`2^{18}`$ 时生成模型的输出层太宽，MAGVIT-v2 把一个 token 拆成两个 $`2^9`$ 类的子 token 分别预测。

### 2.4 光栅自回归的谱系与取舍

| 模型 | token | 网络 | 要点 |
| --- | --- | --- | --- |
| DALL·E（2021） | $`32\times32`$，$`K=8192`$ | 120 亿参数解码器 | 文本和图像 token 接成一个序列，第一次展示大规模文生图 |
| Parti（2022） | ViT-VQGAN，$`32\times32`$，$`K=8192`$ | 200 亿参数编码器–解码器 | 把文生图当作翻译；MS-COCO 零样本 FID 7.23 |
| LlamaGen（2024） | $`r=16`$，$`K=16384`$，码向量 8 维 | 纯 GPT 式解码器，1.1 亿到 31 亿参数 | 不加任何视觉归纳偏置，ImageNet 256 上 FID 2.18（3B，引导强度 1.65） |

**引导。** CFG 直接作用在 logits 上（LlamaGen §2.3）。记条件与无条件 logits 为 $`\ell_c,\ell_\varnothing`$：

```math
\tilde\ell=\ell_\varnothing+w\,(\ell_c-\ell_\varnothing)\quad\Longrightarrow\quad
\tilde p(x_i\mid x_{\lt i})\ \propto\ p_\theta(x_i\mid x_{\lt i},c)^{\,w}\;p_\theta(x_i\mid x_{\lt i})^{\,1-w}.
```

右边是对 softmax 取指数的直接结果。它与 [10 章 §4.1](10-conditioning-guidance.md) 连续情形的式子同形，区别是这里每一步采样的确实就是这个锐化后的条件分布，没有“加噪后不再自洽”的问题；不自洽出现在整条序列上，各步锐化的乘积不是任何一个联合分布按 $`w`$ 锐化的结果。

**设计取舍。**

- **采样成本。** $`L`$ 次顺序前向。KV 缓存让每步只算新 token，但步数不变：$`512\times512`$ 时 $`L=1024`$。
- **顺序是人为的。** 光栅顺序下，左上角的 token 在不知道整体构图时就被定死。§3、§4 分别用随机顺序和粗到细顺序回答这个问题。
- **不能改。** token 一旦采出就成为后续所有步的条件，早期的错误无法修正。扩散的每一步都更新全部维度。
- **好处。** 训练目标是精确似然，没有噪声日程和损失权重；与语言模型同构，可以共用架构、训练设施和一个统一的多模态序列。

**推导起点：** $`p_\theta(y)=\sum_xp_\theta(x)p(y\mid x)\ge p_\theta(\mathrm{enc}(y))\,p(y\mid\mathrm{enc}(y))`$；$`L=HW/r^2`$，$`D=3HW`$。

## 3. MaskGIT：掩码预测与并行解码

### 3.1 训练目标

**问题。** 自回归网络一次前向给出 $`L`$ 个条件分布，采样时却每次只用一个。能不能一次前向就固定多个 token？

**做法。** 换成双向 Transformer（没有因果掩码，BERT 式）。训练时随机挡住一部分 token，让网络根据其余 token 预测被挡住的。抽 $`\rho\sim\mathcal U[0,1)`$，掩码比例取 $`\gamma(\rho)`$，在 $`L`$ 个位置里均匀随机选 $`\lceil\gamma(\rho)L\rceil`$ 个换成 $`[\mathrm M]`$。记掩码位置集合为 $`\mathcal M`$，可见部分为 $`x_{\bar{\mathcal M}}`$：

```math
L_{\mathrm{mask}}=-\,\mathbb E_{x,\ \rho,\ \mathcal M}\Big[\sum_{i\in\mathcal M}\log p_\theta\big(x_i\mid x_{\bar{\mathcal M}}\big)\Big].
```

这是 MaskGIT 的式 (1)。它与 BERT 的区别只有一处：BERT 用固定的 15% 掩码率，学的是表示；这里掩码率从接近 0 到 1 都要见到，因为生成要从全掩码一路走到无掩码。

```python
import math, torch, torch.nn.functional as F
def maskgit_loss(model, x):                          # x: [B, L]，token 编号 1..K；0 号留给 [M]
    rho = torch.rand(x.shape[0], 1)
    n_mask = torch.ceil(torch.cos(math.pi * rho / 2) * x.shape[1])   # ⌈γ(ρ) L⌉，γ 是余弦日程
    rank = torch.rand(x.shape).argsort(1).argsort(1)                 # 每行一个随机排列
    masked = rank < n_mask                                           # 掩码集合 M
    logits = model(torch.where(masked, 0, x))                        # 双向网络，输出 [B, L, K]
    return F.cross_entropy(logits[masked], x[masked] - 1)            # 只在掩码位置上算交叉熵
```

**网络学到的是什么。** 交叉熵对每个位置分别求和，所以最优解是每个掩码位置的**边缘**条件分布 $`p(x_i\mid x_{\bar{\mathcal M}})`$。网络的输出是 $`L`$ 个独立的 softmax，它没有任何部件表示两个掩码位置之间的联合分布。这一点决定了 §3.3 的全部内容。

### 3.2 并行解码与余弦日程

**算法**（MaskGIT §3.2）。从全掩码开始，共 $`S`$ 步。第 $`s`$ 步：

1. **预测。** 一次前向，得到每个掩码位置的分布 $`p_\theta(x_i\mid\text{当前可见 token})`$。
2. **采样。** 每个掩码位置各自独立地抽一个候选 token，把它的概率记作这个位置的置信度（confidence）；已固定的位置置信度记为 1。
3. **定数量。** 这一步之后还应剩下 $`n_s=\lceil\gamma(s/S)\,L\rceil`$ 个掩码。
4. **重新掩码。** 置信度最低的 $`n_s`$ 个位置的候选作废，重新变回 $`[\mathrm M]`$；其余候选被固定，之后不再改动。

$`\gamma`$ 要满足 $`\gamma(0)=1`$（开始全掩码）、$`\gamma(1)=0`$（结束无掩码）且单调下降。MaskGIT 默认取余弦（§3.3、表 3），ImageNet $`256\times256`$ 用 $`S=8`$ 步生成 $`L=256`$ 个 token：

```math
\gamma(\rho)=\cos\Big(\frac{\pi\rho}{2}\Big).
```

**推导：每一步固定多少个。** 忽略取整，第 $`s`$ 步固定的数量是相邻两步掩码数之差：

```math
\Delta_s=n_{s-1}-n_s=L\Big[\cos\frac{\pi(s-1)}{2S}-\cos\frac{\pi s}{2S}\Big].
```

用和差化积 $`\cos a-\cos b=2\sin\frac{a+b}{2}\sin\frac{b-a}{2}`$，取 $`a=\frac{\pi(s-1)}{2S}`$、$`b=\frac{\pi s}{2S}`$，则 $`\frac{a+b}{2}=\frac{\pi(2s-1)}{4S}`$，$`\frac{b-a}{2}=\frac{\pi}{4S}`$：

```math
\boxed{\ \Delta_s=2L\,\sin\frac{\pi(2s-1)}{4S}\,\sin\frac{\pi}{4S}\ \approx\ \frac{\pi L}{2S}\,\sin\frac{\pi(2s-1)}{4S}\ }
```

约等号用了 $`S`$ 较大时 $`\sin\frac{\pi}{4S}\approx\frac{\pi}{4S}`$。$`\Delta_s`$ 随 $`s`$ 按正弦单调上升。两端：

```math
\Delta_1=L\Big(1-\cos\frac{\pi}{2S}\Big)\approx\frac{\pi^2L}{8S^2},\qquad
\Delta_S=L\cos\frac{\pi(S-1)}{2S}=L\sin\frac{\pi}{2S}\approx\frac{\pi L}{2S},\qquad
\frac{\Delta_S}{\Delta_1}\approx\frac{4S}{\pi}.
```

$`L=256`$、$`S=8`$ 时 $`\Delta_1\approx4.9`$、$`\Delta_8\approx50.3`$，最后一步固定的数量是第一步的十倍。带取整的实际序列：

```python
import math
L, S = 256, 8
n = [math.ceil(math.cos(math.pi * s / (2 * S)) * L - 1e-9) for s in range(S + 1)]   # n_0..n_S
print(n)                                           # [256, 252, 237, 213, 182, 143, 98, 50, 0]
print([n[s - 1] - n[s] for s in range(1, S + 1)])  # [4, 15, 24, 31, 39, 45, 48, 50]：每步固定的数量
```

![左：四种掩码日程 γ(ρ) 的曲线，余弦和平方是上凸的，线性是直线，平方根是下凸的。右：L=256、S=8 时每一步固定的 token 数。余弦日程从 4 个逐步增加到 50 个；线性每步 32 个；平方根第一步就固定 90 个，之后越来越少](../assets/book19-schedule.png)

日程的形状只有一个自由度值得记：**上凸（concave）的日程先少后多，下凸的先多后少。** 为什么要先少后多，由下一节的误差分析回答。

### 3.3 推导：并行解码的独立性假设与它的误差

**两个 token 的例子。** $`L=2`$，$`K=2`$，联合分布高度相关：

```math
p(1,1)=p(2,2)=0.45,\qquad p(1,2)=p(2,1)=0.05 .
```

两个边缘都是均匀的：$`p(x_1=1)=0.45+0.05=0.5`$，$`p(x_2=1)=0.5`$。一个训练到最优的掩码模型，在两个位置都被掩码时输出的正是这两个边缘。一步并行解码从它们各自独立采样，得到的是乘积分布，四种组合各占 $`0.25`$：数据里只占 10% 的“不一致”组合 $`(1,2)`$、$`(2,1)`$，在样本里占了 50%。分两步就没有这个问题：先从 $`p(x_1)`$ 抽 $`x_1`$，再把它作为可见 token 送回网络，得到 $`p(x_2\mid x_1)`$，乘起来是精确的联合分布。

![三个 2×2 的概率表。左：真实联合分布，对角线各 0.45，反对角线各 0.05。中：一步并行解码得到的乘积分布，四格都是 0.25。右：分两步解码，先 x1 再 x2，恢复出与左图相同的联合分布](../assets/book19-two-token.png)

**一般结论。** 设当前可见部分是 $`o`$，这一步要同时固定的位置集合是 $`\mathcal S`$。真实条件联合分布是 $`p(x_{\mathcal S}\mid o)`$，并行采样用的是 $`q(x_{\mathcal S}\mid o)=\prod_{i\in\mathcal S}p(x_i\mid o)`$。二者的 KL：

```math
\begin{aligned}
D_{\mathrm{KL}}\big(p\,\Vert\,q\big)
&=\mathbb E_{p}\Big[\log p(x_{\mathcal S}\mid o)-\sum_{i\in\mathcal S}\log p(x_i\mid o)\Big] &&\text{KL 的定义，}q\text{ 是乘积}\\ &=-\mathcal H(x_{\mathcal S}\mid o)+\sum_{i\in\mathcal S}\mathcal H(x_i\mid o) &&\text{熵的定义；}\log p(x_i\mid o)\text{ 的期望只涉及 }x_i\text{ 的边缘}\\ &=:\mathrm{TC}(\mathcal S\mid o).
\end{aligned}
```

各边缘熵之和减去联合熵，叫**全相关**（total correlation）；两个变量时它就是互信息。上面的例子里 $`\mathcal H(x_1)+\mathcal H(x_2)=2\log2=1.386`$，$`\mathcal H(x_1,x_2)=1.018`$，误差 $`0.368`$ nat。

**整个采样器。** 把 $`L`$ 个位置按解码顺序分成组 $`\mathcal S_1,\ldots,\mathcal S_S`$，第 $`k`$ 步固定 $`\mathcal S_k`$。对真实分布按组做链式分解（恒等式），采样器在每一组内部换成乘积：

```math
p(x)=\prod_{k=1}^{S}p\big(x_{\mathcal S_k}\mid x_{\mathcal S_{\lt k}}\big),\qquad
q(x)=\prod_{k=1}^{S}\ \prod_{i\in\mathcal S_k}p\big(x_i\mid x_{\mathcal S_{\lt k}}\big).
```

两式取对数相减再对 $`p`$ 取期望，逐组套用上面的结果：

```math
\boxed{\ D_{\mathrm{KL}}\big(p\,\Vert\,q\big)=\sum_{k=1}^{S}\mathbb E\Big[\mathrm{TC}\big(\mathcal S_k\mid x_{\mathcal S_{\lt k}}\big)\Big]\ }
```

**直觉：** 即使网络完美，并行解码也有误差，它等于“同一步里一起固定的 token 之间、在已知前面各步的条件下还剩多少相关性”，逐步相加。每组只有一个 token 时每项为零，这就是自回归。这个式子同时给出了两条设计原则：

- **一步里放多少。** 一组 token 的全相关不超过 $`\sum_i\mathcal H_i-\max_i\mathcal H_i`$（联合熵不小于任何一个边缘熵）。可见 token 越多，各位置的条件熵越小、彼此越接近条件独立，同样大小的一组付出的误差越小。
- **所以先少后多。** 开头没有上下文，相关性最强，一步只该固定很少几个；结尾上下文充足，可以一次固定一大批。这就是余弦日程的形状。

**toy 验证。** 用一个能把所有量精确算出来的模型：$`4\times4`$ 网格上 16 个二值 token，相邻 token 倾向于取相同值（Ising 模型，耦合 0.5，每个位置加一个小的随机偏置），联合分布有 $`2^{16}`$ 个状态，熵 $`6.881`$ nat。条件分布由枚举得到，相当于一个完美的网络。

![四幅图。(a) 4×4 二值 token、随机选择位置时，四种日程的 KL 随步数 S 的变化：余弦和平方最低，线性略高，平方根（先多后少）高出数倍。(b) 一次并行固定 4 个 token 的全相关随已揭示 token 数的变化：没有上下文时 0.40 nat，已揭示 12 个时降到 0.04 nat。(c) 3×3 二值 token 上三种选择规则的 KL 随步数的变化：随机选择随步数快速下降，纯置信度选择反而上升，按位置确定度选择介于两者之间。(d) 3×3、S=3 时在置信度上加 Gumbel 噪声，样本熵 H(q) 随温度 τ 上升并在 τ≈1 处穿过 H(p)，KL 在 τ=2 附近最小](../assets/book19-parallel-error.png)

图 (b) 是原则本身：同样是一次并行固定 4 个 token，没有任何上下文时误差是 0.40 nat，已经揭示 12 个时只有 0.04 nat。图 (a) 是它的后果，位置随机选择、对 300 个随机顺序取平均：

| 步数 $`S`$ | 1 | 2 | 4 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 余弦 | 3.548 | 1.221 | 0.460 | 0.133 | 0.039 |
| 线性 | 3.548 | 1.509 | 0.600 | 0.187 | 0.061 |
| 平方根（先多后少） | 3.548 | 2.136 | 1.326 | 0.645 | 0.436 |

单位 nat。一步解码的 3.548 是 16 个 token 全部当成独立时的全相关。先少后多的余弦比线性好三成左右，先多后少的平方根日程差出数倍。MaskGIT 表 3 在 ImageNet 上比较了七种日程，结论一致：上凸的日程最好。

### 3.4 置信度选择与重新掩码在做什么

上一节假设位置是随机选的。MaskGIT 选的是置信度最高的候选。算法里有两个机制，作用不同。

**重新掩码限制了误差的范围。** 每一步对所有掩码位置都抽了候选，但只有 $`\Delta_s`$ 个被固定，其余作废。作废的候选不产生任何代价：下一步它们会在更多上下文下重新预测。所以独立性误差只在**同一步被固定的** $`\Delta_s`$ 个 token 之间产生，正是 §3.3 那个求和式里的一项，而 $`\Delta_s`$ 由日程控制。

**置信度选择偏向高概率的取值。** 一个候选能否被固定，取决于它被抽到的那个值的概率 $`p_i(v)`$ 在所有候选里的排名。于是位置 $`i`$ 以取值 $`v`$ 被固定的概率是 $`p_i(v)\times\Pr(\text{排名靠前}\mid\text{置信度}=p_i(v))`$，第二个因子随 $`p_i(v)`$ 增大，被固定的值的分布比 $`p_i`$ 更尖。这是一种**低温采样**，方向与并行解码的误差相反：乘积分布的熵 $`\sum_i\mathcal H_i`$ 大于联合熵，样本偏散；置信度选择把它拉回去。

在 $`3\times3`$ 的同类模型上（状态少到可以精确枚举采样器的输出分布 $`q`$，$`\mathcal H(p)=4.33`$ nat），$`S=3`$ 步：

| 选择规则 | $`D_{\mathrm{KL}}(p\Vert q)`$ | 样本熵 $`\mathcal H(q)`$ | 落在最可能的两个状态上的质量（真值 0.304） |
| --- | ---: | ---: | ---: |
| 随机 | 0.091 | 4.98 | 0.205 |
| 纯置信度（取最高的） | 3.265 | 2.32 | 0.438 |
| 置信度加 Gumbel 噪声，$`\tau=1`$ | 0.089 | 4.21 | 0.325 |
| 置信度加 Gumbel 噪声，$`\tau=2`$ | 0.069 | 4.60 | 0.266 |

随机选择的样本太散（熵 4.98 对 4.33），纯置信度选择的样本塌向少数状态（熵 2.32），两种偏差在中间温度处部分抵消，$`\tau=2`$ 的 KL 比随机选择低四分之一。这解释了实现里的做法：MaskGIT 的官方代码给对数置信度加上 Gumbel 噪声，强度 $`\tau(1-s/S)`$ 随步数线性退火（默认 $`\tau=4.5`$），论文正文只用一句“temperature annealing”带过。**纯置信度选择会损失多样性，噪声温度是 MaskGIT 采样里最敏感的超参数。**

在真实模型上，偏向高概率取值还有第二层好处，与 [10 章 §1.2](10-conditioning-guidance.md) 的引导同理：学到的条件分布偏宽，适度截断低概率区域能提高样本保真度，代价是多样性。

**换一种选法会怎样。** 只按位置的确定度选（$`\max_vp_i(v)`$ 最大的位置先固定，不看抽到了什么）没有上面的偏向，表面上更干净。toy 里它的 KL 是 0.458，比随机选择差五倍（图 (c)）。原因：一个条件分布已经很尖的 token，揭示它带来的信息量不超过它的条件熵，几乎不帮助其余位置消除歧义；歧义大的位置被拖到最后，在最后一步里一起并行固定。

**代码。** 变量与 §3.2 的四步一一对应。

```python
import math, torch
MASK = 0
def maskgit_decode(model, L, S, tau=4.5):
    x = torch.full((L,), MASK)                                        # 全掩码
    for s in range(1, S + 1):
        probs = model(x).softmax(-1)                                  # 1. 预测：[L, K]
        draw = torch.multinomial(probs, 1)[:, 0] + 1                  # 2. 每个位置独立抽候选（编号 1..K）
        conf = probs.gather(1, (draw - 1)[:, None])[:, 0].log()       #    置信度 = 候选的对数概率
        conf = conf + tau * (1 - s / S) * -torch.log(-torch.log(torch.rand(L)))   # 退火的 Gumbel 噪声
        conf[x != MASK] = float("inf")                                #    已固定的位置不参与
        x = torch.where(x == MASK, draw, x)
        n_s = math.ceil(math.cos(math.pi * s / (2 * S)) * L - 1e-9) if s < S else 0   # 3. 剩余掩码数
        if n_s > 0:
            x[conf.argsort()[:n_s]] = MASK                            # 4. 置信度最低的 n_s 个重新掩码
    return x
```

**设计取舍。**

- **步数。** ImageNet $`256\times256`$ 上 8 步，FID 6.18；同一 tokenizer 上的自回归基线要 256 步，FID 15.78（MaskGIT 表 1）。步数继续增加并不单调变好（MaskGIT 图 8）：纯置信度选择下步数越多，低温偏向累积越重，toy 的图 (c) 里红线随 $`S`$ 上升是同一现象。
- **编辑是免费的。** 双向模型对任意掩码模式都能预测，补全、外延、类别条件编辑只需把要保留的 token 设为可见。
- **没有似然。** 采样器输出的分布 $`q`$ 没有闭式，不能报告 NLL。
- **固定的 token 不再改。** 与自回归相同。后续工作让已固定的 token 可以被重新掩码（Token-Critic 一类方法）。
- **引导。** MaskGIT 原文是类别条件、不用 CFG。文生图版本 Muse（2023）在 logits 上做 §2.4 的 CFG，MAR 沿用了它的引导强度日程。

**推导起点：** 最优掩码模型输出边缘 $`p(x_i\mid o)`$；$`D_{\mathrm{KL}}(p\Vert\prod_ip_i)=\sum_i\mathcal H_i-\mathcal H_{\text{联合}}`$；$`\Delta_s=L[\gamma(\tfrac{s-1}{S})-\gamma(\tfrac sS)]`$。

## 4. VAR：把“下一个 token”换成“下一个尺度”

### 4.1 问题

MaskGIT 把一步固定多个 token 的误差交给日程和置信度去控制，分组是采样时临时决定的。另一个思路：**事先设计一种分组，使得组内的 token 在给定前面各组时本来就接近条件独立。** VAR（visual autoregressive modeling，2024）的分组是分辨率：先生成 $`1\times1`$ 的 token 图，再 $`2\times2`$、$`3\times3`$，直到 $`16\times16`$。给定所有更粗的图，同一张图里各位置剩下的只是这个尺度的局部细节，彼此的依赖已经大部分被粗尺度解释掉。

它对光栅自回归的另一条批评是结构性的（VAR §3.1）：VQGAN 编码器的每个特征向量都依赖整张图，token 之间是双向相关的，光栅顺序的单向假设与此不符；而粗到细的顺序里，每个尺度都能看到完整的更粗的图。

### 4.2 多尺度残差量化

要让“下一个尺度”可预测，tokenizer 必须把一张图编码成多张不同分辨率的 token 图 $`x^{(1)},\ldots,x^{(M)}`$。VAR 的算法 1 用残差的方式做：每个尺度只编码前面各尺度没解释掉的部分。记编码器特征图为 $`f`$（边长 $`h_M`$；沿用论文记号，与 01、02 章的逆映射无关），所有尺度**共用一个码本**。

```math
\begin{aligned}
&f^{\mathrm{res}}\leftarrow f,\quad\hat f\leftarrow0;\qquad\text{对 }m=1,\ldots,M:\\ &\qquad x^{(m)}=\mathrm{VQ}\big(\mathrm{down}(f^{\mathrm{res}},h_m)\big) &&\text{残差缩小到 }h_m\times h_m\text{ 后逐位置找最近的码}\\ &\qquad z_m=\phi_m\big(\mathrm{up}(\mathrm{lookup}(x^{(m)}),h_M)\big) &&\text{查码本、放大回 }h_M\times h_M\text{，过一层卷积 }\phi_m\\ &\qquad f^{\mathrm{res}}\leftarrow f^{\mathrm{res}}-z_m,\qquad\hat f\leftarrow\hat f+z_m &&\text{残差减小，重建累加}
\end{aligned}
```

解码（算法 2）只做最后一行的累加：$`\hat f=\sum_mz_m`$，再送进 VQGAN 解码器。这是 RQ-VAE 的残差量化（同一位置叠多层码）在尺度维上的推广。

**一维 toy。** 长度 16 的标量信号，尺度 $`h=(1,2,4,8,16)`$，码本只有 7 个标量 $`\{0,\pm0.1,\pm0.3,\pm0.9\}`$，下采样取平均，上采样线性插值，省去 $`\phi_m`$：

```python
import numpy as np
def multiscale_quantize(f, scales, codebook):
    res, f_hat, tokens = f.copy(), np.zeros_like(f), []
    for h in scales:
        coarse = res.reshape(h, -1).mean(1)                            # down(f_res, h_m)
        x_m = np.abs(coarse[:, None] - codebook[None]).argmin(1)       # x^(m)：逐位置最近的码
        centers = (np.arange(h) + 0.5) * len(f) / h
        z_m = np.interp(np.arange(len(f)) + 0.5, centers, codebook[x_m])   # 查码本并放大回原长
        res, f_hat = res - z_m, f_hat + z_m                            # 残差减小，重建累加
        tokens.append(x_m)
    return tokens, f_hat
```

![左：一维信号 f（黑色粗线）与用前 1 到 5 个尺度累加出的重建，尺度越多越贴近 f。中：残差的均方根随所用尺度数下降，从 0.46 降到 0.05。右：31 个 token（5 个尺度）的块因果注意力掩码，深色表示可见，是一个按尺度分块的下三角矩阵，每个 token 能看到自己所在尺度及所有更粗尺度的全部位置](../assets/book19-var-residual.png)

残差的均方根逐尺度是 0.464、0.302、0.231、0.201、0.053（信号本身 0.478）。只用最细一层、同一个 7 码码本直接量化 16 个位置，误差是 0.128：粗尺度先拿走了大幅度的低频成分，细尺度的码用在小幅度的残差上。共 $`1+2+4+8+16=31`$ 个 token。

### 4.3 next-scale 预测与块因果掩码

**模型**（VAR 式 6）。把每张 token 图当作自回归的一个单位：

```math
p_\theta\big(x^{(1)},\ldots,x^{(M)}\big)=\prod_{m=1}^{M}p_\theta\big(x^{(m)}\mid x^{(\lt m)}\big),\qquad
p_\theta\big(x^{(m)}\mid x^{(\lt m)}\big)=\prod_{i=1}^{h_m^2}p_\theta\big(x^{(m)}_i\mid x^{(\lt m)}\big).
```

第一式是链式分解，是恒等式。第二式是模型假设：一个尺度内的 $`h_m^2`$ 个 token 由一次前向的 $`h_m^2`$ 个 softmax 各自独立采样。这与 §3.3 是同一个独立性假设，误差是同一个全相关公式，只是分组固定为尺度。区别在于 VAR 是一个定义明确的概率模型：训练是这个分解下的精确最大似然，采样是从模型精确采样，token 序列的 NLL 可以算。

**输入与掩码。** 把所有尺度的 token 接成一个长序列，共 $`\sum_mh_m^2`$ 个。预测尺度 $`m`$ 时，输入位置上放的不是 $`x^{(m)}`$ 本身，而是前 $`m-1`$ 个尺度的累加重建 $`\hat f_{m-1}`$ 缩小到 $`h_m\times h_m`$ 的特征（第一个尺度的输入是类别起始 token）。这对应 02 章的输入移位：尺度 $`m`$ 的输入只含 $`x^{(\lt m)}`$ 的信息。注意力掩码按块取下三角：

```math
\text{位置 }i\text{ 能看位置 }j\iff\mathrm{scale}(j)\le\mathrm{scale}(i).
```

同一尺度内的位置互相可见，因为它们的输入都只来自更粗的尺度，不泄漏标签。训练时一次前向并行算出全部尺度的交叉熵（teacher forcing，条件是真实的粗尺度 token）；推理时逐尺度前向，用 KV 缓存，不需要掩码。

```python
import torch
scales = [1, 2, 4, 8, 16]                                    # 一维 toy；二维时每项换成 h_m * h_m
scale_id = torch.cat([torch.full((h,), m) for m, h in enumerate(scales)])   # 每个 token 属于哪个尺度
visible = scale_id[:, None] >= scale_id[None, :]             # [31, 31]，True = 可见：scale(j) <= scale(i)
```

### 4.4 推导：顺序步数与 token 数

设最细的 token 图边长为 $`n`$，尺度按公比 $`a\gt 1`$ 增长：$`h_m=a^{m-1}`$，$`h_M=n`$。

**步数。** $`a^{M-1}=n`$ 给出 $`M=\log_an+1`$，对数级。光栅自回归是 $`n^2`$ 步。

**token 数。** 等比数列求和：

```math
\sum_{m=1}^{M}h_m^2=\sum_{m=1}^{M}a^{2(m-1)}=\frac{a^{2M}-1}{a^2-1}=\frac{a^2n^2-1}{a^2-1}\approx\frac{a^2}{a^2-1}\,n^2 .
```

$`a=2`$ 时是 $`\tfrac43n^2`$：多尺度只比单尺度多三分之一的 token，因为各粗尺度加起来还不到最细一层的三分之一。

**注意力计算量。** 用 KV 缓存时，生成尺度 $`m`$ 需要 $`h_m^2`$ 个新 token 各自关注至多 $`\sum_{j\le m}h_j^2\approx\frac{a^2}{a^2-1}h_m^2`$ 个 token，成本正比于 $`h_m^4=a^{4(m-1)}`$。对 $`m`$ 求和仍是等比数列，由最后一项主导：总成本 $`O(n^4)`$。光栅自回归带 KV 缓存时第 $`i`$ 步关注 $`i`$ 个 token，总成本 $`\sum_{i\le n^2}i\approx n^4/2`$，也是 $`O(n^4)`$。VAR 附录 B 得到的 $`O(n^6)`$ 对 $`O(n^4)`$（引理 B.1、B.2）是把自回归的第 $`i`$ 步按重新计算全部 $`i`$ 个 token 的自注意力（$`i^2`$）计数的结果。**有缓存时两者的总计算量同阶，VAR 的实际优势是顺序步数从 $`n^2`$ 降到 $`\log n`$**：每一步内部可以在 GPU 上并行。

官方 $`256\times256`$ 配置的尺度不是严格等比：边长 $`(1,2,3,4,5,6,8,10,13,16)`$，$`M=10`$ 步，共 $`1+4+9+16+25+36+64+100+169+256=680`$ 个 token，共用 $`K=4096`$ 的码本。

| 方法（ImageNet $`256\times256`$） | token 数 | 顺序步数 | 同一步内的 token |
| --- | ---: | ---: | --- |
| 光栅自回归（LlamaGen，$`r=16`$） | 256 | 256 | 每步 1 个 |
| MaskGIT | 256 | 8 | 条件独立，分组由置信度临时决定 |
| VAR | 680 | 10 | 条件独立，分组固定为尺度 |
| MAR（§5，默认设置） | 256 | 64 | 条件独立，随机顺序；每个 token 再跑 100 步小 MLP 扩散 |

**设计取舍。**

- **结果。** VAR-d30（20 亿参数）在 ImageNet 256 上 FID 1.92，加拒绝采样 1.73（VAR 表 1），采样用 CFG 与 top-$`k`$。这是自回归类方法第一次在这个基准上超过当时的扩散 Transformer。
- **tokenizer 是专用的。** 多尺度残差量化要重新训练 VQVAE，不能复用普通 VQGAN。
- **误差沿尺度累积。** 训练时每个尺度的条件是真实的粗尺度 token，采样时是模型自己生成的；粗尺度的错误无法被细尺度撤销，只能靠残差部分补偿。
- **分辨率绑定在尺度表上。** 换分辨率要换尺度表并重新训练或微调。
- **相邻路线（2026）。** ResTok 把残差层次做进一维 token 序列（长度 1、1、2、4、8、16、32、64 共 128 个），生成器先逐个预测前 4 个，再按组并行，共 9 次网络调用。细节见[ResTok 阅读卡](../readings/restok-image-ar-2026.md)。

**推导起点：** 等比数列 $`\sum_{m\le M}a^{2(m-1)}`$；块因果掩码的可见条件 $`\mathrm{scale}(j)\le\mathrm{scale}(i)`$；尺度内的乘积分解。

## 5. MAR：不用 VQ 的自回归

### 5.1 问题：自回归到底需要离散吗

前面所有方法都要先做向量量化。量化是有损的，而且损失不小：LlamaGen 的 tokenizer 在 256 个 token 下重建 FID 是 2.19，同样 16 倍下采样的连续 KL 自编码器在 0.9 左右（[11 章 §6.1](11-latent-tokenizers.md) 的表）。生成质量被重建质量封顶。

MAR（masked autoregressive，2024）的观察是：**自回归与离散无关。** 回到链式分解 $`p(x)=\prod_ip(x_i\mid x_{\lt i})`$，它对连续变量同样成立（把概率换成密度）。网络把上下文压成一个向量 $`z_i=g_\theta(x_{\lt i})`$，自回归对“$`z_i`$ 之后那一步”只提两个要求：

1. **一个损失函数** $`L(z_i,x_i)`$，衡量 $`z_i`$ 所表示的条件分布对真实 $`x_i`$ 的拟合，并能对 $`z_i`$ 求梯度；
2. **一个采样器**，推理时从 $`p_\theta(x_i\mid z_i)`$ 抽样。

类别分布加交叉熵满足这两条：损失是 $`-\log\mathrm{softmax}(Wz_i)_{x_i}`$，采样是从 softmax 抽。它需要离散，只是因为 softmax 只能表示有限个取值上的分布。任何能表示连续条件分布并满足这两条的模型都可以顶替它。

### 5.2 为什么不能用最简单的回归头

最直接的连续版本是让 $`z_i`$ 过一个线性层，用 L2 损失回归 $`x_i`$。L2 的最优解是条件均值 $`\mathbb E[x_i\mid z_i]`$（[11 章 §5.2](11-latent-tokenizers.md)），等价于假设 $`p(x_i\mid z_i)`$ 是固定方差的高斯。图像 token 的条件分布是多峰的：给定前面的内容，下一块可以是好几种合理的纹理。均值落在几个峰之间，那里的数据密度接近零。类别分布当初胜出，正是因为它能表达多峰（[02 章 §1.4](02-likelihood-models.md)）。连续头要保留这个能力。

### 5.3 推导：扩散损失顶替交叉熵

**模型。** 用一个以 $`z_i`$ 为条件的小扩散模型来表示 $`p_\theta(x_i\mid z_i)`$。$`x_i\in\mathbb R^d`$ 是一个连续 token（MAR 用 16 通道的 KL 自编码器，$`d=16`$）。对它做 05 章的离散时间加噪（$`t`$ 是 DDPM 的离散步，只在这个小模型内部使用）：

```math
x_{i,t}=\sqrt{\bar\alpha_t}\,x_i+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad\epsilon\sim\mathcal N(0,I).
```

去噪网络是一个小 MLP $`\epsilon_\theta(x_{i,t},t,z_i)`$，输入带噪 token、步编号和条件向量。**扩散损失**（MAR 式 1）：

```math
L(z_i,x_i)=\mathbb E_{\epsilon,t}\Big[\big\Vert\epsilon-\epsilon_\theta(x_{i,t},\,t,\,z_i)\big\Vert^2\Big].
```

**它为什么是交叉熵的替身。** 交叉熵是 $`-\log p_\theta(x_i\mid z_i)`$ 本身。对条件扩散模型套用 [05 章 §5](05-ddpm.md) 的 ELBO（推导逐字相同，只是每个分布都多一个条件 $`z_i`$）：

```math
-\log p_\theta(x_i\mid z_i)\ \le\ L_T+\sum_{t=2}^{T}L_{t-1}+L_0 .
```

[05 章 §6.2](05-ddpm.md) 把每个 KL 项化成了带权的噪声回归：$`L_{t-1}=\mathbb E_\epsilon\big[\lambda_t\Vert\epsilon-\epsilon_\theta(x_{i,t},t,z_i)\Vert^2\big]+C_t`$，$`\lambda_t=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}`$，$`L_T`$ 与 $`C_t`$ 都不含参数。于是

```math
-\log p_\theta(x_i\mid z_i)\ \le\ \sum_{t}\lambda_t\,\mathbb E_\epsilon\big\Vert\epsilon-\epsilon_\theta(x_{i,t},t,z_i)\big\Vert^2+\text{常数},
```

把权重 $`\lambda_t`$ 全换成 1 就是扩散损失（05 章 §6.4 的 $`L_{\mathrm{simple}}`$）。对所有位置求和并用链式分解：

```math
\boxed{\ \sum_{i=1}^{L}L(z_i,x_i)\quad\text{是}\quad-\log p_\theta(x)=-\sum_{i=1}^{L}\log p_\theta(x_i\mid z_i)\quad\text{的重新加权的变分上界}\ }
```

交叉熵精确等于负对数似然，扩散损失是它的一个加权上界。两者在训练里扮演同一个角色：一个对 $`z_i`$ 可导的标量，$`z_i`$ 越能刻画 $`x_i`$ 的条件分布它越小。梯度经 $`z_i`$ 传回主干网络。

**它为什么能表达多峰。** 扩散损失的最优解是 $`\epsilon^*(x_{i,t},t,z_i)=\mathbb E[\epsilon\mid x_{i,t},z_i]`$，对应条件分布 $`p(x_i\mid z_i)`$ 各噪声水平上的 score（[05 章 §6.3](05-ddpm.md)）。沿反向过程采样得到的是 $`p(x_i\mid z_i)`$ 本身，不论它有几个峰。对分布形状不做假设，这一点与 softmax 相同。

**采样器。** 推理时主干给出 $`z_i`$，小 MLP 从 $`x_{i,T}\sim\mathcal N(0,I)`$ 开始跑 05 章的祖先采样。MAR 训练用 1000 步余弦日程，推理重采样到 100 步。**温度** $`\tau`$ 乘在每步注入的噪声上（$`\sigma_t\,\tau\,\xi`$，$`\xi\sim\mathcal N(0,I)`$），起类别采样里温度的作用。**CFG** 在小 MLP 的输出上做：$`\tilde\epsilon=\epsilon_\theta(x_t,t,z_\varnothing)+w\,[\epsilon_\theta(x_t,t,z_c)-\epsilon_\theta(x_t,t,z_\varnothing)]`$，两个条件向量来自主干的两次前向（MAR 附录 B；这里的 $`w`$ 按 10 章的约定）。

**代码。** 一个位置的损失只有四行。主干算一次 $`z`$ 很贵而 MLP 很小，MAR 对每个 $`z_i`$ 抽 4 个 $`t`$ 来多用几次。

```python
import torch
def diffusion_loss(head, z, x, abar):                  # z: [B, L, d_z] 主干输出；x: [B, L, d] 连续 token
    t = torch.randint(len(abar), x.shape[:2])          # 每个 token 各抽一个扩散步
    eps = torch.randn_like(x)
    x_t = abar[t].sqrt()[..., None] * x + (1 - abar[t]).sqrt()[..., None] * eps   # x_{i,t}
    return ((eps - head(x_t, t, z)) ** 2).mean()       # L(z, x)；梯度经 z 回到主干
```

**toy。** 用一个标量 token 演示“条件向量决定分布形状”。上下文 $`z=0`$ 时 $`x`$ 在 $`\pm1`$ 两处各有一个窄峰，$`z=1`$ 时是 $`0.4`$ 处的单峰。训练一个三层 MLP 作扩散头（100 步），并与 L2 头对比。

![三幅直方图。左：z=0 时数据在 ±1 处双峰，扩散头的样本与数据直方图重合，L2 头的输出是一条位于 0 附近的竖线，落在两峰之间没有数据的地方。中：z=1 时数据是 0.4 处的单峰，扩散头样本与数据重合，L2 头的输出在峰的中心。右：z=0 时把采样噪声乘以温度 1.0、0.7、0.4，两个峰都保留，峰宽随温度减小](../assets/book19-mar-head.png)

$`z=0`$ 时 L2 头输出 $`-0.03`$，那里的数据密度为零（数据落在 $`\lvert x\rvert\lt 0.5`$ 的比例是 0.1%）；扩散头的样本标准差 1.00（数据 1.01），落在 $`\lvert x\rvert\lt 0.5`$ 的比例 1.1%。$`z=1`$ 时两者都对。温度从 1.0 降到 0.4，峰内标准差从 0.17 降到 0.08，两个峰都还在：降温收窄每个峰，不合并峰。

### 5.4 从自回归到掩码自回归

有了扩散头，token 用什么顺序生成是独立的选择。MAR §3.4 把 §2 与 §3 放进一个式子（式 3）：把 token 分成若干组 $`X^1,\ldots,X^S`$，

```math
p(x_1,\ldots,x_L)=p(X^1,\ldots,X^S)=\prod_{k=1}^{S}p\big(X^k\mid X^1,\ldots,X^{k-1}\big).
```

每组一个 token、光栅顺序、因果注意力，是标准自回归。每组多个 token、随机顺序、双向注意力（MAE 式的编码器–解码器），就是 MaskGIT 的连续版本，MAR 把它叫作掩码自回归。组内每个位置由自己的 $`z_i`$ 和独立的扩散采样生成，所以 **§3.3 的独立性假设原样保留**；每步预测的数量按余弦日程，默认 64 步，位置随机选择而不看置信度。

论文表 1 把两个因素分开测（ImageNet 256，不用 CFG）：同一个掩码自回归模型，交叉熵加 VQ token 的 FID 是 8.79，扩散损失加连续 token 是 3.50；在各种顺序与注意力设置下，扩散损失都更好。最大的 MAR-H 用 CFG 达到 FID 1.55（表 3）。

**设计取舍。**

- **去掉了量化瓶颈**，可以直接用为扩散模型训练的连续自编码器，tokenizer 的进步（11 章 §6.5）两条路线共享。
- **采样成本换了地方。** 64 个主干步，每个 token 另跑 100 步小 MLP。MLP 很小，但总步数不低；后续工作把扩散头换成 flow matching 头或少步头。
- **token 级似然没有了。** 扩散损失是加权上界，不是可以直接报告的 NLL。
- **替代方案。** 用高斯混合作输出头（GIVT，2023）同样满足 §5.1 的两条要求，损失是精确的 $`-\log p`$；峰的数量要预先定，高维 token 上表达力弱于扩散头。
- **统一模型（2024）。** Transfusion 在一个 Transformer 里对文本 token 用下一个 token 的交叉熵，对图像的连续 patch 用扩散损失：文本部分因果注意力，同一张图像内部双向注意力。它与 MAR 的区别在于扩散作用于整张图的所有 patch（主干就是去噪网络，每个去噪步跑一次主干），而 MAR 的扩散只在每个 token 的小 MLP 里。

**推导起点：** 自回归对输出头的两条要求；$`-\log p_\theta(x_i\mid z_i)\le\sum_t\lambda_t\mathbb E\Vert\epsilon-\epsilon_\theta\Vert^2+\text{常数}`$。

## 6. 吸收态离散扩散：把“逐步揭示”写成扩散

本节是理解层面的内容：推导只做到看清 ELBO 的结构，用它把 §3 的 MaskGIT、掩码扩散语言模型（MDLM）和任意顺序自回归连起来。

### 6.1 正向过程

D3PM（2021）把 05 章的扩散搬到类别变量上：正向过程是一条马尔可夫链，每步用转移矩阵 $`Q_t`$ 扰动 token。可选的 $`Q_t`$ 很多（均匀替换、按码向量距离替换）；对本章有用的是**吸收态**（absorbing state）：每步每个 token 以概率 $`\beta_t`$ 变成 $`[\mathrm M]`$，变成之后永远不再变回来。

```math
Q_t=(1-\beta_t)\,I+\beta_t\,\mathbf 1\,e_{\mathrm M}^{\top},
```

$`e_{\mathrm M}`$ 是 $`[\mathrm M]`$ 的 one-hot 向量（D3PM 附录 A.2.2）。各位置独立。连乘之后只需要一个量：到扩散时间 $`u`$ 为止一个 token **还没被掩码**的概率 $`\alpha_u`$，$`\alpha_0=1`$，$`\alpha_1=0`$，单调下降。

```math
q\big(x_u^i\mid x_0^i\big)=\begin{cases}\alpha_u,&x_u^i=x_0^i\\ 1-\alpha_u,&x_u^i=[\mathrm M].\end{cases}
```

$`\alpha_u`$ 与高斯路径的数据系数角色相同：都衡量 $`u`$ 时刻还保留多少数据。线性日程 $`\alpha_u=1-u`$ 下，$`u`$ 就是期望掩码比例。终点 $`u=1`$ 是全掩码序列，与 §1 表中的“简单端”一致。

### 6.2 推导：后验与反向模型

取两个时刻 $`u'\lt u`$，看单个 token。05 章需要高斯后验 $`q(x_{t-1}\mid x_t,x_0)`$；这里需要 $`q(x_{u'}\mid x_u,x_0)`$，分两种情况。

**$`x_u`$ 没被掩码**（$`x_u=x_0`$）。吸收态不可逆，$`u`$ 时刻没被掩码则更早的 $`u'`$ 时刻也没有：$`x_{u'}=x_0`$，概率 1。

**$`x_u=[\mathrm M]`$。** $`x_{u'}`$ 只可能是 $`[\mathrm M]`$ 或 $`x_0`$。用贝叶斯公式，需要三个量：$`\Pr(x_{u'}=[\mathrm M])=1-\alpha_{u'}`$；已经是掩码则之后必是掩码，$`\Pr(x_u=[\mathrm M]\mid x_{u'}=[\mathrm M])=1`$；分母 $`\Pr(x_u=[\mathrm M])=1-\alpha_u`$。所以

```math
\Pr\big(x_{u'}=[\mathrm M]\ \big|\ x_u=[\mathrm M],x_0\big)=\frac{1-\alpha_{u'}}{1-\alpha_u},\qquad
\Pr\big(x_{u'}=x_0\ \big|\ x_u=[\mathrm M],x_0\big)=1-\frac{1-\alpha_{u'}}{1-\alpha_u}=\frac{\alpha_{u'}-\alpha_u}{1-\alpha_u}.
```

这是 MDLM 的式 (8)。读法：一个在 $`u`$ 时刻被掩码的 token，往回走到 $`u'`$ 时以概率 $`\frac{\alpha_{u'}-\alpha_u}{1-\alpha_u}`$ 被揭示成它的真实值，否则保持掩码。

**反向模型。** 网络 $`x_\theta^i(\cdot\mid x_u)`$ 对每个掩码位置输出 $`K`$ 个 token 上的分布，就是 §3.1 的掩码预测网络。把后验里未知的 $`x_0`$ 换成网络的预测（D3PM 式 (4) 的 $`x_0`$ 参数化，MDLM 式 (9)）：

```math
p_\theta\big(x_{u'}^i\mid x_u\big)=\begin{cases}
\text{照抄 }x_u^i, & x_u^i\ne[\mathrm M]\\ {[\mathrm M]}\ \text{的概率}\ \dfrac{1-\alpha_{u'}}{1-\alpha_u},\quad\text{token }k\ \text{的概率}\ \dfrac{\alpha_{u'}-\alpha_u}{1-\alpha_u}\,x_\theta^i(k\mid x_u), & x_u^i=[\mathrm M].
\end{cases}
```

反向模型对各位置取乘积，这又是 §3.3 的独立性假设。

### 6.3 推导：ELBO 化为带权的掩码预测损失

05 章的 ELBO 是一串 $`D_{\mathrm{KL}}\big(q(x_{u'}\mid x_u,x_0)\,\Vert\,p_\theta(x_{u'}\mid x_u)\big)`$ 之和，这个分解对任何马尔可夫正向过程成立。逐位置算 KL：

- **未掩码位置：** 两边都是照抄，KL 为 0。
- **掩码位置：** 记 $`c=\frac{1-\alpha_{u'}}{1-\alpha_u}`$。$`q`$ 在 $`[\mathrm M]`$ 上是 $`c`$、在 $`x_0^i`$ 上是 $`1-c`$；$`p_\theta`$ 在 $`[\mathrm M]`$ 上也是 $`c`$、在 $`x_0^i`$ 上是 $`(1-c)\,x_\theta^i(x_0^i\mid x_u)`$。按定义对 $`q`$ 的两个支撑点求和：

```math
D_{\mathrm{KL}}=c\log\frac{c}{c}+(1-c)\log\frac{1-c}{(1-c)\,x_\theta^i(x_0^i\mid x_u)}=-\frac{\alpha_{u'}-\alpha_u}{1-\alpha_u}\,\log x_\theta^i\big(x_0^i\mid x_u\big).
```

第一项为零：保持掩码的概率两边相同，与网络无关。剩下的就是一个交叉熵乘以系数。取 $`T`$ 个等间隔时刻 $`u_j=j/T`$ 求和（$`\alpha_1=0`$ 时先验匹配项为零，$`j=1`$ 那一项的系数恰为 1，就是重建项）：

```math
-\log p_\theta(x_0)\ \le\ \sum_{j=1}^{T}\frac{\alpha_{u_{j-1}}-\alpha_{u_j}}{1-\alpha_{u_j}}\ \mathbb E_{q(x_{u_j}\mid x_0)}\Big[\sum_{i:\,x_{u_j}^i=[\mathrm M]}-\log x_\theta^i\big(x_0^i\mid x_{u_j}\big)\Big].
```

这是 MDLM 的式 (10)。令 $`T\to\infty`$，$`\alpha_{u-\mathrm du}-\alpha_u=-\alpha_u'\,\mathrm du`$，求和变成积分（MDLM 式 (12)、(13)）：

```math
\boxed{\ -\log p_\theta(x_0)\ \le\ \int_0^1\frac{-\alpha_u'}{1-\alpha_u}\ \mathbb E_{q(x_u\mid x_0)}\Big[\sum_{i:\,x_u^i=[\mathrm M]}-\log x_\theta^i\big(x_0^i\mid x_u\big)\Big]\mathrm du\ }
```

**读这个式子。** 方括号里是掩码位置上的交叉熵之和，与 MaskGIT 的式 (1) 逐字相同。吸收态扩散的 ELBO 就是掩码预测损失在不同掩码率上的加权平均，权重是 $`\frac{-\alpha_u'}{1-\alpha_u}`$。线性日程下权重是 $`1/u`$：掩码率为 $`u`$ 时平均有 $`uL`$ 个掩码位置，$`1/u`$ 把求和归一化成“每个掩码 token 的平均交叉熵乘以 $`L`$”。

```python
import torch
def masked_diffusion_loss(model, x0):                 # x0: [B, L]，token 编号 1..K；0 号是 [M]
    u = torch.rand(x0.shape[0], 1).clamp_min(1e-3)    # 扩散时间；线性日程 α_u = 1 - u
    masked = torch.rand(x0.shape) < u                 # 每个 token 独立地以概率 1 - α_u = u 被掩码
    logp = model(torch.where(masked, 0, x0)).log_softmax(-1)     # [B, L, K]
    ce = -logp.gather(-1, (x0 - 1)[..., None])[..., 0]           # -log x_θ(x0^i | x_u)
    return ((ce * masked).sum(1) / u[:, 0]).mean()    # 权重 -α'_u / (1 - α_u) = 1/u
```

网络输出均匀分布时这个损失等于 $`L\log K`$，可以用来核对实现。

![左：正向过程的示意，24 个 token 随扩散时间 u 从 0 到 1 逐渐被掩码，一旦变黑不再变回。中：线性与余弦两种日程下 ELBO 的权重 −α′/(1−α) 随 u 的曲线，在 u→0 处发散；乘以掩码概率之后的每 token 权重是有界的。右：4×4 二值 token 上用完美去噪器算出的 T 步 ELBO，从 T=1 的 10.43 nat 单调降到 T=64 的 6.92 nat，逼近精确负对数似然 H(p)=6.88 nat](../assets/book19-absorbing.png)

### 6.4 三个联系

**与掩码率的分布：ELBO 不依赖日程。** 把积分变量从 $`u`$ 换成掩码概率 $`\mu=1-\alpha_u`$，$`\mathrm d\mu=-\alpha_u'\,\mathrm du`$：

```math
\int_0^1\frac{1}{\mu}\ \mathbb E\Big[\sum_{i:\text{掩码}}-\log x_\theta^i\ \Big|\ \text{掩码概率 }\mu\Big]\mathrm d\mu .
```

$`\alpha_u`$ 的具体形状消失了（MDLM §3.4）。连续扩散里 ELBO 只依赖两端的信噪比、与日程形状无关（08 章），这里是同一件事的离散版本。

**与 MaskGIT：同一个损失，不同的权重。** MaskGIT 抽 $`\rho\sim\mathcal U[0,1)`$、掩码率取 $`\mu=\cos(\pi\rho/2)`$，不加权。换元得到它对掩码率的密度：$`\rho=\frac2\pi\arccos\mu`$，$`\big\lvert\frac{\mathrm d\rho}{\mathrm d\mu}\big\rvert=\frac{2}{\pi\sqrt{1-\mu^2}}`$。所以

```math
L_{\mathrm{mask}}=\int_0^1\underbrace{\frac{2}{\pi\sqrt{1-\mu^2}}}_{\text{MaskGIT 的权重}}\ \mathbb E\Big[\sum_{i:\text{掩码}}-\log x_\theta^i\ \Big|\ \mu\Big]\mathrm d\mu\qquad\text{对比 ELBO 的权重}\ \frac1\mu .
```

MaskGIT 的训练目标是吸收态 ELBO 的一个重新加权：相对于 ELBO，它压低了低掩码率（$`\mu\to0`$，ELBO 权重发散处），抬高了接近全掩码的情形。这与 DDPM 的 $`L_{\mathrm{simple}}`$ 之于扩散 ELBO 是同一种关系（05 章 §6.4）。另一处细小差别：MaskGIT 每次恰好掩码 $`\lceil\mu L\rceil`$ 个，扩散的正向过程是每个 token 独立抛硬币。D3PM §4 与附录 A.3 用离散时间的日程 $`\beta_t=1/(T-t+1)`$ 推出了同一个结论。

**与自回归：步数无穷时就是任意顺序自回归。** 把 §3.3 的结果和这里对上。取完美去噪器（输出真实的边缘条件分布），$`T`$ 步 ELBO 的每一项是“这一步被揭示的 token 在给定更早揭示的 token 下的边缘条件熵”，对所有位置求和并对数据取期望：

```math
\text{T 步 ELBO}=\mathcal H(p)+\mathbb E\Big[\sum_{k}\mathrm{TC}\big(\mathcal S_k\mid x_{\mathcal S_{\lt k}}\big)\Big],
```

其中分组 $`\mathcal S_k`$ 是各 token 被揭示的步，按正向过程随机产生。**ELBO 的松弛量恰好是 §3.3 的并行解码误差。** 上图右：$`T=1`$ 时所有 token 当作独立，ELBO 是各边缘熵之和 10.43 nat；$`T=64`$ 时 6.92，逼近 $`\mathcal H(p)=6.88`$。$`T\to\infty`$ 时每步至多揭示一个 token，全相关为零，ELBO 等于按均匀随机顺序做自回归的期望负对数似然（Autoregressive Diffusion Models，2021）。D3PM §4 的另一个极限情形：让正向过程每步按固定顺序确定性地掩掉一个 token，ELBO 化为标准的自回归交叉熵。

于是本章的方法排成一条线：

```
光栅自回归 ──换成随机顺序──▶ 任意顺序自回归 ══步数无穷══ 吸收态扩散（MDLM：按 ELBO 权重训练，随机揭示）
                                   │
                              每步揭示多个（付出全相关）
                                   ▼
                    MaskGIT：重新加权的损失 + 置信度选择 + 余弦日程
                                   │
                    ┌──────────────┴──────────────┐
          换成连续 token + 扩散头：MAR        把分组固定为尺度：VAR
```

**推导起点：** 吸收态不可逆；贝叶斯公式算 $`\Pr(x_{u'}=[\mathrm M]\mid x_u=[\mathrm M])`$；两点分布之间的 KL，保持掩码的那一项相消。

## 7. 放回主线图：离散与连续的取舍

| | 连续扩散 / flow（04–10 章） | 离散自回归与掩码生成（本章） |
| --- | --- | --- |
| 表示 | 连续潜变量，瓶颈靠通道数与轻 KL | VQ/FSQ 索引，每图至多 $`L\log_2K`$ bit；MAR 回到连续 |
| 网络输出 | score、速度、噪声 | 条件类别分布（或每 token 一个小扩散模型） |
| 训练目标 | 加权去噪回归，是 ELBO 的重新加权 | 交叉熵：自回归是精确似然；掩码类是吸收态 ELBO 的重新加权 |
| 一步做什么 | 所有维度一起小幅更新，可反复修正 | 一部分位置一次定终值，定了不改 |
| 近似发生在哪 | 求解器的离散化误差 | 同一步内 token 的条件独立（全相关） |
| 步数 | 20–50 步，蒸馏后 1–4 步（15、16 章） | 自回归 $`L`$ 步；掩码与 next-scale 约 10 步 |
| 引导 | CFG 外推 score | CFG 外推 logits，等于逐步锐化条件分布 |
| 与语言模型的关系 | 需要另一套训练与采样设施 | 同构，可并入一个序列模型 |

两条路线在 2024 年之后互相靠拢：MAR 把扩散放进自回归的输出头，Transfusion 把两种损失放进一个 Transformer，掩码扩散把 MaskGIT 式的生成写成了有 ELBO 的扩散模型。判断一个新方法时问三个问题就够定位：状态是离散还是连续；一步揭示或更新哪些位置；同一步内的联合分布由什么表示。

## 8. 论文谱系与阅读指引

### 8.1 谱系

| 层级 | 论文 | 面对的问题 | 关键想法 | 留下的问题 |
| --- | --- | --- | --- | --- |
| 应读 | Ramesh et al. 2021，DALL·E，[arXiv:2102.12092](https://arxiv.org/abs/2102.12092) | 文生图能否像语言模型那样做 | dVAE 把图像变成 1024 个 token，与文本接成一个序列自回归 | tokenizer 重建差；1024 步采样 |
| 应读 | Austin et al. 2021，D3PM，[arXiv:2107.03006](https://arxiv.org/abs/2107.03006) | 扩散能否定义在类别变量上 | 用转移矩阵定义正向过程；吸收态连接掩码语言模型与自回归 | 图像质量不及连续扩散 |
| 必读 | Chang et al. 2022，MaskGIT，[arXiv:2202.04200](https://arxiv.org/abs/2202.04200) | 自回归采样步数等于 token 数 | 双向掩码预测，置信度选择加余弦日程，8 步并行解码 | 同一步内的独立性假设；没有似然 |
| 应读 | Yu et al. 2022，Parti，[arXiv:2206.10789](https://arxiv.org/abs/2206.10789) | 自回归文生图的上限在哪 | ViT-VQGAN 加 200 亿参数编码器–解码器 | 成本高；仍是光栅顺序 |
| 必读 | Tian et al. 2024，VAR，[arXiv:2404.02905](https://arxiv.org/abs/2404.02905) | 光栅顺序不合图像结构 | 多尺度残差量化，next-scale 预测，10 步 | 专用 tokenizer；误差沿尺度累积 |
| 应读 | Sun et al. 2024，LlamaGen，[arXiv:2406.06525](https://arxiv.org/abs/2406.06525) | 不改任何结构的 GPT 能做到多好 | 好的 tokenizer 加放大规模 | 采样步数 |
| 必读 | Li et al. 2024，MAR，[arXiv:2406.11838](https://arxiv.org/abs/2406.11838) | 量化是否必要 | 每个 token 一个扩散头，扩散损失顶替交叉熵 | 每 token 的扩散步开销 |
| 了解 | Sahoo et al. 2024，MDLM，[arXiv:2406.07524](https://arxiv.org/abs/2406.07524) | 掩码扩散的目标过于复杂 | 连续时间 ELBO 化为带权掩码语言模型损失 | 少步采样的独立性误差 |
| 了解 | Zhou et al. 2024，Transfusion，[arXiv:2408.11039](https://arxiv.org/abs/2408.11039) | 文本与图像能否共用一个模型而不量化图像 | 文本用下一个 token 损失，图像 patch 用扩散损失 | 两种目标的平衡 |
| 应读 | ResTok（2026），[arXiv:2601.03955](https://arxiv.org/abs/2601.03955) | 一维 token 序列缺少层次 | 分层残差的一维 tokenizer 加分组自回归，9 次调用生成 128 个 token | 见[阅读卡](../readings/restok-image-ar-2026.md) |

本章正文还用到：Muse（[arXiv:2301.00704](https://arxiv.org/abs/2301.00704)，MaskGIT 的文生图版本与 logits 上的 CFG）、RQ-VAE（[arXiv:2203.01941](https://arxiv.org/abs/2203.01941)，残差量化）、GIVT（[arXiv:2312.02116](https://arxiv.org/abs/2312.02116)，高斯混合输出头）、Autoregressive Diffusion Models（[arXiv:2110.02037](https://arxiv.org/abs/2110.02037)，吸收态扩散与任意顺序自回归的等价）。FSQ 与 MAGVIT-v2 在 [11 章 §9.1](11-latent-tokenizers.md) 的谱系表里。

**接力关系。** VQ-VAE 与 VQGAN（11 章）确立了“先 token 化、再在 token 上自回归”。DALL·E 和 Parti 把它放大到文生图，暴露出采样步数的问题。MaskGIT 用并行解码把步数降到个位数，代价是独立性假设；D3PM 同期从扩散一侧到达同一个模型，给了它一个 ELBO。2024 年的三篇论文各改一处：LlamaGen 说明光栅自回归只靠规模和 tokenizer 就能接近扩散；VAR 把分组换成尺度；MAR 去掉量化。MDLM 把掩码生成的理论整理成最简形式，文本上的掩码扩散由此起步。

### 8.2 必读：MaskGIT（2202.04200）

符号对照：论文的 $`N`$ 是本章的 $`L`$，$`T`$ 是 $`S`$，$`t`$ 是 $`s`$，$`Y`$ 是 token 序列 $`x`$，$`Y_{\bar{\mathbf M}}`$ 是可见部分。

1. **§3.1（MVTM in Training）**：式 (1) 是全文唯一编号的公式，即本章 §3.1 的损失。留意采样掩码率的方式：先抽 $`r`$ 再取 $`\gamma(r)`$。
2. **§3.2（Iterative Decoding）**：四步算法，对应本章 §3.2。读完对照图 2 的解码过程图。文中“temperature annealing”只有一句话，细节在官方代码里（本章 §3.4）。
3. **§3.3（Masking Design）与 §4.4**：日程的性质要求、表 3 的七种日程对比、图 8 的 FID 随步数变化。带着本章 §3.3 的全相关公式读，能解释为什么上凸的日程好、为什么步数不是越多越好。
4. **§4.2 的表 1**：与 VQGAN 自回归基线的对比（同一 tokenizer）。
5. 可以先跳过：§4.3 的编辑应用和附录。

### 8.3 必读：VAR（2404.02905）

符号对照：论文的 $`K`$ 是尺度数（本章 $`M`$），$`V`$ 是码本大小（本章 $`K`$），$`r_k`$ 是第 $`k`$ 个尺度的 token 图（本章 $`x^{(m)}`$），$`(h_k,w_k)`$ 是它的尺寸。

1. **§3.1**：式 (1)–(5) 复习标准的 VQ 自回归；末尾三条对光栅自回归的批评是全文动机，其中“数学前提被违反”一条配合附录 A 读。
2. **§3.2**：式 (6) 是 next-scale 分解；算法 1、2 是多尺度量化的编码与重建，对应本章 §4.2。图 4 画出训练时的输入、块因果掩码与两阶段训练。
3. **附录 B**：引理 B.1、B.2 的复杂度推导，式 (17)–(22)。对照本章 §4.4，注意它对自回归每一步的计数方式。
4. **§5.1 的表 1 与 §5.2**：结果，以及测试损失随参数量的幂律，式 (9)–(16)。
5. 可以先跳过：§6 的零样本任务。$`256\times256`$ 的具体尺度表在官方代码的配置里，论文正文没有列出。

### 8.4 必读：MAR（2406.11838）

符号对照：论文的 $`x^i`$ 是连续 token（本章 $`x_i`$），$`z`$ 是条件向量，$`x_t`$ 是加噪 token（本章 $`x_{i,t}`$），$`K`$ 是分组数（本章 $`S`$）。CFG 的 $`\omega`$ 与本章 $`w`$ 同为 $`\omega=1`$ 不引导的写法。

1. **§3.1（Rethinking Discrete-Valued Tokens）**：两条要求（损失函数与采样器）的原始表述。这一节是全文的论点，一页。
2. **§3.2（Diffusion Loss）**：式 (1) 及其采样器、温度。对应本章 §5.3。
3. **§3.3–§3.4**：式 (2) 是自回归，式 (3) 是按组的推广；“bidirectional attention can perform autoregression”一段解释 MAE 式结构为什么能做自回归。图 2、图 3 是注意力与顺序的示意。
4. **§5.1 的表 1**：交叉熵对扩散损失、各种顺序的对比，是全文最重要的实验。**§5.2 与图 6**：步数与质量的折中。
5. **附录 B**：CFG 的公式与实现细节。可以先跳过附录 C、D。

### 8.5 应读与了解论文怎么读

- **D3PM**：§3 的式 (3)、(4) 是后验与 $`x_0`$ 参数化；§4（Connection to existing probabilistic models for text）一页讲清吸收态与 BERT、自回归、掩码语言模型的三种联系，附录 A.3 是推导。其余转移矩阵可略读。
- **MDLM**：§3.2.1–§3.2.3（式 (8)、(9)）与 §3.3–§3.5（式 (10)、(12)、(13)），对应本章 §6.2–§6.3。
- **LlamaGen**：§2.2 的 tokenizer 设计（低维码向量、$`\ell_2`$ 归一化、码本利用率）与 §3.2 的规模实验。
- **DALL·E、Parti**：读方法总览和 tokenizer 部分即可。
- **Transfusion**：读方法一节里注意力掩码与两种损失如何拼在一个序列上。
- **ResTok**：先读[阅读卡](../readings/restok-image-ar-2026.md)，再对照本章 §4。

## 9. 练习

**练习 1（推导）：DALL·E 的 token 码率。** DALL·E 把 $`256\times256`$ 的图像编码成 $`32\times32`$ 个 token，码本 $`K=8192`$。token 部分的 bits/dim 上限是多少？如果模型的 token 交叉熵是每 token 6.2 nat，token 部分是多少 bits/dim？

<details><summary>提示与答案</summary>

提示：$`r=8`$，用 §2.2 的 $`b/(3r^2)`$，注意 nat 要换成 bit。

上限：$`b=\log_28192=13`$，$`13/(3\cdot64)=0.0677`$ bits/dim（共 $`1024\times13=13312`$ bit）。

每 token 6.2 nat 即 $`6.2/\log2=8.94`$ bit，$`8.94/192=0.0466`$ bits/dim。它比 LlamaGen 的上限 0.018 高，因为下采样只有 8 倍、token 多了四倍。这个数不能与像素模型的 3 bits/dim 比，它不含解码器一项。

</details>

**练习 2（推导）：换一个日程。** 取 $`\gamma(\rho)=1-\rho^2`$。推出每步固定的 token 数 $`\Delta_s`$，并与余弦日程比较 $`\Delta_S/\Delta_1`$。

<details><summary>提示与答案</summary>

提示：直接相减，用平方差。

$`\Delta_s=L\big[(s/S)^2-((s-1)/S)^2\big]=L\,(2s-1)/S^2`$，随 $`s`$ 线性增长。$`\Delta_1=L/S^2`$，$`\Delta_S=L(2S-1)/S^2`$，比值 $`2S-1`$。

余弦的比值约 $`4S/\pi\approx1.27S`$。平方日程开头同样少（$`L=256,S=8`$ 时是 4 个），结尾更多（60 对 50）。§3.3 的 toy 表里两者几乎一样好：决定性的是“开头少”，上凸日程之间的差别很小。

</details>

**练习 3（反事实）：完全相关的 token。** $`L`$ 个 token 永远取同一个值，这个值在 $`K`$ 个符号上均匀分布。一步并行解码的 KL 是多少？采样器生成一个合法序列的概率是多少？最少几步可以做到精确，日程应该怎样取？

<details><summary>提示与答案</summary>

提示：用全相关的定义；想一想第一步之后各位置的条件熵。

每个边缘熵是 $`\log K`$，联合熵也是 $`\log K`$。全相关 $`=L\log K-\log K=(L-1)\log K`$。合法序列（$`L`$ 个位置全相同）的概率是 $`K\cdot K^{-L}=K^{-(L-1)}`$，正好是 $`e^{-\mathrm{KL}}`$。

两步即可精确：第一步只固定 1 个 token，第二步其余 $`L-1`$ 个位置的条件分布都是确定的（条件熵为零，全相关为零），可以一次全部固定。这是“先少后多”的极端情形：第一步之后歧义全部消除。反过来第一步固定 $`L-1`$ 个、第二步固定 1 个，误差是 $`(L-2)\log K`$，几乎没有改善。

</details>

**练习 4（诊断）：样本都长得一样。** 复现 MaskGIT 时，每个类别生成的图像质量不错，但同一类别的 50 张图几乎相同，FID 很差而 precision 很高。训练损失正常。最可能的原因是什么，怎样验证？

<details><summary>提示与答案</summary>

提示：看 §3.4 的表，哪一行是“质量集中在少数状态上”。

最可能是采样时用了纯置信度选择：取置信度最高的候选固定，而没有给置信度加噪声。它偏向每个位置上概率最高的取值，等效于很低的采样温度；toy 里样本熵从 4.33 nat 掉到 2.32，最可能的两个状态上的质量从 0.30 涨到 0.44。

验证：给对数置信度加 Gumbel 噪声并随步数退火（官方实现的默认强度是 4.5），多样性应当恢复；把噪声调得很大则退化成随机选择，样本偏散。另一个检查是增加步数：纯置信度选择下步数越多，偏向累积越重，多样性越差，这与“步数越多越好”的直觉相反，是这个问题的特征。

</details>

**练习 5（推导）：VAR 的 token 数与步数。** 最细边长 $`n=16`$，公比 $`a=2`$。算出尺度数、token 总数；带 KV 缓存时，VAR 与 256 步光栅自回归的注意力计算量（以“查询数乘以被关注的 token 数”计）各是多少？

<details><summary>提示与答案</summary>

提示：尺度是 1、2、4、8、16；逐尺度累加。

$`M=\log_216+1=5`$ 步。token 数 $`1+4+16+64+256=341`$，与公式 $`(4\cdot256-1)/3=341`$ 一致。

VAR：尺度 $`m`$ 的 $`h_m^2`$ 个查询各关注到目前为止的全部 token（累计 1、5、21、85、341）：$`1\cdot1+4\cdot5+16\cdot21+64\cdot85+256\cdot341=1+20+336+5440+87296=93093`$。

光栅自回归：第 $`i`$ 步一个查询关注 $`i`$ 个 token，$`\sum_{i=1}^{256}i=32896`$。

带缓存时 VAR 的注意力计算量反而是光栅的 2.8 倍（token 多了三分之一，而且每个 token 关注的范围更大）。它快在只有 5 次顺序前向，每次内部并行；光栅要 256 次。

</details>

**练习 6（推导）：把余弦日程写成扩散日程。** MaskGIT 解码时进度 $`\rho`$ 处的掩码率是 $`\cos(\pi\rho/2)`$。把它写成 §6 的 $`\alpha_u`$，并求 ELBO 权重 $`\frac{-\alpha_u'}{1-\alpha_u}`$。$`u\to0`$ 时权重怎样发散？为什么这不导致损失发散？

<details><summary>提示与答案</summary>

提示：解码从全掩码走向无掩码，扩散时间反过来，$`u=1-\rho`$。

掩码概率 $`1-\alpha_u=\cos(\pi(1-u)/2)=\sin(\pi u/2)`$，所以 $`\alpha_u=1-\sin(\pi u/2)`$，$`-\alpha_u'=\frac\pi2\cos(\pi u/2)`$。

权重 $`=\frac{\pi}{2}\cot(\pi u/2)`$。$`u\to0`$ 时 $`\cot(\pi u/2)\approx\frac{2}{\pi u}`$，权重约为 $`1/u`$，与线性日程相同（§6.3 图中两条实线在左端重合）。

损失不发散：被加权的是掩码位置上的交叉熵之和，而 $`u\to0`$ 时每个位置被掩码的概率 $`\sin(\pi u/2)\approx\pi u/2`$ 也趋于零。两者相乘，每个 token 的有效权重是 $`-\alpha_u'=\frac\pi2\cos(\pi u/2)`$，有界（图中虚线）。按 §6.4 换成掩码概率作积分变量后，两种日程给出同一个 ELBO。

</details>

**练习 7（反事实）：把扩散头换成高斯头。** 在 §5.3 的 toy 里，把输出头换成一个预测均值和方差的高斯，用负对数似然训练。$`z=0`$ 时它学到什么？从它采样，落在 $`\lvert x\rvert\lt 0.5`$ 的比例大约是多少？

<details><summary>提示与答案</summary>

提示：单个高斯的最大似然解匹配数据的均值和方差。

$`z=0`$ 时数据均值 0、标准差 $`\sqrt{1+0.15^2}=1.01`$。高斯头学到 $`\mathcal N(0,1.01^2)`$：它比 L2 头多了一个正确的方差，但形状仍是单峰。

采样落在 $`\lvert x\rvert\lt 0.5`$ 的比例是 $`\Pr(\lvert\mathcal N(0,1.01^2)\rvert\lt 0.5)\approx0.38`$，而数据在这个区间的比例是 0.1%。三分之一以上的样本落在两个峰之间。在图像 token 上这对应模糊或不合理的纹理。要修好，输出头必须能表示多峰：类别分布、高斯混合或扩散头。

</details>

## 回想骨架

只给起点，在白纸上推到结论。

1. **bits/dim 换算。** 起点：$`p_\theta(y)=\sum_xp_\theta(x)\,p(y\mid x)`$，只留 $`x=\mathrm{enc}(y)`$ 一项；$`L=HW/r^2`$，$`D=3HW`$。终点：token 部分是 $`b/(3r^2)`$ bits/dim，不含解码器一项。
2. **余弦日程每步固定的数量。** 起点：$`n_s=L\cos\frac{\pi s}{2S}`$，相邻相减，和差化积。终点：$`\Delta_s=2L\sin\frac{\pi(2s-1)}{4S}\sin\frac{\pi}{4S}`$，$`\Delta_S/\Delta_1\approx4S/\pi`$。
3. **并行解码的误差。** 起点：最优掩码模型输出边缘 $`p(x_i\mid o)`$；写出 $`D_{\mathrm{KL}}\big(p(x_{\mathcal S}\mid o)\Vert\prod_ip(x_i\mid o)\big)`$。终点：全相关；整个采样器是各步全相关之和；为什么先少后多。
4. **置信度选择。** 起点：位置 $`i`$ 以取值 $`v`$ 被固定的概率 $`\propto p_i(v)\Pr(\text{排名靠前}\mid p_i(v))`$。终点：低温偏向，与并行解码的熵膨胀方向相反；为什么要加噪声。
5. **VAR 的步数与 token 数。** 起点：$`h_m=a^{m-1}`$，$`h_M=n`$。终点：$`M=\log_an+1`$，token 数 $`\approx\frac{a^2}{a^2-1}n^2`$；块因果掩码的可见条件。
6. **扩散损失顶替交叉熵。** 起点：自回归对输出头的两条要求；条件扩散的 ELBO。终点：$`\sum_iL(z_i,x_i)`$ 是 $`-\log p_\theta(x)`$ 的重新加权上界。
7. **吸收态 ELBO。** 起点：$`q(x_u^i\mid x_0^i)`$ 的两点分布；贝叶斯公式求 $`\Pr(x_{u'}=[\mathrm M]\mid x_u=[\mathrm M],x_0)`$；两点分布的 KL。终点：权重 $`\frac{-\alpha_u'}{1-\alpha_u}`$ 乘掩码位置的交叉熵；MaskGIT 是它的重新加权；步数无穷时是任意顺序自回归。

## 一段话总结

状态空间换成一串类别变量之后，运输的简单端是全掩码序列，路径是逐步揭示，网络输出的是掩码位置的条件类别分布，方法之间的区别只剩“按什么顺序揭示、每步揭示几个”。光栅自回归每步一个，似然精确，token 的 NLL 折合不到像素码率的百分之一，其余由解码器补上。MaskGIT 每步揭示多个，把同一步里的 token 当成条件独立，误差是它们的全相关；上下文越多全相关越小，所以余弦日程先少后多，而置信度选择带来的低温偏向要用噪声平衡。VAR 把分组固定为分辨率尺度，用多尺度残差量化和块因果掩码，顺序步数降到对数级。MAR 指出自回归只需要每个位置上一个能算损失、能采样的条件分布，用扩散损失顶替交叉熵，去掉了量化。吸收态离散扩散把这一切写成一个 ELBO：带权的掩码预测损失，MaskGIT 是它的重新加权，步数趋于无穷时它就是任意顺序的自回归。

## 来源

- Chang, Zhang, Jiang, Liu & Freeman, *MaskGIT: Masked Generative Image Transformer*, CVPR 2022，[arXiv:2202.04200](https://arxiv.org/abs/2202.04200)；置信度噪声的退火方式取自其[官方实现](https://github.com/google-research/maskgit)。
- Tian, Jiang, Yuan, Peng & Wang, *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction*, NeurIPS 2024，[arXiv:2404.02905](https://arxiv.org/abs/2404.02905)；$`256\times256`$ 的尺度表取自其[官方实现](https://github.com/FoundationVision/VAR)的默认配置。
- Li, Tian, Li, Deng & He, *Autoregressive Image Generation without Vector Quantization*, NeurIPS 2024，[arXiv:2406.11838](https://arxiv.org/abs/2406.11838)。
- Ramesh et al., *Zero-Shot Text-to-Image Generation*（DALL·E），[arXiv:2102.12092](https://arxiv.org/abs/2102.12092)；Yu et al., *Scaling Autoregressive Models for Content-Rich Text-to-Image Generation*（Parti），[arXiv:2206.10789](https://arxiv.org/abs/2206.10789)；Sun et al., *Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation*（LlamaGen），[arXiv:2406.06525](https://arxiv.org/abs/2406.06525)。
- Austin, Johnson, Ho, Tarlow & van den Berg, *Structured Denoising Diffusion Models in Discrete State-Spaces*（D3PM），NeurIPS 2021，[arXiv:2107.03006](https://arxiv.org/abs/2107.03006)；Sahoo et al., *Simple and Effective Masked Diffusion Language Models*（MDLM），[arXiv:2406.07524](https://arxiv.org/abs/2406.07524)；Hoogeboom et al., *Autoregressive Diffusion Models*，[arXiv:2110.02037](https://arxiv.org/abs/2110.02037)。
- Zhou et al., *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model*，[arXiv:2408.11039](https://arxiv.org/abs/2408.11039)；Chang et al., *Muse: Text-To-Image Generation via Masked Generative Transformers*，[arXiv:2301.00704](https://arxiv.org/abs/2301.00704)；Lee et al., *Autoregressive Image Generation using Residual Quantization*（RQ-VAE），[arXiv:2203.01941](https://arxiv.org/abs/2203.01941)；Tschannen, Eastwood & Mentzer, *GIVT: Generative Infinite-Vocabulary Transformers*，[arXiv:2312.02116](https://arxiv.org/abs/2312.02116)。
- Mentzer et al., *Finite Scalar Quantization: VQ-VAE Made Simple*（FSQ），[arXiv:2309.15505](https://arxiv.org/abs/2309.15505)；Yu et al., *Language Model Beats Diffusion — Tokenizer is Key to Visual Generation*（MAGVIT-v2，LFQ），[arXiv:2310.05737](https://arxiv.org/abs/2310.05737)。
- ResTok，[arXiv:2601.03955](https://arxiv.org/abs/2601.03955)；延伸阅读：[ResTok 阅读卡](../readings/restok-image-ar-2026.md)（128 个分层 token、9 轮分组采样的逐项核对）。
- 图与 toy 数字由 `scripts/figures/book19_figures.py` 生成（CPU，固定种子，约 35 秒，从仓库根目录运行）：§3 的并行解码误差在 $`4\times4`$ 与 $`3\times3`$ 的二值 Ising 网格上由枚举精确计算（$`4\times4`$ 上对 300 个随机顺序取平均）；§4 是一维多尺度残差量化；§5 是 4000 步训练的标量扩散头；§6 的 $`T`$ 步 ELBO 对揭示时刻做 3000 次蒙特卡洛。

上一章：[18 视频 DiT](18-video-dit.md)。下一章：[20 3D 表示：从生成的角度](20-3d-representations.md)。
