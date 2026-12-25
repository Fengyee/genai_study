# 02 · 似然模型：自回归、VAE、归一化流

**先修：** [01 概率工具](01-probability-tools.md)的三个结论：变量替换 $`p_Y(y)=p_X(y/a)/\lvert a\rvert`$ 及其 Jacobian 推广；潜变量模型的边缘似然 $`p(x)=\int p(z)p(x\mid z)\,dz`$ 采样容易、计算难；朴素蒙特卡洛估计 $`p(x)`$ 方差大。会用 PyTorch 自动微分。符号见[符号表](../notation.md)。

**在主线图中的位置。** 全书讲“把简单分布运输到数据分布”。本章的三类模型都是**一步到位**的运输：一次网络前向（或按坐标顺序各做一次）就从噪声到数据，并且能算出或界住 $`\log p_\theta(x)`$。章末的连续归一化流第一次把运输拆成一条随时间演化的路径，它的密度公式是 [06 章](06-sde-probability-flow.md)概率流 ODE 似然与 [07 章](07-flow-matching.md) flow matching 的前置。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 链式分解 $`p(x)=\prod_i p(x_i\mid x_{\lt i})`$；teacher forcing 并行算出精确似然；输入移位加因果掩码保证第 $`i`$ 个输出只依赖 $`x_{\lt i}`$ | [19 章](19-discrete-autoregressive.md)离散 token 上的自回归与掩码生成 |
| ELBO 的两种推导：对重要性采样恒等式用 Jensen；$`\log p_\theta(x)-D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))`$。拆成重建项减 KL 项；IWAE 用 $`K`$ 个样本收紧下界 | [05 章](05-ddpm.md)扩散 ELBO 是同一推导的多层版本；[11 章](11-latent-tokenizers.md)的 KL 正则自编码器 |
| 重参数化 $`z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon`$ 让梯度穿过采样 | 之后所有“采噪声、过网络、反传”的训练 |
| 可逆网络的似然 $`\log p_\theta(x)=\log p_Z(f_\theta(x))+\log\lvert\det J_f(x)\rvert`$，多层时 log 行列式逐层累加；耦合层的 Jacobian 是三角阵，行列式等于 $`\exp(\sum_j s_j)`$；去量化后的连续似然是离散对数似然的下界 | 似然与 bits/dim 的报告方式（[14 章](14-evaluation.md)） |
| 瞬时变量替换 $`\tfrac{d}{dt}\log p_t(x_t)=-\nabla\cdot v(x_t,t)`$ | [06 章](06-sde-probability-flow.md)概率流 ODE 的精确似然；[07 章](07-flow-matching.md)连续性方程与 flow matching |

每节末尾给出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

训练生成模型最直接的办法是打分：把一张真实图片交给模型，问“你觉得它出现的概率有多大”，然后调参数让分数变高。麻烦在于，强大的模型往往会画图，却报不出这个分数：同一张图可能由许多组隐藏的随机数画出来，要把所有可能加在一起才是答案。

本章是三种躲开这个大求和的办法。**自回归**像逐字写文章，每次只猜下一个字，全文的概率就是每一步概率相乘。**VAE** 承认算不准，改算一个保证不高于真实分数的“保底分”，把保底分往上推。**归一化流**像揉一块橡皮泥：只许拉伸、压缩，不许撕开或粘合，于是每个成品点只有一个来处，只要记下那里被拉大了几倍，密度就除以几倍。

最后把“揉”拆成无穷多个小动作，就得到一条随时间流动的路径。扩散模型和 flow matching 都从这里长出来。

## 0. 动机：让 log p(x) 算得出来

### 0.1 最大似然在优化什么

模型 $`p_\theta`$ 的训练目标是让训练数据的对数似然尽量大。把样本均值换成对数据分布的期望，再加减 $`\log p_{\mathrm{data}}`$：

```math
\mathbb E_{x\sim p_{\mathrm{data}}}\big[\log p_\theta(x)\big]
=\mathbb E_{p_{\mathrm{data}}}\big[\log p_{\mathrm{data}}(x)\big]-\mathbb E_{p_{\mathrm{data}}}\!\left[\log\frac{p_{\mathrm{data}}(x)}{p_\theta(x)}\right]
=-H(p_{\mathrm{data}})-D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta).
```

第一项是数据的熵，与 $`\theta`$ 无关。所以**最大似然等价于最小化 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)`$**。这个方向的 KL 在“数据有、模型没有”的地方惩罚最重（$`p_\theta\to0`$ 时 $`\log(p_{\mathrm{data}}/p_\theta)\to\infty`$），因此似然模型倾向于覆盖所有模式，哪怕代价是把一部分概率放到数据之间的空白处。

**算一个数。** 三个格子，数据分布是 $`(\tfrac12,\tfrac12,0)`$。模型甲几乎只会画第一格，$`(0.98,0.01,0.01)`$：KL 是 $`\tfrac12\log\tfrac{0.5}{0.98}+\tfrac12\log\tfrac{0.5}{0.01}=-0.34+1.96=1.62`$ nat。模型乙平均撒开，$`(\tfrac13,\tfrac13,\tfrac13)`$：KL 是 $`\log\tfrac{1/2}{1/3}=0.41`$ nat。乙有三分之一的概率画出不存在的东西，似然仍然远好于漏掉一个模式的甲。[03 章](03-gans.md)的 GAN 常见的失败正好在另一头：样本锐利，但会漏掉模式。

### 0.2 三条路

最大似然要求对每个训练样本算出 $`\log p_\theta(x)`$ 并对 $`\theta`$ 求导。01 章说明了困难所在：表达力强的模型（潜变量 + 神经网络解码器）的 $`p_\theta(x)`$ 是一个高维积分。本章的三类模型是三种绕开积分的办法：

| 模型 | 办法 | 似然 | 采样 | 付出的代价 |
| --- | --- | --- | --- | --- |
| 自回归 | 把联合分布拆成一串一维条件分布，每个都直接归一化 | 精确 | $`D`$ 次网络前向 | 采样慢；要选一个坐标顺序 |
| VAE | 保留积分，优化它的一个下界 | 下界 | 1 次前向 | 下界与真实似然之间有差距 |
| 归一化流 | 只用可逆变换，积分变成变量替换 | 精确 | 1 次前向（连续流要解 ODE） | 网络必须可逆、同维，行列式要算得动 |

三条路在后面各有归宿：自回归在离散 token 上回归（19 章）；VAE 变成潜空间扩散的压缩器（11 章），ELBO 变成扩散模型的训练目标（05 章）；流的连续版本去掉“训练时解 ODE”之后就是 flow matching（07 章）。

## 1. 自回归：把联合分布拆成一串条件分布

### 1.1 链式分解

**问题。** $`x=(x_1,\ldots,x_D)`$ 的联合分布有指数多个取值（$`D`$ 个 256 级像素有 $`256^D`$ 种），无法逐个存概率。

**推导。** 条件概率的定义是 $`p(a,b)=p(a)\,p(b\mid a)`$。把 $`(x_1,\ldots,x_{D-1})`$ 当作 $`a`$、$`x_D`$ 当作 $`b`$：

```math
p(x_1,\ldots,x_D)=p(x_1,\ldots,x_{D-1})\;p(x_D\mid x_1,\ldots,x_{D-1}).
```

对右边第一个因子重复同样的操作，直到只剩 $`p(x_1)`$：

```math
p(x_1,\ldots,x_D)=\prod_{i=1}^{D}p(x_i\mid x_{\lt i}),\qquad x_{\lt i}=(x_1,\ldots,x_{i-1}).
```

这是恒等式，对任何分布、任何坐标顺序都成立，没有引入近似。自回归模型（autoregressive model）用一个共享网络输出每个条件分布：

```math
p_\theta(x)=\prod_{i=1}^{D}p_\theta(x_i\mid x_{\lt i}).
```

**为什么这样就能算似然。** 每个因子是**一维**分布。离散变量用 softmax 输出一个类别分布，自动归一化；归一化的一维条件分布相乘，联合分布也自动归一化：先对 $`x_D`$ 求和，最后一个因子和为 1 消失，再对 $`x_{D-1}`$ 求和，依次到 $`x_1`$。高维积分的困难被拆成了 $`D`$ 个一维归一化。

**算一个例子。** 两个二值像素，$`p(x_1{=}1)=0.6`$，$`p(x_2{=}1\mid x_1{=}1)=0.5`$，$`p(x_2{=}1\mid x_1{=}0)=0.25`$。四张“图” $`(1,1),(1,0),(0,1),(0,0)`$ 的概率依次是 $`0.6\times0.5=0.3`$、$`0.3`$、$`0.4\times0.25=0.1`$、$`0.3`$，加起来自动等于 1。

**直觉：** 一次只回答一个小问题：“已经看到前面这些，下一个是什么？”

### 1.2 Teacher forcing：一次前向算出全部 D 项

对一个训练样本 $`x`$，负对数似然是

```math
-\log p_\theta(x)=-\sum_{i=1}^{D}\log p_\theta(x_i\mid x_{\lt i}).
```

第 $`i`$ 项需要的前缀 $`x_{\lt i}`$ 就在训练样本里。把**真实前缀**喂给网络，叫教师强制（teacher forcing）。$`D`$ 项互不等待，可以一次前向并行算出；每一项是一个 $`V`$ 类分类的交叉熵（$`V`$ 是词表大小，像素取 256）。所以训练一个自回归模型和训练一个分类器在形式上相同，损失就是精确的负对数似然。

单位换算：$`-\log p_\theta(x)`$ 的单位是 nat；除以 $`D\log 2`$ 得到每维比特数（bits/dim），这是图像似然论文报告的数字。上面例子里的图 $`(1,1)`$：两项交叉熵是 $`-\log0.6=0.511`$ 和 $`-\log0.5=0.693`$，合计 $`1.204`$ nat，即 $`1.204/(2\times0.693)=0.87`$ bits/dim。

### 1.3 输入移位与因果掩码

**问题。** 并行计算有一个前提：网络第 $`i`$ 个输出只依赖 $`x_{\lt i}`$。如果它能看到 $`x_i`$ 本身，网络会学会把输入抄到输出，训练损失趋于 0，而模型什么都没学到。

**两个机制各管一半。**

- **因果掩码（causal mask）：** 注意力里第 $`i`$ 个位置只能看输入位置 $`j\le i`$。它保证“输出位置 $`i`$ 不依赖输入位置 $`j\gt i`$”。
- **输入移位（input shift）：** 输入序列是 $`[\mathrm{BOS},x_1,\ldots,x_{D-1}]`$，标签是 $`[x_1,\ldots,x_D]`$。于是输入位置 $`j`$ 上放的是 $`x_{j-1}`$。

合起来：输出位置 $`i`$ 能看输入位置 $`1,\ldots,i`$，其中放的是 $`\mathrm{BOS},x_1,\ldots,x_{i-1}`$，恰好是 $`x_{\lt i}`$。以 $`D=3`$ 为例，输入是 $`[\mathrm{BOS},x_1,x_2]`$，第 2 个输出看到 $`\mathrm{BOS},x_1`$，标签是 $`x_2`$；第 1 个输出只看到起始符 BOS，学的是无条件的 $`p(x_1)`$。只有掩码没有移位时，输入位置 $`i`$ 放的就是 $`x_i`$，标签泄漏。

下图在一个随机初始化的单层因果注意力模型上，用自动微分算出每个输出对每个输入 token 是否有依赖：

![三格 6×6 矩阵。左：因果掩码是下三角（含对角线）。中：只有掩码而输入不移位时，输出 i 对 token x_i 有依赖，对角线标为“漏”。右：掩码加输入移位后，依赖矩阵是严格下三角，预测 x_i 的 logits 只依赖 x_1 到 x_{i-1}，第一行为空](../assets/book02-causal-mask.png)

**代码。** `logits(x)` 的第 $`i`$ 行对应 $`p_\theta(x_i\mid x_{\lt i})`$；`cross_entropy(..., reduction="sum")` 对应 $`-\sum_i\log p_\theta(x_i\mid x_{\lt i})`$。

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
V, D, d = 5, 6, 16                                   # 词表大小、序列长度、宽度
emb, out = torch.nn.Embedding(V + 1, d), torch.nn.Linear(d, V)   # 第 V 号 token 当作 BOS
attn = torch.nn.MultiheadAttention(d, 2, batch_first=True)
mask = torch.triu(torch.ones(D, D, dtype=torch.bool), 1)         # True = 不可见：j > i

def logits(x):                                       # x: [B, D]，返回 [B, D, V]
    inp = torch.cat([torch.full_like(x[:, :1], V), x[:, :-1]], 1)   # 输入移位：[BOS, x_1..x_{D-1}]
    h = emb(inp)
    return out(h + attn(h, h, h, attn_mask=mask)[0])  # 第 i 行是 p(x_i | x_<i) 的 logits

x = torch.randint(V, (1, D))
nll = F.cross_entropy(logits(x)[0], x[0], reduction="sum")   # teacher forcing：-Σ_i log p(x_i | x_<i)
x2 = x.clone(); x2[0, 3:] = (x2[0, 3:] + 1) % V             # 改掉 x_4, x_5, x_6
print(nll.item(), (logits(x) - logits(x2))[0].abs().sum(-1))
```

输出 `11.23` 和 `[0, 0, 0, 0, 2.10, 3.56]`：改掉 $`x_4,x_5,x_6`$ 后，预测 $`x_1`$ 到 $`x_4`$ 的 logits 一位不变（预测 $`x_4`$ 只用 $`x_{\lt 4}`$），预测 $`x_5,x_6`$ 的 logits 变了。

**卷积版本。** PixelCNN 用带掩码的卷积核实现同一件事：第一层用 Mask A，卷积核盖住当前像素及其之后的位置，相当于输入移位；后面各层用 Mask B，允许读当前位置的**特征**，因为经过第一层后该特征只含 $`x_{\lt i}`$ 的信息，相当于“含对角线”的因果掩码。

### 1.4 采样与设计取舍

生成时没有真实前缀，只能逐个采样并把结果送回输入：

```python
s = torch.zeros(1, D, dtype=torch.long)
for i in range(D):                                   # D 次前向，每次只用第 i 行
    s[:, i] = torch.distributions.Categorical(logits=logits(s)[:, i]).sample()
```

- **采样成本。** $`D`$ 次顺序前向。$`32\times32\times3`$ 的像素图要 3072 步，这是像素级自回归没有成为图像生成主流的直接原因。减少步数有两个方向：先把图像压成几百个离散 token 再自回归（11、19 章）；或者每步并行预测多个位置（19 章的 MaskGIT、VAR）。
- **顺序是人为的。** 文本有天然顺序，图像没有；光栅扫描顺序让右下角的像素无法影响左上角的决定。19 章讨论换顺序、换“下一个”的含义（下一个尺度）。
- **训练与采样的输入分布不同。** 训练时前缀来自数据，采样时前缀来自模型自己，早期的错误会被后续步骤当作条件。
- **替代方案为何没被选。** 让每个条件分布是连续密度（高斯、混合 logistic）也可以，但 256 类 softmax 不对分布形状做假设，能表达多峰；PixelRNN 用它替换了此前的连续分布输出。

**推导起点：** $`p(a,b)=p(a)\,p(b\mid a)`$ 反复应用；输出 $`i`$ 可见的输入位置与这些位置上放的 token。

## 2. VAE：给难积分找一个可优化的下界

### 2.1 从重要性采样接上

潜变量模型 $`p_\theta(x,z)=p(z)\,p_\theta(x\mid z)`$ 的边缘似然是 $`p_\theta(x)=\mathbb E_{p(z)}[p_\theta(x\mid z)]`$。01 章 §2 说明从先验采 $`z`$ 的估计几乎每次都得到 0，并给出一条出路：改从一个集中在“可能生成了 $`x`$ 的那些 $`z`$”上的分布 $`q(z\mid x)`$ 采样，再修正权重。把这句话写成公式，在积分里乘以再除以 $`q`$：

```math
p_\theta(x)=\int q(z\mid x)\,\frac{p_\theta(x,z)}{q(z\mid x)}\,dz=\mathbb E_{z\sim q(z\mid x)}\!\left[\frac{p_\theta(x,z)}{q(z\mid x)}\right].
```

记比值 $`w(z)=p_\theta(x,z)/q(z\mid x)`$，叫重要性权重（importance weight）。它回答“这个 $`z`$ 对 $`p_\theta(x)`$ 贡献多少，再除以我抽到它的频率”。这是恒等式，对任何在后验非零处也非零的 $`q`$ 都成立。$`q`$ 选得越好，$`w`$ 的波动越小。

**还差一步。** 训练要最大化的是 $`\log p_\theta(x)=\log\mathbb E_q[w]`$，$`\log`$ 在期望外面。抽一个 $`z`$ 算 $`\log w(z)`$，平均下来得到的是 $`\mathbb E_q[\log w]`$，两者不相等。用一个只有两种 $`z`$ 的例子看差多少，本节后面会反复用它。

**两值例子。** $`z`$ 只取 0 或 1，先验各 $`\tfrac12`$。对手头这个 $`x`$，解码器给出 $`p(x\mid z{=}0)=0.1`$、$`p(x\mid z{=}1)=0.9`$，于是 $`p(x)=\tfrac12(0.1+0.9)=0.5`$，$`\log p(x)=-0.693`$。取 $`q`$ 等于先验，$`w(z)=p(z)\,p(x\mid z)/q(z)=p(x\mid z)`$，以各一半的机会等于 $`0.1`$ 或 $`0.9`$：

```math
\mathbb E_q[\log w]=\tfrac12(\log0.1+\log0.9)=\tfrac12(-2.303-0.105)=-1.204 .
```

它比 $`\log p(x)`$ 低 $`0.511`$。总是偏低，这一点可以利用：$`\mathbb E_q[\log w]`$ 是 $`\log p(x)`$ 的**下界**，而且能用单个样本无偏估计。下面两种推导分别回答“为什么一定偏低”和“低了多少”。

### 2.2 推导一：Jensen 不等式

**用到的事实。** $`\log`$ 是凹函数，它的图像不会高过任意一点的切线。在点 $`a`$ 处，切线的高度是 $`\log a`$、斜率是 $`1/a`$，所以对任意 $`a>0`$ 和 $`w>0`$，

```math
\log w\le\log a+\frac{w-a}{a}.
```

取 $`a=\mathbb E[w]`$（一个固定的数），两边对随机的 $`w`$ 求期望，右边第二项的期望是 $`(\mathbb E[w]-a)/a=0`$，得到 Jensen 不等式 $`\mathbb E[\log w]\le\log\mathbb E[w]`$。等号成立当且仅当 $`w`$ 几乎处处等于常数。

**代入。** 把 $`w(z)=p_\theta(x,z)/q(z\mid x)`$、$`z\sim q`$ 代入：

```math
\log p_\theta(x)=\log\mathbb E_{q}\big[w(z)\big]\ \ge\ \mathbb E_{q(z\mid x)}\!\left[\log\frac{p_\theta(x,z)}{q(z\mid x)}\right]=:\mathcal L(x).
```

$`\mathcal L(x)`$ 叫证据下界（evidence lower bound, ELBO）。它是一个期望在最外层的量，可以用一个 $`z\sim q`$ 的样本无偏估计。等号条件是 $`w(z)`$ 为常数，即 $`p_\theta(x,z)/q(z\mid x)=p_\theta(x)`$，也就是 $`q(z\mid x)=p_\theta(z\mid x)`$。

**直觉：** $`\log`$ 对偏小的 $`w`$ 罚得重、对偏大的 $`w`$ 奖得轻，所以 $`w`$ 一波动，平均 log 就吃亏；$`w`$ 不波动就没有损失。

### 2.3 推导二：log p 减去一个 KL

Jensen 只说“有差距”，第二种推导算出差距是多少。三步：$`\log p_\theta(x)`$ 不含 $`z`$，对 $`q`$ 取期望不变；用贝叶斯公式 $`p_\theta(x)=p_\theta(x,z)/p_\theta(z\mid x)`$；分子分母同乘 $`q`$，再把乘积的 log 拆成两个 log 之和：

```math
\begin{aligned}
\log p_\theta(x)&=\mathbb E_{q(z\mid x)}\big[\log p_\theta(x)\big]=\mathbb E_{q}\!\left[\log\frac{p_\theta(x,z)}{p_\theta(z\mid x)}\right]\\ &=\mathbb E_{q}\!\left[\log\frac{p_\theta(x,z)}{q(z\mid x)}\right]+\mathbb E_{q}\!\left[\log\frac{q(z\mid x)}{p_\theta(z\mid x)}\right]\\ &=\mathcal L(x)+D_{\mathrm{KL}}\big(q(z\mid x)\,\Vert\,p_\theta(z\mid x)\big).
\end{aligned}
```

所以

```math
\mathcal L(x)=\log p_\theta(x)-D_{\mathrm{KL}}\big(q(z\mid x)\,\Vert\,p_\theta(z\mid x)\big).
```

KL 非负，再次得到 $`\mathcal L\le\log p_\theta`$；差距恰好是近似后验到真实后验的 KL。

**用两值例子核对。** 真实后验是 $`p(z{=}1\mid x)=\tfrac12\times0.9/0.5=0.9`$，$`p(z{=}0\mid x)=0.1`$，而 $`q`$ 是各一半。$`D_{\mathrm{KL}}=\tfrac12\log\tfrac{0.5}{0.1}+\tfrac12\log\tfrac{0.5}{0.9}=\tfrac12(1.609-0.588)=0.511`$，正是 §2.1 里低掉的那个数。把 $`q`$ 换成 $`(0.1,0.9)`$，两个 $`w`$ 都等于 $`0.05/0.1=0.45/0.9=0.5=p(x)`$，差距为 0。

**直觉：** 最大化 ELBO 同时调两组参数。对 $`\theta`$：抬高 $`\log p_\theta(x)`$，或者让真实后验变得更像 $`q`$（IWAE 要缓解的正是后一种偏置）。对 $`q`$：$`\log p_\theta(x)`$ 与 $`q`$ 无关，所以抬高 ELBO 就是压低差距，让 $`q`$ 贴近真实后验。

**图。** 换成连续的 $`z`$，取一个仍能手算的例子：$`z\sim\mathcal N(0,1)`$，$`x\mid z\sim\mathcal N(z,0.49)`$，观测 $`x=1.3`$。此时 $`p(x)=\mathcal N(x;0,1.49)`$，$`\log p(x)=-1.685`$；真实后验是 $`\mathcal N(0.872,\,0.573^2)`$。取 $`q=\mathcal N(m,s^2)`$，ELBO 有闭式（§2.4 的两项）。

![左：先验、真实后验与一个中等的 q 三条密度曲线，后验集中在观测 x=1.3 的左侧。中：ELBO 随 q 的均值 m 变化是一条开口向下的抛物线，始终在 log p(x)=-1.685 这条水平线下方，差距等于 q 到后验的 KL；s 取后验标准差且 m 取后验均值时曲线顶点碰到水平线。右：q 取先验时，IWAE 下界随样本数 K 从 -3.31 单调上升，K=64 时到 -1.69，逼近 log p(x)](../assets/book02-elbo-gap.png)

中图：$`s`$ 等于后验标准差的那条曲线，顶点正好碰到 $`\log p(x)`$；$`s=1`$ 的那条无论 $`m`$ 取什么都碰不到，因为 $`q`$ 的宽度不对。

**适用条件：** VAE 让 $`q`$ 取对角高斯，真实后验一般不是高斯，差距不会为零。比较两个 VAE 的 ELBO 时，差别可能来自 $`\log p_\theta`$，也可能来自差距。

### 2.4 重建项与 KL 项

把 $`p_\theta(x,z)=p(z)\,p_\theta(x\mid z)`$ 代入 ELBO，$`\log`$ 把乘积拆成和：

```math
\mathcal L(x)=\mathbb E_{q}\big[\log p_\theta(x\mid z)\big]+\mathbb E_{q}\!\left[\log\frac{p(z)}{q(z\mid x)}\right]
=\underbrace{\mathbb E_{q(z\mid x)}\big[\log p_\theta(x\mid z)\big]}_{\text{重建项}}-\underbrace{D_{\mathrm{KL}}\big(q(z\mid x)\,\Vert\,p(z)\big)}_{\text{KL 项}} .
```

变分自编码器（variational autoencoder, VAE）把 $`q`$ 也交给一个网络：编码器输出 $`q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),\mathrm{diag}\,\sigma_\phi^2(x))`$，解码器输出 $`p_\theta(x\mid z)`$ 的参数。所有样本共用一个编码器，叫摊销推断（amortized inference）。

**重建项。** 从 $`q_\phi`$ 采一个 $`z`$，问解码器给 $`x`$ 多高的概率。解码器取固定方差高斯 $`p_\theta(x\mid z)=\mathcal N(\mu_\theta(z),\sigma^2I)`$ 时，

```math
-\log p_\theta(x\mid z)=\frac{\Vert x-\mu_\theta(z)\Vert_2^2}{2\sigma^2}+\frac D2\log(2\pi\sigma^2),
```

即平方误差除以 $`2\sigma^2`$ 加常数。这里的 $`\sigma`$ 是解码器的固定噪声，与编码器输出的 $`\sigma_\phi(x)`$ 是两个量。“VAE 的重建损失是 MSE”是这个选择的结果；解码器取 Bernoulli 就得到二元交叉熵。

**KL 项。** 一维情形 $`q=\mathcal N(\mu,\sigma^2)`$、$`p=\mathcal N(0,1)`$，按定义 $`D_{\mathrm{KL}}=\mathbb E_q[\log q-\log p]`$ 分别算两个期望，用 $`\mathbb E_q[(z-\mu)^2]=\sigma^2`$ 和 $`\mathbb E_q[z^2]=\mu^2+\sigma^2`$：

```math
\begin{aligned}
\mathbb E_q[\log q(z)]&=-\tfrac12\log(2\pi\sigma^2)-\frac{\mathbb E_q[(z-\mu)^2]}{2\sigma^2}=-\tfrac12\log(2\pi\sigma^2)-\tfrac12,\\ \mathbb E_q[\log p(z)]&=-\tfrac12\log(2\pi)-\tfrac12\,\mathbb E_q[z^2]=-\tfrac12\log(2\pi)-\tfrac12(\mu^2+\sigma^2).
\end{aligned}
```

相减：

```math
D_{\mathrm{KL}}\big(\mathcal N(\mu,\sigma^2)\,\Vert\,\mathcal N(0,1)\big)=\tfrac12\big(\mu^2+\sigma^2-1-\log\sigma^2\big).
```

对角高斯各维独立，$`d`$ 维的 KL 是各维之和。它在 $`\mu=0,\sigma=1`$ 时为 0，把每个样本的 $`q_\phi(z\mid x)`$ 拉向先验。

**算一个例子。** 用 §2.3 图中的高斯例子（$`x=1.3`$，解码器方差 $`0.49`$，$`D=1`$，$`\mu_\theta(z)=z`$）。重建项里 $`\mathbb E_q[(x-z)^2]=(x-\mu)^2+\sigma^2`$，常数项是 $`-\tfrac12\log(2\pi\times0.49)=-0.562`$。比较两个 $`q`$：

| $`q`$ | 重建项 | KL 项 | ELBO |
| --- | --- | --- | --- |
| 先验 $`\mathcal N(0,1)`$ | $`-0.562-\tfrac{1.69+1}{0.98}=-3.307`$ | $`0`$ | $`-3.307`$ |
| 真实后验 $`\mathcal N(0.872,0.329)`$ | $`-0.562-\tfrac{0.183+0.329}{0.98}=-1.084`$ | $`\tfrac12(0.761+0.329-1+1.112)=0.601`$ | $`-1.685`$ |

离开先验要付 $`0.601`$ nat 的 KL，换来重建项改善 $`2.22`$ nat，划算；付到刚好等于真实后验时 ELBO 达到 $`\log p(x)=-1.685`$。

**两项的拉扯。** 重建项希望 $`q_\phi(z\mid x)`$ 又窄又各不相同，好让解码器分清每个 $`x`$；KL 项希望所有 $`q_\phi(z\mid x)`$ 都像先验，这样生成时从 $`p(z)`$ 采的 $`z`$ 落在解码器见过的区域。从信息的角度，KL 项是把 $`x`$ 的信息写进 $`z`$ 要付的“码长”，重建项是剩余信息的码长。

- **去掉 KL 项**得到普通自编码器：重建好，但潜空间没有被约束成先验的形状，从 $`p(z)`$ 采样解码出的不是数据。
- **给 KL 项乘权重 $`\beta`$** 改变压缩与重建的平衡：$`\beta>1`$ 时目标仍是 $`\log p_\theta`$ 的下界，只是更松；$`\beta\lt 1`$ 时目标等于 ELBO 加上 $`(1-\beta)`$ 倍的 KL 项，可能超过 $`\log p_\theta`$，不再保证是下界。[11 章](11-latent-tokenizers.md)的潜空间自编码器用极小的 $`\beta`$：它只要一个尺度合适的潜空间，生成交给扩散模型。
- **代码里的陷阱：** 重建项对像素求**和**才对应上面的公式。对像素取均值相当于把 KL 权重放大 $`D`$ 倍。

### 2.5 重参数化：让梯度穿过采样

**问题。** 重建项 $`\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]`$ 对 $`\theta`$ 求导没有困难：采 $`z`$，反传。对 $`\phi`$ 求导时，$`\phi`$ 出现在“从哪个分布采样”里。`Normal(mu, sigma).sample()` 只返回一个数，计算图到这里断开：反传到 $`z`$ 之后，不知道 $`\phi`$ 动一点时 $`z`$ 该怎么动。

**不改采样方式会怎样。** 记被积函数 $`r(z)=\log p_\theta(x\mid z)`$。把期望写成积分，把导数移进积分号。$`\log`$ 的求导法则 $`\nabla_\phi\log q_\phi=\nabla_\phi q_\phi/q_\phi`$ 改写成 $`\nabla_\phi q_\phi=q_\phi\nabla_\phi\log q_\phi`$，积分里重新出现 $`q_\phi`$，又成为期望：

```math
\nabla_\phi\,\mathbb E_{q_\phi}[r(z)]=\int r(z)\,\nabla_\phi q_\phi(z)\,dz=\int r(z)\,q_\phi(z)\,\nabla_\phi\log q_\phi(z)\,dz=\mathbb E_{q_\phi}\big[r(z)\,\nabla_\phi\log q_\phi(z)\big].
```

这个 score-function 估计（也叫 REINFORCE）无偏，但它只用到 $`r`$ 的**值**，没用 $`r`$ 的梯度：只知道“这个 $`z`$ 得了几分”，不知道“往哪边挪会更好”，方差大。

**重参数化（reparameterization）。** 高斯样本可以写成固定噪声的确定性函数：

```math
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad\epsilon\sim\mathcal N(0,I).
```

由 01 章高斯线性组合的结论，这样得到的 $`z`$ 服从 $`\mathcal N(\mu_\phi,\mathrm{diag}\,\sigma_\phi^2)`$。期望换成对 $`\epsilon`$ 取，$`\epsilon`$ 的分布不含 $`\phi`$，梯度可以移进期望：

```math
\nabla_\phi\,\mathbb E_{q_\phi}[r(z)]=\nabla_\phi\,\mathbb E_{\epsilon}\big[r(\mu_\phi+\sigma_\phi\odot\epsilon)\big]=\mathbb E_{\epsilon}\big[\nabla_\phi r(\mu_\phi+\sigma_\phi\odot\epsilon)\big].
```

右边就是“采一个 $`\epsilon`$，前向，反传”。梯度经过 $`r`$ 的导数流到 $`\mu_\phi,\sigma_\phi`$，利用了解码器的梯度信息。

**直觉：** 把随机性挪到网络外面，网络内部全是确定性计算，自动微分照常工作。

**图。** 取 $`r(z)=z^2`$、$`q=\mathcal N(\mu,1)`$、$`\mu=1`$。$`\mathbb E[z^2]=\mu^2+1`$，真实梯度是 $`2\mu=2`$。重参数化的单样本估计是 $`\partial_\mu(\mu+\epsilon)^2=2z`$；score-function 的是 $`r(z)\,\partial_\mu\log q(z)=z^2(z-\mu)`$，因为 $`\log q(z)=-\tfrac12(z-\mu)^2+\text{常数}`$。抽到 $`\epsilon=2`$（$`z=3`$）时，两者分别给出 $`6`$ 和 $`9\times2=18`$；抽到 $`\epsilon=0`$（$`z=1`$）时给出 $`2`$ 和 $`0`$。平均都是 2，后者的摆幅大得多：

![左：两种单样本梯度估计的直方图，均值都是 2，重参数化估计的标准差 2.0，score-function 估计的标准差 5.5 且有长尾。右：潜变量维数从 1 升到 1024，重参数化估计的标准差保持在 2，score-function 估计的标准差从 5 升到约 2000](../assets/book02-reparam-variance.png)

右图：$`r(z)=\Vert z\Vert^2`$ 时，score-function 估计对 $`\mu_1`$ 的梯度要乘上整个 $`r`$ 的值，其他维度的噪声全部混进来；重参数化估计只涉及 $`\partial r/\partial z_1`$，与维数无关。

**适用条件：** 重参数化要求 $`z`$ 是连续的、可以写成噪声的可导函数。离散潜变量走另一条路（11 章 VQ-VAE 的直通估计）。

**代码。** 用 §2.3 的例子，把 $`q=\mathcal N(m,s^2)`$ 的两个参数当作“编码器”，梯度上升 ELBO。`z` 对应重参数化公式，`rec` 对应 $`\log p(x\mid z)`$，`kl` 对应 KL 闭式。

```python
import math, torch
torch.manual_seed(0)
x, var = 1.3, 0.49                                   # 观测 x；解码器 p(x|z)=N(z, var)
m, log_s = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)   # q = N(m, s²)
opt = torch.optim.Adam([m, log_s], lr=0.05)
for step in range(500):
    eps = torch.randn(64)
    z = m + log_s.exp() * eps                        # 重参数化：z = m + s·ε
    rec = -0.5 * (math.log(2 * math.pi * var) + (x - z) ** 2 / var)    # log p(x|z)
    kl = 0.5 * (log_s.exp() ** 2 + m ** 2 - 1 - 2 * log_s)             # KL(q || p(z)) 闭式
    elbo = rec.mean() - kl
    opt.zero_grad(); (-elbo).backward(); opt.step()
print(m.item(), log_s.exp().item(), elbo.item())
```

输出 `0.884 0.556 -1.688`：$`q`$ 收敛到真实后验 $`\mathcal N(0.872,0.573^2)`$ 附近，ELBO 贴到 $`\log p(x)=-1.685`$（残余差别来自 64 个样本的梯度噪声）。真实 VAE 把 `m, log_s` 换成编码器网络的输出、把 `x - z` 换成 `x - decoder(z)`，其余不变。

### 2.6 IWAE：多采几个样本收紧下界

**问题。** ELBO 的差距由 $`q`$ 的质量决定。$`q`$ 的分布族固定时，还能不能更接近 $`\log p_\theta(x)`$？

**想法。** §2.1 的恒等式 $`p_\theta(x)=\mathbb E_q[w]`$ 用 $`K`$ 个独立样本的均值来估计也无偏。先把 $`K`$ 个 $`w`$ 平均，再取 log，最后对抽样取期望：

```math
\mathcal L_K(x)=\mathbb E_{z_1,\ldots,z_K\sim q(z\mid x)}\!\left[\log\frac1K\sum_{k=1}^{K}w(z_k)\right],\qquad w(z_k)=\frac{p_\theta(x,z_k)}{q(z_k\mid x)} .
```

$`K=1`$ 时 $`\mathcal L_1`$ 就是 ELBO。这是重要性加权自编码器（importance weighted autoencoder, IWAE）的目标。

**它是下界。** 记 $`\bar w_K=\tfrac1K\sum_k w(z_k)`$。期望的线性性给出 $`\mathbb E[\bar w_K]=\mathbb E[w]=p_\theta(x)`$，对 $`\bar w_K`$ 用 Jensen：

```math
\mathcal L_K=\mathbb E\big[\log\bar w_K\big]\le\log\mathbb E\big[\bar w_K\big]=\log p_\theta(x).
```

**它随 $`K`$ 单调变紧。** 要证 $`\mathcal L_K\ge\mathcal L_m`$（$`m\lt K`$；本小节的 $`m`$ 是样本个数，不是 $`q`$ 的均值）。思路是把 $`K`$ 个样本的均值看成“许多 $`m`$ 个样本的均值”再平均一次，然后用 Jensen。

例如 $`K=3,m=2`$：三个两两均值 $`\tfrac{w_1+w_2}2,\tfrac{w_1+w_3}2,\tfrac{w_2+w_3}2`$ 的平均是 $`\tfrac{w_1+w_2+w_3}3`$。一般地，从 $`K`$ 个下标里均匀随机抽 $`m`$ 个组成子集 $`I`$，每个下标被抽中的概率是 $`m/K`$，所以子集均值对 $`I`$ 的期望等于全体均值：

```math
\mathbb E_I\!\left[\frac1m\sum_{k\in I}w(z_k)\right]=\frac1m\sum_{k=1}^{K}\frac mK\,w(z_k)=\bar w_K .
```

把它代入 $`\mathcal L_K`$，对 $`\mathbb E_I`$ 再用一次 Jensen：

```math
\mathcal L_K=\mathbb E_{z_{1:K}}\!\left[\log\mathbb E_I\Big[\frac1m\sum_{k\in I}w(z_k)\Big]\right]\ \ge\ \mathbb E_{z_{1:K}}\mathbb E_I\!\left[\log\frac1m\sum_{k\in I}w(z_k)\right]=\mathcal L_m .
```

最后一个等号：$`z_k`$ 独立同分布，任意 $`m`$ 个的均值与前 $`m`$ 个的均值同分布。于是

```math
\mathcal L_1\le\mathcal L_2\le\cdots\le\mathcal L_K\le\log p_\theta(x).
```

$`K\to\infty`$ 时由大数定律 $`\bar w_K\to p_\theta(x)`$，在 $`w`$ 有界的条件下 $`\mathcal L_K\to\log p_\theta(x)`$。

**直觉：** $`\log`$ 的凹性惩罚的是被平均量的波动。$`K`$ 个权重先平均，波动缩小到 $`1/\sqrt K`$（01 章的蒙特卡洛误差），Jensen 的损失随之缩小。

**用两值例子算 $`K=2`$。** 两个 $`w`$ 的均值以概率 $`\tfrac14,\tfrac12,\tfrac14`$ 等于 $`0.1,0.5,0.9`$，所以 $`\mathcal L_2=\tfrac14(-2.303)+\tfrac12(-0.693)+\tfrac14(-0.105)=-0.949`$，落在 $`\mathcal L_1=-1.204`$ 与 $`\log p(x)=-0.693`$ 之间。一好一坏两个样本凑在一起时，好样本救了坏样本。

§2.3 图的右格是高斯例子的结果：$`q`$ 取先验这个很差的选择，$`\mathcal L_1=-3.31`$，$`\mathcal L_8=-1.77`$，$`\mathcal L_{64}=-1.69`$，逼近 $`-1.685`$。

**怎么用。** IWAE 有两个用途：作为训练目标；更常见的是作为**评价工具**，VAE 论文报告的“测试 log-likelihood”多是用几千个样本算的 $`\mathcal L_K`$。$`K`$ 很大时下界更紧，但编码器收到的梯度信噪比下降（Rainforth et al. 2018），所以训练时 $`K`$ 不是越大越好。

### 2.7 VAE 的设计取舍

- **样本模糊的来源。** 高斯解码器输出的是 $`\mu_\theta(z)`$，在平方误差下最优的 $`\mu_\theta(z)`$ 是“所有可能对应这个 $`z`$ 的 $`x`$”的平均。$`z`$ 没有记下的细节（纹理的具体相位）被平均掉。提高潜变量容量、换感知损失或对抗损失（11 章的 VQGAN）、或者把生成交给更强的先验（潜空间扩散），都是针对这一点。
- **后验坍缩（posterior collapse）。** 解码器强到不看 $`z`$ 也能建模 $`x`$ 时（例如自回归解码器），最优解是 $`q_\phi(z\mid x)=p(z)`$：KL 项为 0，潜变量不携带信息。
- **VAE 在本书后面的两个身份。** 作为压缩器：SD 系列的“VAE”是 KL 权重极小的自编码器，见 11 章与[VAE 重建实验](../vae-reconstruction-report.md)。作为推导模板：把潜变量换成一串逐步加噪的 $`x_1,\ldots,x_T`$、把编码器固定成加噪过程，同样的 ELBO 推导给出 DDPM 的训练目标（[05 章](05-ddpm.md)）。

**推导起点：** $`p_\theta(x)=\mathbb E_q[p_\theta(x,z)/q(z\mid x)]`$ 加 Jensen；$`\log p_\theta(x)=\mathbb E_q[\log p_\theta(x)]`$ 加贝叶斯公式；$`z=\mu+\sigma\epsilon`$。

## 3. 归一化流：用可逆变换精确计算密度

### 3.1 D 维变量替换

**问题。** VAE 的积分来自“很多 $`z`$ 都可能生成同一个 $`x`$”。如果生成器 $`x=g_\theta(z)`$ 是**可逆**的，每个 $`x`$ 只对应一个 $`z=f_\theta(x)`$，其中 $`f_\theta=g_\theta^{-1}`$。积分消失，只需追踪体积变化。

**公式。** 01 章 §1 从 CDF 推出一维情形 $`p_X(x)=p_Z(z)/\lvert g'(z)\rvert`$，并说明 $`D`$ 维时导数换成 Jacobian 行列式。几何上：取 $`z`$ 处边长为 $`\Delta`$ 的小立方体。局部线性近似 $`g_\theta(z+\Delta e_i)\approx g_\theta(z)+\Delta\,J_{g}(z)\,e_i`$ 说明，沿第 $`i`$ 个坐标方向 $`e_i`$ 的那条边被映成 $`\Delta`$ 乘 $`J_g`$ 的第 $`i`$ 列。这 $`D`$ 条新边张成一个平行多面体（二维时是平行四边形），行列式的几何含义就是它的体积：$`\lvert\det J_g(z)\rvert\,\Delta^D`$。小立方体里的概率 $`p_Z(z)\,\Delta^D`$ 搬过去后摊在这个新体积上：

```math
p_\theta(x)=\frac{p_Z(z)}{\lvert\det J_{g}(z)\rvert},\qquad
\log p_\theta(x)=\log p_Z(z)-\log\lvert\det J_{g}(z)\rvert,\qquad z=f_\theta(x),
```

其中 $`J_g(z)=\partial g_\theta(z)/\partial z`$ 是 $`D\times D`$ 矩阵。体积被拉大的地方密度变小。下面把它叫第一种写法。

**换成逆映射来写。** 上式要先求出 $`z`$ 再对 $`g_\theta`$ 求 Jacobian。训练时手里只有 $`x`$，直接用 $`f_\theta`$ 更方便。$`f_\theta(g_\theta(z))=z`$ 两边对 $`z`$ 求导，链式法则给出 $`J_f(x)\,J_g(z)=I`$；取行列式并用 $`\det(AB)=\det A\det B`$，得 $`\det J_f(x)=1/\det J_g(z)`$。代入上式：

```math
\log p_\theta(x)=\log p_Z\big(f_\theta(x)\big)+\log\lvert\det J_{f}(x)\rvert .
```

这是第二种写法，也是全书的标准写法：$`g_\theta:z\mapsto x`$ 是**生成方向**，$`f_\theta=g_\theta^{-1}:x\mapsto z`$ 是**归一化方向**（把数据“归一化”成高斯，normalizing flow 的名字由此而来）。算似然只用 $`f_\theta`$，log 行列式前是加号；采样只用 $`g_\theta`$。Real NVP 与 Glow 用的是同一套字母。

**算一个例子。** 二维生成映射 $`g(z)=(2z_1,\ z_1+z_2)`$，标准高斯先验，数据点 $`x=(2,3)`$。

- 逆映射：$`f(x)=(x_1/2,\ x_2-x_1/2)`$，所以 $`z=(1,2)`$。
- 行列式：$`J_g=\begin{pmatrix}2&0\\1&1\end{pmatrix}`$，$`\det J_g=2`$；$`J_f=\begin{pmatrix}1/2&0\\-1/2&1\end{pmatrix}`$，$`\det J_f=\tfrac12`$，互为倒数。
- 密度：$`\log p_Z(z)=-\log2\pi-\tfrac12(1+4)=-4.338`$，$`\log p(x)=-4.338+\log\tfrac12=-5.031`$。

小正方形被拉成面积两倍的平行四边形，密度减半。$`J_g`$ 左下角的 1 只造成倾斜，不改变面积；§3.3 的耦合层靠的就是这一点。

### 3.2 多层累加

一层可逆变换表达力有限，把 $`K`$ 层串起来（这里 $`K`$ 是层数）。编号从噪声端数起：$`z=h_0\to h_1\to\cdots\to h_K=x`$ 是生成方向，$`h_k`$ 是第 $`k`$ 层之后的中间状态。沿归一化方向记 $`h_K=x`$，$`h_{k-1}=f_k(h_k)`$，$`z=h_0`$，即 $`f_\theta=f_1\circ\cdots\circ f_K`$；生成方向把每层反过来，$`h_k=g_k(h_{k-1})`$，$`g_k=f_k^{-1}`$。

**用到的两个事实。** 复合函数的 Jacobian 是各层 Jacobian 的乘积（链式法则）；乘积的行列式等于行列式的乘积。

```math
J_f(x)=J_{f_1}(h_1)\,J_{f_2}(h_2)\cdots J_{f_K}(h_K),\qquad
\det J_f(x)=\prod_{k=1}^{K}\det J_{f_k}(h_k).
```

取绝对值再取 log，乘积变成和，代入 §3.1 的公式：

```math
\log p_\theta(x)=\log p_Z(z)+\sum_{k=1}^{K}\log\lvert\det J_{f_k}(h_k)\rvert
=\log p_Z(z)-\sum_{k=1}^{K}\log\lvert\det J_{g_k}(h_{k-1})\rvert .
```

第二个等号对每一层用了 §3.1 的 $`\det J_{f_k}(h_k)=1/\det J_{g_k}(h_{k-1})`$。

**直觉：** 每过一层，log 密度记一笔体积账，总账是各层之和。例如一维、两层：$`z=0.5`$ 先乘 3、再除以 2 得到 $`x=0.75`$，$`\log p(x)=\log p_Z(0.5)-\log3+\log2=-1.044-0.405=-1.449`$。训练时从 $`x`$ 出发依次过 $`f_K,\ldots,f_1`$ 得到 $`z`$，沿途累加每层的 log 行列式，最大化上式；采样时从 $`z\sim p_Z`$ 出发依次过 $`g_1,\ldots,g_K`$。

归一化流（normalizing flow）对每一层有两个要求：逆映射算得动；Jacobian 行列式算得动。一般 $`D\times D`$ 矩阵的行列式要 $`O(D^3)`$ 运算，仅构造 Jacobian 就要 $`D`$ 次反传；$`D=3072`$ 时每个样本每层 $`D^3\approx2.9\times10^{10}`$。流模型的架构设计就是在找行列式便宜又足够灵活的层。

### 3.3 耦合层：三角 Jacobian

**构造。** 把输入 $`h`$ 分成两半 $`h=(h_a,h_b)`$，$`h_a`$ 有 $`d`$ 维。仿射耦合层（affine coupling layer）让前一半不动，用它算出后一半的缩放和平移：

```math
h'_a=h_a,\qquad h'_b=h_b\odot\exp\!\big(s(h_a)\big)+t(h_a),
```

$`s,t`$ 是任意神经网络，输入 $`d`$ 维，输出 $`D-d`$ 维：$`s`$ 是缩放的对数，$`t`$ 是平移量（本小节的 $`t`$ 与时间无关）。撇号表示这一层的输出，不是导数。

**Jacobian。** 按 $`(a,b)`$ 分块，四块分别是：$`\partial h'_a/\partial h_a=I`$；$`\partial h'_a/\partial h_b=0`$；$`\partial h'_b/\partial h_a`$ 是包含 $`s,t`$ 导数的稠密块，记作 $`*`$；$`\partial h'_b/\partial h_b=\mathrm{diag}\,\exp(s(h_a))`$，因为 $`h'_b`$ 的第 $`j`$ 个分量只含 $`h_b`$ 的第 $`j`$ 个分量。

```math
J=\begin{pmatrix}I&0\\ *&\mathrm{diag}\,\exp\!\big(s(h_a)\big)\end{pmatrix}.
```

这是下三角矩阵。三角矩阵的行列式等于对角元的乘积（按第一行展开，只有对角元一项非零，递归下去）：

```math
\det J=\prod_{j=1}^{D-d}\exp\!\big(s_j(h_a)\big)=\exp\!\Big(\sum_j s_j(h_a)\Big),\qquad\log\lvert\det J\rvert=\sum_j s_j(h_a).
```

稠密块 $`*`$ 不进入行列式。**$`s,t`$ 的导数一次都不用算**，log 行列式就是网络输出 $`s`$ 的求和，成本 $`O(D)`$。

**逆映射。** $`h_a=h'_a`$ 原样可得，于是 $`s(h_a),t(h_a)`$ 可以原样重算：

```math
h_a=h'_a,\qquad h_b=\big(h'_b-t(h'_a)\big)\odot\exp\!\big(-s(h'_a)\big).
```

**$`s,t`$ 本身不需要求逆。** 这是耦合层的关键：可逆性由“一半不动”的结构保证，网络可以任意复杂。用 $`\exp(s)`$ 而不是直接输出缩放系数，保证缩放恒正、层恒可逆。

**直觉：** 以 $`h_a`$ 为条件，对 $`h_b`$ 做逐元素仿射变换。逐元素变换的体积变化只是各缩放系数的乘积。

**算一个例子。** $`D=2,d=1`$，输入 $`h=(1,2)`$，假设网络在 $`h_a=1`$ 处输出 $`s=0.5,\ t=-1`$。正向：$`h'_b=2e^{0.5}-1=2.297`$。逆向：看到 $`h'_a=1`$，重算出同样的 $`s,t`$，$`h_b=(2.297+1)e^{-0.5}=2`$。log 行列式就是 $`0.5`$：面积放大 $`e^{0.5}=1.65`$ 倍。

**放在哪个方向。** 正向和逆向的成本相同，耦合层当作 $`f_k`$ 还是 $`g_k`$ 都可以。Real NVP 把它放在归一化方向：$`h\mapsto h'`$ 是某一层 $`f_k`$，训练时一次前向就得到 $`z`$ 和 $`\sum_j s_j`$，采样时调用上面的逆映射。下面的代码和图都按这个方向写。

**代码。** `s.sum()` 对应 $`\log\lvert\det J\rvert=\sum_j s_j`$；打印完整 Jacobian 看它的形状。

```python
import torch
torch.manual_seed(0)
D, d = 4, 2
net = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2 * (D - d)))

def coupling(h):                                     # h -> h'，返回 log|det ∂h'/∂h|
    a, b = h[:d], h[d:]
    s, t = net(a).chunk(2)                           # s, t 只看 a
    return torch.cat([a, b * s.exp() + t]), s.sum()

def coupling_inverse(hp):
    a, bp = hp[:d], hp[d:]
    s, t = net(a).chunk(2)                           # a 没变，所以 s, t 能原样重算
    return torch.cat([a, (bp - t) * (-s).exp()])

h = torch.randn(D)
hp, logdet = coupling(h)
J = torch.autograd.functional.jacobian(lambda v: coupling(v)[0], h)
print(J)                                             # 左上 I，右上 0，右下对角
print(logdet.item(), torch.linalg.slogdet(J)[1].item(), (coupling_inverse(hp) - h).abs().max().item())
```

输出的 Jacobian 是

```text
[[ 1.0000,  0.0000,  0.0000,  0.0000],
 [ 0.0000,  1.0000,  0.0000,  0.0000],
 [-0.0349,  0.2575,  1.0735,  0.0000],
 [ 0.0150, -0.2397,  0.0000,  1.0812]]
```

`s.sum()` 与对完整 Jacobian 求 log 行列式都是 `0.1489`，逆映射的还原误差 `1e-7`。

**一层不够：交替分割。** 单层耦合让 $`h_a`$ 原封不动。相邻层交换 $`a,b`$ 的角色，两层之后每一维都被变换过。图像上 Real NVP 用棋盘格掩码和通道掩码划分两半，并在几层之后把一半变量直接送到输出（多尺度结构），减少后续层的计算。

**图。** 在二维双月数据上训练 6 层耦合层（两维交替，每层是一个 $`f_k`$），最大化 §3.2 的精确 log 似然；采样时从 $`z`$ 出发逐层求逆，即依次过 $`g_k`$：

![五格图。前四格：从标准高斯采的 3000 个点（按角度着色）依次逆向经过 0、2、4、6 层耦合层，圆形点云被逐步弯折成两个月牙，颜色保持连续。第五格：模型的精确密度热图，两条月牙状高密度带与橙色数据点重合，两个月牙之间有一条很淡的细丝相连](../assets/book02-coupling-flow.png)

颜色连续说明映射是连续可逆的：相邻的 $`z`$ 映到相邻的 $`x`$。最右格的密度是用变量替换公式逐点算出来的精确值，在网格上数值积分为 1.0000。两个月牙之间那条细丝是可逆映射的痕迹：连通的高斯不能被连续可逆地撕成两块，模型只能把连接处的密度压得很低。

### 3.4 流的家族与设计取舍

- **NICE** 是耦合层的起点，用加性耦合 $`h'_b=h_b+t(h_a)`$。Jacobian 对角线全是 1，$`\det J=1`$，体积处处不变，只在最后加一个逐维缩放层来改变体积。
- **Real NVP** 加入 $`\exp(s)`$ 缩放（NVP 是 non-volume preserving），并给出卷积掩码、多尺度结构、可逆的 batch norm。
- **Glow** 把固定的交替分割换成可学习的可逆 $`1\times1`$ 卷积：输入是 $`h\times w\times c`$ 的特征图，每个空间位置乘同一个 $`c\times c`$ 矩阵 $`W`$。整层的 Jacobian 是 $`hw`$ 个 $`W`$ 组成的块对角阵，log 行列式是 $`h\cdot w\cdot\log\lvert\det W\rvert`$，只需算一个 $`c\times c`$ 的行列式。
- **代价。** 流要求输入输出同维，不能像 VAE 那样压缩；每层只变换一部分变量，需要很多层；可逆性带来上图那样的拓扑限制。在图像似然上，同期的流落后于自回归模型（CIFAR-10 上 Real NVP 为 3.49 bits/dim，PixelRNN 为 3.00，数字来自 Real NVP 论文的表 1），但流一次前向就能采样。
- **替代方案。** 让每一维的变换依赖前面所有维（自回归流），Jacobian 也是三角阵，表达力更强，但采样或求密度之一要串行 $`D`$ 步。耦合层是“只分两组”的自回归流，两个方向都并行。

### 3.5 离散数据：均匀去量化

**问题。** 流给出的是连续密度，而 8-bit 图像的像素是整数 $`x\in\{0,\ldots,255\}^D`$。直接在整数数据上最大化连续密度会退化：模型可以在每个整数点上放一个任意窄的尖峰，密度值任意高，似然没有上界（下图左格）。一维时，宽 $`0.001`$ 的均匀尖峰高度是它所含概率的 1000 倍，log 密度白得 $`\log1000=6.9`$ nat，宽度再减半又多 $`0.69`$。

**做法。** 给每个像素加均匀噪声，在连续数据 $`y=x+u`$、$`u\sim\mathrm{Uniform}[0,1)^D`$ 上训练（这里 $`u`$ 是噪声，不是扩散时间）。这叫均匀去量化（uniform dequantization）。

**它在优化什么。** 一个连续模型 $`p_\theta`$ 自然诱导出一个离散模型：整数图像 $`x`$ 的概率是它所在单位格子里的密度积分，

```math
P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du=\mathbb E_{u}\big[p_\theta(x+u)\big].
```

第二个等号用到 $`u`$ 在单位立方体上的密度是 1。所有格子铺满空间，所以 $`\sum_xP_\theta(x)=1`$，这是一个合法的离散分布。取 log 并用 Jensen（§2.2）：

```math
\log P_\theta(x)=\log\mathbb E_u\big[p_\theta(x+u)\big]\ \ge\ \mathbb E_u\big[\log p_\theta(x+u)\big].
```

右边再对数据取期望，就是去量化数据上的平均连续 log 似然。所以**在去量化数据上训练连续模型，是在最大化离散对数似然的一个下界**。离散对数似然不超过 0（概率不超过 1），退化被排除。

**算一个例子。** 一个像素，模型密度在某个格子的左半边是 $`0.9`$、右半边是 $`0.1`$。格子的离散概率是 $`0.5`$，log 是 $`-0.693`$；加噪后的平均 log 密度是 $`\tfrac12(\log0.9+\log0.1)=-1.204`$，确实更低。数字与 §2.1 的两值例子一样，因为结构一样；模型在格子内越平坦，下界越紧。

![左：直接在整数上拟合混合高斯，峰宽从 0.2 缩到 0.05 时峰高成倍升高。中：加均匀噪声后数据密度是阶梯状直方图，每格高度等于该像素值的离散概率；一个连续模型在格子 [3,4) 下的阴影面积是模型给像素值 3 的离散概率。右：平均对数似然随峰宽 s 的变化，原始整数数据上 s 趋于 0 时无界上升，去量化数据上始终不超过 -H(P)=-1.77 nat](../assets/book02-dequantization.png)

右格的上限从哪来：记 $`P(x)`$ 为像素值的真实离散分布，去量化数据的密度在每个单位格子里是常数 $`P(x)`$，所以它的微分熵 $`-\sum_x\int_0^1P(x)\log P(x)\,du=-\sum_xP(x)\log P(x)`$ 就是离散熵 $`H(P)`$；由 §0.1，任何模型在这份数据上的平均 log 密度不超过 $`-H(P)`$。

**与 ELBO 是同一个结构。** 把 $`u`$ 看成潜变量，对任意噪声分布 $`q(u\mid x)`$ 重复 §2.2，得到 $`\log P_\theta(x)\ge\mathbb E_{q(u\mid x)}[\log p_\theta(x+u)-\log q(u\mid x)]`$。均匀噪声的 $`\log q=0`$，就是上面的式子。把它换成一个学出来的 $`q(u\mid x)`$ 可以收紧下界，这是变分去量化（Flow++）。

**bits/dim 的换算。** 模型常在缩放后的坐标上训练，例如 $`y'=(x+u)/256\in[0,1)^D`$。$`[0,256)`$ 坐标 $`y=256y'`$ 把每一维拉长 256 倍，体积放大 $`256^D`$ 倍，密度除以同样的倍数：$`\log p_Y(y)=\log p_{Y'}(y')-D\log256`$。取负、除以 $`D\log2`$，

```math
\text{bits/dim}=-\frac{\log p_{Y'}(y')-D\log 256}{D\log 2}=-\frac{\log_2p_{Y'}(y')}{D}+8 .
```

Real NVP 还做了一步 logit 变换把 $`[0,1)`$ 拉到整个实轴，这一步的 log 行列式同样计入。漏掉任何一步预处理的 Jacobian，报告的 bits/dim 就和别人不在同一个单位上。

**推导起点：** 小立方体的概率守恒 $`p_Z(z)\Delta^D=p_\theta(x)\lvert\det J_g(z)\rvert\Delta^D`$；$`J_f(x)J_g(z)=I`$；链式法则与 $`\det(AB)=\det A\det B`$；分块三角矩阵的行列式；$`P_\theta(x)=\mathbb E_u[p_\theta(x+u)]`$ 加 Jensen。

## 4. 连续归一化流：把层数推到无穷

### 4.1 从残差层到 ODE

离散流的每一层都要专门设计才能可逆、行列式易算。换一个思路：让每一层只动一点点，

```math
x_{t+h}=x_t+h\,v_\theta(x_t,t),
```

这就是一个残差层。从这里起 $`h`$ 是很小的时间步长（不再是 §3 的层状态），$`t`$ 是时间，$`v_\theta`$ 是任意网络。$`h`$ 足够小时这个映射接近恒等，自然可逆。令 $`h\to0`$、层数趋于无穷，得到常微分方程

```math
\frac{dx_t}{dt}=v_\theta(x_t,t),\qquad x_t\big\vert_{t=0}=z,\quad z\sim p_0=\mathcal N(0,I),
```

$`v_\theta`$ 叫速度场。把轨迹在 $`t=1`$ 的状态记作 $`x`$，从 $`t=0`$ 积到 $`t=1`$ 的映射 $`z\mapsto x`$ 就是生成器 $`g_\theta`$；$`x_t`$ 的分布记作 $`p_t`$，所以 $`p_0`$ 是噪声分布，$`p_1`$ 是模型分布 $`p_\theta`$。这是连续归一化流（continuous normalizing flow, CNF）。时间用全书的流时间：**$`t=0`$ 是噪声，$`t=1`$ 是数据**；带下标的 $`x_t`$ 只表示轨迹上的中间状态，两个端点分别写 $`z`$ 和 $`x`$。

主线图在这里第一次出现“路径”：$`p_0\to p_t\to p_1`$ 是一条概率路径，由速度场刻画。

### 4.2 推导：瞬时变量替换

**目标。** 沿一条轨迹 $`x_t`$，$`\log p_t(x_t)`$ 怎样随时间变化。计划是把 §3.1 的变量替换用在时长为 $`h`$ 的一小步上，看 $`h`$ 很小时行列式剩下什么，再除以 $`h`$ 取极限。

**第一步：一小步的 Jacobian。** 记 $`A=\partial v_\theta(x_t,t)/\partial x`$（$`D\times D`$ 矩阵）。ODE 的解在一小步内满足 $`x_{t+h}=x_t+h\,v_\theta(x_t,t)+O(h^2)`$（对 $`t`$ 的 Taylor 展开）。两边对 $`x_t`$ 求导，$`v_\theta`$ 足够光滑时余项的导数仍是 $`O(h^2)`$，所以 $`x_t\mapsto x_{t+h}`$ 的 Jacobian 是

```math
J_h=I+hA+O(h^2).
```

**第二步：行列式展开到一阶。** 行列式的定义（Leibniz 公式）是“每行每列各取一个元素相乘，再带符号求和”：对 $`D\times D`$ 矩阵 $`M`$，

```math
\det M=\sum_{\pi}\mathrm{sgn}(\pi)\prod_{i=1}^{D}M_{i,\pi(i)},
```

求和遍历 $`\{1,\ldots,D\}`$ 的全部排列 $`\pi`$。取 $`M=I+hA`$，它的对角元是 $`1+hA_{ii}`$，非对角元是 $`hA_{ij}`$。恒等排列 $`\pi(i)=i`$ 对应全取对角元的那一项，符号为正：

```math
\prod_{i=1}^{D}(1+hA_{ii})=1+h\sum_{i=1}^{D}A_{ii}+O(h^2).
```

其余每一项至少取了两个非对角元：排列若把某个 $`i`$ 送到 $`j\ne i`$，它就不能再把 $`j`$ 送到 $`j`$（$`j`$ 已被占用），所以至少有两个位置不在对角线上。每个非对角元带一个因子 $`h`$，这些项都是 $`O(h^2)`$。$`J_h`$ 中的 $`O(h^2)`$ 修正也只贡献 $`O(h^2)`$。所以

```math
\det J_h=1+h\,\mathrm{tr}(A)+O(h^2),\qquad\log\det J_h=h\,\mathrm{tr}(A)+O(h^2),
```

第二式用了 $`\log(1+r)=r+O(r^2)`$。

用数字看一眼：$`A=\begin{pmatrix}1&2\\3&-0.5\end{pmatrix}`$，$`h=0.01`$。精确行列式是 $`1.01\times0.995-0.02\times0.03=1.00435`$，一阶近似是 $`1+0.01\times0.5=1.005`$，相差 $`6.5\times10^{-4}`$；$`h`$ 再缩小 10 倍，差距缩小 100 倍。几何上，对角元沿各轴拉伸，改变体积；非对角元在一阶上只造成倾斜，不改变体积。

**第三步：代入离散变量替换。** $`h`$ 小时 $`\det J_h>0`$，映射可逆。把 $`x_t\mapsto x_{t+h}`$ 当作 §3.1 的生成映射 $`g`$，用第一种写法 $`\log p_\theta(x)=\log p_Z(z)-\log\lvert\det J_g(z)\rvert`$：

```math
\log p_{t+h}(x_{t+h})=\log p_t(x_t)-\log\det J_h=\log p_t(x_t)-h\,\mathrm{tr}(A)+O(h^2).
```

**第四步：取极限。** 移项，除以 $`h`$，令 $`h\to0`$：

```math
\frac{d}{dt}\log p_t(x_t)=-\mathrm{tr}\!\left(\frac{\partial v_\theta}{\partial x}(x_t,t)\right)=-\nabla\cdot v_\theta(x_t,t).
```

$`\mathrm{tr}(\partial v/\partial x)=\sum_i\partial v_i/\partial x_i`$ 就是速度场的散度（divergence）$`\nabla\cdot v`$。这是瞬时变量替换公式（instantaneous change of variables）。

**直觉：** 散度衡量一小团粒子的体积膨胀速率。$`\nabla\cdot v>0`$ 的地方轨迹散开，同样多的概率摊到更大的体积上，密度下降；$`\nabla\cdot v\lt 0`$ 的地方轨迹收拢，密度上升。离散流里昂贵的 $`\log\lvert\det\rvert`$ 在无穷小极限下变成了线性的迹。

**积分形式。** 沿连接 $`z`$（$`t=0`$）与 $`x`$（$`t=1`$）的那条轨迹，把上式从 0 积到 1：

```math
\log p_1(x)=\log p_0(z)-\int_0^1\nabla\cdot v_\theta(x_t,t)\,dt .
```

对照 §3.2 的生成方向写法 $`\log p_\theta(x)=\log p_Z(z)-\sum_k\log\lvert\det J_{g_k}\rvert`$：对层求和变成了对时间积分，每层的 $`\log\lvert\det J_{g_k}\rvert`$ 变成了 $`\nabla\cdot v\,dt`$。

**解析检查。** 取 $`v(x)=ax`$（这里 $`a`$ 是常数）。散度是 $`\sum_i\partial(ax_i)/\partial x_i=aD`$，所以 $`\log p_1(x)=\log p_0(z)-aD`$。直接解 ODE：$`x=e^az`$ 是每维乘 $`e^a`$ 的缩放，01 章的缩放公式给出 $`\log p_1(x)=\log p_0(z)-D\log e^a=\log p_0(z)-aD`$，一致。

**适用条件：** $`v_\theta`$ 对 $`x`$ 满足 Lipschitz 条件、对 $`t`$ 连续时，ODE 从每个初值出发的解存在且唯一，轨迹互不相交，$`z\mapsto x`$ 自动可逆。有限权重、tanh 或 ReLU 激活的网络满足这个条件。

### 4.3 两种视角：跟着粒子走与站在原地看

06、07 章会频繁使用另一条密度方程，这一小节说明它与上面的公式是同一件事。

上面的 $`\tfrac{d}{dt}`$ 是**沿轨迹**的导数：观察者跟着粒子 $`x_t`$ 移动。另一种问法是站在固定位置 $`x`$，看 $`p_t(x)`$ 怎样变。答案是连续性方程（continuity equation）

```math
\frac{\partial p_t(x)}{\partial t}=-\nabla\cdot\big(p_t(x)\,v(x,t)\big),
```

它说“某处密度的变化率等于概率流 $`p_tv`$ 的净流入”，是概率守恒的局部形式；[07 章](07-flow-matching.md)给出推导。两种视角等价。$`p_t(x_t)`$ 里时间出现两次：下标 $`t`$ 和位置 $`x_t`$。链式法则把两份变化相加，$`\tfrac{d}{dt}p_t(x_t)=\partial_tp_t+\sum_i\partial_ip_t\,\tfrac{dx_{t,i}}{dt}`$，而 $`\tfrac{dx_t}{dt}=v`$。再除以 $`p_t`$ 得到 log 的导数：

```math
\frac{d}{dt}\log p_t(x_t)=\frac{\partial_tp_t+v\cdot\nabla p_t}{p_t}\bigg\vert_{x=x_t}.
```

把连续性方程的右边用乘积法则展开，$`\nabla\cdot(p_tv)=p_t\,\nabla\cdot v+v\cdot\nabla p_t`$，代入分子：

```math
\frac{d}{dt}\log p_t(x_t)=\frac{-p_t\,\nabla\cdot v-v\cdot\nabla p_t+v\cdot\nabla p_t}{p_t}=-\nabla\cdot v .
```

**算一个例子。** 一维 $`v(x)=x`$，$`p_0=\mathcal N(0,1)`$，$`t`$ 时刻的分布是 $`\mathcal N(0,e^{2t})`$，$`\log p_t(x)=-t-\tfrac12x^2e^{-2t}+\text{常数}`$。在 $`t=0`$、$`x=2`$ 处：站着不动的人看到 $`\partial_t\log p_t=-1+x^2=3`$，密度在上升，因为粒子正从中间涌过来；跟着粒子走的人还要加上位置移动的 $`v\,\partial_x\log p_t=2\times(-2)=-4`$，合计 $`-1=-\nabla\cdot v`$，密度在下降。

熟悉流体模拟的读者可以这样记：连续性方程是 Euler 视角（固定网格），瞬时变量替换是 Lagrange 视角（跟随粒子）；不可压流 $`\nabla\cdot v=0`$ 对应密度沿轨迹不变，是 NICE 的体积保持层的连续版本。

**图。** 一维速度场 $`v(x)=\sin x`$，初始分布 $`\mathcal N(0,1)`$：

![左：x-t 平面上 25 条轨迹，底色是散度 cos x；原点附近散度为正（红），轨迹散开，x=±π 附近散度为负（蓝），轨迹收拢。中：三条轨迹上的 log 密度随时间的变化，从 z=0 出发的轨迹一直在正散度区，log 密度线性下降 1 nat；从 z=2.5 出发的轨迹在负散度区，log 密度上升。右：t=1 的密度呈双峰，由瞬时变量替换公式积分得到的曲线与 40 万个粒子的直方图重合，原来的单峰高斯用虚线标出](../assets/book02-cnf-divergence.png)

从 $`z=0`$ 出发的粒子不动（$`\sin0=0`$），但那里散度是 $`\cos0=1`$，周围的粒子在离开，所以它的 log 密度每单位时间下降 1 nat。

### 4.4 计算似然：增广 ODE 与散度的成本

**算一个数据点的似然。** 给定数据 $`x`$，把状态 $`x_t`$ 和散度的累积量 $`c_t`$ 拼成一个增广状态，从 $`t=1`$（$`x_t=x`$，$`c_1=0`$）倒着积到 $`t=0`$：

```math
\frac{d}{dt}\begin{pmatrix}x_t\\ c_t\end{pmatrix}=\begin{pmatrix}v_\theta(x_t,t)\\ -\nabla\cdot v_\theta(x_t,t)\end{pmatrix},\qquad
c_0=\int_0^1\nabla\cdot v_\theta(x_t,t)\,dt .
```

第二式：$`c_1-c_0=\int_0^1\tfrac{dc_t}{dt}\,dt=-\int_0^1\nabla\cdot v_\theta\,dt`$，代入 $`c_1=0`$ 即得。到达 $`t=0`$ 时状态就是 $`z`$，用高斯密度算 $`\log p_0(z)`$，再减去累积量：$`\log p_1(x)=\log p_0(z)-c_0`$。这一趟求解算出的就是 $`f_\theta(x)=z`$ 和 $`\log\lvert\det J_f(x)\rvert=-c_0`$。

**代码。** `divergence` 对应 $`\nabla\cdot v=\sum_i\partial v_i/\partial x_i`$；`integral` 对应 $`c_0=\int_0^1\nabla\cdot v\,dt`$；`z` 是轨迹在 $`t=0`$ 的端点；`log_p1` 一行对应积分形式的公式。速度场取 $`v=ax`$ 以便和闭式比较。

```python
import math, torch
torch.manual_seed(0)
D, a, steps = 3, 0.7, 1000
v = lambda x, t: a * x                               # 速度场；换成任意网络 v(x, t) 都可以

def divergence(x, t):                                # ∇·v = Σ_i ∂v_i/∂x_i，D 次反传
    x = x.requires_grad_(True)
    out = v(x, t)
    return sum(torch.autograd.grad(out[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(D))

x_data = torch.randn(5, D)                           # 要算似然的数据点 x（t=1）
x, integral, h = x_data.clone(), torch.zeros(5), 1.0 / steps
for k in range(steps):                               # 从 t=1 倒着积到 t=0
    t = 1 - k * h
    integral += h * divergence(x, t).detach()        # 累加 ∫ ∇·v dt
    x = (x - h * v(x, t)).detach()                   # x_{t-h} = x_t - h v
z = x                                                # 轨迹在 t=0 的端点
log_p1 = -0.5 * (z ** 2).sum(1) - 0.5 * D * math.log(2 * math.pi) - integral   # log p_0(z) - ∫∇·v dt
exact = -0.5 * (x_data ** 2).sum(1) / math.exp(2 * a) - 0.5 * D * math.log(2 * math.pi * math.exp(2 * a))
print(log_p1, exact)
```

输出的第一个样本：`-5.7451`（数值）对 `-5.7455`（闭式 $`\mathcal N(0,e^{2a}I)`$），差别来自 1000 步 Euler 的离散误差。

**散度的成本。** 精确散度要 Jacobian 的 $`D`$ 个对角元，自动微分每次反传给出 Jacobian 的一行，共 $`D`$ 次反传；ODE 的每一步都要算一次。图像维度下不可行。

**Hutchinson 迹估计。** 目标是不逐个取对角元，也能得到它们的和。取随机向量 $`\varepsilon`$ 满足 $`\mathbb E[\varepsilon\varepsilon^\top]=I`$（标准高斯或 $`\pm1`$ 均可）。把二次型展开，用期望的线性性和 $`\mathbb E[\varepsilon_i\varepsilon_j]=\delta_{ij}`$：

```math
\mathbb E\big[\varepsilon^\top A\,\varepsilon\big]=\sum_{i,j}A_{ij}\,\mathbb E[\varepsilon_i\varepsilon_j]=\sum_iA_{ii}=\mathrm{tr}(A).
```

$`\varepsilon^\top A=\varepsilon^\top\partial v/\partial x`$ 是一次向量-Jacobian 乘积，即一次反传。于是每步的散度估计从 $`D`$ 次反传降到 1 次，估计无偏。

用 §4.2 那个 $`2\times2`$ 矩阵 $`A`$ 试一下：$`\varepsilon_i=\pm1`$ 时 $`\varepsilon^\top A\varepsilon=1-0.5+(2+3)\varepsilon_1\varepsilon_2`$，同号得 $`5.5`$，异号得 $`-4.5`$，平均正好是迹 $`0.5`$。对角项因 $`\varepsilon_i^2=1`$ 每次都在，非对角项正负相消；代价是单次估计的噪声。

FFJORD（2018）用它把 CNF 扩展到图像，速度场可以是不受结构限制的网络。

```python
A = torch.randn(D, D); eps = torch.randn(100000, D)
print(A.trace().item(), ((eps @ A) * eps).sum(1).mean().item())   # -0.612 与 -0.607
```

### 4.5 CNF 留下的问题

CNF 去掉了离散流的架构限制：速度场是任意网络，可逆性由 ODE 保证，log 行列式变成迹。代价转移到了训练上。最大似然训练的每一步梯度更新都要：对 batch 里每个样本解一次 ODE（几十到几百次网络求值）、沿途估计散度、再反传穿过整个求解过程（Neural ODE 的伴随法用另一个反向 ODE 完成，内存与步数无关）。训练中速度场越来越复杂，求解器需要的步数还会增长。

这条线之后分成两步解决，都在第二部分：

- **换训练目标。** 不通过似然训练速度场，而是先指定一条概率路径 $`p_t`$，直接回归产生这条路径的速度场，训练时不需要解 ODE。这是 [07 章](07-flow-matching.md)的 flow matching；扩散模型（[05 章](05-ddpm.md)）从另一个方向到达同一类模型。
- **本章的公式继续用。** 训练好的扩散或 flow matching 模型定义了一个 ODE（[06 章](06-sde-probability-flow.md)的概率流 ODE），要算它的精确似然时，用的就是 §4.4 的增广 ODE 加 Hutchinson 估计。

**推导起点：** $`x_{t+h}=x_t+hv+O(h^2)`$ 的 Jacobian $`I+hA`$；行列式展开到一阶；离散变量替换；除以 $`h`$ 取极限。

## 5. 三类模型放回主线图

| | 自回归 | VAE | 耦合流 | 连续流 |
| --- | --- | --- | --- | --- |
| 运输方式 | 按坐标顺序逐个生成 | $`z`$ 经随机解码器一步到 $`x`$ | $`z`$ 经可逆网络一步到 $`x`$ | 沿速度场从 $`p_0`$ 走到 $`p_1`$ |
| $`\log p_\theta(x)`$ | 精确，$`\sum_i\log p_\theta(x_i\mid x_{\lt i})`$ | 下界，重建项减 KL 项 | 精确，$`\log p_Z(f(x))+\sum_k\log\lvert\det J_{f_k}\rvert`$ | 精确，$`\log p_0(z)-\int_0^1\nabla\cdot v\,dt`$ |
| 训练一步的成本 | 1 次前向 | 1 次前向 | 1 次前向 | 解一次 ODE |
| 采样成本 | $`D`$ 次前向 | 1 次 | 1 次 | 解一次 ODE |
| 网络限制 | 因果结构 | 无 | 可逆、同维、行列式易算 | 无（Lipschitz） |
| 后续章节 | 19 | 05、11 | 本章为止 | 06、07 |

三类模型共同的局限把读者送往后面两章。它们都以似然为目标，而似然高不保证样本好看（14 章）；[03 章](03-gans.md)放弃似然，直接用判别器评价样本。它们都要求 $`p_\theta`$ 归一化；[04 章](04-score-langevin.md)改学 $`\nabla_x\log p`$，绕开归一化常数，由此进入扩散模型。

## 6. 论文谱系与阅读指引

### 6.1 谱系

按时间顺序。每条写：面对的问题 → 关键想法 → 关键公式 → 留下的问题。

**VAE**（必读）· Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014, [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- 问题：连续潜变量模型的后验不可解，逐样本的变分推断又慢又难用随机梯度训练。
- 想法：用一个编码器网络给所有样本输出近似后验（摊销）；重参数化让 ELBO 对编码器参数的梯度可以低方差地估计。
- 公式：$`\mathcal L=-D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))+\mathbb E_{q_\phi}[\log p_\theta(x\mid z)]`$；$`z=\mu+\sigma\odot\epsilon`$。
- 留下：下界有多松（IWAE）；对角高斯后验太弱（用流增强后验，Rezende & Mohamed 2015）；样本模糊（VQ-VAE、VQGAN、潜空间扩散，11 章）。

**NICE**（应读）· Dinh, Krueger & Bengio, *NICE: Non-linear Independent Components Estimation*, ICLR 2015 Workshop, [arXiv:1410.8516](https://arxiv.org/abs/1410.8516)
- 问题：想要精确似然、精确推断、一步采样同时成立。
- 想法：用可逆网络做变量替换；加性耦合层让逆和行列式都平凡。
- 公式：$`h'_b=h_b+t(h_a)`$，$`\det J=1`$。
- 留下：体积保持限制了表达力（Real NVP 加缩放）。

**IWAE**（应读）· Burda, Grosse & Salakhutdinov, *Importance Weighted Autoencoders*, ICLR 2016, [arXiv:1509.00519](https://arxiv.org/abs/1509.00519)
- 问题：ELBO 逼着后验去适应简单的 $`q`$，浪费模型容量。
- 想法：用 $`K`$ 个重要性样本的平均权重取 log，得到单调变紧的一族下界。
- 公式：$`\mathcal L_K=\mathbb E[\log\tfrac1K\sum_kw_k]`$，$`\mathcal L_K\le\mathcal L_{K+1}\le\log p(x)`$。
- 留下：$`K`$ 大时编码器梯度信噪比下降（Rainforth et al. 2018）。

**Theis et al.**（了解）· Theis, van den Oord & Bethge, *A Note on the Evaluation of Generative Models*, ICLR 2016, [arXiv:1511.01844](https://arxiv.org/abs/1511.01844)
- 问题：连续密度模型在离散图像上的似然怎样才有意义；似然、样本质量之间是什么关系。
- 想法：均匀去量化后的连续似然是离散似然的下界；似然高与样本好可以互不蕴含。
- 公式：$`\log P(x)\ge\mathbb E_u[\log p(x+u)]`$。
- 留下：均匀噪声给的下界偏松（Flow++ 的变分去量化）；评价问题见 14 章。

**PixelRNN / PixelCNN**（应读）· van den Oord, Kalchbrenner & Kavukcuoglu, *Pixel Recurrent Neural Networks*, ICML 2016, [arXiv:1601.06759](https://arxiv.org/abs/1601.06759)
- 问题：自然图像的精确似然建模。
- 想法：逐像素、逐颜色通道的自回归分解；每个通道用 256 类 softmax；掩码卷积（Mask A / B）让训练并行。
- 公式：$`p(x)=\prod_ip(x_i\mid x_{\lt i})`$，像素内部再按 R、G、B 分解。
- 留下：采样要 $`3HW`$ 步；PixelCNN 的感受野有盲区（后续 Gated PixelCNN）；改在压缩后的离散 token 上自回归（11、19 章）。

**Real NVP**（必读）· Dinh, Sohl-Dickstein & Bengio, *Density Estimation using Real NVP*, ICLR 2017, [arXiv:1605.08803](https://arxiv.org/abs/1605.08803)
- 问题：NICE 的体积保持层表达力不足，图像上效果差。
- 想法：仿射耦合层，三角 Jacobian；棋盘格与通道掩码；多尺度结构。
- 公式（论文记号，耦合层从 $`x`$ 到 $`y`$）：$`y_{d+1:D}=x_{d+1:D}\odot\exp(s(x_{1:d}))+t(x_{1:d})`$，$`\log\lvert\det J\rvert=\sum_js_j`$。
- 留下：固定的变量划分和置换（Glow）；每层必须专门设计（连续流）。

**Neural ODE**（必读）· Chen, Rubanova, Bettencourt & Duvenaud, *Neural Ordinary Differential Equations*, NeurIPS 2018, [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)
- 问题：残差网络的层数趋于无穷时是什么；流模型的行列式瓶颈能否绕开。
- 想法：用网络参数化 ODE 的右端；伴随法以常数内存求梯度；连续时间下 log 密度的变化只需要迹。
- 公式：$`\tfrac{d}{dt}\log p_t(x_t)=-\mathrm{tr}(\partial v_\theta/\partial x)`$（论文 Theorem 1，那里状态写 $`z(t)`$、右端写 $`f`$）。
- 留下：精确迹仍要 $`O(D)`$ 次反传（FFJORD）；训练要反复解 ODE（flow matching，07 章）。

**Glow**（应读）· Kingma & Dhariwal, *Glow: Generative Flow with Invertible 1×1 Convolutions*, NeurIPS 2018, [arXiv:1807.03039](https://arxiv.org/abs/1807.03039)
- 问题：耦合层之间固定的通道置换是手工设计的。
- 想法：每步流由 actnorm、可逆 $`1\times1`$ 卷积、仿射耦合三层组成；$`1\times1`$ 卷积是可学习的广义置换。
- 公式：$`h\times w\times c`$ 特征图上 $`1\times1`$ 卷积的 $`\log\lvert\det\rvert=h\cdot w\cdot\log\lvert\det W\rvert`$（论文式 (9)）。
- 留下：达到同等似然需要的参数量和层数远多于自回归模型；离散流在图像生成上此后被扩散取代。

**FFJORD**（应读）· Grathwohl, Chen, Bettencourt, Sutskever & Duvenaud, *FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models*, ICLR 2019, [arXiv:1810.01367](https://arxiv.org/abs/1810.01367)
- 问题：CNF 的精确迹计算限制了速度场的结构和维度。
- 想法：用 Hutchinson 估计把迹换成一次向量-Jacobian 乘积，速度场可以是任意网络。
- 公式：$`\mathrm{tr}(A)=\mathbb E_\varepsilon[\varepsilon^\top A\varepsilon]`$。
- 留下：训练仍然依赖 ODE 模拟，求值次数随训练增长；由 flow matching 的免模拟训练解决（07 章）。

延伸（了解）：Rezende & Mohamed, *Variational Inference with Normalizing Flows*, ICML 2015, [arXiv:1505.05770](https://arxiv.org/abs/1505.05770)（“normalizing flow”一名的来源，用流增强 VAE 后验）；Ho et al., *Flow++: Improving Flow-Based Generative Models with Variational Dequantization and Architecture Design*, ICML 2019, [arXiv:1902.00275](https://arxiv.org/abs/1902.00275)（变分去量化）；Rainforth et al., *Tighter Variational Bounds are Not Necessarily Better*, ICML 2018, [arXiv:1802.04537](https://arxiv.org/abs/1802.04537)（IWAE 的梯度信噪比）。

### 6.2 必读论文怎么读

**VAE（1312.6114）**

- 先读 §2.2「The variational bound」：式 (1) 是本章 §2.3 的 $`\log p=D_{\mathrm{KL}}+\mathcal L`$；式 (2) 是 ELBO 的联合形式；式 (3) 是重建项减 KL 项。
- 再读 §2.3–2.4：§2.3 的式 (4)–(5) 引入重参数化 $`\tilde z=g_\phi(\epsilon,x)`$（这个 $`g_\phi`$ 是编码器的采样函数，与本章 §3 的生成映射 $`g_\theta`$ 无关）；式 (6) 是通用估计器，式 (7) 是 KL 用闭式的版本（实际使用的那个），式 (8) 是 minibatch 版本。§2.4 列出哪些分布可以重参数化。
- 然后读 §3「Example: Variational Auto-Encoder」式 (9)–(10) 与附录 B：高斯 KL 闭式，即本章 §2.4 的结果按潜变量维数求和。附录 C 给出 Bernoulli 与高斯解码器。
- 可以先跳过：附录 D–F（边缘似然估计器、Monte Carlo EM、对参数做变分贝叶斯）。
- 符号对照：论文的 $`\mathcal L(\theta,\phi;x^{(i)})`$ 是本章的 $`\mathcal L(x)`$；$`g_\phi(\epsilon,x)`$ 是 $`\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon`$；$`L`$ 是每个数据点的 $`z`$ 样本数（论文取 1），$`M`$ 是 batch 大小；先验写作 $`p_\theta(z)`$，取标准高斯时不含参数。

**Real NVP（1605.08803）**

- 先读 §3.1「Change of variable formula」式 (2)–(3)。论文的 $`f:\mathcal X\to\mathcal Z`$ 是数据到潜变量，$`g=f^{-1}`$ 是生成方向，与本章的 $`f_\theta`$、$`g_\theta`$ 一致；式 (3) 就是本章 §3.1 的第二种写法，log 行列式前是加号。论文 §2 的式 (1) 用生成器 $`g`$ 写同一条公式，对应本章 §3.1 的第一种写法。
- 再读 §3.2「Coupling layers」式 (4)–(5) 与 §3.3「Properties」：式 (6) 是三角 Jacobian，式 (7)–(8) 是逆映射。论文的耦合层从 $`x`$ 到 $`y`$，是 $`f`$ 的一层，对应本章从 $`h`$ 到 $`h'`$；$`s,t`$ 含义相同。
- 然后读 §3.4「Masked convolution」式 (9)（用二值掩码 $`b`$ 写的耦合层，棋盘格与通道掩码）和 §3.5「Combining coupling layers」式 (10)–(12)（交替分割、行列式与逆的复合）。
- §3.6「Multi-scale architecture」式 (13)–(16) 读懂“每个尺度送出一半变量”即可；§3.7 的 batch norm 可以先跳过。
- §4.1「Procedure」开头是预处理：像素加噪后位于 $`[0,256]^D`$，再做 $`\mathrm{logit}(\alpha+(1-\alpha)x/256)`$，$`\alpha=0.05`$，对应本章 §3.5 的 bits/dim 换算。

**Neural ODE（1806.07366）**

- 本章需要的是 §4「Continuous Normalizing Flows」：式 (6) 是离散变量替换，式 (7) 是 planar flow；Theorem 1 与式 (8) 是瞬时变量替换；式 (9)–(10) 说明迹是线性的，宽网络的成本只线性增长。
- 证明在附录 A。论文的路线是把 $`\varepsilon`$ 时间的流映射记作 $`T_\varepsilon`$（式 (14)），用 L'Hôpital 法则和行列式导数的 Jacobi 公式求极限；本章 §4.2 用行列式的一阶展开，结论相同。附录 A.2 把定理与 Liouville 方程（无扩散项的 Fokker–Planck 方程，即本章 §4.3 的连续性方程）联系起来，读 06 章前值得看一遍。
- 为理解训练成本，读 §2 的伴随法：式 (3)–(5) 与 Algorithm 1。§6「Scope and Limitations」的 Uniqueness 一段是本章 §4.2 适用条件的出处。
- 可以先跳过：§3（用 ODE 替换残差网络做分类）、§5（时间序列的 latent ODE）。
- 符号对照：论文的状态 $`z(t)`$ 是本章的 $`x_t`$，右端 $`f(z(t),t,\theta)`$ 是本章的速度场 $`v_\theta(x_t,t)`$（不是本章表示逆映射的 $`f_\theta`$）；论文把沿轨迹的导数写成 $`\partial\log p(z(t))/\partial t`$，含义是本章的全导数 $`\tfrac{d}{dt}\log p_t(x_t)`$；论文的积分区间是 $`[t_0,t_1]`$，本章固定为噪声 $`z`$ 在 $`t=0`$、数据 $`x`$ 在 $`t=1`$。

应读论文的入口：PixelRNN 读 §2（§2.1 式 (1)–(2) 的分解，§2.2 把像素当作离散变量）和 §3.4–3.5（掩码卷积与 PixelCNN）；IWAE 读 §3（式 (8) 的定义、Theorem 1 即式 (10)，证明在附录 A）和 §3.1 的归一化权重梯度（式 (13)–(14)）；NICE 读加性耦合层与末端缩放层两部分（论文的 $`f`$ 同样是数据到潜变量）；Glow 读 §3 与其中的表 1（actnorm、可逆 $`1\times1`$ 卷积、仿射耦合三种层各自的逆与 log 行列式），§3.2 的式 (9) 是 $`1\times1`$ 卷积的 log 行列式；FFJORD 读 §3.1「Unbiased Linear-time Log-Density Estimation」，式 (7) 是 Hutchinson 恒等式，式 (8) 把它代入 log 密度的时间积分。

## 7. 练习

**练习 1（诊断）：损失趋于 0 的自回归模型。** 一个图像 token 的自回归 Transformer 训练几百步后交叉熵降到 0.01 nat/token，采样结果却是乱码。注意力用了下三角掩码。最可能的原因是什么，怎样用一次前向确认？

<details><summary>提示</summary>

看 §1.3 的图：掩码管的是“位置”，移位管的是“位置上放什么”。

</details>

<details><summary>答案</summary>

输入没有移位：输入位置 $`i`$ 放的就是标签 $`x_i`$，下三角掩码允许看自己，网络学会了复制。采样时没有标签可抄，输出没有意义。

确认方法：固定一条序列，只改动 $`x_i`$，检查预测 $`x_i`$ 的 logits 是否变化。正确的模型里它只依赖 $`x_{\lt i}`$，不应变化；§1.3 的代码就是这个检查。修复是把输入改成 $`[\mathrm{BOS},x_1,\ldots,x_{D-1}]`$。

</details>

**练习 2（推导）：q 取真实后验时的 IWAE。** 若 $`q(z\mid x)=p_\theta(z\mid x)`$，求 $`\mathcal L_K`$。这说明 IWAE 相对 ELBO 的收益来自哪里？

<details><summary>提示</summary>

先算这时的重要性权重 $`w(z)`$。

</details>

<details><summary>答案</summary>

此时 $`w(z)=p_\theta(x,z)/p_\theta(z\mid x)=p_\theta(x)`$，是与 $`z`$ 无关的常数。$`K`$ 个常数的平均还是它，所以对任意 $`K`$，

$`\mathcal L_K=\log p_\theta(x)`$。

ELBO 已经是紧的，多采样没有收益。IWAE 的收益完全来自权重的波动，即 $`q`$ 与真实后验的不匹配；$`q`$ 越差，增大 $`K`$ 的改善越明显（§2.3 图的右格用的就是一个很差的 $`q`$）。

</details>

**练习 3（反事实）：解码器不看 z。** 设解码器完全忽略潜变量，$`p_\theta(x\mid z)=p_\theta(x)`$。此时最大化 ELBO 的 $`q_\phi`$ 是什么，ELBO 等于多少？什么样的解码器容易走到这一步？

<details><summary>提示</summary>

把 $`p_\theta(x\mid z)=p_\theta(x)`$ 代入“重建项减 KL 项”。

</details>

<details><summary>答案</summary>

重建项变成 $`\log p_\theta(x)`$，与 $`q_\phi`$ 无关；剩下的 $`-D_{\mathrm{KL}}(q_\phi\Vert p(z))`$ 在 $`q_\phi(z\mid x)=p(z)`$ 时取最大值 0。此时 ELBO 等于 $`\log p_\theta(x)`$，下界是紧的，但潜变量不含任何关于 $`x`$ 的信息。这就是后验坍缩。

解码器本身足够强时容易发生：例如自回归解码器不靠 $`z`$ 也能把 $`x`$ 建模好，而使用 $`z`$ 要付 KL 的代价。固定方差的逐像素高斯解码器各像素条件独立，必须靠 $`z`$ 传递全局结构，不容易坍缩。

</details>

**练习 4（反事实）：两层耦合用同一种分割。** 两个仿射耦合层串联，都让 $`h_a`$ 不动、变换 $`h_b`$。合起来等价于什么？表达力有没有增加？

<details><summary>提示</summary>

把第一层的输出代入第二层，注意两层的 $`s,t`$ 都只看 $`h_a`$。

</details>

<details><summary>答案</summary>

第一层：$`h'_b=h_b\odot e^{s_1(h_a)}+t_1(h_a)`$。第二层的条件仍是同一个 $`h_a`$：

$`h''_b=h_b\odot e^{s_1+s_2}+t_1\odot e^{s_2}+t_2`$。

这还是一个仿射耦合层，缩放为 $`s_1+s_2`$，平移为 $`t_1e^{s_2}+t_2`$，都是 $`h_a`$ 的函数。表达力没有增加，$`h_a`$ 的分布始终没被变换，$`h_b`$ 在给定 $`h_a`$ 时始终只是原分布的仿射变换。所以相邻层必须交换角色或插入置换（Glow 的 $`1\times1`$ 卷积）。

</details>

**练习 5（诊断）：越训越好的 bits/dim。** 有人在 8-bit 图像上训练流模型，报告的 bits/dim 随训练持续下降，最后变成负数。预处理是把像素除以 255，没有加噪声。哪里出了问题？正确流程下 bits/dim 的下限是多少？

<details><summary>提示</summary>

离散数据上的连续密度有没有上界？看 §3.5 图的左格和右格。

</details>

<details><summary>答案</summary>

没有去量化。数据只落在 256 个离散值上，连续模型可以把密度集中到这些点附近的任意窄区域，密度无界，负 log 密度可以降到任意低。这个数字不是任何离散分布的码长。

加上均匀噪声后，连续 log 似然是离散 log 似然的下界，而离散概率不超过 1，所以按 §3.5 换算回 $`[0,256)`$ 坐标后的 bits/dim 不小于 0，实际下限是数据的每维熵。

</details>

**练习 6（推导）：bits/dim 换算。** 一个流模型在 $`y'=(x+u)/256`$ 坐标上的平均 log 密度是每维 $`3.47`$ nat。它的 bits/dim 是多少？

<details><summary>提示</summary>

用 §3.5 的换算式，先把 nat 换成 bit。

</details>

<details><summary>答案</summary>

每维 $`\log_2p_{Y'}=3.47/\log2\approx5.0`$ bit。

bits/dim $`=-5.0+8=3.0`$。

$`[0,1)`$ 坐标下密度大于 1（log 密度为正）是正常的，加上的 8 bit 来自 $`256`$ 倍的坐标缩放。

</details>

**练习 7（推导）：时间依赖的线性速度场。** $`D`$ 维 CNF 的速度场为 $`v(x,t)=a(t)\,x`$，$`p_0=\mathcal N(0,I)`$。记轨迹的两个端点为 $`z`$（$`t=0`$）和 $`x`$（$`t=1`$）。求 $`p_1`$ 以及 $`\log p_1(x)-\log p_0(z)`$，并用两种方法核对。

<details><summary>提示</summary>

散度是多少？ODE $`\dot x=a(t)x`$ 的解是什么？

</details>

<details><summary>答案</summary>

方法一：$`\nabla\cdot v=D\,a(t)`$，所以

$`\log p_1(x)-\log p_0(z)=-D\int_0^1a(t)\,dt`$。

方法二：记 $`\Lambda=\int_0^1a(t)\,dt`$，分离变量 $`d\log x_{t,i}/dt=a(t)`$ 积分得 $`x=e^{\Lambda}z`$，每维缩放 $`e^\Lambda`$，所以 $`p_1=\mathcal N(0,e^{2\Lambda}I)`$。缩放公式给出 log 密度减少 $`D\log e^\Lambda=D\Lambda`$，与方法一一致。

只有积分 $`\Lambda`$ 起作用：不同的 $`a(t)`$ 只要积分相同，终点分布就相同。同一对端点分布之间有很多条路径，07 章讨论怎样选路径。

</details>

**练习 8（反事实）：散度处处为零的速度场。** 若 $`\nabla\cdot v_\theta=0`$ 处处成立，CNF 能把 $`\mathcal N(0,I)`$ 变成什么样的分布？它对应哪个离散流？

<details><summary>提示</summary>

沿轨迹 $`\log p_t(x_t)`$ 怎样变化？

</details>

<details><summary>答案</summary>

$`\tfrac{d}{dt}\log p_t(x_t)=0`$，每个粒子带着出发时的密度值移动：$`p_1(x)=p_0(z)`$，其中 $`z`$ 是到达 $`x`$ 的那条轨迹的起点。

密度值的集合不变，只是被重新排列位置。$`p_1`$ 的最大密度等于高斯峰值 $`(2\pi)^{-D/2}`$，不可能出现比它更尖的峰。所以体积保持的流不能把概率集中到低维结构附近。这是 NICE 加性耦合层的连续版本，Real NVP 引入缩放正是为了去掉这个限制。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`\mathbb E_{p_{\mathrm{data}}}[\log p_\theta]`$ 加减 $`\log p_{\mathrm{data}}`$ | 最大似然等价于最小化 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)`$ |
| $`p(a,b)=p(a)\,p(b\mid a)`$ | $`p(x)=\prod_ip(x_i\mid x_{\lt i})`$；NLL 是 $`D`$ 个交叉熵之和；teacher forcing 并行 |
| 输出 $`i`$ 可见输入位置 $`\le i`$；输入位置 $`j`$ 放 $`x_{j-1}`$ | 输出 $`i`$ 只依赖 $`x_{\lt i}`$；去掉移位则标签泄漏 |
| $`p_\theta(x)=\mathbb E_q[p_\theta(x,z)/q(z\mid x)]`$，$`\log`$ 凹 | $`\log p_\theta(x)\ge\mathbb E_q[\log p_\theta(x,z)-\log q]`$；等号当 $`q`$ 为真实后验 |
| $`\log p_\theta(x)=\mathbb E_q[\log p_\theta(x)]`$，贝叶斯公式 | $`\log p_\theta=\mathcal L+D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))`$ |
| $`p_\theta(x,z)=p(z)p_\theta(x\mid z)`$ 代入 ELBO | 重建项减 KL 项；高斯 KL 为 $`\tfrac12(\mu^2+\sigma^2-1-\log\sigma^2)`$ |
| $`z=\mu_\phi+\sigma_\phi\odot\epsilon`$ | $`\nabla_\phi\mathbb E_{q_\phi}[r(z)]=\mathbb E_\epsilon[\nabla_\phi r(\mu_\phi+\sigma_\phi\odot\epsilon)]`$ |
| $`\bar w_K=\tfrac1K\sum_kw_k`$，随机子集的均值 | $`\mathcal L_1\le\cdots\le\mathcal L_K\le\log p_\theta(x)`$ |
| 小立方体概率守恒；$`J_f(x)J_g(z)=I`$；$`\det(AB)=\det A\det B`$ | $`\log p_\theta(x)=\log p_Z(f_\theta(x))+\sum_k\log\lvert\det J_{f_k}\rvert`$ |
| $`h'_a=h_a`$，$`h'_b=h_b\odot e^{s(h_a)}+t(h_a)`$ | Jacobian 下三角；$`\log\lvert\det J\rvert=\sum_js_j`$；逆映射不需要对 $`s,t`$ 求逆 |
| $`P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du`$ | $`\log P_\theta(x)\ge\mathbb E_u[\log p_\theta(x+u)]`$；bits/dim 换算加 8 |
| $`x_{t+h}=x_t+hv`$，$`\det(I+hA)=1+h\,\mathrm{tr}A+O(h^2)`$ | $`\tfrac{d}{dt}\log p_t(x_t)=-\nabla\cdot v`$；$`\log p_1(x)=\log p_0(z)-\int_0^1\nabla\cdot v\,dt`$；Hutchinson 估计 |

## 一段话总结

最大似然等价于最小化 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)`$，困难在于算出 $`\log p_\theta(x)`$。自回归模型用链式法则把联合分布拆成一维条件分布，teacher forcing 一次前向得到精确似然，输入移位加因果掩码保证不偷看标签，代价是 $`D`$ 步采样。VAE 保留潜变量积分，对重要性采样恒等式用 Jensen 得到 ELBO，它与真实对数似然相差 $`D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))`$，可拆成重建项减 KL 项，靠重参数化训练编码器，IWAE 用多个样本收紧它。归一化流只用可逆变换，$`\log p_\theta(x)=\log p_Z(f_\theta(x))+\log\lvert\det J_f(x)\rvert`$，log 行列式逐层累加，耦合层让 Jacobian 成为三角阵；离散图像先去量化，得到离散似然的下界。把层数推到无穷得到连续归一化流，log 行列式变成散度的时间积分 $`\tfrac{d}{dt}\log p_t(x_t)=-\nabla\cdot v`$。这个公式和“概率路径由速度场刻画”的图像，是第二部分扩散与 flow matching 的出发点。

## 来源

六张图由 `scripts/figures/book02_figures.py` 生成（固定种子，CPU 数秒）；正文代码块的输出是在 PyTorch CPU 上按原样运行的结果。

本章引用的 12 篇论文的作者、标题、会议与 arXiv 链接都列在[§6.1 谱系](#61-谱系)，其中 Rezende & Mohamed、Flow++、Rainforth et al. 在该节末尾的“延伸”一段。

延伸阅读：自回归在学习到的离散 token 上的现状见 [ResTok 阅读卡](../readings/restok-image-ar-2026.md)；连续流与扩散的换算见[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)。

下一章：[03 GAN 与对抗训练](03-gans.md)。
