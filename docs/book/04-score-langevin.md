# 04 · Score 与 Langevin 动力学

**先修：** [01 概率工具](01-probability-tools.md) §4.1（高斯线性组合的均值与方差）、§4.3（条件是高斯，边缘是混合）；多元微积分里的分部积分。用到的其他工具在正文第一次出现时就地补上。约定见[符号表](../notation.md)。

**主线位置：** 全书主线是“把简单分布沿一条概率路径运输到数据分布”。这条路径由谁刻画？本章给出第一个答案：**score** $`\nabla_x\log p(x)`$。本章解决三件事：score 是什么、怎样只靠样本学到它、有了它怎样采样。路径在本章还只是“一组离散的噪声水平”；把它变成离散时间的马尔可夫链是 [05 DDPM](05-ddpm.md)，变成连续时间的 SDE 是 [06 SDE 统一视角](06-sde-probability-flow.md)，换成速度场来刻画是 [07 Flow matching](07-flow-matching.md)。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| score 与归一化常数无关：$`\nabla_x\log\big(q(x)/Z\big)=\nabla_x\log q(x)`$ | 10 章引导（条件 score 的贝叶斯分解）、21 章 score distillation |
| score matching：$`\tfrac12\mathbb E\Vert s_\theta-\nabla\log p\Vert^2=\mathbb E\big[\mathrm{tr}(\nabla s_\theta)+\tfrac12\Vert s_\theta\Vert^2\big]+\text{常数}`$（分部积分） | 理解为什么后来都改用去噪目标 |
| 去噪 score matching 与显式 score matching 只差常数；最优解是条件 score 的后验平均 | 05 章噪声回归损失、07 章条件 flow matching 用的是同一个条件期望论证 |
| Tweedie 公式：$`\mathbb E[x_0\mid x_u]=\big(x_u+b^2\nabla\log p_u(x_u)\big)/a`$，最优去噪器 = 后验均值 | 05 章 $`\epsilon`$ 预测与 score 的换算、08 章参数化、09 章采样器、15 章一致性模型 |
| Langevin 动力学 $`x\leftarrow x+\delta\,s(x)+\sqrt{2\delta}\,z`$ 以 $`p`$ 为平稳分布；单一噪声水平失败的两个原因与多噪声尺度（NCSN） | 06 章把噪声水平连续化，09 章的随机采样器 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

把数据分布想成一片山地：越常见的图像，所在位置越高。我们想随机走到一个“像样”的位置，却画不出整张地形图，因为算海拔的绝对值要先量完全世界。

换个办法：不问海拔，只在每个位置立一块路牌，写明“往哪边上坡、有多陡”。这块路牌就是 score。

路牌怎么来？把一张真图弄脏，让网络猜“刚才加的噪声是什么”。猜出噪声，就知道干净图大致在哪个方向，路牌也就有了。

有了路牌，从随便一个点出发，每步沿路牌走一小段，再随机晃一下。只爬坡会全部停在山顶；加上晃动，走过的点才会按山的形状散开。

还有一个麻烦：荒野里没有数据，路牌是乱写的，两座山之间也走不过去。办法是先把图弄得很脏，让群山糊成一个大土包，在上面走；再一点点减轻脏的程度，跟着地形细化走到真图附近。这就是扩散模型的雏形。

## 0. 动机：不知道归一化常数，怎样表示一个分布

[02 章](02-likelihood-models.md)的三类似然模型都在为同一件事付代价：让 $`p_\theta(x)`$ 积分为 1。自回归模型靠链式分解，归一化流靠可逆结构，VAE 靠下界绕开积分。这些约束限制了网络的形状。

如果放弃归一化，表示能力最自由的写法是能量模型（energy-based model）：

```math
p_\theta(x)=\frac{e^{-E_\theta(x)}}{Z_\theta},\qquad Z_\theta=\int e^{-E_\theta(x)}\,dx .
```

$`E_\theta`$ 可以是任意网络，但 $`Z_\theta`$ 是对整个图像空间的积分，算不出来；最大似然需要 $`\log Z_\theta`$ 及其梯度，于是训练卡住。

本章的出路分三步：

1. 换一个描述分布的量，它天生不含 $`Z`$：score（§1）。
2. 找一个只用样本、不用真实 score 的训练目标：score matching（§2）及其便宜版本去噪 score matching（§3）。
3. 只用 score 就能采样：Langevin 动力学（§4）。

三步连起来在真实数据上会失败，原因是数据稀疏的地方 score 学不准。修补办法是给数据加多个强度的高斯噪声（§5）。**这就是扩散模型里“加噪”的来历：加噪起初是为了让 score 在全空间可学、让采样能跨越低密度区。**

本章的运行例子是二维两团高斯混合：

```math
p_{\mathrm{data}}=0.2\,\mathcal N\big((-3,-3),I\big)+0.8\,\mathcal N\big((3,3),I\big).
```

两个峰权重不同、相距 $`6\sqrt2\approx8.5`$ 个标准差，中间几乎没有概率质量。它足够简单，所有量都有闭式；又足够刁钻，能复现本章要讲的每一种失败。

## 1. Score：不含归一化常数的分布描述

### 1.1 定义与直觉

分布 $`p`$ 的 **score**（分数函数）是对数密度对数据变量的梯度：

```math
s(x)=\nabla_x\log p(x)=\frac{\nabla_x p(x)}{p(x)} .
```

它是一个向量场：每个点 $`x`$ 上有一个与 $`x`$ 同维的向量，指向对数密度上升最快的方向。统计学里“score”原指对参数的梯度 $`\nabla_\theta\log p_\theta`$，本书的 score 始终是对数据 $`x`$ 的梯度。

![左：两团高斯混合的密度与 score 箭头，箭头从四周指向两个峰，在两峰之间的分界线两侧方向相反。右：沿对角线的截面，score 分量在两个峰顶和中间鞍点三处过零；把密度乘以 1000 后 score 曲线完全重合](../assets/book04-score-field.png)

左图读法：箭头都指向附近的峰；离峰越远箭头越长（高斯的 score 随距离线性增长）；两峰之间有一条分界线，两侧箭头指向不同的峰。右图是沿对角线的截面：横轴 $`y`$ 表示对角线上的点 $`(y,y)`$。score 在两个峰顶为零（密度极大），在中间 $`y\approx-0.12`$ 处也为零（鞍点，密度沿对角线极小）。

### 1.2 推导：score 不含归一化常数

设 $`p(x)=q(x)/Z`$，$`q`$ 是能算的未归一化密度，$`Z=\int q`$ 是与 $`x`$ 无关的常数。取对数再对 $`x`$ 求梯度：

```math
\nabla_x\log p(x)=\nabla_x\big(\log q(x)-\log Z\big)=\nabla_x\log q(x)-0 .
```

用到的唯一事实：$`\log Z`$ 不依赖 $`x`$，对 $`x`$ 的梯度为零。对能量模型，$`s_\theta(x)=-\nabla_xE_\theta(x)`$，$`Z_\theta`$ 彻底消失。

**直觉：** $`Z`$ 只是把整张密度曲面等比例放大缩小，对数之后变成整体上下平移，平移不改变坡度。上图右的虚线就是把密度乘以 1000 之后的 score，与实线重合。

**丢掉了什么。** score 确定 $`\log p`$ 到相差一个常数为止，而这个常数由“积分为 1”唯一确定，所以在密度处处为正且光滑时 score 与分布一一对应，信息没有丢。丢掉的是**便宜地读出密度值**的能力：从 score 恢复 $`\log p(x)`$ 需要沿路径积分。06 章的概率流 ODE 会把这个积分做出来。

### 1.3 两个要记住的例子

**高斯。** $`p=\mathcal N(\mu,\sigma^2I)`$，$`\log p(x)=-\Vert x-\mu\Vert^2/(2\sigma^2)+\text{常数}`$，所以

```math
s(x)=-\frac{x-\mu}{\sigma^2}.
```

score 指向均值，大小等于“离均值的距离除以方差”。方差越小，同样距离上的 score 越大。本章几乎每个推导都会用到这一式。

**混合。** $`p(x)=\sum_k w_k\,p_k(x)`$。对 $`p`$ 求梯度是线性的，再用 $`\nabla p_k=p_k\nabla\log p_k`$：

```math
s(x)=\frac{\sum_k w_k\nabla p_k(x)}{p(x)}=\sum_k\underbrace{\frac{w_k\,p_k(x)}{p(x)}}_{r_k(x)}\ \nabla\log p_k(x).
```

$`w_k`$ 是第 $`k`$ 个成分的权重，$`p_k`$ 是它的密度。$`r_k(x)`$ 是“$`x`$ 来自第 $`k`$ 个成分”的后验概率，各 $`r_k`$ 之和为 1。**混合分布的 score 是各成分 score 按后验概率的加权平均。** §3 的 Tweedie 公式是它的连续版本。

在某个峰附近，那个峰的 $`r_k\approx1`$，**其他成分的存在与权重几乎不留痕迹**。用运行例子算一次。点 $`(-2,-2)`$ 到左下峰的距离平方是 2，到右上峰是 50，所以

```math
\frac{r_2}{r_1}=\frac{0.8\,e^{-50/2}}{0.2\,e^{-2/2}}=4\,e^{-24}\approx1.5\times10^{-10}.
```

把权重从 0.2 / 0.8 改成 0.5 / 0.5，这个比值从 $`4e^{-24}`$ 变成 $`e^{-24}`$，两者都可忽略，score 都是 $`(-1,-1)`$。§5.3 的失败就源于此。

### 1.4 代码：自动微分直接给出 score

```python
import torch

def log_q(x):                                   # 未归一化的 log 密度：两团高斯，权重 0.2 / 0.8
    mu = torch.tensor([[-3., -3.], [3., 3.]])
    w = torch.tensor([0.2, 0.8])
    return torch.logsumexp(w.log() - ((x[:, None] - mu) ** 2).sum(-1) / 2, dim=1)

def score(log_density, x):                      # s(x) = ∇_x log q(x)
    x = x.requires_grad_(True)
    return torch.autograd.grad(log_density(x).sum(), x)[0]

x = torch.tensor([[0., 0.], [3., 4.]])
print(score(log_q, x))                          # [[1.8, 1.8], [0., -1.]]
print(score(lambda x: log_q(x) + 6.9, x))       # 密度乘以 e^{6.9}≈1000：输出相同
```

`log_q` 对应 $`\log q`$，`score` 对应 $`s`$。原点到两个均值等距，后验权重就是先验权重 $`r=(0.2,0.8)`$；成分 $`k`$ 在原点的 score 是 $`-(0-\mu_k)=\mu_k`$，所以混合的 score 是 $`0.2\cdot(-3,-3)+0.8\cdot(3,3)=(1.8,1.8)`$；点 $`(3,4)`$ 紧挨右上峰，score 就是单个高斯的 $`-(x-\mu)=(0,-1)`$。

### 1.5 连到已知的东西

- **势场与力。** $`\log p`$ 是标量势，score 是它的梯度场，等价于能量 $`E=-\log p`$ 对应的力 $`-\nabla E`$。
- **SDF 与法向。** 学 score 而不学密度，类似只监督隐式曲面的法向（梯度）而不监督 SDF 的值：梯度场确定标量场到相差一个常数。区别是，网络输出的任意向量场 $`s_\theta:\mathbb R^D\to\mathbb R^D`$ 不保证是某个标量函数的梯度（不保证无旋）。实践中多用无约束网络直接输出向量：比“先输出能量再求导”少一次反传。

**推导起点：** $`\log p=\log q-\log Z`$，对 $`x`$ 求梯度。

## 2. Score matching：只用样本学 score

### 2.1 目标与困难

用网络 $`s_\theta(x)`$ 逼近数据分布的 score，最自然的目标是在数据分布下的均方误差：

```math
J_{\mathrm{ESM}}(\theta)=\frac12\,\mathbb E_{x\sim p}\Big[\big\Vert s_\theta(x)-\nabla_x\log p(x)\big\Vert^2\Big].
```

它叫显式 score matching（explicit score matching, ESM），也叫 Fisher 散度。困难很明显：回归目标 $`\nabla_x\log p(x)`$ 正是我们不知道的东西，手里只有样本。

Hyvärinen（2005）的发现是：**把平方展开后，未知的 $`\nabla\log p`$ 可以用分部积分挪到模型身上。**

### 2.2 推导（一维）

目标是把损失改写成只含 $`s_\theta`$ 的样本平均。用到的工具是分部积分 $`\int f'g\,dx=[fg]-\int f\,g'\,dx`$：它把导数从一个函数搬到另一个函数上。先在一维做，撇号表示对 $`x`$ 的导数。展开平方：

```math
J_{\mathrm{ESM}}=\underbrace{\frac12\int p\,s_\theta^2\,dx}_{\text{只含模型}}-\underbrace{\int p\,s_\theta\,(\log p)'\,dx}_{\text{交叉项}}+\underbrace{\frac12\int p\,\big((\log p)'\big)^2dx}_{C_1\text{，与 }\theta\text{ 无关}} .
```

第一项已经是样本平均，第三项与训练无关，只有交叉项含未知的 $`(\log p)'`$。先用 score 的定义 $`p\,(\log p)'=p'`$，再取 $`f=p,\ g=s_\theta`$ 分部积分：

```math
\int p\,s_\theta\,(\log p)'\,dx=\int p'\,s_\theta\,dx=\Big[p\,s_\theta\Big]_{-\infty}^{\infty}-\int p\,s_\theta'\,dx=-\,\mathbb E_p\big[s_\theta'(x)\big].
```

边界项为零，用的是 $`p(x)s_\theta(x)\to0`$（$`\lvert x\rvert\to\infty`$）：密度在无穷远衰减得比 $`s_\theta`$ 增长得快。代回去：

```math
J_{\mathrm{ESM}}(\theta)=\mathbb E_{x\sim p}\Big[s_\theta'(x)+\frac12 s_\theta(x)^2\Big]+C_1 .
```

右边的期望只含模型及其导数，可以用样本平均估计。它叫隐式 score matching（implicit score matching, ISM），记作 $`J_{\mathrm{ISM}}`$。

**手算核对。** 取 $`p=\mathcal N(0,1)`$，真实 score 是 $`-x`$；模型 $`s_\theta(x)=-\theta x`$，于是 $`s_\theta'=-\theta`$。用 $`\mathbb E[x^2]=1`$：

| | $`\theta=0`$ | $`\theta=1`$（正确答案） | $`\theta=2`$ |
| --- | --- | --- | --- |
| $`J_{\mathrm{ESM}}=\tfrac12(1-\theta)^2`$ | 0.5 | 0 | 0.5 |
| $`J_{\mathrm{ISM}}=-\theta+\tfrac12\theta^2`$ | 0 | −0.5 | 0 |

每一列都相差 $`C_1=\tfrac12\mathbb E[x^2]=0.5`$，最小点相同。$`J_{\mathrm{ISM}}`$ 可以是负数，它的绝对大小没有意义。

**多维。** 对每个坐标 $`i`$ 重复同一步：交叉项是 $`\sum_i\int p\,s_{\theta,i}\,\partial_i\log p\,dx=\sum_i\int s_{\theta,i}\,\partial_ip\,dx`$，对第 $`i`$ 个坐标分部积分得 $`-\sum_i\mathbb E_p[\partial_is_{\theta,i}]`$。$`\sum_i\partial_is_{\theta,i}`$ 是 Jacobian $`\nabla_xs_\theta`$ 的迹（也就是散度）：

```math
J_{\mathrm{ESM}}(\theta)=\underbrace{\mathbb E_{x\sim p}\Big[\mathrm{tr}\big(\nabla_xs_\theta(x)\big)+\frac12\big\Vert s_\theta(x)\big\Vert^2\Big]}_{J_{\mathrm{ISM}}(\theta)}+C_1 .
```

**直觉：** 两项在拔河。最小化散度 $`\mathrm{tr}(\nabla s_\theta)`$，要求箭头在数据密集处向内汇聚（散度为负）；$`\tfrac12\Vert s_\theta\Vert^2`$ 则限制箭头的长度。合起来：箭头指向数据密集的地方，但不能无限长。

适用条件：$`p`$ 可微、处处为正，且 $`p\,s_\theta`$ 在无穷远趋于零。数据落在低维流形上时 $`p`$ 不是全空间上的密度，这个推导不成立（§5.1）。

### 2.3 代码：一个不含真实 score 的损失

```python
torch.manual_seed(0)
x = 2.0 * torch.randn(100_000, 1)               # 数据 ~ N(0, 4)，真实 score 是 -x/4
theta = torch.tensor(1.0, requires_grad=True)
opt = torch.optim.SGD([theta], lr=0.05)
for _ in range(200):
    xg = x.clone().requires_grad_(True)
    s = -theta * xg                              # 模型 s_θ(x) = -θx
    ds = torch.autograd.grad(s.sum(), xg, create_graph=True)[0]   # s_θ'(x)
    loss = (ds + 0.5 * s ** 2).mean()            # J_ISM = E[ s_θ' + s_θ²/2 ]
    opt.zero_grad(); loss.backward(); opt.step()
print(theta.item())                              # 0.2494 ≈ 1/4
```

损失里没有出现 $`-x/4`$，但 $`\theta`$ 收敛到了 $`1/4`$。手算核对：$`J_{\mathrm{ISM}}=-\theta+\tfrac12\theta^2\,\mathbb E[x^2]`$，对 $`\theta`$ 求导为零得 $`\theta^*=1/\mathbb E[x^2]=1/4`$。

### 2.4 设计取舍：为什么这个目标没有成为主流

$`\mathrm{tr}(\nabla_xs_\theta)`$ 有 $`D`$ 个对角元，每个要一次反向传播。$`D=3072`$（CIFAR-10）时，一次损失计算要 3072 次反传，之后还要穿过这些导数再对 $`\theta`$ 反传。三条出路：

| 方案 | 做法 | 代价 |
| --- | --- | --- |
| 切片 score matching（Song et al. 2019） | 随机方向 $`v`$，用 $`v^\top\nabla s_\theta\,v`$ 估计迹 | 仍需二阶导，估计有方差 |
| 去噪 score matching（Vincent 2011） | 改学加噪分布的 score，回归目标有闭式 | 学到的是加噪后的分布 |
| 直接建能量再对比散度等 | 需要训练中跑 MCMC | 慢、不稳定 |

第二条只需要一次前向一次反向，而且“加噪”恰好同时解决 §5 的问题，所以成了扩散模型的标准做法。

**推导起点：** 展开 $`\tfrac12\int p\,(s_\theta-(\log p)')^2`$，交叉项里 $`p\,(\log p)'=p'`$，分部积分。

## 3. 去噪 score matching 与 Tweedie 公式

### 3.1 设定：给数据加高斯噪声

沿用 [01 章](01-probability-tools.md)的加噪形式。取干净数据 $`x_0\sim p_{\mathrm{data}}`$ 和独立噪声 $`\epsilon\sim\mathcal N(0,I)`$：

```math
x_u=a\,x_0+b\,\epsilon,\qquad a=\alpha_u,\quad b=\sigma_u .
```

下标 $`u`$ 是全书的扩散时间（$`u=0`$ 是数据，$`u`$ 越大噪声越多）。本章始终停在某一个固定的 $`u`$ 上，所以把该处的数据系数 $`\alpha_u`$ 与噪声系数 $`\sigma_u`$ 简写成两个正数 $`a,b`$，$`x_u`$ 的边缘分布记作 $`p_u`$。两个常用特例：

- NCSN 取 $`a=1,\ b=\sigma`$：只加噪不缩放。此时噪声水平由 $`\sigma`$ 一个数决定，带噪分布也写成 $`p_\sigma`$。这个 $`\sigma`$ 是符号表里的 $`\bar\sigma=\sigma_u/\alpha_u`$；本章 $`a\ne1`$ 的情形只以 $`a,b`$ 出现，不会混淆，所以省去横线。
- DDPM 取 $`a=\sqrt{\bar\alpha_t},\ b=\sqrt{1-\bar\alpha_t}`$（[05 章](05-ddpm.md)，$`t`$ 是离散步）。

本节用到 01 章的两个事实：

- **条件是高斯：** $`p(x_u\mid x_0)=\mathcal N(x_u;\,a x_0,\,b^2I)`$。由 §1.3，它的 score 有闭式

```math
\nabla_{x_u}\log p(x_u\mid x_0)=-\frac{x_u-a x_0}{b^2}=-\frac{\epsilon}{b}.
```

- **边缘是混合：** $`p_u(x_u)=\int p_{\mathrm{data}}(x_0)\,p(x_u\mid x_0)\,dx_0`$，每个数据点贡献一个高斯团。它的 score $`\nabla\log p_u`$ 没有闭式，是我们要学的对象。

### 3.2 核心恒等式：边缘 score 是条件 score 的后验平均

我们想要 $`\nabla\log p_u`$，手里有闭式的只有条件 score。这一节找出两者的关系。

从边缘密度的定义出发，对 $`x_u`$ 求梯度。**第一步**，交换求导与积分（被积函数对 $`x_u`$ 光滑，且高斯核的导数可积）：

```math
\nabla_{x_u}p_u(x_u)=\int p_{\mathrm{data}}(x_0)\,\nabla_{x_u}p(x_u\mid x_0)\,dx_0 .
```

**第二步**，对高斯核求导。任何密度都满足 $`\nabla p=p\,\nabla\log p`$，于是

```math
\nabla_{x_u}p(x_u\mid x_0)=p(x_u\mid x_0)\,\nabla_{x_u}\log p(x_u\mid x_0).
```

**第三步**，两边除以 $`p_u(x_u)`$，左边变成 $`\nabla\log p_u`$；右边出现的 $`p_{\mathrm{data}}(x_0)\,p(x_u\mid x_0)/p_u(x_u)`$ 正是贝叶斯公式给出的后验 $`p(x_0\mid x_u)`$：

```math
\nabla_{x_u}\log p_u(x_u)=\int\underbrace{\frac{p_{\mathrm{data}}(x_0)\,p(x_u\mid x_0)}{p_u(x_u)}}_{p(x_0\mid x_u)}\,\nabla_{x_u}\log p(x_u\mid x_0)\,dx_0
=\mathbb E\big[\nabla_{x_u}\log p(x_u\mid x_0)\ \big|\ x_u\big].
```

**直觉：** 站在带噪点 $`x_u`$ 上，每个可能的来源 $`x_0`$ 都说“往我这边走”（条件 score 指向 $`a x_0`$）；边缘 score 是这些意见按“$`x_u`$ 有多大可能来自 $`x_0`$”加权后的平均。这就是 §1.3 混合 score 公式的连续版本，$`r_k(x)`$ 换成了后验 $`p(x_0\mid x_u)`$。

这一步对任何可微的条件核都成立；高斯的特殊之处只在于条件 score 有闭式。

### 3.3 Tweedie 公式：最优去噪器是后验均值

把高斯核的条件 score $`-(x_u-a x_0)/b^2`$ 代入上式。$`x_u`$ 在条件期望里是已知量，可以提出来；期望的线性性给出

```math
\nabla_{x_u}\log p_u(x_u)=\mathbb E\Big[-\frac{x_u-a x_0}{b^2}\ \Big|\ x_u\Big]=\frac{a\,\mathbb E[x_0\mid x_u]-x_u}{b^2}.
```

解出后验均值，就是 **Tweedie 公式**：

```math
\boxed{\ \mathbb E[x_0\mid x_u]=\frac{x_u+b^2\,\nabla_{x_u}\log p_u(x_u)}{a}\ }
\qquad\xrightarrow{\ a=1,\ b=\sigma\ }\qquad
\mathbb E[x_0\mid x_u]=x_u+\sigma^2\,\nabla\log p_\sigma(x_u).
```

用 $`x_u-a x_0=b\,\epsilon`$ 改写同一式，得到噪声版本：

```math
\nabla_{x_u}\log p_u(x_u)=-\frac{\mathbb E[\epsilon\mid x_u]}{b}.
```

三个量 $`\nabla\log p_u`$、$`\mathbb E[x_0\mid x_u]`$、$`\mathbb E[\epsilon\mid x_u]`$ 互相线性换算：**学 score、学去噪、学噪声是同一件事。** 05 章的 $`\epsilon`$ 预测和 08 章的各种参数化都从这里出发。

**为什么“最优去噪器 = 后验均值”。** 给定 $`x_u`$，要输出一个对 $`x_0`$ 的猜测 $`D(x_u)`$ 使 $`\mathbb E\Vert D(x_u)-x_0\Vert^2`$ 最小。对每个固定的 $`x_u`$，这是“找一个点 $`d`$ 使它到随机变量 $`x_0\mid x_u`$ 的均方距离最小”：

```math
\mathbb E\big[\Vert d-x_0\Vert^2\mid x_u\big]=\big\Vert d-\mathbb E[x_0\mid x_u]\big\Vert^2+\mathbb E\big[\Vert x_0-\mathbb E[x_0\mid x_u]\Vert^2\mid x_u\big].
```

这是“均方误差 = 偏差平方 + 方差”的分解（展开平方，交叉项因 $`\mathbb E[x_0-\mathbb E[x_0\mid x_u]\mid x_u]=0`$ 消失）。第二项与 $`d`$ 无关，所以最优的 $`d`$ 是后验均值。Tweedie 公式于是有了操作性的读法：

> 从带噪点 $`x_u`$ 出发，加上 $`b^2`$ 倍的 score，再除以 $`a`$，就到了所有可能的干净来源的平均位置。

**手算一遍。** 数据只有两个点 $`x_0\in\{-1,+1\}`$，等概率，$`a=1,\ \sigma=1`$，观测到 $`x_u=0.5`$。

1. **后验。** 两个高斯核之比是 $`e^{-(0.5-1)^2/2}:e^{-(0.5+1)^2/2}=e^{-0.125}:e^{-1.125}`$，归一化后，来自 $`+1`$ 的概率是 0.731，来自 $`-1`$ 的概率是 0.269。
2. **条件 score** $`-(x_u-x_0)/\sigma^2`$：来源 $`+1`$ 说“往右 0.5”，来源 $`-1`$ 说“往左 1.5”。
3. **边缘 score** 是加权平均：$`0.731\times0.5+0.269\times(-1.5)=-0.038`$。
4. **Tweedie：** $`0.5+1^2\times(-0.038)=0.462`$。
5. **直接算后验均值：** $`0.731\times1+0.269\times(-1)=0.462`$，一致。

![数据只取 ±1 时三个噪声水平下的样本对与后验均值曲线。σ=0.3 时曲线几乎是阶跃，把每个带噪点送回最近的数据点；σ=0.7 时是平滑的 S 形；σ=1.5 时曲线在很宽的范围内停在 -1 与 +1 之间](../assets/book04-tweedie-denoiser.png)

上图用同一个两点数据，换三个噪声水平。此时后验均值有闭式 $`\mathbb E[x_0\mid x_u]=\tanh(x_u/\sigma^2)`$（练习 B）。三点观察：

- **噪声小**（左）：$`x_u`$ 几乎唯一确定来源，后验均值贴着最近的数据点，去噪器是“吸附到最近邻”。
- **噪声大**（右）：$`x_u=0.5`$ 既可能来自 $`+1`$ 也可能来自 $`-1`$，后验均值落在两者之间的 $`0.22`$，**它不是任何一个真实数据点**。图像上这对应“高噪声时最优去噪结果是模糊的平均图”，与用 MSE 训练的超分、去模糊网络输出偏糊是同一个原因。
- **曲线与对角线之差**等于 $`\sigma^2\nabla\log p_\sigma(x_u)`$，也就是 Tweedie 公式里 score 的贡献。$`\sigma=0.3`$ 时，$`x_u=0.5`$ 被推向最近的数据点 $`+1`$；$`\sigma=1.5`$ 时，两个高斯团已并成一个以 0 为中心的峰，同一个 $`x_u=0.5`$ 被拉向数据的整体均值 0。

一步去噪只能给出平均，所以生成需要多步：每一步去掉一点噪声、后验变窄一点，平均才逐渐收敛到某一个具体样本。这是 05、09 章的内容。

### 3.4 推导：去噪 score matching 与显式 score matching 只差常数

现在说明怎样训练：把算不出的边缘 score 换成有闭式的条件 score 当标签，最优解不变。目标分布取加噪后的 $`p_u`$。显式目标仍含未知的 $`\nabla\log p_u`$：

```math
J_{\mathrm{ESM}}(\theta)=\frac12\,\mathbb E_{x_u\sim p_u}\Big[\big\Vert s_\theta(x_u)-\nabla\log p_u(x_u)\big\Vert^2\Big].
```

Vincent（2011）提出把回归目标换成有闭式的条件 score，这就是去噪 score matching（denoising score matching, DSM）：

```math
J_{\mathrm{DSM}}(\theta)=\frac12\,\mathbb E_{x_0\sim p_{\mathrm{data}},\ x_u\sim p(\cdot\mid x_0)}\Big[\big\Vert s_\theta(x_u)-\nabla_{x_u}\log p(x_u\mid x_0)\big\Vert^2\Big].
```

**断言：** $`J_{\mathrm{ESM}}(\theta)=J_{\mathrm{DSM}}(\theta)+\text{常数}`$，常数与 $`\theta`$ 无关。

**证明。** 两个目标各自展开平方：

```math
\begin{aligned}
J_{\mathrm{ESM}}&=\frac12\,\mathbb E_{p_u}\Vert s_\theta(x_u)\Vert^2-\mathbb E_{p_u}\big[s_\theta(x_u)^\top\nabla\log p_u(x_u)\big]+C_2,\\ J_{\mathrm{DSM}}&=\frac12\,\mathbb E_{x_0,x_u}\Vert s_\theta(x_u)\Vert^2-\mathbb E_{x_0,x_u}\big[s_\theta(x_u)^\top\nabla_{x_u}\log p(x_u\mid x_0)\big]+C_3 .
\end{aligned}
```

$`C_2,C_3`$ 是目标自身的平方项，不含 $`\theta`$。逐项比较：

- **第一项相等。** $`s_\theta(x_u)`$ 只依赖 $`x_u`$；联合分布 $`p_{\mathrm{data}}(x_0)p(x_u\mid x_0)`$ 对 $`x_0`$ 积分后正是 $`p_u(x_u)`$，所以两个期望相同。
- **交叉项相等。** 把 ESM 的交叉项写成积分，依次用 $`p_u\nabla\log p_u=\nabla p_u`$、§3.2 第一步（交换求导与积分）、§3.2 第二步（$`\nabla p=p\nabla\log p`$）：

```math
\begin{aligned}
\int p_u(x_u)\,s_\theta(x_u)^\top\nabla\log p_u(x_u)\,dx_u&=\int s_\theta(x_u)^\top\nabla p_u(x_u)\,dx_u\\ &=\int s_\theta(x_u)^\top\Big[\int p_{\mathrm{data}}(x_0)\,\nabla_{x_u}p(x_u\mid x_0)\,dx_0\Big]dx_u\\ &=\iint p_{\mathrm{data}}(x_0)\,p(x_u\mid x_0)\,s_\theta(x_u)^\top\nabla_{x_u}\log p(x_u\mid x_0)\,dx_0\,dx_u .
\end{aligned}
```

最后一行就是 DSM 的交叉项。所以 $`J_{\mathrm{ESM}}-J_{\mathrm{DSM}}=C_2-C_3`$。∎

**直觉（第二种看法）。** DSM 是一个普通的回归问题：输入 $`x_u`$，带噪的标签 $`\nabla\log p(x_u\mid x_0)`$。均方回归的最优解是标签的条件均值（§3.3 的偏差-方差分解对任何标签都成立），而 §3.2 已经算出这个条件均值就是边缘 score。**单个样本的标签是错的（它指向这一个 $`x_0`$），但平均起来是对的。** 在 §3.3 的手算里，同一个输入 $`x_u=0.5`$ 有 73% 的时候配标签 $`+0.5`$、27% 的时候配 $`-1.5`$；网络只能输出一个数，均方误差最小的那个就是平均值 $`-0.038`$。 07 章证明“条件 flow matching 与边缘 flow matching 梯度相同”用的是同一个论证，只是标签从条件 score 换成条件速度。

![左：对模型 s_θ(x)=-θx，去噪目标、显式目标、隐式目标随 θ 变化的三条曲线是互相平移的抛物线，最小点都在 θ=0.8。右：单样本去噪目标散落在两条斜线上，它们在每个小区间内的平均落在边缘 score 曲线上](../assets/book04-objectives.png)

上图用一维例子核对：数据 $`\pm1`$，$`\sigma=0.5`$，模型 $`s_\theta(x)=-\theta x`$，40 万样本。

- **左图：** 三条目标曲线互为上下平移，最小点都在 $`\theta^*=1/\mathbb E[x_u^2]=1/(1+\sigma^2)=0.8`$（与 §2.3 的手算相同）。
- **ESM 与 ISM 的间距**是 §2.2 的 $`C_1=\tfrac12\mathbb E\Vert\nabla\log p_\sigma\Vert^2`$，实测 1.453。
- **DSM 与 ISM 的间距**是标签自身的平方项 $`C_3=\tfrac12\mathbb E[\epsilon^2/\sigma^2]=1/(2\sigma^2)=2`$，实测 2.006。原因：$`C_1`$ 与 $`C_2`$ 是同一个量，两个等式一减只剩 $`C_3`$。
- **右图：** 橙点是单样本标签 $`-\epsilon/\sigma=-(x_u-x_0)/\sigma^2`$，落在两条斜线上，各对应一个数据点。两个数据点之间，斜线都偏离黑色的边缘 score；但每个小区间内标签的平均（蓝点）落在黑线上。

### 3.5 代码：去噪目标与 Tweedie 核对

代入高斯核的条件 score $`-\epsilon/b`$，DSM 损失只剩一行：

```python
torch.manual_seed(0)
sigma = 0.7
x0 = torch.randint(0, 2, (200_000, 1)) * 2.0 - 1.0     # 数据：±1
net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64),
                          torch.nn.SiLU(), torch.nn.Linear(64, 1))   # s_θ
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for step in range(3000):
    i = torch.randint(0, len(x0), (1024,))
    eps = torch.randn(1024, 1)                           # ε
    xu = x0[i] + sigma * eps                             # x_u = x_0 + σε
    loss = 0.5 * ((net(xu) + eps / sigma) ** 2).mean()   # 标签 -ε/σ = ∇ log p(x_u | x_0)
    opt.zero_grad(); loss.backward(); opt.step()
xu = torch.tensor([[-1.5], [-0.3], [0.0], [0.3], [1.5]])
print((xu + sigma ** 2 * net(xu)).flatten())   # Tweedie: [-1.007, -0.576, -0.014, 0.541, 0.998]
print(torch.tanh(xu / sigma ** 2).flatten())   # 解析值:  [-0.996, -0.546,  0.000, 0.546, 0.996]
```

训练中网络从未见过真实 score，也从未被要求输出后验均值；但学到的 $`s_\theta`$ 代入 Tweedie 公式后，与解析后验均值 $`\tanh(x_u/\sigma^2)`$ 相差不超过 0.03。

### 3.6 设计取舍：$`\sigma`$ 选多大

DSM 学到的是 $`p_\sigma`$ 的 score，不是 $`p_{\mathrm{data}}`$ 的。两头都有代价：

- **$`\sigma`$ 小：** $`p_\sigma\approx p_{\mathrm{data}}`$，偏差小。但标签 $`-\epsilon/\sigma`$ 的幅度按 $`1/\sigma`$ 增长，方差按 $`1/\sigma^2`$ 增长（上面的常数 $`C_3=D/(2\sigma^2)`$ 就是它），梯度噪声大；带噪样本仍挤在数据附近，别处学不到（§5.2）。
- **$`\sigma`$ 大：** 标签平稳，带噪样本铺满空间。但 $`p_\sigma`$ 是被严重模糊的数据分布，从它采样得到的是噪声图。

单个 $`\sigma`$ 没有两全的取值。§5 的答案是全都要：一个网络学一整列 $`\sigma`$。

**推导起点：** $`p_u(x_u)=\int p_{\mathrm{data}}(x_0)\,\mathcal N(x_u;a x_0,b^2I)\,dx_0`$，对 $`x_u`$ 求梯度再除以 $`p_u`$。

## 4. Langevin 动力学：只用 score 采样

### 4.1 更新规则

有了 score，怎样产生样本？Langevin 动力学从任意起点 $`x^{(0)}`$ 出发反复更新，上标 $`(k)`$ 是步数：

```math
x^{(k+1)}=x^{(k)}+\delta\,s\big(x^{(k)}\big)+\sqrt{2\delta}\,z^{(k)},\qquad z^{(k)}\sim\mathcal N(0,I),
```

$`\delta>0`$ 是步长。第一项是沿 $`\log p`$ 的梯度上升，第二项每步注入新的高斯噪声。当 $`\delta\to0`$、步数趋于无穷时，$`x^{(k)}`$ 的分布收敛到 $`p`$。

![左：四条 Langevin 轨迹从方块起点沿 score 漂向最近的峰，之后在峰附近随机游走。中：2000 条带噪声项的链的终点铺成两团，每团形状与数据分布的等高线一致。右：去掉噪声项后所有链塌缩到两个峰顶](../assets/book04-langevin.png)

左图：轨迹先被 score 拉向最近的峰，到达后不停下，而是在峰附近游走。中图：2000 条链（起点在 $`[-8,8]^2`$ 上均匀，$`\delta=0.02`$，1000 步）的终点，右上团内部的标准差实测 0.999（数据为 1）。右图：去掉噪声项，就是纯梯度上升，所有点塌到两个峰顶，得到的是众数而不是样本。

**噪声项的作用**一句话：梯度项把点往高密度处聚，噪声项把点往外推，两者平衡时点云的形状恰好是 $`p`$。

### 4.2 推导：为什么系数是 $`\sqrt{2\delta}`$

要确定的是：噪声加多大，点云才会稳定在 $`p`$ 的形状上。先看能精确算的例子。取 $`p=\mathcal N(0,1)`$，$`s(x)=-x`$，噪声系数先写成待定的 $`c`$：

```math
x^{(k+1)}=(1-\delta)\,x^{(k)}+c\,z^{(k)} .
```

$`x^{(k)}`$ 与 $`z^{(k)}`$ 独立，由 01 章“独立高斯线性组合的方差相加”，方差 $`v_k=\mathrm{Var}(x^{(k)})`$ 满足

```math
v_{k+1}=(1-\delta)^2v_k+c^2 .
```

$`0\lt \delta\lt 2`$ 时 $`(1-\delta)^2\lt 1`$，递推收敛到不动点 $`v_\infty`$，由 $`v_\infty=(1-\delta)^2v_\infty+c^2`$ 解出

```math
v_\infty=\frac{c^2}{1-(1-\delta)^2}=\frac{c^2}{2\delta-\delta^2}.
```

小步长时分母约为 $`2\delta`$。要让 $`v_\infty\to1`$（目标方差），$`c^2`$ 必须取 $`2\delta`$。此时

```math
v_\infty=\frac{2\delta}{2\delta-\delta^2}=\frac{1}{1-\delta/2}.
```

**代入数字。** 取 $`\delta=0.1`$，所有链都从 0 出发（$`v_0=0`$），递推是 $`v_{k+1}=0.81\,v_k+0.2`$，依次得到 0.200、0.362、0.493，第 10 步是 0.925，最后停在 $`0.2/0.19=1.053`$。每步收缩掉 19% 的方差，再补进 0.2；方差涨到两者相等时就不再变化。

由此得到两个结论。第一，$`\sqrt{2\delta}`$ 是小步长极限下让收缩与扩张恰好抵消的系数。第二，**有限步长带来偏差**：$`\delta=0.1`$ 时平稳方差偏大 5%，$`\delta=0.02`$ 时偏大 1%。这个偏差可以用 Metropolis–Hastings 校正消除；生成模型里一般忽略，因为 score 本身的估计误差更大。

**一般分布。** 现在说明同一个系数对任何 $`p`$ 都对。令 $`\delta\to0`$，更新规则成为随机微分方程 $`dx=s(x)\,dt+\sqrt2\,dW`$。这里的 $`t`$ 是链自己的运行时间（走 $`k`$ 步对应 $`t=k\delta`$），$`dW`$ 是方差为 $`dt`$ 的高斯增量，所以 $`\sqrt2\,dW`$ 正好对应 $`\sqrt{2\delta}\,z`$。

设大量粒子在时刻 $`t`$ 的密度是 $`\rho_t`$。它的变化由 Fokker–Planck 方程给出（[06 章](06-sde-probability-flow.md)推导），内容就是粒子数守恒：

```math
\partial_t\rho_t=-\nabla\cdot J_t,\qquad J_t=\underbrace{\rho_t\,s}_{\text{漂移流}}\ \underbrace{-\,\nabla\rho_t}_{\text{扩散流}} .
```

$`J_t`$ 是概率流：单位时间穿过单位面积的概率。散度 $`\nabla\cdot J_t`$ 是一点处的净流出率，净流出多少，密度就降多少。漂移流是“密度乘速度”，扩散流总是从密处流向稀处。把 $`\rho_t=p`$ 代入，用 $`p\,s=p\,\nabla\log p=\nabla p`$：

```math
J=p\,s-\nabla p=\nabla p-\nabla p=0\quad\Longrightarrow\quad\partial_t\rho_t=0 .
```

**直觉：** 漂移把概率往高处运，扩散把概率往低处摊，在 $`\rho=p`$ 时两股流处处相消，所以 $`p`$ 是平稳分布。例如 $`p=\mathcal N(0,1)`$ 在 $`x=1`$ 处密度为 0.242，漂移流是 $`0.242\times(-1)=-0.242`$，扩散流是 $`-p'(1)=+0.242`$。

适用条件：收敛到 $`p`$ 需要 $`p`$ 处处为正且尾部衰减足够快；收敛**有多快**是另一回事，§5.3 说明它可以慢到没有实际意义。

### 4.3 代码

```python
torch.manual_seed(0)
delta = 0.02                                     # 步长 δ
x = torch.rand(2000, 2) * 16 - 8                 # 起点：[-8,8]² 上均匀
for k in range(1000):
    z = torch.randn_like(x)                      # z ~ N(0, I)
    x = (x + delta * score(log_q, x) + (2 * delta) ** 0.5 * z).detach()
right = x.sum(1) > 0
print(x[right].std(0), (~right).float().mean())  # [1.001, 0.997]；0.4995
```

循环体一行对应更新规则。输出的第一项是右上峰内部的标准差，与数据的 1 吻合。第二项是落在左下峰的比例：**0.50，而数据分布里它是 0.20。** 每个峰内部采对了，峰之间的比例错了。下一节解释原因。

**推导起点：** 对 $`\mathcal N(0,1)`$ 写出 $`x^{(k+1)}=(1-\delta)x^{(k)}+c\,z`$ 的方差递推，求不动点。

## 5. 三个困难与多噪声尺度

把 §3 的“学 score”和 §4 的“用 score 采样”直接接起来用在图像上，结果很差。Song 与 Ermon（2019）指出三个原因，并用同一个办法解决。

### 5.1 困难一：数据在低维流形上，score 没有定义

自然图像只占像素空间里极薄的一层（流形假设）。若 $`p_{\mathrm{data}}`$ 支撑在低维流形上，它在全空间没有密度，$`\nabla_x\log p_{\mathrm{data}}`$ 在流形外没有定义，§2.2 的分部积分也不成立。加任意小的高斯噪声后，$`p_\sigma`$ 是处处为正的光滑密度（每个数据点变成一个高斯团），score 处处有定义。

例如二维数据全落在横轴上，$`x_0=(x_{0,1},0)`$。横轴以外密度为 0，$`\log0`$ 没有梯度。加上标准差 $`\sigma`$ 的噪声后，纵坐标 $`x_2`$ 服从 $`\mathcal N(0,\sigma^2)`$，score 的纵向分量是 $`-x_2/\sigma^2`$：处处有定义，并且指回数据所在的横轴。

NCSN 论文图 1 显示：在 CIFAR-10 上直接做切片 score matching，损失不收敛；数据加上 $`\mathcal N(0,0.0001)`$ 的噪声后损失收敛。

### 5.2 困难二：低密度区的 score 学不准

所有 score matching 目标都是**在数据分布下的期望**：

```math
J=\frac12\int p(x)\,\big\Vert s_\theta(x)-\nabla\log p(x)\big\Vert^2dx .
```

误差被 $`p(x)`$ 加权。在 $`p(x)\approx0`$ 的地方，$`s_\theta`$ 错得再离谱也不影响损失，而且那里根本没有训练样本。网络在这些区域的输出是外推，不受约束。

麻烦在于 Langevin 采样的起点是随机的，大概率落在低密度区，开头若干步全靠那里的 score 引路。

![四幅 score 误差热图。只在 σ=0.1 训练的网络与多尺度网络在 σ=0.1 时，误差在两个小圆圈内很小、圈外大片区域饱和；多尺度网络在 σ=1.29 时准确区域扩大到两峰连成一片；σ=10 时整个画面误差都很小](../assets/book04-low-density-error.png)

上图是实测（三层 128 宽 MLP，去噪目标，4000 步；误差以 $`\sqrt{1+\sigma^2}\,\Vert s_\theta-\nabla\log p_\sigma\Vert`$ 计：加噪后每团的标准差是 $`\sqrt{1+\sigma^2}`$，score 的量级是它的倒数，乘回去才能跨 $`\sigma`$ 比较）。青色线内是该噪声水平下 99% 带噪样本所在的区域。

| 网络与评估的 $`\sigma`$ | 青线内平均误差 | 青线外平均误差 |
| --- | --- | --- |
| 只在 $`\sigma=0.1`$ 训练 | 0.25 | 1.61 |
| 多尺度网络，$`\sigma=0.1`$ | 0.25 | 1.69 |
| 多尺度网络，$`\sigma=1.29`$ | 0.07 | 0.40 |
| 多尺度网络，$`\sigma=10`$ | 0.019 | 0.013 |

读法：**学到的 score 只在有训练样本的地方准。** $`\sigma=0.1`$ 时样本只覆盖两个小圆，圈外误差是圈内的 6 倍多，两峰之间的整条带子都是错的。$`\sigma`$ 增大，带噪样本铺开，准确区域随之扩大；$`\sigma=10`$ 时样本覆盖整个画面，score 处处准确。

### 5.3 困难三：Langevin 在峰之间混合极慢，权重信息丢失

即使 score 完全准确，§4.3 的实验也把 20% / 80% 采成了 50% / 50%。这里有两件事同时发生。

**峰附近的 score 不含权重。** §1.3 已算过：在左下峰附近 $`r_1(x)\approx1`$，$`\nabla\log p(x)\approx\nabla\log p_1(x)`$，**权重 $`w_1`$ 在求对数梯度时作为常数消失了。** 改变权重，变的只有两峰之间那条分界线的位置和线附近一窄带的值。链先落进哪个峰，基本由起点在分界线的哪一侧决定；均匀起点时约一半一半。

**链换不了峰。** 要纠正比例，链必须靠噪声翻过中间的低密度区。两峰相距 $`d`$ 时，中点到峰顶的距离是 $`d/2`$，那里的 $`-\log p`$ 比峰顶高约 $`(d/2)^2/2=d^2/8`$。翻越一次的等待时间是 $`e^{d^2/8}`$ 量级，随距离的平方指数增长。

**代入数字。** 运行例子里 $`d^2=72`$，$`e^{72/8}=e^9\approx8100`$。沿对角线对连续时间过程做一维数值积分，从左下峰走到右上峰平均要约 4200 个时间单位，即 $`\delta=0.02`$ 下约 21 万步；反方向约 83 万步。§4.3 只走了 1000 步。两个方向的时间之比正好是 1:4，这就是权重 0.2 / 0.8 的体现：理论上链最终会收敛到正确比例，实际上等不到。

所以“每个峰各占多少质量”这类全局信息只编码在低密度区的 score 里，而那里恰好既学不准、又走不到。

### 5.4 解决：一列噪声水平，从大到小退火

加大噪声同时解决三个困难：

- **流形（5.1）：** $`p_\sigma`$ 是全空间上的密度。
- **低密度区（5.2）：** 带噪样本覆盖全空间，score 处处可学。
- **慢混合（5.3）：** 加噪后每团的方差是 $`1+\sigma^2`$，峰间的“坡高”从 $`d^2/8`$ 降到 $`d^2/\big(8(1+\sigma^2)\big)`$。运行例子里，$`\sigma=0.1`$ 时是 8.9，$`\sigma=2.15`$ 时是 1.6，$`\sigma=10`$ 时只有 0.09，两峰融成一团，链可以自由来回。

代价是 $`p_\sigma`$ 不是数据分布，所以还要把噪声逐级降回去。

NCSN（noise conditional score network）的做法是取一列等比递减的噪声水平

```math
\sigma_1>\sigma_2>\cdots>\sigma_L,\qquad \sigma_i/\sigma_{i+1}=\gamma>1,
```

$`\sigma_1`$ 大到 $`p_{\sigma_1}`$ 近似一个宽高斯，$`\sigma_L`$ 小到 $`p_{\sigma_L}\approx p_{\mathrm{data}}`$，然后：

**训练：一个网络学所有水平。** 网络 $`s_\theta(x,\sigma)`$ 以噪声水平为额外输入，每个水平用 §3 的去噪目标（$`a=1,b=\sigma`$，条件 score 为 $`-(x_u-x_0)/\sigma^2=-\epsilon/\sigma`$）：

```math
J_{\mathrm{DSM}}(\theta;\sigma)=\frac12\,\mathbb E_{x_0,\epsilon}\Big[\big\Vert s_\theta(x_0+\sigma\epsilon,\sigma)+\frac{\epsilon}{\sigma}\big\Vert^2\Big],
\qquad
\mathcal L(\theta)=\frac1L\sum_{i=1}^L\lambda(\sigma_i)\,J_{\mathrm{DSM}}(\theta;\sigma_i).
```

**权重 $`\lambda(\sigma)=\sigma^2`$ 的理由。** 标签 $`-\epsilon/\sigma`$ 的幅度是 $`1/\sigma`$ 量级，所以 $`J_{\mathrm{DSM}}(\theta;\sigma)`$ 是 $`1/\sigma^2`$ 量级；不加权的话 $`\sigma=0.01`$ 一项比 $`\sigma=1`$ 一项大一万倍，训练只顾最小的噪声。乘上 $`\sigma^2`$：

```math
\sigma^2\,J_{\mathrm{DSM}}(\theta;\sigma)=\frac12\,\mathbb E\Big[\big\Vert\sigma\,s_\theta(x_0+\sigma\epsilon,\sigma)+\epsilon\big\Vert^2\Big],
```

括号里是 $`\sigma s_\theta`$ 与 $`-\epsilon`$ 的差，两者都是单位量级，各水平的损失大小一致。令 $`\epsilon_\theta=-\sigma s_\theta`$，这一项就是 $`\tfrac12\mathbb E\Vert\epsilon_\theta-\epsilon\Vert^2`$：**预测噪声的均方误差。** 05 章 DDPM 的简化损失会从完全不同的起点（变分下界）走到同一个式子。

**采样：退火 Langevin 动力学**（annealed Langevin dynamics）。从 $`\sigma_1`$ 开始，每个水平跑 $`K`$ 步 Langevin，终点作为下一个水平的起点。第 $`i`$ 级的步长 $`\delta_i`$ 由最末一级的步长 $`\delta_L`$ 按方差比放大：

```math
x\leftarrow x+\delta_i\,s_\theta(x,\sigma_i)+\sqrt{2\delta_i}\,z,\qquad \delta_i=\delta_L\cdot\frac{\sigma_i^2}{\sigma_L^2}.
```

在大噪声下，链先决定“去哪个峰”，此时峰间畅通、比例正确。噪声减小后，链已身处高密度区，只需在局部细化，而局部的 score 是学得准的。前提是相邻两级重叠足够多：运行例子取 $`\gamma\approx1.67`$，每一级都有超过 83% 的样本落在下一级的 99% 区域内，其余的也离得不远，会被拉回来。

**步长 $`\delta_i\propto\sigma_i^2`$ 的理由。** $`p_{\sigma}`$ 的特征宽度是 $`\sigma`$，score 的量级是 $`1/\sigma`$。一步里漂移项的大小是 $`\delta/\sigma`$，噪声项的大小是 $`\sqrt{2\delta}`$。取 $`\delta=\kappa\,\sigma^2`$（$`\kappa`$ 是与 $`\sigma`$ 无关的常数），两者分别是 $`\kappa\,\sigma`$ 与 $`\sqrt{2\kappa}\,\sigma`$：每一步移动的距离都是当前噪声宽度的固定比例。下面的实验取 $`\sigma_L=0.1,\ \delta_L=10^{-3}`$，即 $`\kappa=0.1`$；到 $`\sigma_1=10`$ 这一级，步长是 $`10^{-3}\times10^4=10`$，而那里每团的方差是 101，一步把偏差收缩 $`10/101\approx10\%`$，100 步后起点的影响只剩 $`0.9^{100}\approx3\times10^{-5}`$。

![四幅采样结果。直接采样左下峰占 21.6%；单一水平 Langevin 占 48.6%；真实 score 的退火 Langevin 占 20.7%；学到的 score 的退火 Langevin 占 22.2%](../assets/book04-annealed-langevin.png)

上图各 2000 个样本，目标比例 20%，抽样误差约 0.9%。退火 Langevin 从 $`\sigma=10`$ 到 $`0.1`$ 共 10 级，每级 $`K=100`$ 步。左下峰占比：直接采样 21.6%，单一水平 Langevin 48.6%，退火加真实 score 20.7%，退火加 §5.2 训练的多尺度网络 22.2%。

### 5.5 代码：退火 Langevin

```python
def score_sigma(x, sigma):                       # p_σ 的 score：每团的方差从 1 变成 1+σ²
    mu = torch.tensor([[-3., -3.], [3., 3.]]); w = torch.tensor([0.2, 0.8])
    d = x[:, None] - mu
    r = torch.softmax(w.log() - (d ** 2).sum(-1) / (2 * (1 + sigma ** 2)), dim=1)   # r_k(x)
    return -(r[..., None] * d).sum(1) / (1 + sigma ** 2)

torch.manual_seed(0)
sigmas = torch.logspace(1, -1, 10)               # σ_1=10 → σ_L=0.1，等比
x = torch.rand(2000, 2) * 16 - 8
for sigma in sigmas:                             # 外层：噪声水平从大到小
    delta = 1e-3 * sigma ** 2 / sigmas[-1] ** 2  # δ_i = δ_L σ_i² / σ_L²，δ_L = 1e-3
    for k in range(100):                         # 内层：K 步 Langevin
        x = x + delta * score_sigma(x, sigma) + (2 * delta) ** 0.5 * torch.randn_like(x)
print((x.sum(1) < 0).float().mean())             # 0.2295
```

`score_sigma` 是 §1.3 的混合 score 公式（`r` 对应 $`r_k(x)`$），闭式来自“高斯卷高斯仍是高斯，方差相加”。左下峰比例从 0.50 回到 0.23。2000 条链的抽样误差约 0.01；把链数加到 20 万条，每级 100 步给出 0.216，每级 300 步给出 0.208。超出 0.20 的部分来自每级步数有限、链没有完全混合，步数越多越小。

### 5.6 设计取舍

- **$`\sigma_1`$ 取多大。** 要让最远的两个数据点之间能混合，$`\sigma_1`$ 应与训练数据两两之间的最大欧氏距离同量级（Song & Ermon 2020，Technique 1）。本章的例子里峰间距 8.5，取 $`\sigma_1=10`$。NCSN 原文在图像上取 $`\sigma_1=1`$，而 CIFAR-10 训练图像两两距离的中位数约为 18；Song & Ermon 2020 §3.1 据此判断这个取值太小，Langevin 链在第一级就难以在不同图像之间转移，样本多样性不足。
- **相邻水平的比值 $`\gamma`$。** 上一级的终点要落在下一级学得准的区域里，所以相邻的 $`p_{\sigma_i}`$ 要有足够重叠。高维下高斯的质量集中在半径 $`\sigma\sqrt D`$ 的薄壳上，壳厚只有 $`\sigma`$ 量级，维数越高相邻壳越难重叠，$`\gamma`$ 要越接近 1、级数 $`L`$ 越多（同上，Technique 2）。
- **为什么是等比。** 各级之间的“相对难度”只取决于比值 $`\sigma_i/\sigma_{i+1}`$；等比让每一级同样难。
- **终点的残余噪声。** 最后得到的是 $`p_{\sigma_L}`$ 的样本，带有标准差 $`\sigma_L`$ 的噪声。用 Tweedie 公式做最后一步去噪 $`x\leftarrow x+\sigma_L^2\,s_\theta(x,\sigma_L)`$ 即可去掉。Song & Ermon 2020 的算法 1 把它作为可选的末行，并在 §2.2 引 Jolicoeur-Martineau et al. 2020 的结果：这一步常常显著改善 FID。
- **成本。** NCSN 生成一张图要 $`L\times K=10\times100=1000`$ 次网络求值。

### 5.7 这一章把主线推进到了哪里

回到主线图。本章结束时已有：

- **概率路径**：一列分布 $`p_{\sigma_1},\ldots,p_{\sigma_L}`$，一端接近宽高斯，一端接近数据。
- **谁刻画路径**：每一级的 score $`\nabla\log p_{\sigma_i}`$，由一个共享网络给出。
- **怎么学**：去噪回归，最优解是条件期望。
- **怎么走**：每一级内跑 Langevin，级与级之间直接交接。

留下的缺口各有章节接手：

| 缺口 | 接手的章节 |
| --- | --- |
| 级与级之间只是“把上一级的终点当起点”，没有利用相邻两级分布之间的精确关系；每级要跑上百步 | [05 DDPM](05-ddpm.md)：把加噪写成马尔可夫链，推出逐级的反向转移，每级只走一步 |
| 噪声水平是手选的离散集合，步长靠调 | [06 SDE 统一视角](06-sde-probability-flow.md)：令级数趋于无穷，NCSN 与 DDPM 成为同一个 SDE 框架的两种离散化；并给出不带噪声的确定性走法 |
| 损失权重 $`\lambda(\sigma)`$、网络该输出 score 还是噪声还是干净数据 | [08 参数化、噪声日程与损失加权](08-parameterization-weighting.md) |
| 采样步数 | [09 采样器](09-samplers.md)、[15 轨迹蒸馏](15-trajectory-distillation.md) |

**推导起点：** 混合 score 公式 $`s=\sum_kr_k\nabla\log p_k`$（看权重如何消失）；标签幅度 $`\Vert\epsilon/\sigma\Vert\sim1/\sigma`$（定 $`\lambda(\sigma)`$ 与 $`\delta_i`$）。

## 6. 论文谱系与阅读指引

### 6.1 谱系

| 年份 | 论文 | 分级 | 面对的问题 | 关键想法 | 关键公式 | 留下的问题 |
| --- | --- | --- | --- | --- | --- | --- |
| 2005 | Hyvärinen，*Estimation of Non-Normalized Statistical Models by Score Matching* | 应读 | 未归一化模型 $`q(x;\theta)/Z(\theta)`$ 无法做最大似然 | 匹配对数据的对数梯度，$`Z`$ 自动消失；分部积分消去未知的数据 score | 式 (2) 定义目标，定理 1 式 (3) 给出 $`\mathbb E[\partial_i\psi_i+\tfrac12\psi_i^2]`$ | 迹项需要二阶导，高维下太贵 → Vincent 2011、切片 score matching |
| 2011 | Vincent，*A Connection Between Score Matching and Denoising Autoencoders* | 必读 | score matching 的二阶导代价；去噪自编码器缺少概率解释 | 改为匹配加噪分布的 score，回归目标换成条件核的 score，两者只差常数 | “Denoising Score Matching (DSM)” 小节：$`J_{\mathrm{ESM}q_\sigma}`$ 与 $`J_{\mathrm{DSM}q_\sigma}`$ 等价；DSM 目标 $`\tfrac12\mathbb E\Vert\psi(\tilde x;\theta)-(x-\tilde x)/\sigma^2\Vert^2`$ | 只用了一个小 $`\sigma`$，未用于生成 → NCSN |
| 2019 | Song & Ermon，*Generative Modeling by Estimating Gradients of the Data Distribution*（NCSN） | 必读 | score matching 加 Langevin 在图像上生成失败 | 诊断出流形、低密度区、慢混合三个原因；多噪声水平的条件 score 网络与退火 Langevin | §4.2 式 (5)(6) 训练目标，$`\lambda(\sigma)=\sigma^2`$；§4.3 算法 1 | 噪声水平与步长靠手调，高分辨率不稳，每张图 1000 次求值 → Song & Ermon 2020、DDPM、Score SDE |
| 2020 | Song & Ermon，*Improved Techniques for Training Score-Based Generative Models* | 应读 | NCSN 的配置在分辨率升高后失效（$`64^2`$ 人脸出现色偏，$`96^2`$ 以上结构全错） | 从理论分析给出五条配置规则：$`\sigma_1`$、等比 $`\gamma`$、$`s_\theta(x,\sigma)=s_\theta(x)/\sigma`$、步长、EMA | §3.1 命题 1 式 (3)（$`\sigma_1`$ 与样本间距）；§4 命题 3 式 (4)（选步数与步长） | 仍是离散水平加逐级 Langevin → [06 章](06-sde-probability-flow.md)的 Score SDE 统一并取代 |

同期的另一条线（Sohl-Dickstein 2015 → DDPM 2020）从变分下界出发得到同样的噪声回归，见 [05 章](05-ddpm.md)；两条线在 [06 章](06-sde-probability-flow.md)汇合。

“Tweedie 公式”的名字来自经验贝叶斯文献：Robbins（1956）最早发表这个公式，并把它归功于与 M. C. K. Tweedie 的通信；Efron（2011）以它为题讨论选择偏差。Vincent 2011 与 NCSN 原文都没有用这个名字；Song & Ermon 2020（§2.2）引 Efron 2011，把去噪末步称作 Tweedie's formula，此后它成为扩散文献里的通称。

### 6.2 必读：Vincent 2011

下面按小节标题定位。

- **先读：** “Explicit Score Matching (ESM)”“Implicit Score Matching (ISM)”两小节，对应本章 §2；然后读 “Denoising Score Matching (DSM)” 小节，对应本章 §3.4。附录是 ESM 与 DSM 等价的证明，与 §3.4 的证明逐行对应，读完本章后应能不看附录自己写出。
- **可先跳过：** 去噪自编码器与受限玻尔兹曼机能量函数的对应（“Linking Score Matching to the Denoising Autoencoder Objective”）。它是论文的原始动机，对理解扩散模型不是必需的。
- **读的时候留意：** 论文中 DSM 的目标对象是 Parzen 窗密度估计（经验分布卷高斯核）的 score。这就是 01 章“$`N`$ 个数据点各放一个高斯团”的边缘分布。
- **符号对照：**

| Vincent 2011 | 本章 |
| --- | --- |
| $`x`$，$`\tilde x`$ | $`x_0`$，$`x_u`$（$`a=1`$） |
| $`q_\sigma(\tilde x\mid x)`$，$`q_\sigma(\tilde x)`$ | $`p(x_u\mid x_0)`$，$`p_\sigma(x_u)`$ |
| $`\psi(\tilde x;\theta)`$ | $`s_\theta(x_u)`$ |
| $`(x-\tilde x)/\sigma^2`$ | $`-\epsilon/\sigma`$ |

### 6.3 必读：NCSN（arXiv:1907.05600）

- **先读 §2**（Score-based generative modeling）：§2.1 的式 (1) 是隐式 score matching 目标（本章 §2.2），式 (2) 是去噪 score matching（§3.4）；§2.2 的式 (4) 是 Langevin 更新（§4.1）。式 (3) 的切片 score matching 知道存在即可。
- **精读 §3**（Challenges）：§3.1 流形假设与图 1；§3.2.1 低密度区 score 不准与图 2；§3.2.2 混合慢与图 3。本章 §5.1–5.3 及后两张图是这一节在本章例子上的复现；读原文时对照图 2、图 3。
- **精读 §4**：§4.1 噪声水平的等比序列与条件网络；§4.2 式 (5)（单水平损失）与式 (6)（加权求和），以及选 $`\lambda(\sigma)=\sigma^2`$ 的那一段；§4.3 算法 1 与步长 $`\alpha_i=\epsilon\,\sigma_i^2/\sigma_L^2`$ 的信噪比论证（本章 §5.4“步长的理由”）。
- **可先跳过：** §5 实验细节、附录 A 的网络结构（RefineNet 加条件 instance normalization，已被 U-Net 加时间嵌入取代，见 [12 章](12-architectures.md)）。记住图像实验的配置即可：$`L=10`$，$`\sigma_1=1`$ 到 $`\sigma_{10}=0.01`$，每级 $`T=100`$ 步，$`\epsilon=2\times10^{-5}`$（论文的 $`T`$、$`\epsilon`$ 见下表）。
- **符号对照：**

| NCSN | 本章 |
| --- | --- |
| $`x`$，$`\tilde x`$，$`q_\sigma(\tilde x\mid x)`$ | $`x_0`$，$`x_u`$，$`p(x_u\mid x_0)`$ |
| $`s_\theta(\tilde x,\sigma)`$ | $`s_\theta(x_u,\sigma)`$ |
| 步长 $`\epsilon`$、$`\alpha_i=\epsilon\sigma_i^2/\sigma_L^2`$，更新 $`x+\tfrac{\alpha_i}{2}s_\theta+\sqrt{\alpha_i}\,z`$ | 步长 $`\delta_i=\alpha_i/2`$、$`\delta_L=\epsilon/2`$，更新 $`x+\delta_is_\theta+\sqrt{2\delta_i}\,z`$；本章的 $`\epsilon`$ 只表示加噪用的高斯噪声 |
| 每级步数 $`T`$ | $`K`$（$`T`$ 留给 05 章的扩散步数） |
| 单级损失 $`\ell(\theta;\sigma)`$ | $`J_{\mathrm{DSM}}(\theta;\sigma)`$（$`\ell`$ 在全书表示对数信噪比） |
| $`\sigma_1>\cdots>\sigma_L`$ | 相同 |

### 6.4 应读

- **Hyvärinen 2005**（JMLR 6:695–709）：读 §2 到定理 1（式 (1)–(4)）和附录里定理 1 的证明，就是本章 §2.2。§3.1 的高斯例子说明 score matching 估计在高斯族上与最大似然完全相同（本章练习 A）。记号：模型 score 写作 $`\psi(\xi;\theta)`$，数据 score 写作 $`\psi_x`$。
- **Song & Ermon 2020**（arXiv:2006.09011）：读 §3.1–3.3（Technique 1–3）和 §4（Technique 4），对应本章 §5.6；§5 的 Technique 5 是对参数做指数滑动平均。它的 Langevin 写法是 $`x+\alpha s+\sqrt{2\alpha}\,z`$（式 (1)），步长 $`\alpha`$ 就是本章的 $`\delta`$。

## 7. 练习

**练习 A（推导）：score matching 在高斯族上给出什么。** 一维数据，模型 $`s_\theta(x)=-(x-\mu)/v`$，参数 $`\theta=(\mu,v)`$。写出 $`J_{\mathrm{ISM}}`$ 并求最小点。

<details><summary>提示与答案</summary>

提示：$`s_\theta'=-1/v`$。

$`J_{\mathrm{ISM}}=-1/v+\mathbb E[(x-\mu)^2]/(2v^2)`$。

对 $`\mu`$：$`\mathbb E[(x-\mu)^2]`$ 在 $`\mu=\mathbb E[x]`$ 处最小。记此时的值为 $`V=\mathrm{Var}(x)`$。

对 $`v`$ 求导：$`1/v^2-V/v^3=0`$，得 $`v=V`$。

结果是样本均值与样本方差，与最大似然估计相同。推导没有假设数据是高斯：score matching 在高斯模型族里总是匹配前两阶矩。

</details>

**练习 B（推导）：两点数据的后验均值。** $`x_0\in\{-1,+1\}`$ 等概率，$`x_u=x_0+\sigma\epsilon`$。(1) 用贝叶斯公式直接求 $`\mathbb E[x_0\mid x_u]`$；(2) 求 $`\nabla\log p_\sigma(x_u)`$ 并用 Tweedie 公式核对。

<details><summary>提示与答案</summary>

提示：后验概率之比等于两个高斯核之比，指数里的平方项相消。

(1) 后验权重正比于 $`\exp(-(x_u\mp1)^2/(2\sigma^2))`$，约去公共因子后正比于 $`\exp(\pm x_u/\sigma^2)`$。

所以 $`\mathbb E[x_0\mid x_u]=\dfrac{e^{x_u/\sigma^2}-e^{-x_u/\sigma^2}}{e^{x_u/\sigma^2}+e^{-x_u/\sigma^2}}=\tanh(x_u/\sigma^2)`$。

(2) 由 §1.3 的混合公式，score 是两个成分 score $`-(x_u\mp1)/\sigma^2`$ 按同样的后验权重平均，等于 $`(\tanh(x_u/\sigma^2)-x_u)/\sigma^2`$。

代入 Tweedie：$`x_u+\sigma^2\cdot(\tanh(x_u/\sigma^2)-x_u)/\sigma^2=\tanh(x_u/\sigma^2)`$，一致。

</details>

**练习 C（推导）：高斯数据的 Tweedie。** $`x_0\sim\mathcal N(0,\tau^2)`$，$`x_u=x_0+\sigma\epsilon`$。求 $`\mathbb E[x_0\mid x_u]`$，解释 $`\sigma\to0`$ 与 $`\sigma\to\infty`$ 两个极限。

<details><summary>提示与答案</summary>

提示：$`x_u`$ 的边缘分布是 $`\mathcal N(0,\tau^2+\sigma^2)`$。

边缘 score 是 $`-x_u/(\tau^2+\sigma^2)`$。Tweedie 给出

$`\mathbb E[x_0\mid x_u]=x_u-\dfrac{\sigma^2}{\tau^2+\sigma^2}x_u=\dfrac{\tau^2}{\tau^2+\sigma^2}\,x_u`$。

$`\sigma\to0`$：系数趋于 1，观测几乎无噪声，直接相信 $`x_u`$。$`\sigma\to\infty`$：系数趋于 0，观测不含信息，退回先验均值 0。中间是按信噪比 $`\tau^2/\sigma^2`$ 向先验均值收缩，这正是 Wiener 滤波的增益。

</details>

**练习 D（反事实）：噪声系数写错。** 把 Langevin 更新里的 $`\sqrt{2\delta}`$ 误写成 $`\sqrt{\delta}`$。对 $`p=\mathcal N(0,1)`$，链的平稳方差是多少？生成的图像会呈现什么现象？

<details><summary>提示与答案</summary>

提示：§4.2 的不动点公式里令 $`c^2=\delta`$。

$`v_\infty=\delta/(2\delta-\delta^2)=1/(2-\delta)\approx1/2`$。

平稳分布的方差只有目标的一半：等价于从 $`p^2`$（重新归一化后）采样，分布被锐化。图像上表现为多样性下降、样本偏向高密度的“典型”模式。反过来，噪声系数偏大则方差偏大，样本带残余噪声。10 章的引导会有意利用“锐化”这一方向。

</details>

**练习 E（诊断）：比例不对。** 某人在两类数量比为 1:9 的数据上训练了单一小噪声水平的 score 网络，用 Langevin 从均匀噪声出发采样。每张生成图都清晰，但两类的比例接近 1:1。score 网络在数据附近的验证损失很低。问题出在哪里？加大 Langevin 步数能解决吗？

<details><summary>提示与答案</summary>

提示：§5.3。

问题不在网络，而在采样。两类在像素空间里是相距很远的峰，各自附近的 score 不含类别权重；链落入哪个峰由起点决定，之后几乎无法跨越低密度区。验证损失低只说明高密度区的 score 准，与此无关。

把步数加大到实际可行的范围没有用，换峰的等待时间随峰间距的平方指数增长（§5.3）。解决办法是多噪声水平加退火：在大噪声下两类融成一团，比例在那里被正确分配。

</details>

**练习 F（反事实）：不加权的多尺度损失。** 把 NCSN 目标里的 $`\lambda(\sigma)=\sigma^2`$ 换成 $`\lambda(\sigma)=1`$，噪声水平从 1 到 0.01。训练会怎样？对采样的哪个阶段影响最大？

<details><summary>提示与答案</summary>

提示：估计 $`J_{\mathrm{DSM}}(\theta;\sigma)`$ 在初始化附近的量级。

$`J_{\mathrm{DSM}}(\theta;\sigma)`$ 的量级是 $`D/(2\sigma^2)`$，$`\sigma=0.01`$ 的一项比 $`\sigma=1`$ 的一项大 $`10^4`$ 倍，梯度几乎全部来自最小的几个噪声水平。

大噪声水平的 score 学不好，而退火 Langevin 恰恰在大噪声阶段决定全局结构和模式比例。结果是局部纹理清晰、全局结构和多样性差。

</details>

**练习 G（推导）：换成 DDPM 的系数。** 取 $`a=\sqrt{\bar\alpha_t}`$、$`b=\sqrt{1-\bar\alpha_t}`$，带噪变量按 05 章的离散记号写成 $`x_t`$，边缘分布写成 $`q_t`$。用 $`\mathbb E[\epsilon\mid x_t]`$ 写出 score 和 $`\mathbb E[x_0\mid x_t]`$。

<details><summary>提示与答案</summary>

提示：直接代入 §3.3 的两个式子。

$`\nabla\log q_t(x_t)=-\mathbb E[\epsilon\mid x_t]/\sqrt{1-\bar\alpha_t}`$。

$`\mathbb E[x_0\mid x_t]=\big(x_t-\sqrt{1-\bar\alpha_t}\,\mathbb E[\epsilon\mid x_t]\big)/\sqrt{\bar\alpha_t}`$。

第二式就是把 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ 两边取条件期望再解出来。05 章把 $`\mathbb E[\epsilon\mid x_t]`$ 换成网络 $`\epsilon_\theta(x_t,t)`$。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`p=q/Z`$，取对数再对 $`x`$ 求梯度 | score 不含 $`Z`$；高斯的 score 是 $`-(x-\mu)/\sigma^2`$；混合的 score 是成分 score 的后验加权平均 |
| 展开 $`\tfrac12\int p\,(s_\theta-(\log p)')^2dx`$，交叉项用 $`p(\log p)'=p'`$ | 分部积分 → $`\mathbb E[\mathrm{tr}(\nabla s_\theta)+\tfrac12\Vert s_\theta\Vert^2]+\text{常数}`$；迹项要 $`D`$ 次反传 |
| $`p_u(x_u)=\int p_{\mathrm{data}}(x_0)\,\mathcal N(x_u;a x_0,b^2I)\,dx_0`$，对 $`x_u`$ 求梯度、除以 $`p_u`$ | $`\nabla\log p_u=\mathbb E[\nabla\log p(x_u\mid x_0)\mid x_u]`$ → Tweedie：$`\mathbb E[x_0\mid x_u]=(x_u+b^2\nabla\log p_u)/a`$，$`\nabla\log p_u=-\mathbb E[\epsilon\mid x_u]/b`$ |
| 展开 $`J_{\mathrm{ESM}}`$ 与 $`J_{\mathrm{DSM}}`$ 的平方，比较交叉项 | 两者只差常数；等价说法：均方回归的最优解是标签的条件均值 |
| 对 $`\mathcal N(0,1)`$：$`x'=(1-\delta)x+c\,z`$，写方差递推 | $`c^2=2\delta`$；有限步长的平稳方差 $`1/(1-\delta/2)`$；一般情形 $`p\,s=\nabla p`$ 使漂移流与扩散流相消 |
| 在某个峰附近 $`r_k\approx1`$ | 权重从 score 里消失 → Langevin 采不对峰间比例；损失按 $`p`$ 加权 → 低密度区学不准 |
| 标签 $`-\epsilon/\sigma`$ 的幅度 $`\sim1/\sigma`$ | $`\lambda(\sigma)=\sigma^2`$ 使损失变成噪声预测的均方误差；步长 $`\delta_i\propto\sigma_i^2`$ |

## 一段话总结

score $`\nabla_x\log p`$ 是不含归一化常数的分布描述。它可以只用样本来学：score matching 用分部积分消去未知的数据 score，但要算 Jacobian 的迹；去噪 score matching 改学加噪分布的 score，回归标签是高斯核的 score $`-\epsilon/b`$，其条件均值恰是边缘 score，于是训练只是一次带噪标签的均方回归。同一个条件期望给出 Tweedie 公式：score、后验均值 $`\mathbb E[x_0\mid x_u]`$、后验噪声 $`\mathbb E[\epsilon\mid x_u]`$ 三者线性互换，最优去噪器就是后验均值。有了 score，Langevin 动力学用“梯度上升加 $`\sqrt{2\delta}`$ 噪声”采样。只用一个小噪声水平会失败：低密度区 score 学不准，峰之间的权重不在局部 score 里、链也翻不过去。NCSN 用一列从大到小的噪声水平同时训练、逐级退火采样，缓解了这两个问题，也第一次给出了“从噪声到数据的一列分布，由 score 刻画”这条路径。05 章把这列分布组织成马尔可夫链，06 章把它连续化。

## 延伸

- **切片 score matching。** 用随机投影 $`v^\top\nabla s_\theta v`$ 估计迹，保留“学的是未加噪分布的 score”这一性质，代价是二阶导。Song et al., [arXiv:1905.07088](https://arxiv.org/abs/1905.07088)。
- **Tweedie 的二阶版本。** 对 §3.2 的恒等式再求一次导，可得后验协方差 $`\mathrm{Cov}(x_0\mid x_u)=\tfrac{b^2}{a^2}\big(I+b^2\nabla^2\log p_u(x_u)\big)`$：score 的 Jacobian 给出去噪的不确定度。
- **本仓库的延伸阅读。** [扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)在连续时间的高斯路径上重做本章 §3 的换算，并接到概率流 ODE；旧版[扩散章](../chapters/_archive/02-diffusion.md)有二维 DDPM 实验，可在学完 05 章后运行。

## 来源

六张图由 `scripts/figures/book04_figures.py` 生成（CPU，固定种子，约 10 秒）；§3.4、§4.1、§5.2、§5.4 的实测数字是该脚本的打印结果，代码块注释里的数字是该代码块在同一环境（PyTorch CPU，种子 0）的输出。

- A. Hyvärinen, *Estimation of Non-Normalized Statistical Models by Score Matching*, JMLR 6:695–709, 2005，[PDF](https://www.jmlr.org/papers/volume6/hyvarinen05a/hyvarinen05a.pdf)。§2 式 (1)–(4)、定理 1。
- P. Vincent, *A Connection Between Score Matching and Denoising Autoencoders*, Neural Computation 23(7):1661–1674, 2011，[DOI 10.1162/NECO_a_00142](https://doi.org/10.1162/NECO_a_00142)。
- Y. Song & S. Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution*, NeurIPS 2019，[arXiv:1907.05600](https://arxiv.org/abs/1907.05600)。§2 式 (1)(2)(4)，§3，§4 式 (5)(6) 与算法 1。
- Y. Song & S. Ermon, *Improved Techniques for Training Score-Based Generative Models*, NeurIPS 2020，[arXiv:2006.09011](https://arxiv.org/abs/2006.09011)。§2.2（去噪末步），§3 Technique 1–3，§4 Technique 4，算法 1。
- Y. Song, S. Garg, J. Shi & S. Ermon, *Sliced Score Matching*, UAI 2019，[arXiv:1905.07088](https://arxiv.org/abs/1905.07088)。
- H. Robbins, *An Empirical Bayes Approach to Statistics*, Proc. Third Berkeley Symposium on Mathematical Statistics and Probability, vol. 1, 157–163, 1956。
- A. Jolicoeur-Martineau, R. Piché-Taillefer, R. Tachet des Combes & I. Mitliagkas, *Adversarial Score Matching and Improved Sampling for Image Generation*, 2020，[arXiv:2009.05475](https://arxiv.org/abs/2009.05475)。
- B. Efron, *Tweedie's Formula and Selection Bias*, JASA 106(496):1602–1614, 2011，[DOI 10.1198/jasa.2011.tm11181](https://doi.org/10.1198/jasa.2011.tm11181)。

下一章：[05 DDPM](05-ddpm.md)。
