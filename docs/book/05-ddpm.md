# 05 · DDPM：离散时间扩散的定义、训练与采样

**先修：** [01 概率工具](01-probability-tools.md)（高斯线性组合、一步加噪闭式）；[02 似然模型](02-likelihood-models.md)（ELBO 与 Jensen 不等式）；[04 Score 与 Langevin 动力学](04-score-langevin.md)（score、去噪 score matching、Tweedie 公式）。用到的每条结论在第一次出现时重述一遍。符号见[符号表](../notation.md)：$`t\in\{1,\ldots,T\}`$，$`t=0`$ 是干净数据，$`t`$ 越大噪声越多。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 后验 $`q(x_{t-1}\mid x_t,x_0)`$ 是高斯，均值是 $`x_0`$ 与 $`x_t`$ 两个估计的精度加权插值，方差 $`\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t`$ | 本章 ELBO 与采样；[09 采样器](09-samplers.md)的 DDIM 把这个后验换成一族非马尔可夫后验 |
| 扩散 ELBO 拆成 $`L_T+\sum_{t\ge2}L_{t-1}+L_0`$，每一项是两个高斯之间的 KL | [06 SDE 统一视角](06-sde-probability-flow.md)的连续时间 ELBO；[14 评价](14-evaluation.md)的似然指标 |
| ε 参数化下 $`L_{t-1}`$ 等于带权噪声 MSE，权重 $`\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}`$；丢掉权重得到 $`L_{\mathrm{simple}}`$ | [08 参数化与损失加权](08-parameterization-weighting.md)把“丢权重”一般化成加权族 |
| $`\epsilon_\theta`$、score、$`\hat x_0`$ 三者线性互换：$`s_\theta=-\epsilon_\theta/\sqrt{1-\bar\alpha_t}`$ | 06 章反向 SDE；[10 引导](10-conditioning-guidance.md)对 score 做加法；[21 Score distillation](21-score-distillation.md) |
| 祖先采样：$`x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta\big)+\sigma_t z`$，以及反向方差落在 $`[\tilde\beta_t,\beta_t]`$ 的原因 | 09 章所有采样器的基线；06 章把它认作反向 SDE 的离散化 |

## 先用大白话说一遍

往一张照片上撒噪点，一次撒满，照片就找不回来了。分成一千次、每次只撒一点，“倒退一次”就简单得多：前后两张图几乎一样，只差一层薄薄的噪点。

DDPM 就练习这个倒退动作。训练时，随便挑一张照片和一个噪声强度，把噪点混进去，让网络猜混进去的是什么。噪点是我们自己撒的，标准答案现成。

生成时，从一张纯噪点图开始：猜噪点，减掉一小部分，补一点新噪点，再猜。每次只减一小部分，是因为噪点很重时网络只能猜出“许多可能照片的平均”，一步减完会得到一张糊图；走一小步再重猜，答案才逐渐具体。

本章要回答：猜噪点为什么等于在学习整个数据分布？从“让真实照片在模型眼里尽量可能出现”这个目标出发，把它拆到每一步，剩下的正是猜噪点，只是各步轻重不同。

## 1. 动机：把一次困难的生成拆成许多次容易的去噪

[04 章](04-score-langevin.md)留下两个结论和一个缺口。结论一：给数据加高斯噪声后，带噪分布的 score 可以用去噪回归学到。结论二：有了多个噪声水平上的 score，可以用退火 Langevin 动力学从大噪声走到小噪声来采样。缺口：Langevin 采样在每个噪声水平上要迭代多步，步长与步数靠手调，也没有一个统一的目标函数告诉我们“模型离数据分布还差多少”。

DDPM（Denoising Diffusion Probabilistic Models）用一个潜变量模型补上这个缺口：

- **正向过程** $`q`$：固定的马尔可夫链，$`T`$ 步小高斯噪声把数据变成标准高斯。它没有可学参数。
- **反向过程** $`p_\theta`$：从标准高斯出发的马尔可夫链，每一步是一个均值由网络给出的高斯。
- **训练目标**：负对数似然的变分上界（即 ELBO 取负号，本章沿用习惯仍称 ELBO）。它恰好拆成 $`T`$ 个“在噪声水平 $`t`$ 上去噪”的回归问题。
- **采样**：每个噪声水平只走一步，$`T`$ 次网络调用。

在全书主线图里，本章填的是这几格：

```text
概率路径 p_t   ：VP 正向过程的边缘 q_t(x_t)，离散时间 t=1..T
由谁刻画       ：score（经由噪声预测 ε_θ 表达）
怎么学         ：去噪回归，来自 ELBO
怎么走         ：祖先采样（每步一个高斯转移）
```

[06 章](06-sde-probability-flow.md)让 $`T\to\infty`$，把这条链认作一个 SDE；[07 章](07-flow-matching.md)换成速度场刻画同一类路径；[08 章](08-parameterization-weighting.md)系统比较 ε、$`x_0`$、v 等预测目标；[09 章](09-samplers.md)把 $`T`$ 次调用压到几十次。

全章的二维例子用同一份设定：数据是半径 2 的圆上八个高斯团（各团标准差 0.08），噪声日程是 $`T=100`$、$`\beta_t`$ 从 $`10^{-4}`$ 线性增到 $`0.1`$ 的 toy 日程；图像上的标准设定（DDPM 论文的 $`T=1000`$，$`\beta_t`$ 从 $`10^{-4}`$ 线性增到 $`0.02`$，下文称 DDPM 日程）只在 §6.4 的权重图和 §8 的方差、日程图里使用。正文里出现的具体步数（如 $`t=30`$）凡未注明 $`T=1000`$ 的，都指 toy 日程。

## 2. 正向过程

### 2.1 定义与一步闭式

正向过程是一条马尔可夫链，每步把上一步缩小一点、加一点高斯噪声：

```math
q(x_t\mid x_{t-1})=\mathcal N\big(x_t;\ \sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big),\qquad \alpha_t=1-\beta_t,\qquad
q(x_{1:T}\mid x_0)=\prod_{t=1}^T q(x_t\mid x_{t-1}).
```

$`\beta_t\in(0,1)`$ 是第 $`t`$ 步加入的噪声方差，事先定好，整列 $`\beta_1,\ldots,\beta_T`$ 叫**噪声日程**（noise schedule）。先乘 $`\sqrt{\alpha_t}`$ 再加噪，是为了让尺度不膨胀：若 $`x_{t-1}`$ 方差为 1，则 $`x_t`$ 的方差是 $`\alpha_t+\beta_t=1`$。这类路径因此叫 VP（variance preserving，保方差）。

训练需要直接得到任意 $`t`$ 的 $`x_t`$，一步步模拟太慢，所以把 $`t`$ 步合成一步。先合两步，$`\epsilon_1,\epsilon_2`$ 是两步各自新加的标准高斯：

```math
x_2=\sqrt{\alpha_2}\big(\sqrt{\alpha_1}x_0+\sqrt{\beta_1}\epsilon_1\big)+\sqrt{\beta_2}\epsilon_2
=\sqrt{\alpha_1\alpha_2}\,x_0+\underbrace{\sqrt{\alpha_2\beta_1}\,\epsilon_1+\sqrt{\beta_2}\,\epsilon_2}_{\text{方差 }\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_1\alpha_2}.
```

独立高斯之和仍是高斯，方差相加，所以两份噪声合成一份。信号系数连乘，噪声方差是“1 减去连乘积”；重复 $`t`$ 次（[01 章](01-probability-tools.md)的归纳）得到：

```math
q(x_t\mid x_0)=\mathcal N\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big),\qquad
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal N(0,I),\qquad \bar\alpha_t=\prod_{s=1}^t\alpha_s .
```

这里的 $`\epsilon`$ 是 $`t`$ 步累计的噪声，与单步新加的 $`\epsilon_t`$ 是两个量；网络后面要猜的是累计的 $`\epsilon`$。

**贯穿全章的手算例子。** 取一维、两步：$`\beta_1=0.5`$、$`\beta_2=0.2`$，于是 $`\alpha_2=0.8`$，$`\bar\alpha_1=0.5`$，$`\bar\alpha_2=0.5\times0.8=0.4`$。数据 $`x_0=1`$，累计噪声抽到 $`\epsilon=1`$，则 $`x_2=\sqrt{0.4}\times1+\sqrt{0.6}\times1=0.632+0.775=1.407`$。后面推出的每个公式都在这组数上算一遍（这里的 $`\beta`$ 特意取大，便于看清数字）。

一步闭式有三个用处：训练时任意 $`t`$ 的 $`x_t`$ 一行代码构造出来；$`\bar\alpha_T\approx0`$ 时 $`x_T`$ 接近 $`\mathcal N(0,I)`$，生成可以从标准高斯出发；$`\epsilon`$ 是我们自己采的，可以当回归目标。

![二维八高斯数据在 t=0、5、15、30、100 五个时刻的正向加噪结果：t=5 时八个团略微变胖，t=15 时相邻团开始接触，t=30 时团已混在一起但仍能看出环形，t=100 时与标准高斯无法区分](../assets/book05-forward.png)

图中同一批数据点配同一份噪声，只改变 $`t`$。颜色标记每个点来自哪个模式，虚线圆的半径是 $`2\sqrt{\bar\alpha_t}`$，即模式中心被缩到的位置。toy 日程下 $`t=30`$ 时信噪比 $`S_t=\bar\alpha_t/(1-\bar\alpha_t)=1.8`$，颜色已经大面积交叠：看到一个 $`x_{30}`$，无法确定它来自哪个模式。这个“一个 $`x_t`$ 对应多个可能的 $`x_0`$”的事实贯穿后面所有推导。

### 2.2 两个要分清的分布

- **条件分布** $`q(x_t\mid x_0)`$：固定一个数据点后的分布，是高斯，闭式已知。
- **边缘分布** $`q_t(x_t)=\int q(x_0)\,q(x_t\mid x_0)\,dx_0`$：对所有数据点平均后的分布，是高斯混合（上图每一格的整体形状），没有闭式。

主线图里的概率路径 $`p_t`$ 指的是边缘 $`q_t`$。生成要沿这条边缘路径倒着走，可我们能写出闭式的只有条件分布。本章的全部技巧在于：**训练目标只需要条件分布就能写出来，而它的最优解自动对应边缘分布。**

## 3. 后验 $`q(x_{t-1}\mid x_t,x_0)`$

### 3.1 问题

生成要从 $`x_t`$ 倒退一步到 $`x_{t-1}`$。真实的反向条件 $`q(x_{t-1}\mid x_t)`$ 由贝叶斯公式给出：

```math
q(x_{t-1}\mid x_t)=\frac{q(x_t\mid x_{t-1})\,q_{t-1}(x_{t-1})}{q_t(x_t)} ,
```

其中出现了边缘 $`q_{t-1}`$ 和 $`q_t`$，它们要对整个数据分布积分，算不出来。但如果**额外告诉我们 $`x_0`$**，边缘就换成了条件分布 $`q(x_{t-1}\mid x_0)`$，一切都是高斯，可以算到底。这个带 $`x_0`$ 的后验是训练时的“标准答案”：训练时 $`x_0`$ 已知，我们让模型的反向一步去逼近它。

### 3.2 直觉：两个高斯相乘

已知 $`x_0`$ 和 $`x_t`$，对中间的 $`x_{t-1}`$ 有两条独立的信息：

- 从 $`x_0`$ 往前推：$`x_{t-1}\sim\mathcal N\big(\sqrt{\bar\alpha_{t-1}}\,x_0,\ (1-\bar\alpha_{t-1})I\big)`$。
- 从 $`x_t`$ 往回推：$`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t`$（$`\epsilon_t`$ 是这一步新加的噪声），解出 $`x_{t-1}=x_t/\sqrt{\alpha_t}-\sqrt{\beta_t/\alpha_t}\,\epsilon_t`$，即 $`x_{t-1}`$ 大约在 $`x_t/\sqrt{\alpha_t}`$ 附近，方差 $`\beta_t/\alpha_t`$。

两条信息合并，就是把两个高斯密度相乘。高斯相乘的规则是：**精度（方差的倒数）相加，均值按精度加权平均**。就像用两把精度不同的尺子量同一个长度，合并后的读数偏向更准的那把，误差比任何一把都小。所以后验比两者都窄，均值落在两个估计之间。

![一维示意。左（t=5）：由 x0 预测的高斯与由 xt 回推的高斯同样窄，后验均值落在两者中间偏 xt 一侧，x0 一侧权重 0.39。中（t=60）：由 x0 预测的高斯很宽，后验几乎与 xt 回推的高斯重合，x0 权重 0.07。右：x0 一侧权重随 t 增大从 0.9 降到 0.1 以下，方差比从 0.1 升到 1](../assets/book05-posterior.png)

图用 toy 日程，三条曲线依次是两条信息和它们相乘归一化后的后验。右格的“$`x_0`$ 一侧权重”就是下面推出的 $`w_t=\beta_t/(1-\bar\alpha_t)`$。

### 3.3 推导：配方

目标是把 §3.2 的直觉变成 $`\tilde\mu_t`$（后验均值）和 $`\tilde\beta_t`$（后验方差）的显式公式。办法是配方：把指数整理成 $`x_{t-1}`$ 的二次式，再读出均值和方差。

**第一步，贝叶斯公式加马尔可夫性。** 在给定 $`x_0`$ 的条件下对 $`x_{t-1}`$ 和 $`x_t`$ 用贝叶斯公式：

```math
q(x_{t-1}\mid x_t,x_0)=\frac{q(x_t\mid x_{t-1},x_0)\,q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}
=\frac{q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)} .
```

第二个等号用马尔可夫性：知道 $`x_{t-1}`$ 后，$`x_t`$ 只依赖这一步新加的噪声，与 $`x_0`$ 无关。分母不含 $`x_{t-1}`$，作为 $`x_{t-1}`$ 的函数它只是归一化常数。

**第二步，写出指数。** 分子两个因子都是已知高斯（§2.1）。取对数，只保留含 $`x_{t-1}`$ 的项：

```math
\log q(x_{t-1}\mid x_t,x_0)=-\frac{\Vert x_t-\sqrt{\alpha_t}\,x_{t-1}\Vert^2}{2\beta_t}-\frac{\Vert x_{t-1}-\sqrt{\bar\alpha_{t-1}}\,x_0\Vert^2}{2(1-\bar\alpha_{t-1})}+\text{常数}.
```

**第三步，展开平方，按 $`x_{t-1}`$ 的二次项和一次项整理。** 两个平方各自按 $`\Vert a-b\Vert^2=\Vert a\Vert^2-2a^\top b+\Vert b\Vert^2`$ 展开：第一个给出 $`\frac{\alpha_t}{\beta_t}\Vert x_{t-1}\Vert^2-\frac{2\sqrt{\alpha_t}}{\beta_t}x_t^\top x_{t-1}`$，第二个给出 $`\frac{1}{1-\bar\alpha_{t-1}}\Vert x_{t-1}\Vert^2-\frac{2\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0^\top x_{t-1}`$，不含 $`x_{t-1}`$ 的项并入常数。合并同类项：

```math
\log q(x_{t-1}\mid x_t,x_0)=-\frac12\Bigg[\underbrace{\Big(\frac{\alpha_t}{\beta_t}+\frac{1}{1-\bar\alpha_{t-1}}\Big)}_{\text{精度 }\kappa}\Vert x_{t-1}\Vert^2-2\underbrace{\Big(\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0\Big)}_{\text{一次项系数 }h}{}^{\!\top}x_{t-1}\Bigg]+\text{常数}.
```

**第四步，对照高斯的标准形。** 高斯 $`\mathcal N(\mu,\kappa^{-1}I)`$ 的对数密度是 $`-\frac{\kappa}{2}\Vert x-\mu\Vert^2+\text{常数}=-\frac12\big[\kappa\Vert x\Vert^2-2(\kappa\mu)^\top x\big]+\text{常数}`$（$`\kappa`$ 是精度，即方差的倒数，本节局部使用）。上一步的指数是 $`x_{t-1}`$ 的二次函数且二次项系数为负，所以后验是高斯；对照二次项与一次项得方差 $`=1/\kappa`$，均值 $`=h/\kappa`$。

**第五步，化简精度。** 通分，并用 $`\alpha_t(1-\bar\alpha_{t-1})+\beta_t=\alpha_t-\bar\alpha_t+1-\alpha_t=1-\bar\alpha_t`$（其中 $`\alpha_t\bar\alpha_{t-1}=\bar\alpha_t`$，$`\beta_t=1-\alpha_t`$）：

```math
\kappa=\frac{\alpha_t(1-\bar\alpha_{t-1})+\beta_t}{\beta_t(1-\bar\alpha_{t-1})}=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}
\quad\Longrightarrow\quad
\tilde\beta_t:=\frac1\kappa=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t .
```

**第六步，均值。** $`\tilde\mu_t=h/\kappa=\tilde\beta_t\,h`$。把 $`\tilde\beta_t`$ 乘进 $`h`$ 的两项，$`x_0`$ 一项里 $`(1-\bar\alpha_{t-1})`$ 约掉，$`x_t`$ 一项里 $`\beta_t`$ 约掉：

```math
\tilde\mu_t(x_t,x_0)=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0+\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t .
```

结论：

```math
q(x_{t-1}\mid x_t,x_0)=\mathcal N\big(x_{t-1};\ \tilde\mu_t(x_t,x_0),\ \tilde\beta_t I\big).
```

**写成插值。** 把均值改写成 §3.2 两个估计的加权平均，权重相加为 1：

```math
\tilde\mu_t=\underbrace{\frac{\beta_t}{1-\bar\alpha_t}}_{w_t}\cdot\underbrace{\sqrt{\bar\alpha_{t-1}}\,x_0}_{\text{由 }x_0\text{ 预测}}+\underbrace{\frac{\alpha_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}}_{1-w_t}\cdot\underbrace{\frac{x_t}{\sqrt{\alpha_t}}}_{\text{由 }x_t\text{ 回推}} ,
\qquad w_t+(1-w_t)=\frac{\beta_t+\alpha_t-\bar\alpha_t}{1-\bar\alpha_t}=1 .
```

**手算一遍。** 用 §2.1 的数字，$`t=2`$，求 $`x_1`$ 的后验。

| | 估计位置 | 方差 | 精度 | 权重 |
| --- | --- | --- | --- | --- |
| $`x_0`$ 往前推 | $`\sqrt{0.5}\times1=0.707`$ | $`1-\bar\alpha_1=0.5`$ | 2 | $`2/6=1/3`$ |
| $`x_2`$ 往回推 | $`1.407/\sqrt{0.8}=1.573`$ | $`\beta_2/\alpha_2=0.25`$ | 4 | $`4/6=2/3`$ |
| 后验 | $`\tfrac13(0.707)+\tfrac23(1.573)=1.284`$ | $`1/6=0.167`$ | $`2+4=6`$ | |

公式给出同样的数：$`w_2=\beta_2/(1-\bar\alpha_2)=0.2/0.6=1/3`$，$`\tilde\beta_2=\frac{0.5}{0.6}\times0.2=0.167`$。

**直觉：** 谁更准就听谁的。$`t`$ 小时 $`x_0`$ 一侧的估计极准（$`1-\bar\alpha_{t-1}`$ 很小），后验贴着 $`x_0`$；$`t`$ 大时 $`x_0`$ 一侧的估计方差接近 1，而 $`x_t`$ 回推的方差只有 $`\beta_t/\alpha_t`$，后验贴着 $`x_t`$。后验方差 $`\tilde\beta_t\lt\beta_t`$：多知道一个 $`x_0`$，不确定性只会减少。

**端点。** $`t=1`$ 时 $`\bar\alpha_0=1`$，$`\tilde\beta_1=0`$，$`\tilde\mu_1=x_0`$：这一步要求的就是 $`x_0`$ 自己，而它已知。

### 3.4 代码：后验的均值与方差

从 $`x_0`$ 正向采 $`(x_{t-1},x_t)`$（toy 日程，$`t=30`$），看残差 $`x_{t-1}-\tilde\mu_t(x_t,x_0)`$ 的均值为 0、方差为 $`\tilde\beta_t`$、与 $`x_t`$ 不相关：

```python
import torch
T = 100
beta = torch.linspace(1e-4, 0.1, T)                 # beta[k] 是 β_t，k = t-1
alpha, abar = 1 - beta, (1 - beta).cumprod(0)       # α_t, ᾱ_t
k, x0, g = 29, 1.5, torch.Generator().manual_seed(0)           # t = 30
x_prev = abar[k-1].sqrt() * x0 + (1 - abar[k-1]).sqrt() * torch.randn(10**6, generator=g)  # x_{t-1} ~ q(·|x_0)
x_t = alpha[k].sqrt() * x_prev + beta[k].sqrt() * torch.randn(10**6, generator=g)          # x_t ~ q(·|x_{t-1})
w = beta[k] / (1 - abar[k])                                                 # x_0 一侧权重 w_t
mu = w * abar[k-1].sqrt() * x0 + (1 - w) * x_t / alpha[k].sqrt()            # 后验均值 μ̃_t
beta_tilde = beta[k] * (1 - abar[k-1]) / (1 - abar[k])                      # 后验方差 β̃_t
r = x_prev - mu
print(r.mean().item(), r.var().item(), beta_tilde.item(), torch.corrcoef(torch.stack((r, x_t)))[0, 1].item())
# 8.0e-06 0.027783 0.027785 0.00067
```

残差方差 0.027783 对上 $`\tilde\beta_{30}=0.027785`$，与 $`x_t`$ 的相关系数为 0：$`\tilde\mu_t`$ 用尽了 $`x_t`$ 里的信息。

## 4. 反向过程与它的高斯假设

### 4.1 模型

反向过程从标准高斯出发，每一步是一个高斯转移：

```math
p(x_T)=\mathcal N(0,I),\qquad
p_\theta(x_{t-1}\mid x_t)=\mathcal N\big(x_{t-1};\ \mu_\theta(x_t,t),\ \sigma_t^2 I\big),\qquad
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
```

均值 $`\mu_\theta`$ 由网络给出（同一个网络，$`t`$ 作为输入）；方差 $`\sigma_t^2`$ 在 DDPM 里是不学的常数，取值留到 §7.3。模型对数据的密度是把中间变量积掉：$`p_\theta(x_0)=\int p_\theta(x_{0:T})\,dx_{1:T}`$。这是一个潜变量模型，潜变量 $`x_{1:T}`$ 与数据同维；与 [02 章](02-likelihood-models.md)的 VAE 相比，“编码器”$`q(x_{1:T}\mid x_0)`$ 是固定的加噪过程，只有“解码器”$`p_\theta`$ 要学。

### 4.2 为什么一个高斯就够

§3 的后验知道 $`x_0`$，所以是高斯。生成时 $`x_0`$ 未知，真实的反向条件 $`q(x_{t-1}\mid x_t)`$ 是对所有可能的 $`x_0`$ 平均后的结果，可以是多峰的。DDPM 敢用单个高斯去拟合它，靠的是**每步噪声很小**。下面说明为什么，并顺便读出均值。

出发点是 §3.1 的贝叶斯公式，去掉与 $`x_{t-1}`$ 无关的分母：$`q(x_{t-1}\mid x_t)\propto q(x_t\mid x_{t-1})\,q_{t-1}(x_{t-1})`$。

**第一个因子是窄高斯。** 把 $`q(x_t\mid x_{t-1})\propto\exp\big(-\Vert x_t-\sqrt{\alpha_t}x_{t-1}\Vert^2/(2\beta_t)\big)`$ 看成 $`x_{t-1}`$ 的函数，提出 $`\sqrt{\alpha_t}`$：它正比于 $`\exp\big(-\Vert x_{t-1}-m\Vert^2/(2v)\big)`$，中心 $`m=x_t/\sqrt{\alpha_t}`$，方差 $`v=\beta_t/\alpha_t`$。

**第二个因子的对数在窄窗口内近似是直线。** 任何光滑曲线放大到足够小的一段都像直线。窗口宽度只有 $`\sqrt v`$，在窗口内对 $`\log q_{t-1}`$ 做一阶展开：$`\log q_{t-1}(x_{t-1})\approx\log q_{t-1}(x_t)+g^\top(x_{t-1}-x_t)`$，$`g=\nabla\log q_{t-1}(x_t)`$。

**相乘后配方。** 指数是 $`-\Vert x_{t-1}-m\Vert^2/(2v)+g^\top x_{t-1}`$。展开验证 $`-\Vert x-m\Vert^2/(2v)+g^\top x=-\Vert x-(m+vg)\Vert^2/(2v)+\text{常数}`$：两边 $`x`$ 的二次项都是 $`-\Vert x\Vert^2/(2v)`$，一次项都是 $`(m/v+g)^\top x`$。所以乘积仍是高斯，方差不变（$`v`$），均值平移 $`vg`$。

保留到 $`\beta_t`$ 的一阶：$`v=\beta_t/\alpha_t\approx\beta_t`$，相邻两步的边缘几乎相同，$`g\approx\nabla\log q_t(x_t)`$。于是

```math
q(x_{t-1}\mid x_t)\approx\mathcal N\big(x_{t-1};\ x_t/\sqrt{\alpha_t}+\beta_t\nabla\log q_t(x_t),\ \beta_t I\big)\qquad(\beta_t\ \text{小}).
```

均值分两部分：$`x_t/\sqrt{\alpha_t}`$ 撤销正向的缩小，$`\beta_t\nabla\log q_t`$ 朝高密度方向挪一小步。§6.3 会看到 DDPM 的反向均值正是这个形式。

**用数字看“小”的含义。** 数据取 $`\mathcal N(0,1)`$，则每个 $`q_t`$ 都是 $`\mathcal N(0,1)`$，score 是 $`-x_t`$，精确的反向均值是 $`\sqrt{\alpha_t}\,x_t`$（两个单位方差变量的协方差为 $`\sqrt{\alpha_t}`$）。近似式给出 $`(1/\sqrt{\alpha_t}-\beta_t)x_t`$。$`\beta_t=0.01`$ 时两个系数是 0.9950 和 0.9950；$`\beta_t=0.6`$ 时是 0.632 和 0.981，近似已经失效。

![数据取 ±1。左：单步噪声 0.01 时，真实反向条件是一个窄峰，与同均值同方差的高斯重合。右：单步噪声 0.6 时，真实反向条件是双峰，同矩高斯把质量放在两峰之间的低密度区](../assets/book05-reverse-shape.png)

图中两格的上一时刻边缘相同，只改变单步噪声 $`\beta_t`$。$`\beta_t=0.01`$ 时窗口很窄，边缘密度在窗口里几乎是直线，反向条件就是高斯。$`\beta_t=0.6`$ 时窗口盖住了两个模式，反向条件是双峰，单个高斯把概率放到两峰之间。

**这就是扩散模型需要许多步的原因**：步数多，单步噪声小，高斯反向转移才是好近似。步数少时这个假设失效，是少步生成（第 [15](15-trajectory-distillation.md)、[16](16-distribution-matching.md) 章）要另想办法的根源。

## 5. 训练目标：扩散 ELBO

### 5.1 从负对数似然到上界

这一节要得到一个能算、能训练的目标。路线分四步：用 Jensen 得到上界，代入两条链，把正向转移翻转方向，相邻项相消。终点是“每一步一个高斯 KL”。

要最小化 $`-\log p_\theta(x_0)`$，但 $`p_\theta(x_0)`$ 是对 $`x_{1:T}`$ 的高维积分。按 [02 章](02-likelihood-models.md)的做法：乘除一个容易采样的分布，把积分写成期望，再用 Jensen 不等式。这里现成的分布是正向过程 $`q(x_{1:T}\mid x_0)`$：

```math
\begin{aligned}
-\log p_\theta(x_0)&=-\log\int p_\theta(x_{0:T})\,dx_{1:T}\\ &=-\log\int q(x_{1:T}\mid x_0)\,\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\,dx_{1:T}\\ &=-\log\,\mathbb E_{q(x_{1:T}\mid x_0)}\!\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]\\ &\le\mathbb E_{q(x_{1:T}\mid x_0)}\!\left[-\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]=:L(x_0).
\end{aligned}
```

第二行乘除 $`q`$；第三行是期望的定义；第四行用 Jensen 不等式：$`-\log`$ 是凸函数，先取函数再平均，不小于先平均再取函数（1 和 4 等概率时，前者是 $`-0.69`$，后者是 $`-\log2.5=-0.92`$）。$`L(x_0)`$ 是负对数似然的上界（负的 ELBO），最小化它就是在压低负对数似然。下面所有期望都在 $`q(x_{1:T}\mid x_0)`$ 下，简写为 $`\mathbb E_q`$。

### 5.2 代入两条链

把 $`p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^Tp_\theta(x_{t-1}\mid x_t)`$ 和 $`q(x_{1:T}\mid x_0)=\prod_{t=1}^Tq(x_t\mid x_{t-1})`$ 代入，对数把乘积变成求和：

```math
L(x_0)=\mathbb E_q\!\left[-\log p(x_T)-\sum_{t=1}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_t\mid x_{t-1})}\right].
```

这个式子已经可以用蒙特卡洛估计，但不好用：每一项比较的是 $`p_\theta(x_{t-1}\mid x_t)`$（关于 $`x_{t-1}`$ 的分布）和 $`q(x_t\mid x_{t-1})`$（关于 $`x_t`$ 的分布），两者方向相反。KL 只能比较同一个变量上的两个分布，所以这里写不成 KL。Sohl-Dickstein 等人的关键一步是把 $`q`$ 也翻转成“给定 $`x_t`$ 时 $`x_{t-1}`$ 的分布”。

### 5.3 翻转正向转移

对 $`t\ge2`$，用 §3.3 第一步的同一个贝叶斯恒等式，反过来解出 $`q(x_t\mid x_{t-1})`$：

```math
q(x_t\mid x_{t-1})=q(x_t\mid x_{t-1},x_0)=\frac{q(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)}\qquad(t\ge2).
```

第一个等号是马尔可夫性，第二个是贝叶斯公式。右边的 $`q(x_{t-1}\mid x_t,x_0)`$ 与 $`p_\theta(x_{t-1}\mid x_t)`$ 终于是同一个变量上的分布，§3 又已算出它的闭式。$`t=1`$ 不能这样做：$`q(x_0\mid x_1,x_0)`$ 是点质量，没有密度，所以 $`t=1`$ 那一项单独留着。把求和拆成 $`t=1`$ 和 $`t\ge2`$，对后者代入上式：

```math
\begin{aligned}
L(x_0)&=\mathbb E_q\!\left[-\log p(x_T)-\sum_{t=2}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_t\mid x_{t-1})}-\log\frac{p_\theta(x_0\mid x_1)}{q(x_1\mid x_0)}\right]\\ &=\mathbb E_q\!\left[-\log p(x_T)-\sum_{t=2}^T\log\!\left(\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t,x_0)}\cdot\frac{q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}\right)-\log\frac{p_\theta(x_0\mid x_1)}{q(x_1\mid x_0)}\right].
\end{aligned}
```

### 5.4 望远镜求和

把 $`\log`$ 里的乘积拆开。第二个因子的求和是相邻项相消的望远镜和：

```math
\sum_{t=2}^T\log\frac{q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}
=\log\frac{q(x_1\mid x_0)}{q(x_2\mid x_0)}+\log\frac{q(x_2\mid x_0)}{q(x_3\mid x_0)}+\cdots+\log\frac{q(x_{T-1}\mid x_0)}{q(x_T\mid x_0)}
=\log\frac{q(x_1\mid x_0)}{q(x_T\mid x_0)} .
```

代回去，$`-\log q(x_1\mid x_0)`$ 与 $`t=1`$ 项分母贡献的 $`+\log q(x_1\mid x_0)`$ 抵消，$`+\log q(x_T\mid x_0)`$ 与 $`-\log p(x_T)`$ 合并：

```math
L(x_0)=\mathbb E_q\!\left[-\log\frac{p(x_T)}{q(x_T\mid x_0)}-\sum_{t=2}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t,x_0)}-\log p_\theta(x_0\mid x_1)\right].
```

### 5.5 把期望写成 KL

三类项各自只依赖 $`x_{1:T}`$ 中的一两个变量。期望只需对被积函数真正依赖的变量取，其余变量积掉（它们的条件密度积分为 1）：

- 第一项只依赖 $`x_T`$：$`\mathbb E_{q(x_T\mid x_0)}\big[\log\frac{q(x_T\mid x_0)}{p(x_T)}\big]=D_{\mathrm{KL}}\big(q(x_T\mid x_0)\,\Vert\,p(x_T)\big)`$，这正是 KL 的定义 $`D_{\mathrm{KL}}(q\Vert p)=\mathbb E_q[\log q-\log p]`$。
- 求和中的第 $`t`$ 项只依赖 $`(x_{t-1},x_t)`$。把联合分布分解成 $`q(x_{t-1},x_t\mid x_0)=q(x_t\mid x_0)\,q(x_{t-1}\mid x_t,x_0)`$，先对 $`x_{t-1}`$ 取内层期望：

```math
\mathbb E_{q(x_t\mid x_0)}\,\underbrace{\mathbb E_{q(x_{t-1}\mid x_t,x_0)}\!\left[\log\frac{q(x_{t-1}\mid x_t,x_0)}{p_\theta(x_{t-1}\mid x_t)}\right]}_{D_{\mathrm{KL}}\left(q(x_{t-1}\mid x_t,x_0)\,\Vert\,p_\theta(x_{t-1}\mid x_t)\right)} .
```

- 最后一项只依赖 $`x_1`$。

于是

```math
L(x_0)=\underbrace{D_{\mathrm{KL}}\big(q(x_T\mid x_0)\,\Vert\,p(x_T)\big)}_{L_T}
+\sum_{t=2}^T\underbrace{\mathbb E_{q(x_t\mid x_0)}\Big[D_{\mathrm{KL}}\big(q(x_{t-1}\mid x_t,x_0)\,\Vert\,p_\theta(x_{t-1}\mid x_t)\big)\Big]}_{L_{t-1}}
+\underbrace{\mathbb E_{q(x_1\mid x_0)}\big[-\log p_\theta(x_0\mid x_1)\big]}_{L_0}.
```

**下标怎么读：** $`L_{t-1}`$ 的下标是这一步的**目的地**，它对应从 $`x_t`$ 走到 $`x_{t-1}`$ 的那一步。$`T=3`$ 时共有四项：$`L_3`$ 检查终点，$`L_2`$ 管 $`x_3\to x_2`$，$`L_1`$ 管 $`x_2\to x_1`$，$`L_0`$ 管 $`x_1\to x_0`$。

**直觉：** 三类项各管一件事。

- $`L_T`$：正向过程的终点离标准高斯多远。它不含可学参数，由噪声日程和数据尺度决定。
- $`L_{t-1}`$：模型的反向一步，离“知道 $`x_0`$ 时的正确反向一步”（§3 的后验）多远。两边都是 $`x_{t-1}`$ 上的高斯，KL 有闭式。
- $`L_0`$：最后一步从 $`x_1`$ 重建 $`x_0`$ 的负对数似然，对应 VAE 的重建项。

一个 $`T`$ 层的生成问题被拆成 $`T`$ 个单步去噪问题，每次训练只需随机抽一个 $`t`$。翻转 $`q`$ 还降低了估计方差：对 $`x_{t-1}`$ 的期望已经解析积掉，只剩对 $`x_t`$ 采样。

### 5.6 $`L_T`$ 有多大

两个各向同性高斯之间的 KL 后面还要用，这里推一次。设 $`q=\mathcal N(m_q,v_qI)`$，$`p=\mathcal N(m_p,v_pI)`$，维数 $`D`$。两个对数密度相减，$`(2\pi)^{-D/2}`$ 抵消：

```math
\log q(x)-\log p(x)=-\frac D2\log\frac{v_q}{v_p}-\frac{\Vert x-m_q\Vert^2}{2v_q}+\frac{\Vert x-m_p\Vert^2}{2v_p}.
```

在 $`q`$ 下取期望。$`\mathbb E_q\Vert x-m_q\Vert^2=Dv_q`$（$`D`$ 个坐标各贡献方差 $`v_q`$）；$`\mathbb E_q\Vert x-m_p\Vert^2=\mathbb E_q\Vert (x-m_q)+(m_q-m_p)\Vert^2=Dv_q+\Vert m_q-m_p\Vert^2`$（交叉项因 $`\mathbb E_q[x-m_q]=0`$ 消失）。代入：

```math
D_{\mathrm{KL}}\big(\mathcal N(m_q,v_qI)\,\Vert\,\mathcal N(m_p,v_pI)\big)=\frac{\Vert m_q-m_p\Vert^2}{2v_p}+\frac D2\left(\frac{v_q}{v_p}-1-\log\frac{v_q}{v_p}\right).
```

第一项管均值差，第二项管方差比（方差相等时为零）。例如 $`D=1`$、均值差 1、两个方差都是 1 时，KL 是 0.5 nat；均值差减半，KL 降到四分之一。

对 $`L_T`$ 取 $`m_q=\sqrt{\bar\alpha_T}x_0`$、$`v_q=1-\bar\alpha_T`$、$`m_p=0`$、$`v_p=1`$：

```math
L_T=\frac12\Big[\bar\alpha_T\Vert x_0\Vert^2-D\,\bar\alpha_T-D\log(1-\bar\alpha_T)\Big].
```

手算例子 $`\bar\alpha_2=0.4`$，$`L_T=\frac12[0.4-0.4-\log0.6]=0.255`$ nat，终点离标准高斯还很远。toy 日程下 $`\bar\alpha_T=0.0056`$、$`\Vert x_0\Vert^2\approx4`$、$`D=2`$，$`L_T\approx0.011`$ nat，可以忽略。$`L_T`$ 不小时（日程太短，或数据没归一化使 $`\bar\alpha_T\Vert x_0\Vert^2`$ 很大），采样起点 $`\mathcal N(0,I)`$ 与训练时见到的 $`x_T`$ 分布对不上，这部分差距训练补不回来。

## 6. 从 KL 到噪声回归

### 6.1 KL 化为均值的平方误差

$`L_{t-1}`$ 中两个分布是 $`q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_tI)`$ 和 $`p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta,\sigma_t^2I)`$。套 §5.6 的公式（$`m_q=\tilde\mu_t`$、$`v_q=\tilde\beta_t`$、$`m_p=\mu_\theta`$、$`v_p=\sigma_t^2`$）：

```math
L_{t-1}=\mathbb E_{q(x_t\mid x_0)}\!\left[\frac{1}{2\sigma_t^2}\big\Vert\tilde\mu_t(x_t,x_0)-\mu_\theta(x_t,t)\big\Vert^2\right]+C_t,\qquad
C_t=\frac D2\left(\frac{\tilde\beta_t}{\sigma_t^2}-1-\log\frac{\tilde\beta_t}{\sigma_t^2}\right).
```

方差不学，$`C_t`$ 与 $`\theta`$ 无关。前面的 $`1/(2\sigma_t^2)`$ 是换算尺：同样的均值误差，反向高斯越窄，罚得越重。**训练就是让网络的均值回归后验均值。** 最直接的做法是让网络输出 $`\mu_\theta`$ 去拟合 $`\tilde\mu_t`$；DDPM 换了一种参数化。

### 6.2 ε 参数化

我们想知道 $`\tilde\mu_t`$ 里到底有哪些东西是网络不知道的。训练时 $`x_t`$ 是由 $`x_0`$ 和 $`\epsilon`$ 构造的：$`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon`$。反解 $`x_0=\big(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon\big)/\sqrt{\bar\alpha_t}`$，代入 §3.3 的 $`\tilde\mu_t`$，把它改写成 $`x_t`$ 和 $`\epsilon`$ 的函数：

```math
\begin{aligned}
\tilde\mu_t&=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\cdot\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon}{\sqrt{\bar\alpha_t}}+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t\\ &=\frac{1}{1-\bar\alpha_t}\left[\frac{\beta_t}{\sqrt{\alpha_t}}+\sqrt{\alpha_t}(1-\bar\alpha_{t-1})\right]x_t-\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}\,\epsilon\\ &=\frac{1}{\sqrt{\alpha_t}}\cdot\frac{\beta_t+\alpha_t-\bar\alpha_t}{1-\bar\alpha_t}\,x_t-\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}\,\epsilon\\ &=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\right).
\end{aligned}
```

第二行用 $`\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t}=1/\sqrt{\alpha_t}`$；第三行把方括号通分；第四行用 $`\beta_t+\alpha_t=1`$。

$`x_t`$ 是网络的输入，已知；后验均值里唯一未知的是 $`\epsilon`$。所以让网络只预测这一个未知量，其余照抄公式：

```math
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right).
```

两式相减，$`x_t`$ 项抵消：$`\tilde\mu_t-\mu_\theta=\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}(\epsilon_\theta-\epsilon)`$。代入 §6.1；固定 $`x_0`$ 时 $`x_t`$ 的随机性全部来自 $`\epsilon`$，所以对 $`x_t`$ 的期望改写成对 $`\epsilon`$ 的期望：

```math
L_{t-1}=\mathbb E_{\epsilon}\!\left[\underbrace{\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}}_{\text{权重 }\lambda_t}\,\big\Vert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\Vert^2\right]+C_t .
```

**手算一遍。** 接着 $`x_2=1.407`$、真实 $`\epsilon=1`$，取 $`\sigma_2^2=\beta_2=0.2`$。

- 后验均值：$`\tilde\mu_2=\frac{1}{\sqrt{0.8}}\big(1.407-\frac{0.2}{\sqrt{0.6}}\times1\big)=1.118\times1.149=1.284`$，与 §3.3 的插值结果相同。
- 设网络猜 $`\epsilon_\theta=0.7`$，则 $`\mu_\theta=1.118\times(1.407-0.258\times0.7)=1.371`$。
- 走均值：$`\frac{(1.284-1.371)^2}{2\times0.2}=0.019`$。走噪声：$`\lambda_2=\frac{0.2^2}{2\times0.2\times0.8\times0.6}=0.208`$，乘以 $`(1-0.7)^2=0.09`$，也是 0.019 nat。

**直觉：** ELBO 的每一项就是“给 $`x_0`$ 加噪，让网络猜加了什么噪声”，前面乘一个只依赖 $`t`$ 的权重。猜噪声与猜 $`x_0`$ 是同一件事：由 $`\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}`$ 得 $`\Vert\epsilon-\epsilon_\theta\Vert^2=\frac{\bar\alpha_t}{1-\bar\alpha_t}\Vert x_0-\hat x_0\Vert^2`$，两者差一个信噪比因子 $`S_t`$。

**$`L_0`$ 也是同一个形式**（第一遍可以只记这个结论）。取 $`p_\theta(x_0\mid x_1)=\mathcal N(\mu_\theta(x_1,1),\sigma_1^2I)`$，则 $`L_0=\frac D2\log(2\pi\sigma_1^2)+\frac{1}{2\sigma_1^2}\mathbb E\Vert x_0-\mu_\theta(x_1,1)\Vert^2`$。$`t=1`$ 时 $`\bar\alpha_1=\alpha_1`$，上面的代数原样成立（$`\tilde\mu_1=x_0`$），得 $`\Vert x_0-\mu_\theta\Vert^2=\frac{\beta_1}{\alpha_1}\Vert\epsilon-\epsilon_\theta\Vert^2`$，系数 $`\frac{1}{2\sigma_1^2}\cdot\frac{\beta_1}{\alpha_1}`$ 正是 $`\lambda_1`$（$`1-\bar\alpha_1=\beta_1`$）。所以 $`t=1,\ldots,T`$ 可以统一处理。

图像像素是离散的 8-bit 数值，DDPM 论文在这一步把高斯密度在每个量化区间上积分，得到可与其他模型比较的离散似然；连续 toy 数据不需要。

### 6.3 ε 预测就是 score

这一节要说明：猜噪声的网络，乘一个已知常数就是 score。分两步，先看最优的 $`\epsilon_\theta`$，再看 score。

**最优预测是条件均值。** 固定 $`(x_t,t)`$，网络只能输出一个向量 $`e`$。误差 $`\mathbb E\big[\Vert\epsilon-e\Vert^2\mid x_t\big]`$ 对 $`e`$ 求导置零，$`-2\,\mathbb E[\epsilon-e\mid x_t]=0`$，得 $`\epsilon^*(x_t,t)=\mathbb E[\epsilon\mid x_t]`$。

一个 $`x_t`$ 可以由不同的 $`(x_0,\epsilon)`$ 产生，网络学到的是这些可能噪声的平均。例如数据是等概率的 ±1，$`\bar\alpha_t=0.4`$，看到 $`x_t=0`$：来自 $`+1`$ 则 $`\epsilon=-0.632/0.775=-0.816`$，来自 $`-1`$ 则 $`\epsilon=+0.816`$，两者等可能。最优输出是 0，平方误差是 $`0.816^2=0.67`$。所以最优 MSE 本身不为零。

**边缘 score 是条件 score 的后验平均。** 这是 [04 章](04-score-langevin.md)的结论，推导只有一行：对 $`q_t(x_t)=\int q(x_0)q(x_t\mid x_0)dx_0`$ 求梯度，用 $`\nabla q=q\nabla\log q`$，再除以 $`q_t(x_t)`$，

```math
\nabla\log q_t(x_t)=\int\underbrace{\frac{q(x_0)\,q(x_t\mid x_0)}{q_t(x_t)}}_{q(x_0\mid x_t)}\nabla_{x_t}\log q(x_t\mid x_0)\,dx_0=\mathbb E\big[\nabla_{x_t}\log q(x_t\mid x_0)\,\big\vert\,x_t\big].
```

条件分布是高斯，$`\nabla_{x_t}\log q(x_t\mid x_0)=-\frac{x_t-\sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t}=-\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}`$。所以

```math
\nabla_{x_t}\log q_t(x_t)=-\frac{\mathbb E[\epsilon\mid x_t]}{\sqrt{1-\bar\alpha_t}}
\qquad\Longrightarrow\qquad
s_\theta(x_t,t)=-\frac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}} .
```

负号的含义：噪声把样本从数据推开，score 指回数据，两者方向相反。三个量线性互换，知道一个就知道另外两个（$`\hat x_0`$ 一行由 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon`$ 两边取条件均值解出）：

| 网络输出 | 含义（最优时） | 由 $`\epsilon_\theta`$ 换算 |
| --- | --- | --- |
| $`\epsilon_\theta`$ | $`\mathbb E[\epsilon\mid x_t]`$ | — |
| $`s_\theta`$ | $`\nabla\log q_t(x_t)`$ | $`-\epsilon_\theta/\sqrt{1-\bar\alpha_t}`$ |
| $`\hat x_0`$ | $`\mathbb E[x_0\mid x_t]`$（Tweedie 公式） | $`(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}`$ |

手算例子里 $`\epsilon_\theta=0.7`$ 对应 $`s_\theta=-0.7/0.775=-0.904`$，$`\hat x_0=(1.407-0.775\times0.7)/0.632=1.37`$。

把 $`\epsilon_\theta=-\sqrt{1-\bar\alpha_t}\,s_\theta`$ 代入反向均值：

```math
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\big(x_t+\beta_t\,s_\theta(x_t,t)\big).
```

这与 §4.2 用“窄窗口内 $`\log q`$ 近似线性”得到的反向条件均值一致（差别是 $`\beta_t`$ 的高阶项）。两条路在这里会合：ELBO 路线（本章）和 score 路线（04 章）训练的是同一个东西，$`L_{t-1}`$ 就是噪声水平 $`t`$ 上的去噪 score matching 乘以一个权重。

**条件训练，边缘最优。** 训练目标里的“标准答案”$`\tilde\mu_t(x_t,x_0)`$ 依赖 $`x_0`$，而网络只看得到 $`x_t`$。平方误差下网络学到的是 $`\mathbb E[\tilde\mu_t(x_t,x_0)\mid x_t]`$。$`\tilde\mu_t(x_t,x_0)`$ 本身是 $`x_{t-1}`$ 在已知 $`(x_t,x_0)`$ 时的均值，再对 $`x_0`$ 平均（全期望公式），得到的就是真实反向条件 $`q(x_{t-1}\mid x_t)`$ 的均值。又因 $`\tilde\mu_t`$ 对 $`x_0`$ 是线性的，它还等于 $`\tilde\mu_t\big(x_t,\mathbb E[x_0\mid x_t]\big)`$。§2.2 说的“只用条件分布写目标，最优解对应边缘”在这里兑现。

### 6.4 丢掉权重：$`L_{\mathrm{simple}}`$

Ho 等人发现，把权重 $`\lambda_t`$ 全部换成 1、$`t`$ 均匀采样，样本质量更好：

```math
L_{\mathrm{simple}}=\mathbb E_{x_0\sim q(x_0),\ t\sim\mathrm{Unif}\{1,\ldots,T\},\ \epsilon\sim\mathcal N(0,I)}\Big[\big\Vert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\Vert^2\Big].
```

要看丢掉的是什么，画出 ELBO 权重 $`\lambda_t`$。取 $`\sigma_t^2=\beta_t`$ 时 $`\lambda_t=\frac{\beta_t}{2\alpha_t(1-\bar\alpha_t)}`$；取 $`\sigma_t^2=\tilde\beta_t`$ 时 $`\lambda_t=\frac{\beta_t}{2\alpha_t(1-\bar\alpha_{t-1})}`$。

![左：DDPM 日程（T=1000）下 ELBO 权重随 t 的变化（双对数坐标），t=1 时为 0.5，t=100 之后稳定在 0.005 到 0.01 之间，小 t 的权重是大 t 的 49 倍。右：L_simple 权重与 ELBO 权重之比，t 趋于 0 时趋于 0，在 t≈350 处最大](../assets/book05-weights.png)

DDPM 日程（$`T=1000`$）下取 $`\sigma_t^2=\beta_t`$：$`\lambda_1=0.50`$，$`\lambda_{10}=0.074`$，$`\lambda_{100}=0.010`$，$`\lambda_{1000}=0.010`$。ELBO 把大量权重压在最小的几个噪声水平上。原因是似然按相对精度计分：小 $`t`$ 处反向高斯极窄，均值偏一点点，对数密度就掉很多，尽管图像上看不出差别。

换成 $`L_{\mathrm{simple}}`$，相当于在 ELBO 的基础上把每一步再乘 $`1/\lambda_t`$（右图）：小噪声步被压低，中高噪声步相对抬高。三个后果：

- **样本质量提高。** 小 $`t`$ 的去噪任务容易（噪声几乎不遮挡内容），决定图像全局结构和语义的是中高噪声水平。把容量让给难的任务，FID 更好。DDPM 论文表 2 的消融中，ε 预测加 $`L_{\mathrm{simple}}`$ 在 CIFAR-10 上的样本质量最好。
- **似然变差。** $`L_{\mathrm{simple}}`$ 不再是负对数似然的上界，训练出的模型 bits/dim 不如直接优化 ELBO 的模型。
- **目标更好优化。** 回归目标 $`\epsilon`$ 在所有 $`t`$ 上都是单位方差，各噪声水平的损失尺度一致，不需要权重去平衡。

$`L_{\mathrm{simple}}`$ 的求和包含 $`t=1`$（对应 $`L_0`$），不含 $`L_T`$（无参数）。每个 $`t`$ 上的最优解没有变，仍是 $`\mathbb E[\epsilon\mid x_t]`$；权重只决定容量有限的网络在各个 $`t`$ 之间如何分配误差。“该用什么权重”因此是一个独立的设计维度，[08 章](08-parameterization-weighting.md)沿这条线展开（按 SNR 加权、时间步采样分布）。

**为什么预测 ε，而不是 $`\tilde\mu_t`$ 或 $`x_0`$。** 三者在带各自 ELBO 权重时完全等价，区别出现在丢掉权重之后。对 ε 的无权 MSE 等于对 $`x_0`$ 误差按信噪比 $`S_t`$ 加权（§6.2）；直接对 $`x_0`$ 做无权 MSE 相当于权重恒为 1，高噪声处占比更大。DDPM 的消融里直接预测 $`\tilde\mu_t`$ 只有配完整 ELBO 才训得好。ε 预测的弱点在高噪声端：$`t\to T`$ 时 $`\hat x_0`$ 的换算要除以 $`\sqrt{\bar\alpha_t}\to0`$，预测误差被放大；这是 [08 章](08-parameterization-weighting.md) v 预测的出发点。

### 6.5 代码：训练

算法 1（DDPM 论文 Algorithm 1）在二维八高斯上的完整实现。`TimeMLP` 是三层全连接网络，输入 $`x_t`$ 与 $`t/T`$ 的正弦嵌入，定义在 [`toy.py`](../../src/genai_study/toy.py)：

```python
import torch
from genai_study.toy import TimeMLP, sample_data
torch.manual_seed(0); g = torch.Generator().manual_seed(0)
T = 100
beta = torch.linspace(1e-4, 0.1, T)                 # beta[k] 是 β_t，数组下标 k = t-1
alpha, abar = 1 - beta, (1 - beta).cumprod(0)       # α_t, ᾱ_t
eps_theta = TimeMLP(); opt = torch.optim.Adam(eps_theta.parameters(), lr=1e-3)
for step in range(5000):
    x0 = sample_data(256, g)                                    # x_0 ~ q(x_0)
    k = torch.randint(T, (256,), generator=g)                   # t ~ Unif{1..T}
    eps = torch.randn(256, 2, generator=g)                      # ε ~ N(0, I)
    xt = abar[k, None].sqrt() * x0 + (1 - abar[k, None]).sqrt() * eps      # 一步闭式
    loss = (eps - eps_theta(xt, (k + 1) / T)).square().mean()   # L_simple
    opt.zero_grad(); loss.backward(); opt.step()
```

训练循环里没有任何反向链的模拟：每步随机抽一个 $`t`$，构造 $`x_t`$，回归噪声。代码的 `.mean()` 对 batch 和坐标都取平均，与公式的 $`\Vert\cdot\Vert^2`$ 差一个常数因子 $`D`$。数组下标从 0 开始，`beta[0]` 是 $`\beta_1`$；把 `k` 误当成 $`t`$ 是实现里最常见的错位。

## 7. 采样

### 7.1 祖先采样

模型是 $`p(x_T)\prod_tp_\theta(x_{t-1}\mid x_t)`$，从联合分布采样的办法是沿链依次采：先采 $`x_T\sim\mathcal N(0,I)`$，再对 $`t=T,\ldots,1`$ 采 $`x_{t-1}\sim p_\theta(\cdot\mid x_t)`$。这叫**祖先采样**（ancestral sampling）：每个变量在它的“祖先”采好之后采。高斯采样用重参数化写成

```math
x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)+\sigma_t z,\qquad z\sim\mathcal N(0,I),\quad t=T,\ldots,1 ,
```

最后一步（$`t=1`$）不加噪声，直接输出均值（DDPM 论文 Algorithm 2）。$`\sigma_t^2`$ 取 $`\beta_t`$ 或 $`\tilde\beta_t`$（来历见 §8.1），本章的 toy 采样用后者。

**手算一步。** 从 $`x_2=1.407`$ 出发，网络输出 0.7，均值是 §6.2 算过的 1.371。取 $`\sigma_2=\sqrt{\tilde\beta_2}=0.408`$，抽到 $`z=-0.5`$，则 $`x_1=1.371-0.204=1.167`$。下一步把 1.167 和 $`t=1`$ 送进网络，继续。

**每一步在做什么。** 用 §6.3 的换算，同一个更新有两种读法。

**读法一：先估计 $`\hat x_0`$，再按后验插值。** $`x_{t-1}=\tilde\mu_t(x_t,\hat x_0)+\sigma_tz`$。每一步都是“猜出干净数据，再退回到噪声水平 $`t-1`$”。早期 $`\hat x_0=\mathbb E[x_0\mid x_t]`$ 是很多可能数据的平均（模糊），随 $`t`$ 减小逐渐变具体。代入数字：$`\hat x_0=1.37`$，$`\tilde\mu_2=\tfrac13(0.707\times1.37)+\tfrac23(1.573)=1.37`$，与上面一致。

**读法二：沿 score 走一小步再加噪声。** $`x_{t-1}=\frac{1}{\sqrt{\alpha_t}}(x_t+\beta_ts_\theta)+\sigma_tz`$。这与 [04 章](04-score-langevin.md)的 Langevin 更新 $`x\leftarrow x+\delta\,s+\sqrt{2\delta}\,z`$ 形状相同，漂移（score 项）却大一倍。取 $`\sigma_t^2=\beta_t`$，让两边噪声相等，$`2\delta=\beta_t`$，即 $`\delta=\beta_t/2`$；这样的 Langevin 步漂移是 $`\tfrac12\beta_ts_\theta`$，而 DDPM 用了 $`\beta_ts_\theta`$。多出的一半有明确的分工：

- 前一半 $`\tfrac12\beta_ts_\theta`$ 与噪声组成一步 Langevin，让样本在 $`q_t`$ 内部混合，分布不变。
- 后一半 $`\tfrac12\beta_ts_\theta`$ 连同 $`1/\sqrt{\alpha_t}`$ 的放大，把分布从 $`q_t`$ 推到噪声更小的 $`q_{t-1}`$。

04 章的退火 Langevin 在一个噪声水平上原地走许多步再换级；DDPM 每步同时混合和降噪，每个噪声水平只走一步。[06 章](06-sde-probability-flow.md)会把这个拆分写成“反向 SDE = 概率流 ODE + Langevin”。

新加的噪声 $`\sigma_tz`$ 不能省：均值更新把分布往高密度处收缩，噪声把被收缩掉的方差补回来。全部去掉噪声而不改均值系数，得到的不是确定性采样器，样本会过度集中；确定性采样需要重新推导更新公式，即 [09 章](09-samplers.md)的 DDIM。

### 7.2 代码与结果

接着 §6.5 的变量，$`T=100`$ 步，反向方差取 $`\sigma_t^2=\tilde\beta_t`$：

```python
abar_prev = torch.cat((torch.ones(1), abar[:-1]))            # ᾱ_{t-1}，ᾱ_0 = 1
beta_tilde = beta * (1 - abar_prev) / (1 - abar)             # β̃_t，beta_tilde[0] = 0
x = torch.randn(2048, 2, generator=g)                        # x_T ~ N(0, I)
with torch.no_grad():
    for k in reversed(range(T)):                             # t = T, ..., 1
        e = eps_theta(x, torch.full((2048,), (k + 1) / T))   # ε_θ(x_t, t)
        mu = (x - beta[k] / (1 - abar[k]).sqrt() * e) / alpha[k].sqrt()        # μ_θ(x_t, t)
        x = mu + beta_tilde[k].sqrt() * torch.randn(x.shape, generator=g) if k > 0 else mu
```

![左起：训练数据的八个团；采样起点的标准高斯点云；反向走到 t=30 时点云中心出现空洞；t=15 时出现八个模糊的团；t=5 时八个团清晰；最终生成结果与训练数据形状一致，团与团之间残留少量散点](../assets/book05-samples.png)

反向过程把 §2.1 的正向图倒着放了一遍：先出现环形（全局结构），再分出八个团（模式），最后收紧（细节）。这个“先粗后细”的顺序是噪声水平决定的：大噪声下只有低频、大尺度的结构还留在 $`x_t`$ 里。

实测（`scripts/figures/book05_toy.py`，笔记本 CPU 单线程，种子 0，训练加采样几秒）：91.1% 的生成点落在某个模式中心 3 倍标准差（0.24）以内，八个模式全部覆盖，数据本身的理论值是 98.9%。

### 7.3 ELBO 作为一个数

这一小节把上界的每一项算成数字，看各占多少。先要定反向方差：同一个网络配上不同的 $`\sigma_t^2`$ 是不同的概率模型。这里取 $`\sigma_t^2=\beta_t`$，与 §7.2 采样用的 $`\tilde\beta_t`$ 不同，原因在 $`t=1`$：$`\tilde\beta_1=0`$ 使 $`p_\theta(x_0\mid x_1)`$ 成为点质量，连续数据上 $`L_0`$ 无定义；$`\sigma_1^2=\beta_1`$ 才给出一个有密度的模型。

接着 §7.2 的变量，逐项按 §5.6、§6.1、§6.2 的公式算（$`D=2`$，2 万个数据点）：

```python
D, m = 2, 20000
with torch.no_grad():
    x0 = sample_data(m, g)                                               # x_0 ~ q(x_0)
    L_T = 0.5 * (abar[-1] * x0.square().sum(1) - D * abar[-1] - D * (1 - abar[-1]).log())   # §5.6
    L = []
    for k in range(T):                                                   # t = k + 1
        eps = torch.randn(m, D, generator=g)
        xt = abar[k].sqrt() * x0 + (1 - abar[k]).sqrt() * eps
        err = (eps - eps_theta(xt, torch.full((m,), (k + 1) / T))).square().sum(1)          # ‖ε - ε_θ‖²
        lam = beta[k] / (2 * alpha[k] * (1 - abar[k]))                   # λ_t，取 σ_t² = β_t
        r = beta_tilde[k] / beta[k]                                      # β̃_t / σ_t²
        C = D / 2 * (r - 1 - r.log()) if k > 0 else D / 2 * (2 * torch.pi * beta[0]).log()  # C_t；t = 1 时是 L_0 的常数
        L.append((lam * err + C).mean())                                 # L_{t-1} = λ_t E‖ε - ε_θ‖² + C_t
print(L_T.mean().item(), sum(L[1:]).item(), L[0].item())                 # 0.011  6.95  -6.34
```

`lam` 对应 $`\lambda_t`$，`C` 对应 §6.1 的 $`C_t`$。下表是图脚本里同一计算的输出（随机数序列不同，与上面的打印差在第二位小数）：

| 项 | 数值（nat） |
| --- | --- |
| $`L_T`$ | 0.011 |
| $`\sum_{t=2}^{T}L_{t-1}`$ | 6.96 |
| $`L_0`$ | −6.33 |
| 上界 $`\mathbb E[L(x_0)]`$ | 0.64 |
| 数据分布的熵 $`-\mathbb E\log q(x_0)`$ | −0.13 |

$`L_0`$ 为负是因为它是连续密度的负对数，$`\sigma_1^2=\beta_1=10^{-4}`$ 的高斯密度远大于 1。上界 0.64 高于熵 −0.13：平均负对数似然等于熵加 $`D_{\mathrm{KL}}(q\Vert p_\theta)\ge0`$，上界又不低于负对数似然。0.77 nat 的差距由两部分构成：模型分布与数据分布的 KL，以及 §5.1 用 Jensen 时丢掉的变分间隙。

反向方差的选择对这个数影响很大。把 $`t\ge2`$ 各步换成 $`\sigma_t^2=\tilde\beta_t`$（此时 $`C_t=0`$，权重变成 $`\frac{\beta_t}{2\alpha_t(1-\bar\alpha_{t-1})}`$），同一个网络的 $`\sum_{t\ge2}L_{t-1}`$ 从 6.96 升到 14.74 nat。差别几乎全在最小的几个 $`t`$：那里噪声小于团的宽度 0.08，数据在局部看像一个宽高斯，最优方差靠近 $`\beta_t`$（§8.1）。把一个团当成标准差 0.08 的高斯来算，$`t=2`$ 的最优方差约为 $`0.85\beta_2`$，而 $`\tilde\beta_2`$ 只有 $`0.08\beta_2`$，窄了十倍。DDPM 论文报告两种选择的样本质量相近；在似然上，它们可以差到一倍。

![左：逐步 KL 项 L_{t-1} 随 t 的柱状图，t=2 时为 2.4 nat，t=5 时降到 0.3，t>10 后每步不足 0.06。右：未加权噪声 MSE 随 t 的曲线，训练出的网络与解析最优预测几乎重合，t=1 时约为 2，t=10 附近降到 0.3 到 0.4，t=30 附近回升到 1.1，之后单调降到 0](../assets/book05-elbo-terms.png)

左图是 §6.4 的权重图在真实模型上的体现：ELBO 的绝大部分数值来自最小的几个 $`t`$。右图是无权的噪声 MSE，虚线是八高斯混合的解析最优预测 $`\mathbb E[\epsilon\mid x_t]`$ 的误差（闭式见[解析对照报告](../ddpm-oracle-report.md)）：

- $`t=1`$ 时误差接近 2（恒输出 0 的水平）。噪声标准差 0.01 远小于团的宽度 0.08，从 $`x_1`$ 看不出哪部分是噪声。
- $`t\approx10`$ 时噪声与团宽相当又远小于团间距，噪声最好猜。
- $`t\approx30`$ 时误差回升：团开始交叠，$`x_t`$ 来自哪个模式有歧义（§2.1 的图），不同模式对应的 $`\epsilon`$ 差别很大。
- $`t\to T`$ 时 $`x_t\approx\epsilon`$，误差趋于 0。

对 $`t`$ 平均、再对两维平均后，网络的损失是 0.31，下限是 0.30：训练损失在 0.3 附近不再下降，是因为已经贴着下限。判断训练是否充分要与下限比，或看样本。

## 8. 反向方差与噪声日程

### 8.1 最优方差落在 $`\tilde\beta_t`$ 与 $`\beta_t`$ 之间

DDPM 的 $`\sigma_t^2`$ 只依赖 $`t`$。这一节问：最优的那个数多大，凭什么可以手工取 $`\tilde\beta_t`$ 或 $`\beta_t`$？

先看真实反向条件 $`q(x_{t-1}\mid x_t)`$ 的协方差。全方差公式说：总方差 = 内层方差的期望 + 内层均值的方差。内层是 §3 的后验（给定 $`x_0`$），方差 $`\tilde\beta_tI`$，均值 $`\tilde\mu_t`$ 对 $`x_0`$ 的系数是 $`c_t=\sqrt{\bar\alpha_{t-1}}\beta_t/(1-\bar\alpha_t)`$：

```math
\mathop{\mathrm{Cov}}\nolimits(x_{t-1}\mid x_t)=\tilde\beta_tI+c_t^2\,\mathop{\mathrm{Cov}}\nolimits(x_0\mid x_t).
```

第二项是“看到 $`x_t`$ 后对 $`x_0`$ 还剩多少不确定”带来的额外方差。

$`\sigma_t^2`$ 对所有 $`x_t`$ 共用一个值，最优值是上式的平均。原因：均值已最优时，要最小化的平均负对数密度（略去常数）是 $`\frac{1}{2\sigma_t^2}\mathbb E\Vert x_{t-1}-\mu_\theta\Vert^2+\frac D2\log\sigma_t^2`$，对 $`\sigma_t^2`$ 求导置零得 $`\sigma_t^2=\frac1D\mathbb E\Vert x_{t-1}-\mu_\theta\Vert^2`$，即每维的平均条件方差：

```math
\sigma_t^{2\,*}=\tilde\beta_t+c_t^2\cdot\underbrace{\tfrac1D\,\mathbb E\big\Vert x_0-\mathbb E[x_0\mid x_t]\big\Vert^2}_{\text{猜 }x_0\text{ 的最小均方误差 }e_t}.
```

- **下界。** $`e_t\ge0`$，所以 $`\sigma_t^{2\,*}\ge\tilde\beta_t`$；数据是单个点时 $`e_t=0`$，取到等号。
- **上界。** 设数据每个坐标的二阶矩不超过 1（归一化到 $`[-1,1]`$ 的图像满足）。条件均值是最好的猜法，至少不差于线性猜法 $`\sqrt{\bar\alpha_t}\,x_t`$。后者的误差是 $`(1-\bar\alpha_t)x_0-\sqrt{\bar\alpha_t(1-\bar\alpha_t)}\,\epsilon`$，每维均方不超过 $`(1-\bar\alpha_t)^2+\bar\alpha_t(1-\bar\alpha_t)=1-\bar\alpha_t`$。所以 $`e_t\le1-\bar\alpha_t`$，代入得

```math
\sigma_t^{2\,*}\le\tilde\beta_t+\frac{\bar\alpha_{t-1}\beta_t^2}{1-\bar\alpha_t}=\beta_t\cdot\frac{(1-\bar\alpha_{t-1})+\bar\alpha_{t-1}\beta_t}{1-\bar\alpha_t}=\beta_t\cdot\frac{1-\bar\alpha_{t-1}\alpha_t}{1-\bar\alpha_t}=\beta_t .
```

数据恰为 $`\mathcal N(0,I)`$ 时线性猜法就是最优的，取到等号。手算例子：$`\tilde\beta_2=0.167`$，$`c_2^2=0.5\times0.04/0.36=0.0556`$，标准高斯数据的 $`e_2=0.6`$，合计 $`0.167+0.033=0.2=\beta_2`$。

这两个界管的是对 $`x_t`$ 平均后的方差。单看某个 $`x_t`$ 可以越界：数据为 ±1、$`x_2=0`$ 时 $`x_0`$ 完全不确定，条件方差是 1，合计 $`0.167+0.056=0.222>0.2`$。

DDPM 论文（§3.2）两种都试了，样本质量相近，原因见下图右：DDPM 日程（$`T=1000`$）下 $`\tilde\beta_t/\beta_t`$ 只在前几十步明显小于 1，绝大多数步上两者几乎相等。

![两格都是 T=1000。左：线性日程与 cosine 日程的累积信号比例；线性日程在 t/T=0.67 处已低于 0.01，cosine 日程接近线性下降到 t/T=1。右：两种固定方差之比随 t 的变化，t=2 时约 0.45，t=10 时约 0.85，t>100 后接近 1](../assets/book05-schedule-variance.png)

差别出现在两处。一是对数似然：小 $`t`$ 贡献了大部分 ELBO（§7.3 左图），那里正是两种方差相差最大的地方。二是步数减少时：步长变大，$`\tilde\beta_t`$ 与 $`\beta_t`$ 的差距随之变大。

第二点可以在高斯数据上精确算出来。数据为 $`\mathcal N(0,I)`$ 时，精确的反向均值是 $`\sqrt{\alpha_t}\,x_t`$（§4.2）。用 $`\tilde\beta_t`$ 采样时样本方差按 $`V_{t-1}=\alpha_tV_t+\tilde\beta_t`$ 递推（$`V_T=1`$）。toy 日程（$`T=100`$）的终点方差是 0.942，DDPM 日程（$`T=1000`$）是 0.991，目标是 1；换成 $`\beta_t`$ 则 $`V_{t-1}=\alpha_tV_t+\beta_t=1`$ 逐步保持。

### 8.2 学习方差（Improved DDPM）

Nichol 与 Dhariwal 让网络多输出一个向量 $`v`$（每个坐标一个分量；沿用论文记号，与后面章节的速度 $`v`$ 无关），在对数域里对两个极端插值：

```math
\Sigma_\theta(x_t,t)=\exp\big(v\log\beta_t+(1-v)\log\tilde\beta_t\big).
```

对数域插值就是取加权几何平均：手算例子里 $`v=0.5`$ 给出 $`\sqrt{0.2\times0.167}=0.183`$。

**为什么输出插值系数。** 合理的方差数值很小，又随 $`t`$ 跨几个数量级（DDPM 日程下从 $`10^{-4}`$ 到 $`0.02`$），网络很难直接输出准。§8.1 已给出最优值的上下界，于是网络只需报告“在两者之间的哪个位置”，一个量级为 1 的数。

**怎么训练。** $`L_{\mathrm{simple}}`$ 不含方差，对 $`v`$ 没有梯度。所以用混合目标 $`L_{\mathrm{hybrid}}=L_{\mathrm{simple}}+0.001\,L_{\mathrm{vlb}}`$，$`L_{\mathrm{vlb}}`$ 是 §5.5 的完整上界 $`L`$。在 $`L_{\mathrm{vlb}}`$ 一项里对 $`\mu_\theta`$ 做 stop-gradient：均值仍只由 $`L_{\mathrm{simple}}`$ 训练，$`L_{\mathrm{vlb}}`$ 只负责方差。结果是似然明显改善，且少步采样时质量下降更慢。

### 8.3 cosine 日程

DDPM 的线性日程（$`T=1000`$）下，$`\bar\alpha_t`$ 从 $`t/T\approx0.67`$ 起低于 0.01（上图左）：后三分之一的步数里 $`x_t`$ 几乎是纯噪声，这些步对生成贡献很小。Improved DDPM 在 $`32^2`$ 和 $`64^2`$ 图像上观察到这个问题；同样的噪声在低分辨率下破坏信息更快（[13 章](13-high-resolution-efficiency.md)）。Improved DDPM 直接设计 $`\bar\alpha_t`$ 的形状：

```math
\bar\alpha_t=\frac{f(t)}{f(0)},\qquad f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\cdot\frac\pi2\right),\qquad s=0.008,
```

其中 $`f`$ 与 $`s`$ 沿用论文记号，只在本小节使用（$`s`$ 是一个小偏移，与 score 无关）。走到一半（$`t/T=0.5`$）时，cosine 日程的 $`\bar\alpha_t=0.49`$，线性日程只剩 0.079。再由 $`\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}`$ 反推单步噪声，并把 $`\beta_t`$ 截断到不超过 0.999，避免 $`t\to T`$ 时 $`\bar\alpha_t\to0`$ 带来的奇异。$`\bar\alpha_t`$ 在中段近似线性下降，两端变化平缓；偏移 $`s`$ 防止 $`t`$ 接近 0 时 $`\beta_t`$ 太小。日程的本质是“信噪比随 $`t`$ 怎么走”，它与损失权重、时间步采样是耦合的设计，系统讨论在 [08 章](08-parameterization-weighting.md)。

## 9. 论文谱系与阅读指引

| 级别 | 论文 | 面对的问题 | 关键想法 | 关键公式 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 必读 | Sohl-Dickstein et al. 2015，*Deep Unsupervised Learning using Nonequilibrium Thermodynamics*，[arXiv:1503.03585](https://arxiv.org/abs/1503.03585) | 灵活的模型难以归一化和采样，易处理的模型不够灵活 | 用固定的扩散链把数据逐步变成简单分布，学习逆向链；单步噪声小时逆向一步与正向同为高斯；把 $`q`$ 翻转成后验使下界成为逐步 KL | 下界 $`K`$ 的 KL 形式（式 14，附录 B 式 51） | 样本质量远不如同期 GAN；直接回归均值和方差，目标各项尺度悬殊；高斯扩散的 $`\beta_t`$ 也靠对下界做梯度上升来学（§2.4.1） |
| 必读 | Ho, Jain & Abbeel 2020，*Denoising Diffusion Probabilistic Models*，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239) | 2015 年的框架为何出不了高质量样本 | ε 参数化把 ELBO 变成多噪声水平的去噪 score matching；丢掉权重得 $`L_{\mathrm{simple}}`$；U-Net 加固定方差 | 式 (5) ELBO 分解，式 (7) 后验，式 (11) 均值参数化，式 (12) 带权噪声 MSE，式 (14) $`L_{\mathrm{simple}}`$ | 似然不及同期似然模型；采样要 1000 步；方差与日程是手定的 |
| 应读 | Nichol & Dhariwal 2021，*Improved Denoising Diffusion Probabilistic Models*，[arXiv:2102.09672](https://arxiv.org/abs/2102.09672) | DDPM 的似然差、步数多 | 对数域插值学习方差，混合目标；cosine 日程；按损失大小对 $`t`$ 做重要性采样；跳步采样 | 式 (15) 方差参数化，式 (16) $`L_{\mathrm{hybrid}}`$，式 (17) cosine 日程 | 跳步采样仍需上百步；架构与条件生成的改进（由 [10 章](10-conditioning-guidance.md)的 ADM 接着做） |

**谱系中的接力。** Sohl-Dickstein 2015 建立了全部结构（正向链、反向链、翻转后的 ELBO），但样本质量不行。四年后 Song 与 Ermon 的 NCSN（[04 章](04-score-langevin.md)）从 score 路线得到了高质量样本。DDPM 把两条线接上：它证明 2015 年的 ELBO 在 ε 参数化下就是 NCSN 的多噪声 score matching，再借用后者“各噪声水平等权”的经验。Improved DDPM 修补似然与效率。之后分成三路：Score SDE 把离散链推到连续时间并统一 DDPM 与 NCSN（[06 章](06-sde-probability-flow.md)）；DDIM 用同一个训练好的网络做少步确定性采样（[09 章](09-samplers.md)）；ADM 与 classifier-free guidance 解决条件生成（[10 章](10-conditioning-guidance.md)）。

### 阅读指引：DDPM（Ho et al. 2020）

符号与本章完全一致（$`\beta_t,\alpha_t,\bar\alpha_t,\tilde\mu_t,\tilde\beta_t,\epsilon_\theta,\sigma_t`$）；论文把反向协方差写成 $`\Sigma_\theta`$，实验中取 $`\sigma_t^2I`$。

1. **§2 Background**，式 (1)–(7)：反向链 (1)、正向链 (2)、变分上界 (3)、一步闭式 (4)、ELBO 分解 (5)、后验 (6)–(7)。对应本章 §2–§5。式 (3) 到 (5) 正文只给结论，推导在 **附录 A** 式 (17)–(22)：式 (19) 拆出 $`t=1`$ 项，式 (20) 翻转正向转移，式 (21) 望远镜相消，对应本章 §5.3–§5.5。先读附录 A 再回 §2。
2. **§3.2**，式 (8)–(12)：KL 化为均值误差 (8)，代入 $`x_0`$ 的 ε 表达 (9)–(10)，均值参数化 (11)，带权噪声 MSE (12)。对应本章 §6.1–§6.2。这一节同时讨论了 $`\sigma_t^2=\beta_t`$ 与 $`\tilde\beta_t`$ 两种选择及各自最优的数据分布，对应本章 §8.1。
3. **§3.4** 式 (14) 与 **Algorithm 1、2**：$`L_{\mathrm{simple}}`$、训练和采样。对应本章 §6.4–§7.1。
4. **§4.2 与表 2**：参数化与目标的消融，是“为什么预测 ε、为什么丢权重”的实验依据。
5. **§3.3** 式 (13)（离散解码器）第一遍读懂它在做什么即可；**§4.3**（渐进编码与率失真）、**§4.4**（插值）可以先跳过。§3.1 只有一段，说明 $`\beta_t`$ 固定后 $`L_T`$ 是常数。

### 阅读指引：Sohl-Dickstein et al. 2015

符号对照：论文的 $`x^{(t)}`$ 是本章的 $`x_t`$；正向核写作 $`T_\pi(x^{(t)}\mid x^{(t-1)};\beta_t)`$，$`\pi`$ 是终点的简单分布（本章的 $`\mathcal N(0,I)`$）；论文**最大化**对数似然的下界 $`K`$，本章**最小化**负对数似然的上界 $`L`$，两者只差符号和整理方式（论文把 $`L_T`$ 与 $`L_0`$ 对应的部分写成熵 $`H_q(X^{(T)}\mid X^{(0)})`$、$`H_q(X^{(1)}\mid X^{(0)})`$ 和 $`H_p(X^{(T)})`$）。

1. **§2.1–§2.3**，式 (1)–(9)：正向核与正向轨迹 (1)–(3)、反向轨迹 (4)–(5)、模型概率写成正向样本上的比值期望 (6)–(9)。对应本章 §2、§4.1、§5.1 前三行。
2. **§2.4**，式 (10)–(14)：对数似然 (10)–(11)，Jensen 不等式 (12)，下界 $`K`$ (13) 及其 KL 形式 (14)。推导在**附录 B**：B.3 先用马尔可夫性把 $`x^{(0)}`$ 加进条件（式 47），再用贝叶斯公式改写成后验（式 48），对应本章 §5.3；B.4 整理成 KL 与熵（式 49–51）。附录 B.2 处理 $`t=1`$ 的方式与 DDPM 不同：它规定反向最后一步等于正向核（式 44），直接消去该项。
3. **§2.2** 开头说明了单步扩散率小时反向转移与正向同型（高斯扩散的逆仍是高斯），本章 §4.2 是这句话的展开。
4. **§2.5**（与另一个分布相乘、求后验，用于修复与去噪）、**§2.6**（反向熵的界）可以先跳过；§2.5 的想法后来以“引导”的形式回到 [10 章](10-conditioning-guidance.md)。§3 的 Swiss roll 实验是二维 toy 的原型。

### 阅读指引：Improved DDPM（应读）

§2 是对 DDPM 的复述（式 1–14，可用来自测）。重点是 **§3.1**（式 15–16，学习方差，对应本章 §8.2）和 **§3.2**（式 17，cosine 日程，对应 §8.3）。**§3.3**（式 18）按各 $`t`$ 的损失历史做重要性采样以降低 $`L_{\mathrm{vlb}}`$ 的梯度噪声，是 [08 章](08-parameterization-weighting.md)时间步采样的前身。**§4** 的跳步采样（式 19）在 [09 章](09-samplers.md)有更好的替代。

## 10. 练习

**练习 1（推导）：用联合高斯重推后验。** 给定 $`x_0`$，$`(x_{t-1},x_t)`$ 是联合高斯。用高斯条件公式 $`\mathbb E[a\mid b]=\mathbb E[a]+\mathop{\mathrm{Cov}}\nolimits(a,b)\mathop{\mathrm{Var}}\nolimits(b)^{-1}(b-\mathbb E[b])`$ 和 $`\mathop{\mathrm{Var}}\nolimits(a\mid b)=\mathop{\mathrm{Var}}\nolimits(a)-\mathop{\mathrm{Cov}}\nolimits(a,b)^2/\mathop{\mathrm{Var}}\nolimits(b)`$（一维）得到 $`\tilde\mu_t`$ 与 $`\tilde\beta_t`$。

<details><summary>提示与答案</summary>

提示：先写出四个矩，协方差来自 $`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t`$。

给定 $`x_0`$：$`\mathbb E[x_{t-1}]=\sqrt{\bar\alpha_{t-1}}x_0`$，$`\mathop{\mathrm{Var}}\nolimits(x_{t-1})=1-\bar\alpha_{t-1}`$，$`\mathbb E[x_t]=\sqrt{\bar\alpha_t}x_0`$，$`\mathop{\mathrm{Var}}\nolimits(x_t)=1-\bar\alpha_t`$，$`\mathop{\mathrm{Cov}}\nolimits(x_{t-1},x_t)=\sqrt{\alpha_t}(1-\bar\alpha_{t-1})`$。

条件方差：$`(1-\bar\alpha_{t-1})-\frac{\alpha_t(1-\bar\alpha_{t-1})^2}{1-\bar\alpha_t}=(1-\bar\alpha_{t-1})\frac{1-\bar\alpha_t-\alpha_t+\bar\alpha_t}{1-\bar\alpha_t}=\frac{(1-\bar\alpha_{t-1})\beta_t}{1-\bar\alpha_t}=\tilde\beta_t`$。

条件均值：$`\sqrt{\bar\alpha_{t-1}}x_0+\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}(x_t-\sqrt{\bar\alpha_t}x_0)`$。$`x_0`$ 的系数为 $`\sqrt{\bar\alpha_{t-1}}\big(1-\frac{\alpha_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\big)=\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}`$，与 §3.3 一致。

</details>

**练习 2（推导）：$`x_0`$ 参数化的权重。** 令网络输出 $`\hat x_0`$，均值取 $`\mu_\theta=\tilde\mu_t(x_t,\hat x_0)`$。把 $`L_{t-1}`$ 写成 $`\Vert x_0-\hat x_0\Vert^2`$ 的带权形式，并用 §6.2 的换算核对它与 ε 形式一致。

<details><summary>提示与答案</summary>

提示：$`\tilde\mu_t`$ 对 $`x_0`$ 线性，$`x_t`$ 项相减抵消。

$`\tilde\mu_t(x_t,x_0)-\tilde\mu_t(x_t,\hat x_0)=c_t(x_0-\hat x_0)`$，其中 $`c_t=\sqrt{\bar\alpha_{t-1}}\beta_t/(1-\bar\alpha_t)`$。所以权重是 $`\frac{c_t^2}{2\sigma_t^2}=\frac{\bar\alpha_{t-1}\beta_t^2}{2\sigma_t^2(1-\bar\alpha_t)^2}`$。

核对：$`\Vert\epsilon-\epsilon_\theta\Vert^2=\frac{\bar\alpha_t}{1-\bar\alpha_t}\Vert x_0-\hat x_0\Vert^2`$，乘以 ε 权重 $`\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}`$ 得 $`\frac{\bar\alpha_t\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)^2}`$，而 $`\bar\alpha_t/\alpha_t=\bar\alpha_{t-1}`$，两者相同。

</details>

**练习 3（反事实）：只用两步。** 取 $`T=2`$，数据是 ±1 两个点，$`\bar\alpha_2\approx0`$。训练到最优后祖先采样能生成正确分布吗？问题出在哪一步？

<details><summary>提示与答案</summary>

提示：看 §4.2 的图，想想 $`q(x_1\mid x_2)`$ 的形状。

不能。$`\bar\alpha_2\approx0`$ 要求至少一步的 $`\beta`$ 接近 1。若 $`\beta_2`$ 大，$`x_2`$ 几乎不含 $`x_1`$ 的信息，真实的 $`q(x_1\mid x_2)`$ 接近边缘 $`q_1`$，是双峰；模型用单个高斯拟合，最优均值落在两峰之间，方差固定，采出的 $`x_1`$ 是一个单峰团。若 $`\beta_1`$ 大，困难移到最后一步：$`x_1`$ 几乎看不出 $`x_0`$ 是 $`+1`$ 还是 $`-1`$，模型输出的均值落在 0 附近。ELBO 的推导没有错，它只是一个更松的上界：$`L_1`$ 项里 $`p_\theta`$ 的函数族装不下目标。噪声预测再精确也修不好，这是模型族的限制，步数多了才消失。

</details>

**练习 4（诊断）：最后一步多加了噪声。** 某实现在 $`t=1`$ 时也加了 $`\sqrt{\beta_1}z`$。toy 日程下八高斯的生成样本会怎样？换成 $`T=1000`$、$`\beta_1=10^{-4}`$ 的图像模型呢？

<details><summary>提示与答案</summary>

每个输出点多了标准差 $`\sqrt{\beta_1}=0.01`$ 的噪声。toy 中团的标准差从 0.08 变为 $`\sqrt{0.08^2+0.01^2}\approx0.0806`$，看不出来。图像在 $`[-1,1]`$ 上，0.01 约等于 255 级中的 1.3 级，表现为轻微的高频颗粒，肉眼不明显但会拉低似然与 FID。若错把更大的 $`\beta`$（比如下标错位用了 $`\beta_T`$）用在最后一步，样本会明显发糊带噪，这是时间下标错位的典型症状。

</details>

**练习 5（诊断）：损失不降。** 训练二维八高斯，$`L_{\mathrm{simple}}`$（两维平均）从 1.0 降到 0.3 附近后不再下降。同事认为网络欠拟合，建议加宽网络。怎样判断？

<details><summary>提示与答案</summary>

提示：§7.3 右图。

无权噪声 MSE 的下限不为零。用解析最优预测（或一个训练充分的大网络）算出各 $`t`$ 的下限再平均：本例下限 0.30，网络 0.31，加宽网络不会明显降低损失。该看的是与下限的差距在哪些 $`t`$ 上（本例在 $`t\approx10`$ 附近），以及样本本身。

</details>

**练习 6（推导）：数据没归一化时的 $`L_T`$。** 图像像素留在 $`[0,255]`$，$`32\times32\times3`$，DDPM 日程 $`\bar\alpha_T=4\times10^{-5}`$，设像素均方值为 $`128^2`$。估算 $`L_T`$ 并解释后果。

<details><summary>提示与答案</summary>

$`D=3072`$，$`\Vert x_0\Vert^2\approx3072\times16384\approx5.0\times10^7`$。$`L_T\approx\frac12\bar\alpha_T\Vert x_0\Vert^2\approx\frac12\times4\times10^{-5}\times5.0\times10^7\approx1000`$ nat（其余两项之和接近 0）。归一化到 $`[-1,1]`$ 后 $`\Vert x_0\Vert^2\le3072`$，$`L_T\le0.06`$ nat。未归一化时 $`x_T`$ 的均值 $`\sqrt{\bar\alpha_T}x_0`$ 每维约 0.8，与标准差 1 同量级，采样起点与训练分布不匹配，生成从第一步起就偏离。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)`$，两个高斯 | 配方：精度相加得 $`\tilde\beta_t`$；均值是 $`\sqrt{\bar\alpha_{t-1}}x_0`$ 与 $`x_t/\sqrt{\alpha_t}`$ 的加权平均，权重 $`\beta_t/(1-\bar\alpha_t)`$ |
| $`q(x_{t-1}\mid x_t)\propto q(x_t\mid x_{t-1})\,q_{t-1}(x_{t-1})`$，$`\beta_t`$ 小 | 窄窗口内 $`\log q`$ 线性 → 反向一步近似高斯，均值 $`\approx x_t/\sqrt{\alpha_t}+\beta_t\nabla\log q_t`$ |
| $`-\log p_\theta(x_0)=-\log\mathbb E_q\big[p_\theta(x_{0:T})/q(x_{1:T}\mid x_0)\big]`$ | Jensen → 代入两条链 → $`t\ge2`$ 用贝叶斯翻转 $`q(x_t\mid x_{t-1})`$ → 望远镜相消 → $`L_T+\sum_{t\ge2}L_{t-1}+L_0`$ |
| 两个各向同性高斯的 KL；$`x_0=(x_t-\sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}`$ 代入 $`\tilde\mu_t`$ | $`\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)`$；$`L_{t-1}=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\mathbb E\Vert\epsilon-\epsilon_\theta\Vert^2+C_t`$；丢权重得 $`L_{\mathrm{simple}}`$ |
| MSE 最优解是条件均值；$`\nabla_{x_t}\log q(x_t\mid x_0)=-\epsilon/\sqrt{1-\bar\alpha_t}`$ | $`s_\theta=-\epsilon_\theta/\sqrt{1-\bar\alpha_t}`$；$`\mu_\theta=\frac{1}{\sqrt{\alpha_t}}(x_t+\beta_ts_\theta)`$；祖先采样的两种读法 |
| 全方差公式用于 $`x_{t-1}\mid x_t`$ | $`\mathop{\mathrm{Cov}}\nolimits=\tilde\beta_tI+c_t^2\mathop{\mathrm{Cov}}\nolimits(x_0\mid x_t)`$，对 $`x_t`$ 平均；点数据得 $`\tilde\beta_t`$，标准高斯数据得 $`\beta_t`$ |

## 一段话总结

DDPM 把生成建成一条反向马尔可夫链，去逆转一条固定的加噪链。因为每步噪声小，反向一步可以用高斯近似；因为知道 $`x_0`$ 时反向一步有闭式的高斯后验（两个高斯相乘，均值是 $`x_0`$ 与 $`x_t`$ 两侧估计的精度加权插值），负对数似然的变分上界可以拆成逐步的高斯 KL。把后验均值里唯一未知的 $`\epsilon`$ 交给网络预测，每个 KL 就变成带权的噪声 MSE，它正是该噪声水平上的去噪 score matching，$`\epsilon_\theta`$、score 与 $`\hat x_0`$ 线性互换。丢掉 ELBO 权重的 $`L_{\mathrm{simple}}`$ 牺牲似然、换来样本质量，把“各噪声水平怎么加权”变成独立的设计维度。采样沿链逐步进行，每步是“沿 score 走一步再补噪声”，反向方差的最优值夹在 $`\tilde\beta_t`$ 与 $`\beta_t`$ 之间。留给后面的问题：$`T\to\infty`$ 时这条链是什么（06 章）；能否不走满 $`T`$ 步（09 章）；权重、日程与预测目标怎么选（08 章）。

## 来源

- Sohl-Dickstein, Weiss, Maheswaranathan & Ganguli, *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*, ICML 2015，[arXiv:1503.03585](https://arxiv.org/abs/1503.03585)。
- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)。
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021，[arXiv:2102.09672](https://arxiv.org/abs/2102.09672)。
- 图由 `scripts/figures/book05_analytic.py`（闭式曲线与固定种子的正向散点）和 `scripts/figures/book05_toy.py`（二维训练、采样与 ELBO 各项，约 6 秒）生成，均从仓库根目录运行。§7.2、§7.3 的数字来自后者的输出；§6.4、§8.1 的权重与方差比由前者按闭式算出。
- 动手入口：[旧 02 章 §5 二维八高斯实验](../chapters/_archive/02-diffusion.md)、[CPU 实测报告](../experiment-report.md)、[DDPM 解析对照](../ddpm-oracle-report.md)。延伸阅读：[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)、[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)。

下一章：[06 · SDE 统一视角与概率流 ODE](06-sde-probability-flow.md)。
