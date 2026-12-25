# 06 · SDE 统一视角与概率流 ODE

**先修：** [04 Score 与 Langevin 动力学](04-score-langevin.md)（score、去噪 score matching、Tweedie 公式、Langevin 采样、NCSN 的多噪声尺度）；[05 DDPM](05-ddpm.md)（正向加噪、一步闭式、后验 $`q(x_{t-1}\mid x_t,x_0)`$、ε 预测与 score 的换算、祖先采样）；[01 概率工具](01-probability-tools.md)（高斯线性组合的均值与方差）。不要求学过随机微分方程，本章从离散更新取极限把它引入。符号见[符号表](../notation.md)。

**时间约定。** 本章用连续时间 $`u\in[0,1]`$，**$`u=0`$ 是数据，$`u=1`$ 是噪声**，与 DDPM 的离散索引同向：$`u=t/T`$。高斯路径写成 $`x_u=\alpha(u)x_0+\sigma(u)\epsilon`$，其中 $`\alpha(u)`$ 对应 DDPM 的 $`\sqrt{\bar\alpha_t}`$，$`\sigma(u)`$ 对应 $`\sqrt{1-\bar\alpha_t}`$。Score SDE 论文把这个时间写作 $`t\in[0,T]`$，方向相同；[07 章](07-flow-matching.md)的 flow matching 时间方向相反（0 是噪声）。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 离散更新 $`x\leftarrow x+f\,\Delta u+g\sqrt{\Delta u}\,z`$ 的极限是 SDE；线性 SDE 的 $`f,g`$ 与路径系数 $`\alpha,\sigma`$ 互相决定 | 08 章换噪声日程，09 章设计求解器 |
| DDPM 的极限是 VP-SDE，NCSN 的极限是 VE-SDE；两者差一个坐标缩放，共同的不变量是信噪比 $`S(u)=\alpha^2/\sigma^2`$ | 08 章 EDM 的 σ 坐标，11 章潜空间日程 |
| Fokker–Planck 方程；概率流 ODE $`\tfrac{dx}{du}=f-\tfrac12g^2\nabla\log p_u`$ 与 SDE 的边缘分布逐时刻相同；反向 SDE 的漂移是 $`f-g^2\nabla\log p_u`$ | 07 章速度场，09 章 DDIM 与确定性采样，15 章一致性模型 |
| 沿概率流 ODE 累加散度得到精确对数似然 | 14 章似然评价 |
| 连续时间 ELBO 写成对 SNR 的积分，只依赖两个端点的 SNR；其他训练目标是它的加权版本 | 08 章损失加权与时间步采样 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

往一张照片上不停撒噪声，最后只剩噪点；生成就是把这段录像倒着放。04、05 两章把录像切成固定的若干帧，本章把每一步切到无限细，得到一段连续的录像。

想象一滴墨水落进水里。单个墨粒被水分子撞来撞去，走得歪歪扭扭，每次都不同；整团墨的浓淡却平滑、确定地变化。生成模型只关心浓淡，也就是样本的整体分布。同一段浓淡变化可以由两种粒子运动产生：一种一路抖动，一种不抖、沿光滑路线走。倒放时两种都能从噪声回到数据，而且都只需要知道一件事：在每个位置，往哪边走墨更浓。

不抖的那种走法可逆，沿着它能算出每个样本的精确概率。最后，把“过了多久”换成“还剩多少信号”来计时，DDPM 与 NCSN 就成了同一件事的两种写法。

## 1. 动机：步数趋于无穷之后

主线图是“把简单分布沿一条概率路径 $`p_u`$ 运输到数据分布”。04、05 两章各给了一种做法：

- NCSN（04 章）：准备一串从大到小的噪声标准差 $`\sigma_1\gt\cdots\gt\sigma_L`$，学每个噪声水平下的 score，采样时逐级跑 Langevin。
- DDPM（05 章）：定义 $`T`$ 步马尔可夫加噪链，学反向每一步的高斯均值，采样时走祖先采样。

两者留下三个缺口。

1. **它们是什么关系？** 05 章已经看到 ε 预测与 score 只差一个系数 $`-1/\sigma`$，训练目标几乎相同，但采样算法看起来完全不同。
2. **步数是模型的一部分吗？** DDPM 用 $`T=1000`$ 步训练，采样也走 1000 步。能否训练和采样用不同的步数，甚至换一种采样算法？
3. **似然只有下界。** ELBO 给的是 $`\log p_\theta(x)`$ 的下界，没有精确值。

本章的回答是让步数趋于无穷。加噪链变成一个随机微分方程（stochastic differential equation, SDE），于是：

- NCSN 与 DDPM 成为同一个 SDE 框架里两组不同的系数（§3）；
- 模型只学一个连续时间的 score 函数 $`s_\theta(x,u)\approx\nabla_x\log p_u(x)`$，采样变成“数值求解一个微分方程”，步数和算法在训练之后再选（§5，求解器留给 [09 章](09-samplers.md)）；
- 存在一个**确定性**的常微分方程（概率流 ODE），它的边缘分布和 SDE 完全相同，沿它可以算出精确似然（§5、§6）。

**在主线图中的位置：** 本章不换路径、不换预测目标、不换表示空间，而是把“概率路径 $`p_u`$、由 score 刻画、沿 SDE/ODE 生成”这个框架本身搭起来。之后每一章都是在这个框架里改一格。

## 2. 从离散更新到 SDE

### 2.1 噪声项为什么是 $`\sqrt{\Delta u}`$

把时间区间 $`[0,1]`$ 切成 $`N`$ 步，步长 $`\Delta u=1/N`$，每步加一个独立高斯扰动：

```math
W_{k+1}=W_k+c(\Delta u)\,z_k,\qquad z_k\sim\mathcal N(0,1)\ \text{独立},\quad W_0=0 .
```

问题是每步的标准差 $`c(\Delta u)`$ 应该怎样随步长缩小，才能在 $`N\to\infty`$ 时得到一个有意义的极限。独立变量之和的方差等于方差之和（01 章），所以终点方差是

```math
\mathrm{Var}(W_N)=N\,c(\Delta u)^2=\frac{c(\Delta u)^2}{\Delta u}.
```

三种选择：

- $`c=\Delta u`$：$`\mathrm{Var}=\Delta u\to0`$，噪声在极限下消失。
- $`c`$ 与步长无关：$`\mathrm{Var}=c^2N\to\infty`$，发散。
- $`c=\sqrt{\Delta u}`$：$`\mathrm{Var}=1`$，与 $`N`$ 无关。

只有第三种给出非平凡的极限（下图右）。代入数字：100 步时每步标准差 $`0.1`$，方差 $`100\times0.01=1`$；10000 步时每步标准差 $`0.01`$，方差 $`10000\times0.0001=1`$。它的含义是**方差与经过的时间成正比**：走过时间 $`h`$，累积的方差就是 $`h`$。把一步切成两个半步，方差 $`\Delta u/2+\Delta u/2`$ 仍是 $`\Delta u`$，所以切得多细都描述同一个过程（下图左）。

![左：同一条随机路径分别用 10、100、1000 步观察，粗步长的折线是细步长路径的抽样。右：终点方差随步数的变化，每步标准差取步长时方差趋于 0，取根号步长时恒为 1，取常数时发散；圆点为 4000 次模拟的实测](../assets/book06-brownian-scaling.png)

极限过程叫**布朗运动**（Brownian motion，也叫 Wiener 过程）$`W_u`$，由三条性质刻画：$`W_0=0`$；不相交时间段上的增量相互独立；增量 $`W_{u+h}-W_u\sim\mathcal N(0,hI)`$。记号 $`dW_u`$ 表示无穷小增量，可以读作“$`\sqrt{du}`$ 乘一个标准高斯”：

```math
dW_u\ \approx\ \sqrt{\Delta u}\;z,\qquad \mathbb E[dW_u]=0,\qquad \mathbb E[dW_u\,dW_u^\top]=du\,I .
```

**一个后果：路径不可导。** 增量的量级是 $`\sqrt{\Delta u}`$，除以 $`\Delta u`$ 得到 $`1/\sqrt{\Delta u}\to\infty`$。所以随机过程的方程不写成 $`dx/du=\cdots`$，而写成增量形式 $`dx=\cdots`$。

### 2.2 Itô SDE 与 Euler–Maruyama

在每一步里同时加一个确定性的位移和一个随机扰动：

```math
x_{u+\Delta u}=x_u+\underbrace{f(x_u,u)\,\Delta u}_{\text{漂移：量级 }\Delta u}+\underbrace{g(u)\sqrt{\Delta u}\;z}_{\text{扩散：量级 }\sqrt{\Delta u}},\qquad z\sim\mathcal N(0,I).
```

令 $`\Delta u\to0`$，把极限记成

```math
dx=f(x,u)\,du+g(u)\,dW_u .
```

这就是 Itô SDE。$`f`$ 叫漂移（drift）系数，$`g`$ 叫扩散（diffusion）系数。读这个式子的方式就是读上面的离散更新：SDE 是它的极限，离散更新是 SDE 最简单的数值解法，叫 **Euler–Maruyama 法**。漂移和噪声都在时间步的起点 $`x_u`$ 处取值，这是 Itô 约定；本章的 $`g`$ 只依赖时间，不同约定给出同一个过程，后面不需要 Itô 微积分的其他工具。

下面用十行代码模拟 §3 要推出的 VP-SDE（$`f=-\tfrac12\beta(u)x`$，$`g=\sqrt{\beta(u)}`$），并与 §2.3 的闭式对比：

```python
import numpy as np
rng = np.random.default_rng(0)
beta = lambda u: 0.1 + 19.9 * u                    # β(u)
N, x0 = 1000, 2.0
du = 1.0 / N                                       # Δu
x = np.full(100_000, x0)                           # 10 万条路径，都从 x_0 = 2 出发
for i in range(N):
    u = i * du
    f, g = -0.5 * beta(u) * x, np.sqrt(beta(u))    # 漂移 f(x,u)，扩散系数 g(u)
    x = x + f * du + g * np.sqrt(du) * rng.standard_normal(x.shape)   # 一步 Euler–Maruyama
    if i + 1 in (250, 1000):
        B = 0.1 * (u + du) + 9.95 * (u + du) ** 2  # ∫β
        print(f"u={u + du:.2f}  均值 {x.mean():.4f} (α x0 = {np.exp(-B / 2) * x0:.4f})  "
              f"方差 {x.var():.4f} (σ² = {1 - np.exp(-B):.4f})")
```

输出（NumPy，种子 0）：

```text
u=0.25  均值 1.4513 (α x0 = 1.4473)  方差 0.4759 (σ² = 0.4763)
u=1.00  均值 0.0151 (α x0 = 0.0131)  方差 1.0057 (σ² = 1.0000)
```

模拟的均值、方差与闭式 $`\alpha(u)x_0`$、$`\sigma(u)^2`$ 相差在千分之几，来自有限步长和有限样本。

### 2.3 线性 SDE 的均值与方差

训练时要从 $`x_0`$ 一步跳到任意时刻的 $`x_u`$，所以需要 $`x_u\mid x_0`$ 的闭式分布。扩散模型用的正向过程都是**线性**的：$`f(x,u)=f(u)\,x`$（带 $`x`$ 的 $`f(x,u)`$ 是漂移向量，只带 $`u`$ 的 $`f(u)`$ 是标量系数）。这时闭式可以直接算出来。

**条件分布是高斯。** 离散更新 $`x_{u+\Delta u}=(1+f\Delta u)\,x_u+g\sqrt{\Delta u}\,z`$ 每一步都是“乘一个常数，再加一个独立高斯”。从固定的 $`x_0`$ 出发，$`x_u`$ 是 $`x_0`$ 的倍数加上若干独立高斯的线性组合，所以是高斯（01 章）。只需要求它的均值和方差。

**均值。** 记 $`m(u)=\mathbb E[x_u\mid x_0]`$。对离散更新取期望，噪声项期望为零：

```math
m(u+\Delta u)=(1+f(u)\Delta u)\,m(u)\quad\Longrightarrow\quad \frac{m(u+\Delta u)-m(u)}{\Delta u}=f(u)\,m(u)\quad\xrightarrow{\ \Delta u\to0\ }\quad m'(u)=f(u)\,m(u).
```

**方差。** 记每维方差 $`V(u)=\mathrm{Var}(x_u\mid x_0)`$。$`x_u`$ 与新噪声 $`z`$ 独立，方差按系数平方相加：

```math
V(u+\Delta u)=(1+f\Delta u)^2\,V(u)+g^2\Delta u=V(u)+\big(2f\,V(u)+g^2\big)\Delta u+f^2V(u)\,\Delta u^2 .
```

移项、除以 $`\Delta u`$、取极限，$`\Delta u^2`$ 项消失：

```math
V'(u)=2f(u)\,V(u)+g(u)^2 .
```

**与路径系数对应。** 把解写成 $`x_u\mid x_0\sim\mathcal N\big(\alpha(u)x_0,\ \sigma(u)^2I\big)`$，即 $`m=\alpha x_0`$、$`V=\sigma^2`$，初值 $`\alpha(0)=1`$、$`\sigma(0)=0`$。上面两个方程变成

```math
\alpha'=f\,\alpha,\qquad (\sigma^2)'=2f\,\sigma^2+g^2 .
```

反过来解出 $`f`$ 和 $`g`$。第一式给 $`f=\alpha'/\alpha`$。第二式移项并代入 $`f`$：$`g^2=(\sigma^2)'-2(\alpha'/\alpha)\sigma^2`$。右边正好是商的求导法则 $`\big(\sigma^2/\alpha^2\big)'=\big((\sigma^2)'-2(\alpha'/\alpha)\sigma^2\big)/\alpha^2`$ 的分子，所以

```math
\boxed{\,f(u)=\frac{\alpha'(u)}{\alpha(u)},\qquad g(u)^2=\alpha(u)^2\,\frac{d}{du}\!\left(\frac{\sigma(u)^2}{\alpha(u)^2}\right)\,}
```

**直觉：** $`f`$ 决定数据系数衰减多快；$`g^2`$ 决定噪信比 $`\sigma^2/\alpha^2`$ 增长多快。$`g^2\ge0`$ 要求噪信比单调不减，也就是信噪比单调不增。任何满足这个条件的高斯路径 $`(\alpha,\sigma)`$ 都对应一个线性 SDE，反之亦然：**选一条噪声日程和选一个线性 SDE 是同一件事。**

**手算一例。** 取常数 $`f=-1`$、$`g^2=2`$。由 $`\alpha'=-\alpha`$ 得 $`\alpha=e^{-u}`$；试 $`\sigma^2=1-e^{-2u}`$，左边 $`(\sigma^2)'=2e^{-2u}`$，右边 $`-2(1-e^{-2u})+2=2e^{-2u}`$，吻合。从 $`x_0=2`$ 出发，$`u=0.5`$ 时 $`\alpha=0.607`$、$`\sigma^2=0.632`$，所以 $`x_{0.5}\sim\mathcal N(1.213,\,0.632)`$。反向代入方框：$`\sigma^2/\alpha^2=e^{2u}-1`$，求导乘 $`\alpha^2`$ 得 $`2e^{2u}\cdot e^{-2u}=2=g^2`$。

这个条件分布 $`p_u(x\mid x_0)`$ 在 Score SDE 论文里叫扰动核（perturbation kernel）。它有闭式，训练时就能像 DDPM 那样一步采出 $`x_u`$，不需要模拟 SDE。

**推导起点：** $`x_{u+\Delta u}=(1+f\Delta u)x_u+g\sqrt{\Delta u}\,z`$，对它取期望、取方差。

## 3. VP 与 VE：DDPM 与 NCSN 的连续极限

### 3.1 DDPM 的极限是 VP-SDE

DDPM 的正向一步（05 章）是

```math
x_t=\sqrt{1-\beta_t}\;x_{t-1}+\sqrt{\beta_t}\;z_t,\qquad t=1,\ldots,T .
```

令 $`\Delta u=1/T`$、$`u=t/T`$。步数加倍时，每一步的噪声方差要减半，总噪声量才不变，所以 $`\beta_t`$ 应与步长成正比。定义连续函数 $`\beta(u)`$ 使

```math
\beta_t=\beta(u)\,\Delta u .
```

DDPM 的线性日程（$`T=1000`$，$`\beta_t`$ 从 $`10^{-4}`$ 到 $`0.02`$）对应 $`\beta(u)=T\beta_t`$ 从 $`0.1`$ 线性增到 $`20`$，即 $`\beta(u)=0.1+19.9u`$。

代入后对平方根做一阶 Taylor 展开 $`\sqrt{1-a}=1-\tfrac12a+O(a^2)`$，其中 $`a=\beta(u)\Delta u`$（DDPM 里最大的 $`a=0.02`$：$`\sqrt{0.98}=0.98995`$，近似值 $`0.99`$，差 $`5\times10^{-5}`$）：

```math
\begin{aligned}
x_{u}&=\sqrt{1-\beta(u)\Delta u}\;x_{u-\Delta u}+\sqrt{\beta(u)\Delta u}\;z\\ &=x_{u-\Delta u}-\tfrac12\beta(u)\,x_{u-\Delta u}\,\Delta u+\sqrt{\beta(u)}\,\sqrt{\Delta u}\;z+O(\Delta u^2).
\end{aligned}
```

对照 §2.2 的模板 $`x+f\Delta u+g\sqrt{\Delta u}\,z`$，读出 $`f=-\tfrac12\beta(u)x`$、$`g=\sqrt{\beta(u)}`$：

```math
\boxed{\,dx=-\tfrac12\beta(u)\,x\,du+\sqrt{\beta(u)}\;dW_u\,}\qquad\text{（VP-SDE）}
```

**路径系数。** 记 $`B(u)=\int_0^u\beta(r)\,dr`$。由 §2.3，$`\alpha'=-\tfrac12\beta\alpha`$ 且 $`\alpha(0)=1`$，解为 $`\alpha(u)=e^{-B(u)/2}`$。噪声系数用 $`g^2=\alpha^2(\sigma^2/\alpha^2)'`$：

```math
\frac{d}{du}\!\left(\frac{\sigma^2}{\alpha^2}\right)=\frac{g^2}{\alpha^2}=\beta(u)\,e^{B(u)}=\frac{d}{du}e^{B(u)}
\quad\Longrightarrow\quad
\frac{\sigma^2}{\alpha^2}=e^{B(u)}-1
\quad\Longrightarrow\quad
\sigma(u)^2=1-e^{-B(u)} .
```

第二步用了初值 $`\sigma(0)=0`$。所以

```math
x_u\mid x_0\ \sim\ \mathcal N\!\Big(e^{-B(u)/2}\,x_0,\ \big(1-e^{-B(u)}\big)I\Big),\qquad \alpha(u)^2+\sigma(u)^2=1 .
```

$`\alpha^2+\sigma^2=1`$ 就是**方差保持**（variance preserving, VP）：数据是单位方差时，$`x_u`$ 的方差始终为 1。

**与离散 DDPM 对照。** 离散的累积系数是 $`\bar\alpha_t=\prod_{s\le t}(1-\beta_s)`$。取对数并用 $`\log(1-a)\approx-a`$：$`\log\bar\alpha_t\approx-\sum_{s\le t}\beta(s/T)\,\Delta u\to-B(u)`$，所以 $`\bar\alpha_t\to e^{-B(u)}=\alpha(u)^2`$。数值上（$`T=1000`$ 线性日程）：

| $`t`$ | 100 | 250 | 500 | 1000 |
| --- | --- | --- | --- | --- |
| 离散 $`\sqrt{\bar\alpha_t}`$ | 0.9471 | 0.7239 | 0.2803 | 0.00635 |
| 连续 $`\alpha(t/T)=e^{-B/2}`$ | 0.9467 | 0.7237 | 0.2812 | 0.00657 |

1000 步的 DDPM 已经非常接近它的连续极限。

### 3.2 NCSN 的极限是 VE-SDE

NCSN（04 章）在第 $`i`$ 个噪声水平上直接用 $`x_i=x_0+\sigma_iz`$。这里沿加噪方向编号，$`\sigma_i`$ 随 $`i`$ 增大，与 04 章和 §1 的从大到小相反。把相邻水平连成马尔可夫链：从 $`x_{i-1}`$ 到 $`x_i`$ 需要补上方差 $`\sigma_i^2-\sigma_{i-1}^2`$（独立高斯的方差相加），

```math
x_i=x_{i-1}+\sqrt{\sigma_i^2-\sigma_{i-1}^2}\;z_{i-1}.
```

令 $`\sigma_i=\sigma(u_i)`$、$`u_i=i/N`$。相邻方差之差是 $`\sigma(u)^2`$ 的差分：$`\sigma_i^2-\sigma_{i-1}^2=\tfrac{d\sigma^2}{du}\Delta u+O(\Delta u^2)`$。于是

```math
x_{u+\Delta u}=x_u+\sqrt{\frac{d\sigma(u)^2}{du}}\;\sqrt{\Delta u}\;z ,
```

对照模板，$`f=0`$，$`g=\sqrt{d\sigma^2/du}`$：

```math
\boxed{\,dx=\sqrt{\frac{d\,\sigma(u)^2}{du}}\;dW_u\,}\qquad\text{（VE-SDE）}
```

这与 §2.3 的通式一致：$`\alpha\equiv1`$ 时 $`f=0`$、$`g^2=(\sigma^2)'`$。扰动核是 $`x_u\mid x_0\sim\mathcal N(x_0,\sigma(u)^2I)`$。数据不缩小，噪声越加越大，总方差发散，所以叫**方差爆炸**（variance exploding, VE）。NCSN 用几何级数 $`\sigma(u)=\sigma_{\min}(\sigma_{\max}/\sigma_{\min})^u`$，此时 $`g(u)=\sigma(u)\sqrt{2\ln(\sigma_{\max}/\sigma_{\min})}`$。VE 的 $`\sigma(0)=\sigma_{\min}`$ 是一个小正数，$`u=0`$ 处的分布是被 $`\sigma_{\min}`$ 轻微模糊过的数据。

### 3.3 两者是同一族

| | 来源 | $`f(x,u)`$ | $`g(u)^2`$ | $`\alpha(u)`$ | $`\sigma(u)^2`$ | 噪声端 $`p_1`$ |
| --- | --- | --- | --- | --- | --- | --- |
| VP | DDPM | $`-\tfrac12\beta(u)x`$ | $`\beta(u)`$ | $`e^{-B(u)/2}`$ | $`1-e^{-B(u)}`$ | $`\approx\mathcal N(0,I)`$ |
| VE | NCSN | $`0`$ | $`\tfrac{d}{du}\sigma(u)^2`$ | $`1`$ | $`\sigma(u)^2`$ | $`\approx\mathcal N(0,\sigma_{\max}^2I)`$ |

![左：VP 的数据系数从 1 降到 0，噪声系数从 0 升到 1，单位方差数据的总标准差恒为 1。中：VE 的数据系数恒为 1，噪声系数按几何级数从 0.01 升到 50，总标准差随之爆炸。右：两者的 log SNR 都单调下降，VP 从约 9 降到约 -10，VE 沿直线从约 9 降到约 -8](../assets/book06-vp-ve-schedules.png)

**VP 和 VE 只差一个坐标缩放。** 对任意高斯路径 $`x_u=\alpha x_0+\sigma\epsilon`$，两边除以 $`\alpha`$：

```math
\bar x_u:=\frac{x_u}{\alpha(u)}=x_0+\frac{\sigma(u)}{\alpha(u)}\,\epsilon .
```

$`\bar x_u`$ 是一条 VE 路径，噪声标准差是 $`\bar\sigma=\sigma/\alpha`$。也就是说，VP 路径上的每个状态除以 $`\alpha(u)`$ 就落到 VE 路径上，一一对应。

例如 §3.1 的 VP 日程在 $`u=0.5`$ 处 $`\alpha=0.281`$、$`\sigma=0.960`$。同一个带噪样本，VP 记作 $`0.281x_0+0.960\epsilon`$，除以 $`0.281`$ 后 VE 记作 $`x_0+3.41\epsilon`$。

score 也只差一个因子。记 $`\bar x_u`$ 的密度为 $`\bar p_u`$。变量替换（01 章）给 $`\log p_u(x)=\log\bar p_u(x/\alpha)-D\log\alpha`$（$`D`$ 是维数），第二项与 $`x`$ 无关，对 $`x`$ 求导用链式法则：$`\nabla_x\log p_u(x)=\tfrac1{\alpha}\nabla_{\bar x}\log\bar p_u(\bar x)`$。一个 VP 的 score 网络包一层输入输出缩放就是一个 VE 的 score 网络。

缩放不改变的量是**信噪比**（signal-to-noise ratio）

```math
S(u)=\frac{\alpha(u)^2}{\sigma(u)^2}.
```

上例两种写法分别给 $`0.281^2/0.960^2`$ 和 $`1/3.41^2`$，都等于 $`0.086`$。

全书把对数信噪比记作 $`\ell(u)=\log S(u)`$。上图右把两种 SDE 画在同一个坐标上：它们都只是一条单调下降的 $`\ell(u)`$ 曲线，区别在曲线的形状和端点，以及网络看到的输入尺度。§8 会看到似然目标只依赖这条曲线的两个端点；输入尺度、曲线形状怎样影响训练是 [08 章](08-parameterization-weighting.md)的主题。

Score SDE 论文还提出了 sub-VP SDE（漂移与 VP 相同，扩散系数更小，方差处处不超过 VP），在似然上略好；它是同一族里的另一组系数，本章不展开。

**推导起点：** DDPM 一步更新代入 $`\beta_t=\beta(u)\Delta u`$ 并展开 $`\sqrt{1-a}`$；NCSN 相邻噪声水平的方差差分。

## 4. Fokker–Planck 方程：密度怎样随时间变化

SDE 描述的是单个样本的随机运动。生成模型关心的是所有样本构成的密度 $`p_u(x)`$ 怎样演化。这一节推出 $`p_u`$ 满足的偏微分方程，它是下一节概率流 ODE 的全部依据。

### 4.1 两种流量

先看一维。把概率想成一种流体，$`J(x,u)`$ 表示单位时间内从左向右穿过点 $`x`$ 的概率量（流量）。小区间 $`[x,x+dx]`$ 里的概率 $`p\,dx`$ 的变化率等于左边流入减右边流出：

```math
\partial_u p\;dx=J(x,u)-J(x+dx,u)=-\partial_xJ\;dx\quad\Longrightarrow\quad\partial_up=-\partial_xJ .
```

流量有两个来源：

- **漂移。** 粒子以速度 $`f`$ 运动，流量是“密度 × 速度”：$`J_{\text{漂移}}=f\,p`$。只有这一项时得到**连续性方程**（continuity equation）$`\partial_up=-\partial_x(fp)`$，它描述确定性运动下的密度演化，也是 07 章 flow matching 的出发点。
- **扩散。** 每个粒子各自随机抖动，没有偏好的方向。但若左边粒子比右边多，从左向右越过 $`x`$ 的粒子就比反向的多，净流量从密处指向疏处，与密度的斜率成正比：$`J_{\text{扩散}}=-\tfrac12g^2\,\partial_xp`$。

系数 $`\tfrac12g^2`$ 可以由纯噪声的一步看出来。只有扩散时 $`x_{u+\Delta u}=x_u+g\sqrt{\Delta u}\,z`$，新密度是旧密度在随机位移上的平均。对 $`p_u`$ 做二阶 Taylor 展开，并用 $`\mathbb E[z]=0`$、$`\mathbb E[z^2]=1`$：

```math
p_{u+\Delta u}(x)=\mathbb E_z\big[p_u(x-g\sqrt{\Delta u}\,z)\big]
=p_u(x)-g\sqrt{\Delta u}\;\mathbb E[z]\;\partial_xp_u+\tfrac12g^2\Delta u\;\mathbb E[z^2]\;\partial_x^2p_u+\cdots
=p_u(x)+\tfrac12g^2\Delta u\;\partial_x^2p_u+\cdots
```

即 $`\partial_up=\tfrac12g^2\partial_x^2p`$（热方程）。与 $`\partial_up=-\partial_xJ`$ 对照，正好读出 $`J_{\text{扩散}}=-\tfrac12g^2\partial_xp`$。一阶项因 $`\mathbb E[z]=0`$ 消失，留下的是二阶导数；$`\tfrac12`$ 来自 Taylor 展开的二阶系数，$`g^2\Delta u`$ 来自位移的方差。

两种流量相加，就得到一维的 Fokker–Planck 方程 $`\partial_up=-\partial_x(fp)+\tfrac12g^2\partial_x^2p`$。

### 4.2 完整推导

上面分开处理了漂移和扩散，而且只有一维。下面同时处理两者，对任意维数、任意漂移 $`f(x,u)`$ 成立。

**思路。** 我们知道样本怎样走一步，想知道密度怎样变。中间的桥是平均值：任取一个函数 $`\varphi(x)`$ 当探针，$`\mathbb E[\varphi(x_u)]`$ 既能从样本的一步更新算，也能写成 $`\int\varphi\,p_u\,dx`$。两种算法对所有探针都一致，就锁定了 $`p_u`$ 的变化。

**记号。** 向量场 $`F`$ 的散度 $`\nabla\cdot F=\sum_i\partial_iF_i`$ 是一点附近的净流出率，一维时就是 $`\partial_xF`$。Laplace 算子 $`\nabla^2\varphi=\sum_i\partial_i^2\varphi`$ 是标量，一维时就是二阶导数。$`H_\varphi`$ 是二阶导数矩阵，$`(H_\varphi)_{ij}=\partial_i\partial_j\varphi`$，它的迹等于 $`\nabla^2\varphi`$。

**第一步：展开。** 取光滑、在远处为零的 $`\varphi`$，记一步的位移为 $`\Delta x=f(x_u,u)\Delta u+g(u)\sqrt{\Delta u}\,z`$，二阶 Taylor 展开：

```math
\varphi(x_u+\Delta x)=\varphi(x_u)+\nabla\varphi(x_u)^\top\Delta x+\tfrac12\,\Delta x^\top H_\varphi(x_u)\,\Delta x+O(\lVert\Delta x\rVert^3).
```

**第二步：取期望。** 先固定 $`x_u`$，对新噪声 $`z`$ 取期望（$`z`$ 与 $`x_u`$ 独立，$`\mathbb E[z]=0`$，$`\mathbb E[zz^\top]=I`$）：

- 一阶项：$`\mathbb E[\Delta x]=f\,\Delta u`$。
- 二阶项：$`\mathbb E[\Delta x\,\Delta x^\top]=g^2\Delta u\,I+ff^\top\Delta u^2`$，$`f`$ 与 $`z`$ 的交叉项含 $`\mathbb E[z]=0`$ 而消失。把二次型写成分量 $`\sum_{ij}(H_\varphi)_{ij}\,\Delta x_i\Delta x_j`$，取期望后主阶只剩 $`i=j`$ 的项，每项 $`g^2\Delta u`$，合计 $`g^2\Delta u\sum_i\partial_i^2\varphi=g^2\Delta u\,\nabla^2\varphi`$。
- 余项：$`\lVert\Delta x\rVert^3`$ 的量级是 $`\Delta u^{3/2}`$，除以 $`\Delta u`$ 后仍趋于零。

噪声的位移是 $`\sqrt{\Delta u}`$ 量级，平方后才是 $`\Delta u`$，所以必须展开到二阶。

再对 $`x_u\sim p_u`$ 取期望：

```math
\mathbb E\big[\varphi(x_{u+\Delta u})\big]-\mathbb E\big[\varphi(x_u)\big]=\Delta u\;\mathbb E_{x\sim p_u}\!\Big[f\cdot\nabla\varphi+\tfrac12g^2\nabla^2\varphi\Big]+O(\Delta u^{3/2}).
```

左边按期望的定义等于 $`\int\varphi(x)\big(p_{u+\Delta u}(x)-p_u(x)\big)dx`$。两边除以 $`\Delta u`$ 并取极限：

```math
\int\varphi\;\partial_up_u\;dx=\int p_u\,\big(f\cdot\nabla\varphi\big)\,dx+\tfrac12g^2\int p_u\,\nabla^2\varphi\;dx .
```

**第三步：把导数移到密度上。** 右边用分部积分把导数从 $`\varphi`$ 移到 $`p_u`$ 上；$`\varphi`$ 在远处为零，边界项消失。第一项分部一次，带出一个负号；第二项分部两次，符号不变：

```math
\int p_u\,\big(f\cdot\nabla\varphi\big)\,dx=-\int\varphi\;\nabla\cdot(f\,p_u)\,dx,\qquad
\int p_u\,\nabla^2\varphi\;dx=\int\varphi\;\nabla^2p_u\;dx .
```

于是对任意 $`\varphi`$ 都有 $`\int\varphi\,\big[\partial_up_u+\nabla\cdot(fp_u)-\tfrac12g^2\nabla^2p_u\big]dx=0`$。对所有测试函数成立，方括号必须处处为零：

```math
\boxed{\,\partial_up_u(x)=-\nabla\cdot\big(f(x,u)\,p_u(x)\big)+\tfrac12\,g(u)^2\,\nabla^2p_u(x)\,}\qquad\text{（Fokker–Planck 方程）}
```

**直觉：** 第一项是漂移搬运密度，第二项是噪声把密度抹平：密度的峰顶二阶导数为负，密度下降；谷底为正，密度上升。令 $`g=0`$，同一个推导给出 ODE $`\tfrac{dx}{du}=f(x,u)`$ 的连续性方程 $`\partial_up=-\nabla\cdot(fp)`$。

**手算一例（例 A，§5、§6 继续用）。** 一维数据 $`p_0=\mathcal N(0,1)`$，取 $`f=0`$、$`g^2=3`$，即每单位时间加 3 份方差，所以 $`p_u=\mathcal N(0,\,1+3u)`$。用探针 $`\varphi=x^2`$ 核对第二步的式子（高斯尾部衰减足够快，$`x^2`$ 也可以用）：$`\tfrac{d}{du}\mathbb E[x^2]=\mathbb E[0+\tfrac12\cdot3\cdot2]=3`$，与方差 $`1+3u`$ 的斜率一致。

**适用条件：** 推导假设 $`p_u`$ 足够光滑、在远处衰减足够快；扩散系数只依赖时间。$`g`$ 依赖 $`x`$ 或是矩阵时多出散度项，见 Score SDE 论文附录 A。

**推导起点：** $`\mathbb E[\varphi(x_{u+\Delta u})]`$ 的二阶 Taylor 展开，加分部积分。

## 5. 概率流 ODE 与反向 SDE

### 5.1 概率流 ODE：同样的边缘分布，没有噪声

**问题：** Fokker–Planck 方程里的扩散项能否改写成一个漂移项？如果能，就存在一个没有噪声的过程，密度演化与 SDE 完全相同。

**推导。** 两个恒等式：Laplace 算子是梯度的散度，$`\nabla^2p=\nabla\cdot(\nabla p)`$；对数求导给出 $`\nabla p=p\,\nabla\log p`$。合起来

```math
\tfrac12g^2\,\nabla^2p_u=\tfrac12g^2\,\nabla\cdot\big(p_u\,\nabla\log p_u\big)=-\nabla\cdot\Big(p_u\cdot\big(-\tfrac12g^2\,\nabla\log p_u\big)\Big).
```

扩散项被写成了“密度 × 某个速度”的散度。代回 Fokker–Planck 方程，两个散度合并：

```math
\partial_up_u=-\nabla\cdot\Big(p_u\,\underbrace{\big[f(x,u)-\tfrac12g(u)^2\,\nabla_x\log p_u(x)\big]}_{=:\ \tilde v(x,u)}\Big).
```

这是一个以 $`\tilde v`$ 为速度场的连续性方程。$`\tilde v`$ 沿扩散时间 $`u`$（从数据指向噪声）；[07 章](07-flow-matching.md)的边缘速度 $`v_t`$ 沿流时间 $`t=1-u`$，两者是同一个场的两个方向：$`v_t(x)=-\tilde v(x,1-t)`$。由 §4.2 末尾，连续性方程正是 ODE 的密度演化方程。所以考虑

```math
\boxed{\,\frac{dx}{du}=f(x,u)-\tfrac12\,g(u)^2\,\nabla_x\log p_u(x)\,}\qquad\text{（概率流 ODE，probability flow ODE）}
```

**边缘一致性。** 把 $`\tilde v`$ 看成一个给定的速度场。让初始样本 $`x_0\sim p_0`$ 沿这个 ODE 运动，记它在时刻 $`u`$ 的密度为 $`\rho_u`$。那么：

1. $`\rho_u`$ 满足 $`\partial_u\rho=-\nabla\cdot(\rho\,\tilde v)`$（ODE 的连续性方程）；
2. SDE 的密度 $`p_u`$ 也满足 $`\partial_up=-\nabla\cdot(p\,\tilde v)`$（刚才的改写）；
3. 两者初值相同：$`\rho_0=p_0`$。

同一个线性偏微分方程、同一个初值，解相同：$`\rho_u=p_u`$ 对所有 $`u`$ 成立。同样的论证从 $`u=1`$ 出发倒着积分也成立：若 $`x_1\sim p_1`$，沿 ODE 从 $`u=1`$ 积到 $`u=0`$，每个中间时刻的分布都是 $`p_u`$，终点分布是数据分布 $`p_0`$。

**直觉：** 噪声对密度的净效应是把概率从密处推向疏处，速度为 $`-\tfrac12g^2\nabla\log p`$（score 指向密度增大的方向，负号使它指向疏处）。概率流 ODE 让每个粒子确定地按这个平均效应移动，省去抖动。密度看不出区别，单个粒子的轨迹完全不同。

**手算例 A**（$`f=0`$，$`g^2=3`$，$`p_u=\mathcal N(0,1+3u)`$）。score 是 $`-x/(1+3u)`$，概率流 ODE 为

```math
\frac{dx}{du}=-\tfrac12\cdot3\cdot\Big(-\frac{x}{1+3u}\Big)=\frac{1.5\,x}{1+3u}\quad\Longrightarrow\quad x_u=x_0\sqrt{1+3u} .
```

对右式求导即可验证它是解。每个点按同一比例向外拉伸：$`x_0=1`$ 确定地走到 $`x_1=2`$。样本方差从 $`1`$ 变成 $`1+3u`$，与加噪声的 SDE 完全一样。SDE 靠抖动把分布变宽，ODE 靠拉伸。

**适用条件：** 边缘一致要求 score 精确、初始分布匹配、速度场足够正则使 ODE 解唯一。用学到的 $`s_\theta`$ 代替真实 score 后，ODE 与 SDE 的边缘分布不再严格相等。

系数 $`\tfrac12`$ 的一个快速检验：取 $`f=-x`$、$`g^2=2`$、$`p_u=\mathcal N(0,1)`$（这是该 SDE 的平稳分布，即不随时间改变的分布），则 $`\nabla\log p_u=-x`$，概率流速度 $`-x-\tfrac12\cdot2\cdot(-x)=0`$：分布不变，粒子也不动。漏掉 $`\tfrac12`$ 会得到速度 $`x`$，方差随时间指数增长，与平稳矛盾。

### 5.2 反向时间 SDE

**结论（Anderson 1982）。** 正向 SDE $`dx=f\,du+g\,dW_u`$ 的时间反演仍是一个扩散过程：

```math
\boxed{\,dx=\big[f(x,u)-g(u)^2\,\nabla_x\log p_u(x)\big]\,du+g(u)\,d\bar W_u\,}\qquad\text{（反向时间 SDE，}u\text{ 从 }1\text{ 走到 }0\text{）}
```

其中 $`d\bar W_u`$ 是时间倒流时的布朗运动，$`du`$ 是负的无穷小步长。

**score 的系数为什么是 ODE 的两倍。** 往回走要做两件事。第一，把正向噪声摊开的密度收回来，这需要一份 $`\tfrac12g^2\nabla\log p_u`$，正是概率流 ODE 里的那份。第二，反向 SDE 每步自己又撒了新噪声，再次把密度摊开，需要第二份 $`\tfrac12g^2\nabla\log p_u`$ 抵消。

写成向数据方向走一步（步长 $`\Delta u>0`$）的更新：

```math
x_{u-\Delta u}=x_u-\big[f(x_u,u)-g(u)^2\,\nabla\log p_u(x_u)\big]\Delta u+g(u)\sqrt{\Delta u}\;z .
```

Anderson 的定理说的是整条路径的分布：把正向过程的录像倒着放，统计上与反向 SDE 生成的路径无法区分。生成模型只需要较弱的一条：反向 SDE 的边缘分布是 $`p_u`$。这一条可以用 Fokker–Planck 方程直接验证。

**验证边缘分布。** 目标是把倒放的密度写成某个 SDE 的 Fokker–Planck 方程，再读出它的漂移。定义反向时间 $`\tau=1-u`$ 和 $`q_\tau(x):=p_{1-\tau}(x)`$，即同一串密度按倒序编号。链式法则给 $`\partial_\tau q=-\partial_up`$，代入 Fokker–Planck 方程：

```math
\partial_\tau q=\nabla\cdot(f\,q)-\tfrac12g^2\,\nabla^2q .
```

扩散项的符号是负的，这不是任何正向 SDE 的 Fokker–Planck 方程（“反扩散”）。把它拆成 $`-\tfrac12g^2\nabla^2q=+\tfrac12g^2\nabla^2q-g^2\nabla^2q`$，再对多出来的 $`-g^2\nabla^2q`$ 用 §5.1 的改写 $`\nabla^2q=\nabla\cdot(q\,\nabla\log q)`$：

```math
\partial_\tau q=-\nabla\cdot\Big(q\,\big[-f+g^2\,\nabla\log q\big]\Big)+\tfrac12g^2\,\nabla^2q .
```

这正是 SDE $`dx=\big[-f+g^2\nabla\log q_\tau\big]d\tau+g\,dW_\tau`$ 的 Fokker–Planck 方程。换回 $`u=1-\tau`$（$`d\tau=-du`$）就是上面的反向 SDE。所以从 $`x_1\sim p_1`$ 出发求解反向 SDE，每个时刻的分布都是 $`p_u`$。

**直觉：反向 SDE = 概率流 ODE + Langevin。** 把反向漂移里的 $`g^2\nabla\log p`$ 拆成两半。沿生成方向（$`\tau`$ 增加）：

```math
dx=\underbrace{\big[-f+\tfrac12g^2\,\nabla\log p_u\big]d\tau}_{\text{概率流 ODE：把分布从 }p_u\text{ 运到 }p_{u-du}}+\underbrace{\tfrac12g^2\,\nabla\log p_u\;d\tau+g\,dW_\tau}_{\text{Langevin 动力学：保持 }p_u\text{ 不变}} .
```

第二组正是 04 章的 Langevin 动力学 $`dx=s\,dt+\sqrt2\,dW`$，只是时间单位换成了 $`dt=\tfrac12g^2d\tau`$。验证它保持 $`p_u`$ 不变：它的 Fokker–Planck 方程右边是 $`-\nabla\cdot(p\cdot\tfrac12g^2\nabla\log p)+\tfrac12g^2\nabla^2p=-\tfrac12g^2\nabla^2p+\tfrac12g^2\nabla^2p=0`$。所以反向 SDE 的每一小步做两件事：沿概率流把分布往数据方向运一点，再用一小步 Langevin 在当前噪声水平上“搅拌”。搅拌不改变正确的分布，但会把偏离 $`p_u`$ 的样本拉回去，这是随机采样器对 score 误差和离散误差更宽容的原因（[09 章](09-samplers.md)）。

**手算例 A 的一步。** 在 $`u=1`$ 处方差是 4，score 是 $`-x/4`$。从 $`x=2`$ 往回走 $`\Delta u=0.1`$，score $`=-0.5`$：

| | 更新 | 全体样本的新方差 |
| --- | --- | --- |
| 概率流 ODE | $`2-\tfrac12\cdot3\cdot0.5\cdot0.1=1.925`$ | $`(1.925/2)^2\cdot4=3.706`$ |
| 反向 SDE | $`2-3\cdot0.5\cdot0.1+\sqrt{0.3}\,z=1.85+0.548z`$ | $`(1.85/2)^2\cdot4+0.3=3.723`$ |

目标是 $`u=0.9`$ 处的方差 $`1+2.7=3.7`$，两者都到了；小数点后的偏差来自有限步长。反向 SDE 收缩得更多，再由噪声补回来。

### 5.3 一族边缘相同的过程

Langevin 那一组保持 $`p_u`$ 不变，所以搅拌快慢可以随意调。把它的速度乘以 $`\eta^2\ge0`$：漂移变成 $`\eta^2\cdot\tfrac12g^2\nabla\log p_u`$，噪声方差乘 $`\eta^2`$，即系数变成 $`\eta g`$。与概率流那一组相加，得到一族生成过程（沿 $`\tau=1-u`$）：

```math
dx=\Big[-f+\tfrac12\big(1+\eta^2\big)g^2\,\nabla\log p_u\Big]d\tau+\eta\,g\,dW_\tau .
```

$`\eta=0`$ 是概率流 ODE，$`\eta=1`$ 是反向 SDE，中间和更大的 $`\eta`$ 是不同随机程度的采样器。**训练只需要一个 score 函数，随机性是采样时的选择。** DDIM 的 $`\eta`$ 参数、EDM 的 churn 都是这个自由度的离散实现，见 [09 章](09-samplers.md)。

### 5.4 图与代码：同一边缘，不同轨迹

取一维两成分混合高斯作数据（权重 0.4 / 0.6，均值 −1.2 / 0.9，标准差 0.25 / 0.35），正向过程用 §3.1 的 VP-SDE。每个成分 $`\mathcal N(\mu_k,s_k^2)`$ 经过 $`x_u=\alpha x_0+\sigma\epsilon`$ 变成 $`\mathcal N(\alpha\mu_k,\ \alpha^2s_k^2+\sigma^2)`$，所以 $`p_u`$ 和它的 score 都有闭式，可以不训练网络、单独观察两种采样过程。

![左：反向 SDE 的 7 条轨迹叠在边缘密度热图上，轨迹剧烈抖动并相互交叉，终点落在数据的两个峰附近。中：从相同起点出发的概率流 ODE 轨迹，光滑且互不交叉，在 u 约 0.3 以下分成两束流向两个峰。右：两种方法各 2 万个样本在 u=0 的直方图与数据密度曲线重合](../assets/book06-sde-vs-ode.png)

三点观察：

- **边缘相同。** 两种方法在 $`u=0`$ 的直方图都落在数据密度上（右图）；中间每个时刻的分布也相同，都是热图所示的 $`p_u`$。
- **轨迹不同。** SDE 的轨迹抖动、交叉，同一个起点每次得到不同的终点。ODE 的轨迹光滑、互不交叉（ODE 解的唯一性），起点 $`x_1`$ 唯一决定终点 $`x_0`$：这是一个从噪声到数据的确定性映射，噪声可以当作数据的编码。
- **分叉发生在中间时刻。** $`u\gtrsim0.4`$ 时密度接近单个高斯，ODE 轨迹几乎是平的；两个峰在 $`u\approx0.2`$–$`0.3`$ 分开，轨迹在这里急转。这一段曲率最大，求解器步数应多分配在这里（09 章）。

最小代码，变量与公式对应：`g2` 是 $`g^2=\beta`$，`-0.5 * g2 * x` 是 $`f`$，`score` 是 $`\nabla\log p_u`$。

```python
import numpy as np
rng = np.random.default_rng(0)
w, mu, sd = np.array([0.4, 0.6]), np.array([-1.2, 0.9]), np.array([0.25, 0.35])
beta = lambda u: 0.1 + 19.9 * u

def score(x, u):                                   # 混合高斯在 VP 路径上的精确 score
    B = 0.1 * u + 9.95 * u * u
    a2, s2 = np.exp(-B), 1 - np.exp(-B)            # α², σ²
    var = a2 * sd**2 + s2                          # 每个成分在时刻 u 的方差
    d = x[:, None] - np.sqrt(a2) * mu
    r = w * np.exp(-0.5 * d * d / var) / np.sqrt(var)
    return (r * (-d / var)).sum(1) / r.sum(1)

N = 1000; du = 1.0 / N
x_sde = x_ode = rng.standard_normal(20_000)        # 两者从同一批 N(0,1) 样本出发
for i in range(N):
    u = 1 - i * du
    g2 = beta(u)                                   # g² = β，f = -βx/2
    z = rng.standard_normal(x_sde.shape)
    x_sde = x_sde - (-0.5 * g2 * x_sde - g2 * score(x_sde, u)) * du + np.sqrt(g2 * du) * z   # 反向 SDE
    x_ode = x_ode - (-0.5 * g2 * x_ode - 0.5 * g2 * score(x_ode, u)) * du                    # 概率流 ODE
for name, x in (("SDE", x_sde), ("ODE", x_ode)):
    print(f"{name}: 均值 {x.mean():.3f}  标准差 {x.std():.3f}  左峰占比 {(x < -0.3).mean():.3f}")
```

输出（数据的真实值：均值 0.060，标准差 1.076，左峰权重 0.4）：

```text
SDE: 均值 0.067  标准差 1.075  左峰占比 0.398
ODE: 均值 0.061  标准差 1.075  左峰占比 0.401
```

两行更新只差两处：score 前的系数（$`g^2`$ 与 $`\tfrac12g^2`$）和有没有噪声项。

### 5.5 离散化回到 DDPM 与 NCSN

把反向 VP-SDE 用一步 Euler–Maruyama 离散，$`f=-\tfrac12\beta x`$、$`g^2=\beta`$，并记 $`\beta_t=\beta(u)\Delta u`$：

```math
x_{t-1}=x_t+\tfrac12\beta_t\,x_t+\beta_t\,s_\theta(x_t,t)+\sqrt{\beta_t}\;z .
```

DDPM 的祖先采样（05 章，方差取 $`\beta_t`$，并用 $`\epsilon_\theta=-\sqrt{1-\bar\alpha_t}\,s_\theta`$ 换成 score）是

```math
x_{t-1}=\frac{1}{\sqrt{1-\beta_t}}\Big(x_t+\beta_t\,s_\theta(x_t,t)\Big)+\sqrt{\beta_t}\;z .
```

展开 $`1/\sqrt{1-\beta_t}=1+\tfrac12\beta_t+O(\beta_t^2)`$，第二式等于第一式加上 $`O(\beta_t^2)`$ 的项。**DDPM 祖先采样是反向 VP-SDE 的一种一阶离散。**

NCSN 的退火 Langevin 采样对应另一半：在每个噪声水平上跑若干步 Langevin，就是 §5.2 拆分中“保持 $`p_u`$ 不变”的那一组；它靠 Langevin 的混合把样本从一个噪声水平带到下一个。Score SDE 论文把两者合成 predictor–corrector 采样器：predictor 走一步反向 SDE，corrector 跑几步 Langevin。

**推导起点：** Fokker–Planck 方程，加恒等式 $`\nabla^2p=\nabla\cdot(p\,\nabla\log p)`$。概率流 ODE：把全部扩散项改写成漂移。反向 SDE：换成反向时间后，把符号错误的扩散项拆成 $`+\tfrac12-1`$。

## 6. ODE 下的精确似然

**问题：** 05 章的 ELBO 只给似然的下界。概率流 ODE 是确定性的可逆映射，能否像归一化流（[02 章](02-likelihood-models.md)）那样算出精确似然？

**推导。** 思路是跟着一个样本走，记录它所在位置的 $`\log p_u`$ 怎样变；终点的密度已知，倒推就得到起点的密度。设样本沿 ODE $`\tfrac{dx}{du}=\tilde v(x,u)`$ 运动，密度 $`p_u`$ 满足连续性方程。把连续性方程用乘积法则展开，再除以 $`p_u`$：

```math
\partial_up_u=-\nabla\cdot(p_u\tilde v)=-p_u\,\nabla\cdot\tilde v-\tilde v\cdot\nabla p_u
\quad\Longrightarrow\quad
\partial_u\log p_u=-\nabla\cdot\tilde v-\tilde v\cdot\nabla\log p_u .
```

沿轨迹看对数密度的变化，要同时计入“时间在变”和“位置在变”（全导数的链式法则，$`\tfrac{dx_u}{du}=\tilde v`$）：

```math
\frac{d}{du}\log p_u(x_u)=\partial_u\log p_u(x_u)+\nabla\log p_u(x_u)\cdot\tilde v
=-\nabla\cdot\tilde v(x_u,u).
```

两个 $`\tilde v\cdot\nabla\log p_u`$ 项相消。从 $`u=0`$ 积到 $`u=1`$ 并移项：

```math
\boxed{\,\log p_0(x_0)=\log p_1(x_1)+\int_0^1\nabla\cdot\tilde v(x_u,u)\,du\,}
```

**直觉：** $`\nabla\cdot\tilde v`$ 是速度场在该点的体积膨胀率。轨迹周围的小体积膨胀多少，密度就稀释多少；把一路的膨胀率加起来再取指数，就是数据点处的密度相对于噪声端密度的倍数。这是 02 章连续归一化流的瞬时变量替换公式；概率流 ODE 把扩散模型变成了一个连续归一化流，只是速度场由 score 给出，训练时不需要对 ODE 求导。

**手算例 A。** 求 $`x_0=1`$ 的对数密度。速度 $`\tilde v=1.5x/(1+3u)`$，散度是它对 $`x`$ 的导数 $`1.5/(1+3u)`$。

- 终点：$`x_1=2`$，$`p_1=\mathcal N(0,4)`$，$`\log p_1(2)=-\tfrac12\ln(2\pi\cdot4)-\tfrac{4}{8}=-2.112`$。
- 散度积分：$`\int_0^1\tfrac{1.5}{1+3u}du=\tfrac12\ln4=0.693`$。拉伸 2 倍，密度稀释 2 倍，$`\ln2=0.693`$。
- 相加：$`-1.419`$，等于直接算的 $`\log\mathcal N(1;0,1)=-\tfrac12\ln2\pi-\tfrac12`$。

**怎么算。** 取一个数据点 $`x_0`$，用 $`\tilde v_\theta=f-\tfrac12g^2s_\theta`$ 从 $`u=0`$ 积到 $`u=1`$，同时累加散度，终点用先验密度（VP 为 $`\mathcal N(0,I)`$）。

高维时散度 $`\nabla\cdot\tilde v=\mathrm{tr}(\partial\tilde v/\partial x)`$ 需要 $`D`$ 次反向传播，实际用 Hutchinson 估计，拿随机向量去探矩阵的迹：取 $`\mathbb E[zz^\top]=I`$ 的随机向量 $`z`$，则 $`\mathbb E[z^\top(\partial\tilde v/\partial x)z]=\sum_{ij}(\partial\tilde v_i/\partial x_j)\,\mathbb E[z_iz_j]=\mathrm{tr}(\partial\tilde v/\partial x)`$，每个 $`z`$ 只需一次向量–Jacobian 乘积。

![左：17 个等距数据点沿概率流 ODE 从 u=0 走到 u=1，轨迹互不交叉，间距被重新分配成标准高斯的形状。右：沿每条轨迹累加散度并加上终点的标准高斯对数密度，得到的 17 个点落在精确的 log p0 曲线上](../assets/book06-ode-likelihood.png)

接着 §5.4 的 `score` 与 `beta`，对三个数据点算似然。一维的散度就是 $`\partial\tilde v/\partial x`$，用中心差分近似：

```python
def velocity(x, u):                                # ṽ = f - g² s / 2
    return -0.5 * beta(u) * x - 0.5 * beta(u) * score(x, u)

x0 = np.array([-1.2, 0.0, 0.9])                    # 三个数据点：左峰、谷底、右峰
x, div_int = x0.copy(), np.zeros(3)                # div_int 累加 ∫∇·ṽ du
N, h = 4000, 1e-4; du = 1.0 / N
for i in range(N):                                 # 从 u=0 积到 u=1，中点法
    u = (i + 0.5) * du
    xm = x + 0.5 * du * velocity(x, i * du)
    div_int += du * (velocity(xm + h, u) - velocity(xm - h, u)) / (2 * h)   # ∇·ṽ
    x = x + du * velocity(xm, u)
log_p0 = -0.5 * x**2 - 0.5 * np.log(2 * np.pi) + div_int                     # log N(x_1;0,1) + ∫∇·ṽ du
exact = np.log((w * np.exp(-0.5 * (x0[:, None] - mu)**2 / sd**2) / np.sqrt(2 * np.pi * sd**2)).sum(1))
print(np.round(log_p0, 3), np.round(exact, 3))
```

```text
[-0.449 -3.686 -0.38 ] [-0.449 -3.686 -0.38 ]
```

**设计取舍。** 这个似然是“概率流 ODE 模型”的似然：用 $`s_\theta`$ 定义的 ODE 所生成的分布的密度。用同一个 $`s_\theta`$ 跑反向 SDE 得到的是另一个分布，它的似然没有这样的公式，只有 ELBO 下界（§8）。Score SDE 论文用这个公式在 CIFAR-10 上报告了 2.99 bits/dim。

**推导起点：** 连续性方程展开成 $`\partial_u\log p`$，加沿轨迹的全导数。

## 7. 训练目标：连续时间的去噪 score matching

反向 SDE 和概率流 ODE 都只需要 $`\nabla_x\log p_u(x)`$。训练方法就是 04 章的去噪 score matching，把离散的噪声水平换成连续时间：

```math
\mathcal L(\theta)=\mathbb E_{u\sim\mathcal U(0,1)}\;\lambda(u)\;\mathbb E_{x_0,\,\epsilon}\Big[\big\Vert s_\theta(x_u,u)-\nabla_{x_u}\log p_u(x_u\mid x_0)\big\Vert_2^2\Big],\qquad x_u=\alpha(u)x_0+\sigma(u)\epsilon .
```

扰动核是高斯，回归目标有闭式：$`\nabla_{x_u}\log p_u(x_u\mid x_0)=-(x_u-\alpha x_0)/\sigma^2=-\epsilon/\sigma(u)`$。例如 $`\alpha=0.6`$、$`\sigma=0.8`$、$`x_0=2`$、$`\epsilon=0.5`$ 时 $`x_u=1.6`$，目标是 $`-(1.6-1.2)/0.64=-0.625=-0.5/0.8`$。

**为什么回归单个样本的目标，学到的却是边缘 score。** 平方误差的最优解是条件期望（04 章），即 $`\mathbb E[\nabla_x\log p_u(x\mid x_0)\mid x_u=x]`$。它等于边缘 score，因为 $`p_u(x)=\int p_0(x_0)\,p_u(x\mid x_0)\,dx_0`$，两边求梯度并用 $`\nabla p=p\nabla\log p`$，再除以 $`p_u(x)`$：

```math
\nabla\log p_u(x)=\int\frac{p_0(x_0)\,p_u(x\mid x_0)}{p_u(x)}\,\nabla_x\log p_u(x\mid x_0)\,dx_0 .
```

分式由 Bayes 公式就是后验 $`p(x_0\mid x_u=x)`$，右边正是那个条件期望。

**加权。** 令 $`s_\theta=-\epsilon_\theta/\sigma`$，方括号里变成 $`\Vert\epsilon-\epsilon_\theta\Vert^2/\sigma^2`$：

- $`\lambda(u)=\sigma(u)^2`$ 时，损失是 $`\mathbb E\Vert\epsilon-\epsilon_\theta\Vert^2`$，即 DDPM 的简化损失取连续时间；NCSN 的加权 $`\lambda\propto\sigma_i^2`$ 也是这一种。
- $`\lambda(u)=g(u)^2`$ 时，损失的一半加上与 $`\theta`$ 无关的项是负对数似然的上界，即负 ELBO（§8.3）。

所以 NCSN 与 DDPM 在训练上是同一个目标，差别只在噪声日程 $`(\alpha,\sigma)`$ 与加权 $`\lambda`$。时间变成连续后，训练时每个样本独立采一个 $`u`$，训练不再绑定某个步数。加权和时间采样分布怎样选是 [08 章](08-parameterization-weighting.md)的主题。

## 8. VDM：SNR 视角与连续时间 ELBO

§3.3 说 VP 和 VE 只是两条不同的 SNR 曲线。Variational Diffusion Models（VDM）把这个观察推到似然目标上：**连续时间的 ELBO 可以写成对 SNR 的积分，它只依赖日程两个端点的 SNR，与中间的形状无关。**

### 8.1 离散时间：一步 KL 等于 SNR 之差乘去噪误差

05 章把负 ELBO 拆成三部分：

- **先验项**：终点 $`x_1`$ 与纯噪声先验差多少；
- **重建项**：从噪声最小的 $`x_{u=0}`$ 还原数据的代价；
- **扩散损失**：中间每一步，真实后验 $`q`$ 与模型反向一步 $`p_\theta`$ 的 KL 之和。

训练主要在降第三项。这里对一般的 $`(\alpha,\sigma)`$ 重算其中一步，看它到底依赖日程的什么。取两个时刻 $`r\lt u`$（$`r`$ 噪声较小），简记 $`\alpha_r=\alpha(r)`$ 等。推导分三步：求转移、求后验、比较均值。

**相邻时刻的转移。** 由 §2.3，从 $`x_r`$ 出发到 $`u`$ 的条件分布仍是高斯。写成 $`x_u=\alpha_{u\mid r}\,x_r+\sigma_{u\mid r}\,\epsilon'`$，与 $`x_r=\alpha_rx_0+\sigma_r\epsilon`$ 复合后必须等于 $`\alpha_ux_0+\sigma_u\epsilon''`$。比较 $`x_0`$ 的系数和总方差（独立高斯方差相加）：

```math
\alpha_{u\mid r}=\frac{\alpha_u}{\alpha_r},\qquad \sigma_{u\mid r}^2=\sigma_u^2-\alpha_{u\mid r}^2\,\sigma_r^2 .
```

**后验。** $`q(x_r\mid x_u,x_0)`$ 由先验 $`x_r\mid x_0\sim\mathcal N(\alpha_rx_0,\sigma_r^2I)`$ 和观测 $`x_u\mid x_r\sim\mathcal N(\alpha_{u\mid r}x_r,\sigma_{u\mid r}^2I)`$ 配方得到，与 05 章推 $`q(x_{t-1}\mid x_t,x_0)`$ 是同一步。高斯先验乘高斯似然，精度（方差的倒数）相加，均值是按精度加权的组合：

```math
\frac{1}{\sigma_Q^2}=\frac{1}{\sigma_r^2}+\frac{\alpha_{u\mid r}^2}{\sigma_{u\mid r}^2},\qquad
\mu_Q(x_u,x_0)=\sigma_Q^2\left(\frac{\alpha_r}{\sigma_r^2}\,x_0+\frac{\alpha_{u\mid r}}{\sigma_{u\mid r}^2}\,x_u\right).
```

把第一式通分，分子是 $`\sigma_{u\mid r}^2+\alpha_{u\mid r}^2\sigma_r^2=\sigma_u^2`$，所以

```math
\sigma_Q^2=\frac{\sigma_r^2\,\sigma_{u\mid r}^2}{\sigma_u^2}.
```

**模型与 KL。** 和 DDPM 一样，模型的反向一步取成后验，但把未知的 $`x_0`$ 换成数据预测网络的输出 $`x_\theta(x_u,u)`$：$`p_\theta(x_r\mid x_u)=q(x_r\mid x_u,x_0=x_\theta)`$。两个高斯方差相同，KL 只剩均值差（两个同方差高斯的 KL 是 $`\Vert\mu_1-\mu_2\Vert^2/(2\sigma^2)`$）。均值只在 $`x_0`$ 那一项上不同：

```math
D_{\mathrm{KL}}\big(q(x_r\mid x_u,x_0)\,\Vert\,p_\theta(x_r\mid x_u)\big)
=\frac{1}{2\sigma_Q^2}\left(\sigma_Q^2\,\frac{\alpha_r}{\sigma_r^2}\right)^{2}\big\Vert x_0-x_\theta\big\Vert_2^2
=\frac{\sigma_Q^2\,\alpha_r^2}{2\,\sigma_r^4}\,\big\Vert x_0-x_\theta\big\Vert_2^2 .
```

代入 $`\sigma_Q^2`$ 化简系数，用 $`S=\alpha^2/\sigma^2`$：

```math
\frac{\sigma_Q^2\,\alpha_r^2}{\sigma_r^4}
=\frac{\sigma_{u\mid r}^2}{\sigma_u^2}\cdot\frac{\alpha_r^2}{\sigma_r^2}
=\frac{\sigma_u^2-\alpha_u^2\sigma_r^2/\alpha_r^2}{\sigma_u^2}\;S(r)
=\Big(1-\frac{S(u)}{S(r)}\Big)S(r)=S(r)-S(u).
```

所以

```math
\boxed{\,D_{\mathrm{KL}}\big(q(x_r\mid x_u,x_0)\,\Vert\,p_\theta(x_r\mid x_u)\big)=\tfrac12\big(S(r)-S(u)\big)\,\big\Vert x_0-x_\theta(x_u,u)\big\Vert_2^2\,}
```

**直觉：** 从 $`u`$ 退一步到 $`r`$，信噪比提高了 $`S(r)-S(u)`$。这一步的代价是“提高了多少信噪比”乘“此刻去噪去得多不准”。$`\alpha`$ 和 $`\sigma`$ 各自的取值不出现，只出现它们的比值。

**手算一例。** VP 路径，$`r`$ 处 $`(\alpha^2,\sigma^2)=(0.8,0.2)`$，$`S(r)=4`$；$`u`$ 处 $`(0.5,0.5)`$，$`S(u)=1`$。转移：$`\alpha_{u\mid r}^2=0.5/0.8=0.625`$，$`\sigma_{u\mid r}^2=0.5-0.625\times0.2=0.375`$。后验方差 $`\sigma_Q^2=0.2\times0.375/0.5=0.15`$。系数 $`\sigma_Q^2\alpha_r^2/\sigma_r^4=0.15\times0.8/0.04=3`$，正是 $`4-1`$。若真值 $`x_0=1`$、网络猜 $`0.8`$，这一步的 KL 是 $`\tfrac12\times3\times0.04=0.06`$ nat。

### 8.2 连续时间：对 SNR 积分

$`T`$ 步的扩散损失是各步 KL 对 $`x_u\sim q(x_u\mid x_0)`$ 的期望之和，$`u_i=i/T`$：

```math
\mathcal L_T(x_0)=\tfrac12\sum_{i=1}^{T}\big(S(u_{i-1})-S(u_i)\big)\;\mathbb E_\epsilon\big\Vert x_0-x_\theta(x_{u_i},u_i)\big\Vert_2^2 .
```

$`T\to\infty`$ 时 $`S(u_{i-1})-S(u_i)=-S'(u_i)\,\Delta u+O(\Delta u^2)`$，求和变成 Riemann 积分：

```math
\mathcal L_\infty(x_0)=-\tfrac12\int_0^1S'(u)\;\mathbb E_\epsilon\big\Vert x_0-x_\theta(x_u,u)\big\Vert_2^2\;du .
```

$`S`$ 单调下降，$`S'\lt 0`$，损失为正。

**步数越多，界越紧。** 求和的每一段都用噪声较大那一端的去噪误差代表整段。只要误差随 $`S`$ 增大而减小，每段都高估，切细就降低总和。用误差 $`1/(1+S)`$（标准高斯数据的最优值，练习 5）从 $`S=4`$ 走到 $`S=1`$：一步的损失是 $`\tfrac12\cdot3\cdot\tfrac12=0.75`$；经过 $`S=2`$ 分两步是 $`\tfrac12(2\cdot\tfrac13+1\cdot\tfrac12)=0.583`$；无穷多步是 $`\tfrac12\int_1^4\tfrac{dS}{1+S}=\tfrac12\ln\tfrac52=0.458`$ nat。

**换元到 SNR。** $`S(u)`$ 单调，可以直接用信噪比的值 $`S`$ 作为积分变量，$`dS=S'(u)\,du`$。$`u`$ 从 0 到 1 时 $`S`$ 从 $`S_{\max}=S(0)`$ 降到 $`S_{\min}=S(1)`$，负号用来交换上下限：

```math
\boxed{\,\mathcal L_\infty(x_0)=\tfrac12\int_{S_{\min}}^{S_{\max}}\mathbb E_\epsilon\big\Vert x_0-x_\theta(x_S;S)\big\Vert_2^2\;dS\,}
```

这里 $`x_S`$ 是信噪比为 $`S`$ 的带噪样本，$`x_\theta(\cdot\,;S)`$ 是同一个去噪网络改用 SNR 值作时间标签。被积函数只依赖 $`S`$：由 §3.3，信噪比为 $`S`$ 的带噪样本缩放后总是 $`x_0+\epsilon/\sqrt S`$，不管它出现在哪条日程的哪个时刻。

**结论：** 日程 $`S(u)`$ 在两个端点之间的形状从积分里消失了。两条端点 SNR 相同的日程（比如一条 VP、一条 VE），配同一个去噪器（只差输入缩放），给出相同的扩散损失；ELBO 的另外两项，先验项和重建项，分别只依赖 $`S_{\min}`$ 和 $`S_{\max}`$。**连续时间 ELBO 只依赖端点的 SNR。**

**直觉：** 时间 $`u`$ 只是 SNR 轴上的一个标签。ELBO 把每个 SNR 水平上的去噪误差恰好累加一次。日程的形状决定以多快的速度扫过 SNR 轴；训练时均匀采 $`u`$，形状就是一个在噪声水平上的重要性采样分布，它影响蒙特卡洛估计的方差，不影响期望。

![左：三条 log SNR 日程，端点都是 10 和 -10，形状分别是直线、线性 β 的 VP 形状和 cosine 形状。右：单位高斯数据配最优去噪器时，扩散损失从 0 累积到 u 的曲线；三条曲线途中不同，在 u=1 都到达 5.000 nat](../assets/book06-snr-invariance.png)

数值验证：数据取一维 $`\mathcal N(0,1)`$，最优去噪器 $`\hat x_0=\mathbb E[x_0\mid x_u]`$ 的误差就是上面的 $`1/(1+S)`$，按时间积分 $`-\tfrac12S'(u)\cdot\mathbb E\Vert x_0-\hat x_0\Vert^2`$：

```python
import numpy as np
u = np.linspace(0, 1, 200_001)
for name, log_S in (("线性 log SNR", 10 - 20 * u),
                    ("先慢后快", 10 - 20 * u**3),
                    ("中间加快", 10 - 20 * (u - 0.15 * np.sin(2 * np.pi * u)))):
    S = np.exp(log_S)                              # S(u)，端点都是 e^{10} 与 e^{-10}
    mse = 1 / (1 + S)                              # 最优去噪误差 E‖x0 - x̂0‖²
    integrand = -0.5 * np.gradient(S, u) * mse     # -½ S'(u) · E‖x0 - x̂0‖²
    print(name, round(float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(u))), 4))
```

```text
线性 log SNR 5.0
先慢后快 5.0
中间加快 5.0
```

三条日程都给出 $`\tfrac12\ln\frac{1+e^{10}}{1+e^{-10}}=5.0000`$ nat。

### 8.3 加权：其他训练目标与 ELBO 的关系

§8.2 的损失用 $`x_\theta`$ 写成。实际训练多用 $`\epsilon_\theta`$ 或 $`s_\theta`$，这一节把它换过去，看清 DDPM 的简化损失相当于给各噪声水平配了什么权重。

**ε 形式。** 由 $`x_u=\alpha x_0+\sigma\epsilon`$ 与 $`x_\theta=(x_u-\sigma\epsilon_\theta)/\alpha`$，有 $`x_0-x_\theta=-(\sigma/\alpha)(\epsilon-\epsilon_\theta)`$，即 $`\Vert x_0-x_\theta\Vert^2=\Vert\epsilon-\epsilon_\theta\Vert^2/S`$。代入时间形式：

```math
\mathcal L_\infty(x_0)=-\tfrac12\int_0^1\frac{S'(u)}{S(u)}\;\mathbb E_\epsilon\Vert\epsilon-\epsilon_\theta\Vert_2^2\;du
=\tfrac12\int_0^1\Big(-\frac{d\ell}{du}\Big)\;\mathbb E_\epsilon\Vert\epsilon-\epsilon_\theta\Vert_2^2\;du ,\qquad \ell=\log S .
```

**ELBO 就是 $`\lambda=g^2`$ 的 score matching。** §7 的目标里，$`\lambda(u)\Vert s_\theta+\epsilon/\sigma\Vert^2=(\lambda/\sigma^2)\Vert\epsilon-\epsilon_\theta\Vert^2`$。取 $`\lambda=g^2`$ 并用 §2.3 的 $`g^2=\alpha^2(\sigma^2/\alpha^2)'`$：

```math
\frac{g^2}{\sigma^2}=\frac{\alpha^2}{\sigma^2}\cdot\frac{d}{du}\Big(\frac{1}{S}\Big)=S\cdot\Big(-\frac{S'}{S^2}\Big)=-\frac{S'}{S}=-\frac{d\ell}{du}.
```

与上式的权重相同（差常数 $`\tfrac12`$）。所以 VDM 的连续时间 ELBO 与 score SDE 框架里 $`\lambda(u)=g(u)^2`$ 的去噪 score matching 是同一个目标；这个加权叫 likelihood weighting（似然加权）。

**一般加权。** 在 SNR 积分里插入一个权重函数 $`w(S)`$：

```math
\mathcal L_w(x_0)=\tfrac12\int_{S_{\min}}^{S_{\max}}w(S)\;\mathbb E_\epsilon\big\Vert x_0-x_\theta(x_S;S)\big\Vert_2^2\;dS .
```

$`w\equiv1`$ 是 ELBO。DDPM 的简化损失 $`\mathbb E_u\Vert\epsilon-\epsilon_\theta\Vert^2`$ 对应 ε 形式里把权重 $`-\tfrac{d\ell}{du}`$ 换成常数，即 $`w(S)\propto1/\big(-\tfrac{d\ell}{du}\big)`$，在信噪比等于 $`S`$ 的那个时刻 $`u`$ 取值。这个权重依赖日程的形状。所以：

- 用 ELBO 加权训练时，日程形状只影响估计方差；
- 用简化损失训练时，换日程等于换了对各噪声水平的加权，结果会变。

简化损失相对 ELBO 压低了高 SNR（低噪声）水平的权重。用 §3.1 的 VP 日程算：$`-\tfrac{d\ell}{du}=\beta/(1-e^{-B})`$，在 $`u=0.01`$ 处约 $`150`$，在 $`u=0.5`$ 处约 $`10.9`$。取倒数，简化损失给前者的相对权重只有后者的 $`1/14`$。低噪声水平决定肉眼难辨的细节，压低它让感知质量更好、似然更差。

VDM 走另一头：用 ELBO 加权、把日程端点也当作可学参数、用方差最小化选日程形状，在 CIFAR-10 上报告 2.65 bits/dim。各种加权和时间步采样的系统比较见 [08 章](08-parameterization-weighting.md)。

**推导起点：** 高斯后验的精度相加 → 一步 KL 等于 $`\tfrac12(S(r)-S(u))\Vert x_0-x_\theta\Vert^2`$ → Riemann 和 → 以 $`S`$ 为积分变量换元。

## 9. 小结：统一之后的地图

| 主线图的格子 | 04–05 章（离散） | 本章（连续） | 之后谁来改 |
| --- | --- | --- | --- |
| 概率路径 | $`T`$ 步加噪链 / $`N`$ 个噪声水平 | 高斯路径 $`x_u=\alpha(u)x_0+\sigma(u)\epsilon`$，由线性 SDE 生成；不变量是 $`S(u)`$ | 07 章换成直线路径，08 章换日程 |
| 由谁刻画 | $`\epsilon_\theta(x_t,t)`$ 或 $`s_\theta(x,\sigma_i)`$ | 连续时间 score $`s_\theta(x,u)`$ | 07 章换成速度场，08 章比较各种参数化 |
| 怎么学 | 简化损失 / 加权去噪 score matching | 连续时间去噪 score matching，加权 $`\lambda(u)`$；$`\lambda=g^2`$ 是 ELBO | 08 章 |
| 怎么走 | 祖先采样 / 退火 Langevin | 反向 SDE、概率流 ODE，以及两者之间的一族；它们的离散化 | 09 章 |
| 似然 | ELBO | ODE 的精确似然；ELBO 是对 SNR 的积分 | 14 章 |

[07 章](07-flow-matching.md)从另一个方向到达同一个框架：不经过 SDE，直接回归概率流 ODE 的速度场 $`\tilde v`$。练习 1 先走一遍这座桥。

## 论文谱系与阅读指引

### 谱系

**Anderson 1982，Reverse-time diffusion equation models（了解）。**

- 面对的问题：一个扩散过程倒着看，还是不是扩散过程？它的方程是什么？这是随机系统理论里的问题，与生成模型无关。
- 关键想法：反向过程仍是扩散，漂移多出一项与对数密度梯度成正比的修正。
- 关键公式：反向 SDE 的漂移 $`f-g^2\nabla\log p_u`$（§5.2）。
- 留下的问题：公式需要 $`\nabla\log p_u`$，对一般的数据分布没有办法得到。近四十年后去噪 score matching（04 章）补上了这一块。

**背景：Sohl-Dickstein 2015、NCSN 2019、DDPM 2020（04、05 章）。** 三者分别建立了扩散的变分框架、多噪声尺度的 score matching、以及简化的噪声回归目标。到 2020 年它们留下的问题就是 §1 的三个缺口：两条线的关系、步数与模型的绑定、精确似然。

**Song, Sohl-Dickstein, Kingma, Kumar, Ermon & Poole，Score-Based Generative Modeling through Stochastic Differential Equations，ICLR 2021（必读，[arXiv:2011.13456](https://arxiv.org/abs/2011.13456)）。**

- 面对的问题：NCSN 与 DDPM 是不是同一种模型？采样算法能否与训练解耦？
- 关键想法：把加噪过程写成 SDE；NCSN 是 VE-SDE、DDPM 是 VP-SDE 的离散化；用 Anderson 的反向 SDE 生成；存在边缘相同的概率流 ODE，由此得到精确似然、确定性编码和黑盒 ODE 求解器采样。
- 关键公式：正向 SDE、反向 SDE、概率流 ODE（本章 §2.2、§5.2、§5.1）。
- 留下的问题：采样仍需上千次网络求值，怎样用更少的步数（09 章：DDIM、DPM-Solver、EDM）；$`\lambda(u)`$ 怎样选、与似然是什么关系（VDM 与 Song et al. 2021）；能否直接学 ODE 的速度场、选更直的路径（07 章：flow matching、rectified flow）；VP 与 VE 的设计空间能否系统化（08 章：EDM）。

**Kingma, Salimans, Poole & Ho，Variational Diffusion Models，NeurIPS 2021（应读，[arXiv:2107.00630](https://arxiv.org/abs/2107.00630)）。**

- 面对的问题：扩散模型的似然落后于自回归模型；ELBO 与噪声日程到底是什么关系。
- 关键想法：用 SNR 重写 ELBO；连续时间下扩散损失只依赖端点 SNR；日程的端点可学，形状用来降低估计方差。
- 关键公式：$`\mathcal L_\infty=\tfrac12\int_{S_{\min}}^{S_{\max}}\mathbb E\Vert x_0-x_\theta\Vert^2dS`$（§8.2）及其加权版本（§8.3）。
- 留下的问题：感知质量好的模型用的都不是 ELBO 加权，非均匀加权该怎样理解。Kingma & Gao 2023（[arXiv:2303.00848](https://arxiv.org/abs/2303.00848)，08 章必读）证明单调加权等价于带数据增广的 ELBO。

**延伸（不在本章分级清单内）：** Song, Durkan, Murray & Ermon，Maximum Likelihood Training of Score-Based Diffusion Models，NeurIPS 2021（[arXiv:2101.09258](https://arxiv.org/abs/2101.09258)）从 SDE 一侧证明 $`\lambda=g^2`$ 的 score matching 损失是负对数似然的上界，与 §8.3 的结论一致。

### Score SDE 阅读指引

符号对照：

| 论文 | 本章 | 说明 |
| --- | --- | --- |
| $`t\in[0,T]`$ | $`u\in[0,1]`$ | 方向相同，0 是数据；论文实验取 $`T=1`$ |
| $`\mathbf x(t)`$，$`p_t`$ | $`x_u`$，$`p_u`$ | |
| $`p_{0t}(\mathbf x(t)\mid\mathbf x(0))`$ | $`p_u(x\mid x_0)=\mathcal N(\alpha x_0,\sigma^2I)`$ | 扰动核 |
| $`\mathbf w`$，$`\bar{\mathbf w}`$ | $`W_u`$，$`\bar W_u`$ | 正向、反向布朗运动 |
| $`\beta(t)`$，$`\sigma(t)`$ | $`\beta(u)`$，VE 的 $`\sigma(u)`$ | 相同 |
| $`\bar\beta_{\min},\bar\beta_{\max}`$ | $`\beta(0)=0.1`$，$`\beta(1)=20`$ | 线性日程的端点 |
| $`\lambda(t)`$ | $`\lambda(u)`$ | 损失加权 |
| SMLD | NCSN | 论文对 NCSN 一线的称呼 |

阅读顺序：

1. **§3.1–§3.3**（正文核心）。式 (5) 正向 SDE，式 (6) 反向 SDE，式 (7) 连续时间训练目标。对应本章 §2.2、§5.2、§7。图 1 和图 2 是全文的示意图，先看。
2. **§3.4 与附录 B**。式 (8)–(9) 是 NCSN 马尔可夫链与 VE-SDE，式 (10)–(11) 是 DDPM 链与 VP-SDE；附录 B 的式 (20)–(25) 是取极限的完整过程，对应本章 §3.1、§3.2；式 (29) 给出三种 SDE 的扰动核，对应 §2.3 的结果。式 (12) 的 sub-VP 第一遍可跳过。
3. **§4.3 与附录 D.1、D.2**。式 (13) 是概率流 ODE；附录 D.1 从 Kolmogorov 前向方程（即 Fokker–Planck 方程，式 (35)–(37)）推出 ODE，对应本章 §4、§5.1，论文处理的是矩阵值、依赖状态的扩散系数，比本章一般；附录 D.2 的式 (39) 是似然公式，式 (40) 是 Hutchinson 估计，对应本章 §6。
4. **§4.1–§4.2 与附录 E–G**：反向扩散采样器、predictor–corrector。读到 [09 章](09-samplers.md)时再回来，对应本章 §5.5。
5. **第一遍可跳过：** §4.4 与附录 H（架构改进，属 12 章）；§5 与附录 I（条件生成，属 10 章，式 (14) 是分类器引导的出发点）；附录 A（一般矩阵扩散系数）；附录 C（各 SDE 的具体超参数）。

读完能回答：式 (6) 与式 (13) 中 score 的系数为何差一倍；表格里同一个模型用 SDE 采样和 ODE 采样的 FID 为何不同（边缘相同只在 score 精确时成立）。

### VDM 阅读指引

符号对照：

| 论文 | 本章 | 说明 |
| --- | --- | --- |
| $`t\in[0,1]`$，$`s\lt t`$ | $`u`$，$`r\lt u`$ | 方向相同，0 是数据 |
| $`\mathbf x`$，$`\mathbf z_t`$ | $`x_0`$，$`x_u`$ | 数据与带噪潜变量 |
| $`\alpha_t,\sigma_t`$ | $`\alpha(u),\sigma(u)`$ | |
| $`\mathrm{SNR}(t)`$ | $`S(u)`$ | |
| $`\gamma_\eta(t)`$ | $`-\ell(u)=-\log S(u)`$ | 论文用单调网络参数化负 log SNR |
| $`\hat{\mathbf x}_\theta(\mathbf z_t;t)`$ | $`x_\theta(x_u,u)`$ | 数据预测网络 |
| $`v=\mathrm{SNR}(t)`$ | 积分变量 $`S`$ | 换元变量；本书的 $`v`$ 留给速度 |

阅读顺序：

1. **§3.1、§3.5**：式 (1)–(2) 定义扰动核与 SNR，式 (11) 是 ELBO 的三项拆分。
2. **§4**：式 (12)–(13) 是离散时间扩散损失，$`(\mathrm{SNR}(s)-\mathrm{SNR}(t))\Vert\mathbf x-\hat{\mathbf x}_\theta\Vert^2`$ 对应本章 §8.1；推导在附录 A（各高斯条件分布）与附录 E。
3. **§5、§5.1、§5.2**：式 (15)–(17) 是连续时间损失，式 (18) 换元到 SNR，式 (19) 是加权版本，对应本章 §8.2、§8.3。§5.1 的不变性论述是全文的核心。
4. **附录 D（As a SDE）与附录 G**：与本章 SDE 框架的对应，以及不同扩散设定等价的证明。
5. **第一遍可跳过：** §3.2 的可学日程网络与附录 H；§3.4 与附录 C 的 Fourier 特征；§5.3 与附录 I 的方差最小化；§6.3 无损压缩。

## 练习

**练习 1（推导）：直线路径对应哪个 SDE？** 取 $`\alpha(u)=1-u`$、$`\sigma(u)=u`$（07 章 rectified flow 的路径，按本章的时间方向书写）。求 $`f`$、$`g^2`$ 和概率流 ODE 的速度，并把速度写成条件期望。

<details><summary>提示与答案</summary>

提示：用 §2.3 的方框公式；score 用 $`\nabla\log p_u=-\mathbb E[\epsilon\mid x_u]/\sigma`$（04、05 章）。

$`f=\alpha'/\alpha=-1/(1-u)`$。

噪信比 $`\sigma^2/\alpha^2=u^2/(1-u)^2`$，对 $`u`$ 求导得 $`2u/(1-u)^3`$，乘 $`\alpha^2`$ 得 $`g^2=2u/(1-u)`$。

概率流速度 $`\tilde v=fx-\tfrac12g^2\nabla\log p_u=-\dfrac{x}{1-u}+\dfrac{u}{1-u}\cdot\dfrac{\mathbb E[\epsilon\mid x]}{u}=\dfrac{\mathbb E[\epsilon\mid x]-x}{1-u}`$。

对 $`x=(1-u)x_0+u\epsilon`$ 取条件期望：$`x=(1-u)\mathbb E[x_0\mid x]+u\,\mathbb E[\epsilon\mid x]`$，代入得 $`\tilde v=\mathbb E[\epsilon-x_0\mid x_u=x]`$。

这正是直线路径的条件速度 $`\tfrac{d}{du}x_u=\epsilon-x_0`$ 的条件期望。概率流 ODE 的速度场就是 07 章 flow matching 回归的对象；换到 07 章的时间方向只需取负号。$`g^2`$ 在 $`u\to1`$ 发散，但 ODE 的速度处处有限。

</details>

**练习 2（反事实）：采样时去掉噪声但不改漂移。** 有人把反向 SDE 的噪声项直接删掉，保留漂移 $`f-g^2\nabla\log p_u`$，当作确定性采样器。用平稳例子 $`f=-x`$、$`g^2=2`$、$`p_u=\mathcal N(0,1)`$ 分析样本的方差会怎样，并说明在真实模型上会看到什么现象。

<details><summary>提示与答案</summary>

提示：写出沿生成方向 $`\tau=1-u`$ 的 ODE，解出方差。

反向漂移沿 $`\tau`$ 是 $`-f+g^2\nabla\log p=x-2x=-x`$，删掉噪声后 $`dx/d\tau=-x`$，解为 $`x(\tau)=x(0)e^{-\tau}`$，方差按 $`e^{-2\tau}`$ 衰减。正确的分布应保持方差 1。

原因：漂移里多出的 $`\tfrac12g^2\nabla\log p`$ 是 Langevin 的漂移部分，它把样本推向高密度区，原本由噪声抵消。删掉噪声后只剩“向高密度收缩”。

真实模型上的现象：样本过度集中在模式附近，多样性下降，图像过度平滑、细节丢失。正确的确定性采样器要同时把 score 系数减半。

</details>

**练习 3（诊断）：噪声端不是高斯。** 一个 Euler–Maruyama 的正向模拟在 $`u=1`$ 处给出的样本几乎全部挤在 0 附近，方差约 $`10^{-3}`$，而不是 1。代码的漂移项正确。最可能的错误是什么？

<details><summary>提示与答案</summary>

提示：回到 §2.1，看每步噪声的量级。

噪声项写成了 $`g\,\Delta u\,z`$ 而不是 $`g\sqrt{\Delta u}\,z`$。每步噪声方差是 $`g^2\Delta u^2=(g^2\Delta u)\,\Delta u`$，相当于把 $`g^2`$ 换成了 $`g^2\Delta u`$。§2.3 的方差方程 $`V'=2fV+g^2`$ 对 $`g^2`$ 是线性的，初值 $`V(0)=0`$，所以方差整体乘上 $`\Delta u`$：$`V(1)=\Delta u\,\sigma(1)^2`$。

对 $`N=1000`$ 的 VP-SDE，$`\sigma(1)^2\approx1`$，$`V(1)\approx10^{-3}`$，与现象相符。漂移正确，数据项照常被压到 $`\alpha(1)x_0\approx0`$；噪声没加够，样本就塌缩在 0 附近。

检查方法：把步数加倍，正确的实现结果不变，这个错误会让方差再减半。

</details>

**练习 4（推导）：高斯数据上验证反向 SDE。** 数据 $`x_0\sim\mathcal N(0,v_0)`$，正向过程是 VP-SDE。写出 $`p_u`$ 的方差 $`q(u)`$ 和它的导数，再证明反向 SDE 的方差演化与之一致。

<details><summary>提示与答案</summary>

提示：$`x_u=\alpha x_0+\sigma\epsilon`$ 的方差；反向 SDE 是线性的，用 §2.3 的方差方程 $`V'=2aV+b^2`$。

方差 $`q(u)=\alpha^2v_0+\sigma^2=1+(v_0-1)e^{-B(u)}`$，求导得 $`q'(u)=-\beta(u)\,(q-1)`$。

$`p_u=\mathcal N(0,q)`$ 的 score 是 $`-x/q`$。反向 SDE 沿 $`\tau=1-u`$ 的漂移为 $`-f+g^2\nabla\log p=\tfrac12\beta x-\beta x/q=\beta\,(\tfrac12-\tfrac1q)\,x`$，扩散系数 $`\sqrt\beta`$。

它是线性 SDE，方差满足 $`dV/d\tau=2\beta\,(\tfrac12-\tfrac1q)\,V+\beta`$。

代入 $`V=q`$：右边 $`=\beta q-2\beta+\beta=\beta\,(q-1)`$。

另一方面 $`dq/d\tau=-dq/du=\beta\,(q-1)`$。两边相等，所以 $`V(\tau)=q(1-\tau)`$ 是方差方程的解：从 $`\mathcal N(0,q(1))`$ 出发，反向 SDE 在每个时刻的分布正是 $`p_u`$。

对照：若把 score 系数错写成 $`\tfrac12g^2`$ 但保留噪声，右边变成 $`\beta q-\beta+\beta=\beta q\ne\beta(q-1)`$，方差偏大。

</details>

**练习 5（推导）：高斯数据的扩散损失。** 数据是一维 $`\mathcal N(0,1)`$。求信噪比为 $`S`$ 时最优去噪器的均方误差，并算出 $`\mathcal L_\infty`$ 对数据的期望。它和日程形状有关吗？

<details><summary>提示与答案</summary>

提示：用缩放后的观测 $`y=x_0+\epsilon/\sqrt S`$；联合高斯的条件方差公式。

$`x_0`$ 与 $`y`$ 联合高斯，$`\mathrm{Var}(x_0)=1`$，$`\mathrm{Var}(y)=1+1/S`$，$`\mathrm{Cov}(x_0,y)=1`$。

最优去噪器是条件均值，均方误差等于条件方差 $`\mathrm{Var}(x_0)-\mathrm{Cov}(x_0,y)^2/\mathrm{Var}(y)`$：$`1-\dfrac{1}{1+1/S}=\dfrac{1}{1+S}`$。

代入 SNR 积分：$`\mathbb E\,\mathcal L_\infty=\tfrac12\int_{S_{\min}}^{S_{\max}}\dfrac{dS}{1+S}=\tfrac12\ln\dfrac{1+S_{\max}}{1+S_{\min}}`$。

结果只含两个端点。$`S_{\max}=e^{10}`$、$`S_{\min}=e^{-10}`$ 时 $`\tfrac{1+e^{10}}{1+e^{-10}}=e^{10}`$，结果恰为 5 nat，与 §8.2 的数值一致。$`S_{\max}\to\infty`$ 时这一项按 $`\tfrac12\ln S_{\max}`$ 发散，ELBO 的重建项以相反的符号发散，两者之和有限。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`N`$ 步独立高斯之和，每步标准差 $`c(\Delta u)`$ | 只有 $`c=\sqrt{\Delta u}`$ 给出有限非零的方差；$`dW\approx\sqrt{du}\,z`$ |
| $`x_{u+\Delta u}=(1+f\Delta u)x_u+g\sqrt{\Delta u}\,z`$，取期望与方差 | $`\alpha'=f\alpha`$，$`(\sigma^2)'=2f\sigma^2+g^2`$；$`f=\alpha'/\alpha`$，$`g^2=\alpha^2(\sigma^2/\alpha^2)'`$ |
| $`x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,z`$，$`\beta_t=\beta(u)\Delta u`$ | VP-SDE $`dx=-\tfrac12\beta x\,du+\sqrt\beta\,dW`$；$`\alpha=e^{-B/2}`$，$`\sigma^2=1-e^{-B}`$ |
| $`x_i=x_{i-1}+\sqrt{\sigma_i^2-\sigma_{i-1}^2}\,z`$ | VE-SDE $`dx=\sqrt{d\sigma^2/du}\,dW`$；$`x_u/\alpha(u)`$ 把任何高斯路径变成 VE |
| $`\mathbb E[\varphi(x_{u+\Delta u})]`$ 二阶 Taylor 展开 + 分部积分 | $`\partial_up=-\nabla\cdot(fp)+\tfrac12g^2\nabla^2p`$ |
| $`\nabla^2p=\nabla\cdot(p\,\nabla\log p)`$ | 概率流 ODE $`\tfrac{dx}{du}=f-\tfrac12g^2\nabla\log p_u`$，边缘与 SDE 相同 |
| 反向时间 $`\tau=1-u`$，$`-\tfrac12=+\tfrac12-1`$ | 反向 SDE 漂移 $`f-g^2\nabla\log p_u`$；等于概率流 ODE 加 Langevin |
| 连续性方程展开 + 沿轨迹全导数 | $`\log p_0(x_0)=\log p_1(x_1)+\int_0^1\nabla\cdot\tilde v\,du`$ |
| 高斯后验精度相加，同方差高斯的 KL | 一步 KL $`=\tfrac12(S(r)-S(u))\Vert x_0-x_\theta\Vert^2`$ |
| Riemann 和，以 $`S`$ 为积分变量换元 | $`\mathcal L_\infty=\tfrac12\int_{S_{\min}}^{S_{\max}}\mathbb E\Vert x_0-x_\theta\Vert^2dS`$，只依赖端点；$`\lambda=g^2`$ 即 ELBO |

## 一段话总结

让加噪的步数趋于无穷，每步噪声的标准差按 $`\sqrt{\Delta u}`$ 缩小，加噪链就成为 SDE $`dx=f\,du+g\,dW`$。线性 SDE 的系数与高斯路径的 $`\alpha(u),\sigma(u)`$ 互相决定，DDPM 给出 VP-SDE，NCSN 给出 VE-SDE，两者差一个坐标缩放，共同的不变量是信噪比曲线 $`S(u)`$。密度按 Fokker–Planck 方程演化，其中的扩散项可以用 score 改写成漂移，于是得到与 SDE 边缘分布逐时刻相同的概率流 ODE；把扩散项的符号翻转再改写，得到反向 SDE，它等于概率流 ODE 加一份 Langevin 搅拌。模型只需要学一个连续时间的 score，采样时再决定走 ODE、SDE 还是两者之间，以及用多少步。沿 ODE 累加散度给出精确似然；ELBO 在连续时间下是去噪误差对 SNR 的积分，只依赖端点 SNR，其他训练目标是它的加权版本。

## 来源

五张图由 `scripts/figures/book06_figures.py` 生成（从仓库根目录运行 `.venv/bin/python scripts/figures/book06_figures.py`）：日程与密度曲线是闭式，轨迹与直方图是固定种子 0 的模拟。正文代码的输出在 CPU 上用 NumPy 实际运行得到。

- Song, Sohl-Dickstein, Kingma, Kumar, Ermon & Poole, *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021，[arXiv:2011.13456](https://arxiv.org/abs/2011.13456)：SDE 框架、VE 与 VP、概率流 ODE、似然计算。
- Kingma, Salimans, Poole & Ho, *Variational Diffusion Models*, NeurIPS 2021，[arXiv:2107.00630](https://arxiv.org/abs/2107.00630)：离散与连续时间的扩散损失、SNR 换元与加权。
- Anderson, *Reverse-time diffusion equation models*, Stochastic Processes and their Applications 12(3), 1982，[DOI 10.1016/0304-4149(82)90051-5](https://doi.org/10.1016/0304-4149(82)90051-5)：反向时间 SDE。
- Song, Durkan, Murray & Ermon, *Maximum Likelihood Training of Score-Based Diffusion Models*, NeurIPS 2021，[arXiv:2101.09258](https://arxiv.org/abs/2101.09258)：likelihood weighting $`\lambda=g^2`$。
- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)；Song & Ermon, *Generative Modeling by Estimating Gradients of the Data Distribution*, NeurIPS 2019，[arXiv:1907.05600](https://arxiv.org/abs/1907.05600)：本章取极限的两个离散模型。
- 仓库内的相关材料：[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)（同一套 $`u,\alpha,\sigma`$ 记号下的 DDIM 与 SVD 采样坐标）；[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)；旧版 [02 扩散](../chapters/_archive/02-diffusion.md)。

下一章：[07 Flow matching 与 rectified flow](07-flow-matching.md)。
