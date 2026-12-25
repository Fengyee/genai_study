# 00 · 概率、噪声与实验基础

> 第一版课程的存档。新版内容见 [全书对应章节](../../book/01-probability-tools.md)。

**先修：** 张量运算、自动微分、线性代数（期望与协方差的定义）。**依赖：** 无 GenAI 课程依赖。**范围：** 只讲后面扩散与 flow 章节真正要用的概率工具，每个工具都从定义推到结论。约定见[符号表](../../notation.md)。

## 本章要带走的三件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 坐标缩放改变密度：$`p_Y(y)=p_X(y/a)/\lvert a\rvert`$ | 01 章可逆流的变量替换公式、连续流的对数密度方程 |
| 采样容易不等于似然容易：$`p(x)=\int p(z)p(x\mid z)\,dz`$ 一般积不出来 | 01 章 VAE 与 ELBO |
| 一步加噪闭式 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$；条件分布是高斯，边缘分布是混合 | 02 章扩散训练、03 章 flow 的高斯路径 |

每节末尾标出**推导起点**。章末的[回想骨架](#回想骨架)把起点汇总在一起：合上书，从起点推到结论，卡住的地方就是要回来重读的地方。

## 1. 从判别到生成

判别模型回答“这张图是不是猫”，学的是 $`p(y\mid x)`$。生成模型要能“再画一张没见过的猫”，学的是 $`p(x)`$ 或条件版本 $`p(x\mid c)`$，并且能从中**采样**。条件生成和判别都在建模条件分布，区别在输出：类别预测输出一个小的离散变量，文本到图像输出几十万维的像素或潜变量。

我们手里只有训练集 $`\{x_i\}_{i=1}^N`$，它对应**经验分布**（empirical distribution）

```math
\hat p_N=\frac1N\sum_{i=1}^N\delta_{x_i},
```

即在每个训练样本上放 $`1/N`$ 的概率质量，其余地方为零。从 $`\hat p_N`$ 采样就是随机返回一张训练图。这个“生成器”对训练集拟合得完美，但它只会复读，对没见过的变化一无所知。我们真正想逼近的是产生训练集的那个未知分布 $`p_{\mathrm{data}}`$。所以后面评价生成模型时要分开问四件事：样本质量、模式覆盖、条件遵循、是否记忆训练数据（05 章展开）。

## 2. 密度不是点概率

### 2.1 密度是“每单位长度的概率”

连续变量的概率要对区间积分：$`P(X\in A)=\int_A p(x)\,dx`$。对一个很短的区间，

```math
P\big(X\in[x,\,x+\Delta]\big)\approx p(x)\,\Delta .
```

所以密度的单位是“概率 / 坐标单位”，它可以大于 1；单点的概率是 $`\Delta\to0`$ 的极限，等于 0。例如 $`X\sim\mathrm{Uniform}(0,0.1)`$ 的密度是 10，因为 $`10\times0.1=1`$（下图左）。

![左：Uniform(0,0.1) 的密度为 10，面积为 1。右：Y=2X 的密度曲线变宽一倍、变矮一半，对应区间的面积相同](../../assets/ch00-density-scaling.png)

### 2.2 推导：缩放坐标时密度怎么变

设 $`Y=aX`$。从分布函数（CDF）出发，因为概率不随坐标改变。先看 $`a>0`$：

```math
F_Y(y)=P(aX\le y)=P\!\left(X\le \tfrac{y}{a}\right)=F_X\!\left(\tfrac{y}{a}\right).
```

两边对 $`y`$ 求导，链式法则带出 $`1/a`$：

```math
p_Y(y)=p_X\!\left(\tfrac{y}{a}\right)\cdot\frac1a .
```

$`a\lt 0`$ 时不等号反向，$`F_Y(y)=1-F_X(y/a)`$，求导得 $`-p_X(y/a)/a`$。两种情况合起来：

```math
p_Y(y)=\frac{p_X(y/a)}{\lvert a\rvert}.
```

**直觉：** 把坐标拉长 2 倍，同样多的概率摊在 2 倍长的区间上，密度就减半（上图右，两块阴影面积相同）。

**推广。** 一般的可逆变换 $`y=g(x)`$ 中，$`1/\lvert a\rvert`$ 换成 $`\lvert d g^{-1}/dy\rvert`$；到 $`D`$ 维换成 Jacobian 行列式的绝对值。如果每一维都乘 $`a`$，Jacobian 是 $`aI`$，行列式是 $`a^D`$，所以

```math
\log p_Y(y)=\log p_X(y/a)-D\log\lvert a\rvert .
```

01 章 §5 的可逆流公式就是这一式的非线性版本：每一层 flow 都是一次坐标变换，log 密度每次加上一个 log 行列式。

### 2.3 一个会咬人的数字

把像素从 $`[0,255]`$ 缩放到 $`[0,1]`$，即 $`a=1/255`$。对 $`32\times32\times3`$ 的图像，$`D=3072`$：

```math
\log p_Y(y)-\log p_X(x)=D\log 255\approx 17023\ \text{nat}.
```

折合每维 $`\log_2 255\approx7.99`$ bit。同一个模型、同一批数据，只是换了单位，负对数似然就差了约 8 bits/dim。比较两篇论文的似然时，先确认它们的预处理和单位一致。

**8-bit 图像的额外一步。** 整数像素是离散数据，连续密度在某个整数点的取值不是这张图的概率。标准做法是**均匀去量化**（uniform dequantization）：在 $`[0,255]`$ 的整数坐标下给每个像素加 $`u\sim\mathrm{Uniform}[0,1)^D`$，再用连续模型建模。这张图的离散概率是它所在单位格子里的密度积分，Jensen 不等式给出

```math
\log P(x)=\log\int_{[0,1)^D}p(x+u)\,du=\log\mathbb E_u\big[p(x+u)\big]\ \ge\ \mathbb E_u\big[\log p(x+u)\big].
```

所以在去量化数据上训练的连续似然，是离散对数似然的下界。“log 一个期望 ≥ 期望 log”这一步在 01 章推 ELBO 时会再出现一次。

**推导起点：** $`P(Y\le y)=P(aX\le y)`$，对 $`y`$ 求导。

## 3. 条件化、边缘化与采样

### 3.1 采样容易，算似然难

潜变量模型（latent variable model）先采一个潜变量 $`z`$，再根据 $`z`$ 生成 $`x`$：

```math
p_\theta(x,z)=p(z)\,p_\theta(x\mid z),\qquad
p_\theta(x)=\int p(z)\,p_\theta(x\mid z)\,dz .
```

**例子：两成分高斯混合。** $`z\in\{0,1\}`$，$`P(z=1)=\pi`$，$`x\mid z\sim\mathcal N(\mu_z,\sigma^2)`$。

- 采样两行代码：先抛硬币得 $`z`$，再采 $`x\sim\mathcal N(\mu_z,\sigma^2)`$。
- 似然也容易：$`p(x)=(1-\pi)\,\mathcal N(x;\mu_0,\sigma^2)+\pi\,\mathcal N(x;\mu_1,\sigma^2)`$，积分只是两项求和。

现在把 $`z`$ 换成 64 维连续向量，把 $`p_\theta(x\mid z)`$ 换成神经网络解码器。采样仍然两行代码；但 $`p_\theta(x)`$ 要对 64 维空间积分一个神经网络，没有闭式。

### 3.2 为什么朴素蒙特卡洛估不准

最直接的想法是把积分写成期望，再用样本均值估：

```math
p_\theta(x)=\mathbb E_{z\sim p(z)}\big[p_\theta(x\mid z)\big]\approx\frac1M\sum_{m=1}^M p_\theta(x\mid z_m).
```

问题在于：对一张具体的图 $`x`$，从先验随便采的 $`z_m`$ 几乎都解码成别的图，$`p_\theta(x\mid z_m)\approx0`$；估计值由极少数“碰巧命中”的 $`z`$ 决定，方差巨大。

解决思路是改从一个集中在“可能生成了 $`x`$ 的那些 $`z`$”上的分布 $`q(z\mid x)`$ 采样，再用比值修正（重要性采样，importance sampling）：

```math
p_\theta(x)=\int q(z\mid x)\,\frac{p_\theta(x,z)}{q(z\mid x)}\,dz=\mathbb E_{z\sim q(z\mid x)}\!\left[\frac{p_\theta(x,z)}{q(z\mid x)}\right].
```

对这个式子取 log 再用 Jensen 不等式，就得到 01 章的 ELBO。VAE 的编码器 $`q_\phi(z\mid x)`$ 本质上就在回答“哪些 $`z`$ 可能生成了这个 $`x`$”。

### 3.3 蒙特卡洛误差按 $`1/\sqrt M`$ 缩小

设 $`f(X_1),\ldots,f(X_M)`$ 独立同分布，方差为 $`\sigma^2`$，估计量 $`\hat\mu=\frac1M\sum_m f(X_m)`$。方差的推导只用到“独立变量之和的方差等于方差之和”：

```math
\mathrm{Var}(\hat\mu)=\frac{1}{M^2}\sum_{m=1}^M\mathrm{Var}\big(f(X_m)\big)=\frac{\sigma^2}{M},
\qquad \mathrm{std}(\hat\mu)=\frac{\sigma}{\sqrt M}.
```

样本翻 4 倍误差才减半，要多一位有效数字得多 100 倍样本（下图，点是实测，线是理论）。

![估计 E[X²] 的误差随样本数 M 变化，对数坐标下斜率为 -1/2，实测点落在 σ/√M 理论线上](../../assets/ch00-monte-carlo-error.png)

**样本相关时。** 去掉独立假设，和的方差要加上所有交叉协方差。设任意两样本之间的平均相关系数为 $`\bar\rho`$：

```math
\mathrm{Var}\Big(\sum_m f(X_m)\Big)=\sum_{i}\sum_{j}\mathrm{Cov}\big(f(X_i),f(X_j)\big)=M\sigma^2+M(M-1)\bar\rho\,\sigma^2 .
```

于是 $`\mathrm{Var}(\hat\mu)=\frac{\sigma^2}{M}\big(1+(M-1)\bar\rho\big)`$，等效独立样本数 $`M_{\mathrm{eff}}=M/\big(1+(M-1)\bar\rho\big)`$。同一段视频的 16 帧若 $`\bar\rho\approx0.9`$，$`M_{\mathrm{eff}}\approx16/14.5\approx1.1`$：16 帧只抵 1 个独立样本。

**推导起点：** $`\mathrm{Var}(\sum_m Y_m)=\sum_i\sum_j\mathrm{Cov}(Y_i,Y_j)`$。

## 4. 高斯噪声：下一章公式的原材料

### 4.1 线性组合的均值与协方差

设 $`X\sim\mathcal N(\mu,\Sigma)`$，$`E\sim\mathcal N(0,I)`$，二者独立，$`Y=aX+bE`$。

均值直接由期望的线性性得到：$`\mathbb E[Y]=a\mu+b\cdot0=a\mu`$。

协方差先把 $`Y`$ 去中心：$`Y-a\mu=a(X-\mu)+bE`$，再展开外积：

```math
\begin{aligned}
\mathrm{Cov}(Y)&=\mathbb E\big[(a(X-\mu)+bE)(a(X-\mu)+bE)^\top\big]\\ &=a^2\,\mathbb E[(X-\mu)(X-\mu)^\top]+ab\,\mathbb E[(X-\mu)E^\top]+ab\,\mathbb E[E(X-\mu)^\top]+b^2\,\mathbb E[EE^\top]\\ &=a^2\Sigma+0+0+b^2I .
\end{aligned}
```

两个交叉项为零，用的是独立性：$`\mathbb E[(X-\mu)E^\top]=\mathbb E[X-\mu]\,\mathbb E[E]^\top=0`$。练习 A 看去掉独立性会怎样。

**$`Y`$ 为什么还是高斯。** 两个独立高斯向量拼起来 $`(X,E)`$ 是一个联合高斯向量，$`Y=[aI,\ bI]\,(X;E)`$ 是它的线性映射，高斯向量的线性映射仍是高斯。注意分工：均值和协方差公式对任何分布的 $`X`$ 都成立；“$`Y`$ 是高斯”这一结论需要 $`X`$ 本身是高斯。

### 4.2 条件是高斯，边缘是混合

这是本章最重要的一张图。固定 $`X=x`$ 后，唯一的随机性来自 $`E`$，所以不管 $`X`$ 是什么分布，都有

```math
Y\mid X=x\ \sim\ \mathcal N(ax,\ b^2I).
```

边缘分布要对 $`x`$ 积分：

```math
p_Y(y)=\int p_X(x)\,\mathcal N(y;\,ax,\,b^2I)\,dx
\quad\xrightarrow{\ \text{数据是 }N\text{ 个样本}\ }\quad
p_Y(y)=\frac1N\sum_{i=1}^N\mathcal N(y;\,a x_i,\,b^2I).
```

读法：把每个数据点缩放 $`a`$ 倍，换成一个宽度为 $`b`$ 的高斯团，再叠加起来。数据有两个模式时，$`b`$ 小，边缘分布仍是两个尖峰；$`b`$ 变大，两个团逐渐融成一个接近 $`\mathcal N(0,1)`$ 的鼓包：

![数据取 ±1 时，四个噪声水平下的分布。虚线是两个条件高斯团，实线是它们的和（边缘分布），点线是 N(0,1)。alpha_bar 从 0.99 降到 0.05，双峰逐渐融成标准高斯](../../assets/ch00-conditional-vs-marginal.png)

两个联系：

- 这正是 §3 的潜变量模型，潜变量就是干净数据 $`x_0`$。所以采样带噪数据很容易（挑一个 $`x_i`$，加噪声）。
- 02 章的去噪网络学的是这个混合分布的 score $`\nabla_y\log p_Y(y)`$。混合分布的 score 一般没有简单形式，这也是需要一个网络去学它的原因。

### 4.3 DDPM：从逐步加噪到一步到位

DDPM 的正向过程每一步加一点噪声（$`\alpha_t=1-\beta_t`$，$`\epsilon_t`$ 彼此独立且都服从 $`\mathcal N(0,I)`$）：

```math
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t .
```

**系数为什么是 $`\sqrt{\alpha_t}`$ 和 $`\sqrt{1-\alpha_t}`$。** 套 §4.1：若 $`\mathrm{Cov}(x_{t-1})=I`$，则 $`\mathrm{Cov}(x_t)=\alpha_tI+(1-\alpha_t)I=I`$。方差始终保持为 1，这叫方差保持（variance preserving, VP）。数据归一化到单位方差附近后，整条路径都停在这个尺度上。

**两步合并。** 把 $`x_1`$ 代入 $`x_2`$：

```math
x_2=\sqrt{\alpha_2}\big(\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1\big)+\sqrt{1-\alpha_2}\,\epsilon_2
=\sqrt{\alpha_1\alpha_2}\,x_0+\underbrace{\sqrt{\alpha_2(1-\alpha_1)}\,\epsilon_1+\sqrt{1-\alpha_2}\,\epsilon_2}_{\text{两个独立高斯之和}} .
```

下括号里是两个独立的零均值高斯，和仍是零均值高斯，方差相加：

```math
\alpha_2(1-\alpha_1)+(1-\alpha_2)=1-\alpha_1\alpha_2 .
```

所以 $`x_2=\sqrt{\alpha_1\alpha_2}\,x_0+\sqrt{1-\alpha_1\alpha_2}\,\bar\epsilon`$，$`\bar\epsilon\sim\mathcal N(0,I)`$。

**归纳到任意 $`t`$。** 设 $`x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,x_0+\sqrt{1-\bar\alpha_{t-1}}\,\bar\epsilon`$，代入一步更新，噪声部分的方差是 $`\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t)=1-\bar\alpha_t`$，其中 $`\bar\alpha_t=\prod_{s=1}^t\alpha_s`$。于是

```math
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
```

这就是 §4.1 取 $`a=\sqrt{\bar\alpha_t}`$、$`b=\sqrt{1-\bar\alpha_t}`$ 的情形。它的工程意义：训练时要在随机的 $`t`$ 上构造输入。没有闭式就得对每个样本模拟 $`t`$ 步；有了闭式只要一行 `x_t = sqrt(ab[t]) * x0 + sqrt(1 - ab[t]) * eps`。而且 `eps` 是我们自己采的，正好作为 02 章的回归目标。

### 4.4 看数字

DDPM 论文用 $`T=1000`$、$`\beta_t`$ 从 $`10^{-4}`$ 线性增到 $`0.02`$。信噪比（SNR）定义为 $`\bar\alpha_t/(1-\bar\alpha_t)`$，即数据系数平方与噪声系数平方之比：

| $`t`$ | 1 | 100 | 250 | 500 | 750 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 数据系数 $`\sqrt{\bar\alpha_t}`$ | 1.000 | 0.947 | 0.724 | 0.280 | 0.058 | 0.0064 |
| 噪声系数 $`\sqrt{1-\bar\alpha_t}`$ | 0.010 | 0.321 | 0.690 | 0.960 | 0.998 | 1.000 |
| SNR | 9999 | 8.7 | 1.1 | 0.085 | 0.0034 | 0.00004 |

![左：数据系数从 1 降到接近 0，噪声系数从 0 升到 1，两者在 t=259 相等（SNR=1）。右：log SNR 随 t 单调下降](../../assets/ch00-ddpm-schedule.png)

三点观察：

- 终点 $`\sqrt{\bar\alpha_T}\approx0.0064`$，数据项几乎消失，$`x_T`$ 接近 $`\mathcal N(0,I)`$，所以生成可以从标准高斯出发。**前提是数据在 $`[-1,1]`$。** 若忘了归一化、直接喂 $`[0,255]`$，残留的数据项最大可达 $`0.0064\times255\approx1.6`$，和噪声标准差 1 同量级：训练时模型见到的 $`x_T`$ 并不是标准高斯，采样起点就和训练对不上。
- 本仓库的 CPU toy 实验用 $`T=100`$、$`\beta`$ 从 $`10^{-4}`$ 增到 $`0.1`$，终点 $`\sqrt{\bar\alpha_T}\approx0.075`$，残留比 DDPM 大一个数量级。终点离标准高斯多近，由噪声日程和数据尺度共同决定。
- 整条路径完全由 SNR 随 $`t`$ 的变化决定。02、03 章比较不同噪声日程时，看的就是右图这条 log SNR 曲线。

**推导起点：** $`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t`$，以及“独立高斯之和的方差相加”。

## 5. 随机性与可复现性

“固定种子”只是固定随机数流的起点。代码里每一次随机调用都从这条流里取数，所以只要调用顺序或次数变了（换 batch 大小、多加一层 dropout），后面的随机数就全部错位。跨设备、跨 PyTorch 版本、跨算子实现的逐位一致需要单独验证，PyTorch 官方 [Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html) 页面列出了哪些情形可以保证；该页面会更新，实验记录里要固定实际安装的版本。

一份能复查的实验记录至少包含：

- 代码提交、依赖版本、CPU/GPU 与数值精度；
- 数据生成或下载方式、训练/评估拆分、归一化；
- 训练种子、采样种子、参数更新次数、batch 大小；
- 采样器、步数与噪声日程；
- 实际耗时及统计口径，结果文件与评价定义。

训练随机性和评估随机性分开管理：固定一组评估噪声，可以在代码改动后定位回归；再换多个评估种子，衡量结果波动。一次运行足够发现故障；要说“方法 A 优于 B”，需要多个种子，而种子间的标准误同样按 §3.3 的 $`1/\sqrt{\text{种子数}}`$ 缩小。

## 6. 实践与练习

先完成 [README](../../../README.md) 的第一次 CPU 运行。阅读输出时回答：输入是几维，噪声来自哪里，训练损失按哪些轴求均值，采样起点是什么分布？这四个问题决定了公式是否真的对应代码。

**练习 A：破坏独立性。** 若标量 $`X=E\sim\mathcal N(0,1)`$，$`Y=aX+bE`$，还可以用 $`a^2+b^2`$ 作为方差吗？

<details><summary>答案</summary>

不可以。此时 $`Y=(a+b)X`$，方差为 $`(a+b)^2`$；对应到 §4.1，交叉项 $`2ab\,\mathrm{Cov}(X,E)`$ 不再为零。$`a=b=1`$ 时方差为 4，不是 2。

</details>

**练习 B：高斯扰动会立刻抹掉模式吗？** 数据 $`X`$ 等概率取 $`-3`$ 和 $`3`$，$`Y=X+0.1E`$。写出 $`p_Y`$ 并解释形状。

<details><summary>答案</summary>

$`p_Y(y)=\tfrac12\mathcal N(y;-3,0.01)+\tfrac12\mathcal N(y;3,0.01)`$，两个窄高斯的混合，仍有两个明显的峰，相当于 §4.2 图中最左一格。条件扰动核是高斯，边缘分布却不是单个高斯。

</details>

**练习 C：缩放损失。** 数据和预测一起从坐标 $`x`$ 变为 $`10x`$，均方误差如何变化？这代表模型变差了吗？

<details><summary>答案</summary>

MSE 乘以 100。只是换了单位，模型质量没变；比较必须在同一坐标系和同一归一化下进行。

</details>

**练习 D：同种子但结果不同。** 改变 batch 大小后保留种子，能否要求训练轨迹逐步一致？

<details><summary>答案</summary>

不能。每步用到的数据与噪声、梯度估计、随机调用的顺序都变了，随机数流整体错位。固定种子是实验控制手段，不保证跨配置轨迹一致。

</details>

**练习 E：换一种归一化。** 像素从 $`[0,255]`$ 映射到 $`[-1,1]`$（DDPM 的做法），连续对数密度每维变化多少 bit？

<details><summary>答案</summary>

映射是 $`y=\tfrac{2}{255}x-1`$，平移不改变密度，缩放因子 $`a=2/255`$。每维 log 密度增加 $`\log_2(255/2)=\log_2 127.5\approx7.0`$ bit。

</details>

**练习 F：没归一化的数据还“方差保持”吗？** 数据每维方差为 4，按 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ 加噪。$`x_t`$ 每维方差是多少？$`t\to T`$ 时呢？

<details><summary>答案</summary>

由 §4.1，方差为 $`4\bar\alpha_t+(1-\bar\alpha_t)=1+3\bar\alpha_t`$。$`t=0`$ 时为 4，随 $`\bar\alpha_t\to0`$ 降到 1。方差保持只在数据本身是单位方差时成立；否则整条路径的尺度在变，网络要同时适应变化的输入幅度。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次 5 分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`P(Y\le y)=P(aX\le y)`$ | $`p_Y(y)=p_X(y/a)/\lvert a\rvert`$；$`D`$ 维时 log 密度减 $`D\log\lvert a\rvert`$；$`[0,255]\to[0,1]`$ 差约 8 bits/dim |
| 离散概率 = 单位格子里的密度积分 | 去量化似然是离散对数似然的下界（Jensen） |
| $`p(x)=\mathbb E_{p(z)}[p(x\mid z)]`$ | 朴素估计方差大的原因；改写成 $`\mathbb E_{q(z\mid x)}[p(x,z)/q(z\mid x)]`$ |
| $`\mathrm{Var}(\sum_m Y_m)=\sum_i\sum_j\mathrm{Cov}(Y_i,Y_j)`$ | 独立时误差 $`\sigma/\sqrt M`$；相关时 $`M_{\mathrm{eff}}=M/(1+(M-1)\bar\rho)`$ |
| $`Y=aX+bE`$，$`X`$ 与 $`E`$ 独立 | $`\mathrm{Cov}(Y)=a^2\Sigma+b^2I`$；$`Y\mid X=x\sim\mathcal N(ax,b^2I)`$；边缘是混合 |
| $`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t`$ | 两步合并 → 归纳 → $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ |

## 来源与验证边界

概率推导在本章完整给出，可直接代入解析反例核对。四张图由 `scripts/plot_ch00_figures.py` 生成：除蒙特卡洛一格使用固定种子 0 的实测外，其余曲线都是闭式密度或日程；§4.4 表格数字由同一日程公式计算。

- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)，§2 式 (4)：一步加噪闭式；§4：$`T=1000`$ 与线性 $`\beta`$ 日程、数据缩放到 $`[-1,1]`$。
- Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014，[arXiv:1312.6114](https://arxiv.org/abs/1312.6114)：潜变量模型与变分推断背景。
- Theis, van den Oord & Bethge, *A Note on the Evaluation of Generative Models*, ICLR 2016，[arXiv:1511.01844](https://arxiv.org/abs/1511.01844)，§3.1：均匀去量化与离散对数似然下界。

本章不报告新增模型性能测量。

下一章：[生成模型的共同问题](01-generative-models.md)。
