# 16 · 分布匹配与对抗蒸馏

**先修：** score 与 Tweedie 公式（[04 Score 与 Langevin](04-score-langevin.md) §3.3、§3.4）；最优判别器与生成器梯度（[03 GAN](03-gans.md) §3.1、§4.1、§7.2）；轨迹蒸馏在做什么（[15 轨迹蒸馏](15-trajectory-distillation.md) §1）。用到的结论都会就地重述。

**本章的记号。** 时间用扩散时间 $`u\in[0,1]`$，$`u=0`$ 是数据，$`u=1`$ 是噪声，加噪写成 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$（见[符号表](../notation.md)）。其余记号如下。

| 记号 | 是什么 |
| --- | --- |
| $`x_0=G_\theta(z)`$ | 学生：一步生成器，把噪声 $`z\sim\mathcal N(0,I)`$ 直接变成样本；03 章写作 $`g_\theta`$ |
| $`p_{\mathrm{fake}},\ p_{\mathrm{fake},u}`$ | 学生样本的分布，以及把它加噪到时刻 $`u`$ 后的分布 |
| $`p_{\mathrm{real}},\ p_{\mathrm{real},u}`$ | 教师代表的数据分布，以及它加噪后的分布 |
| $`s_{\mathrm{real}}(x,u),\ s_{\mathrm{fake}}(x,u)`$ | 两个加噪分布的 score，即 $`\nabla_x\log p_{\mathrm{real},u}(x)`$ 与 $`\nabla_x\log p_{\mathrm{fake},u}(x)`$ |
| $`\epsilon_\phi,\ \epsilon_\psi`$ | 冻结的教师网络，与在线训练的 fake 网络，都预测噪声 |
| $`w(u)`$ | 各噪声水平的权重（沿用本方向论文的写法） |
| $`h_\xi`$ | 判别器的 logit，参数是 $`\xi`$ |

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 反向 KL（加噪后、按 $`w(u)`$ 加权）穿过一步生成器的梯度是两个 score 之差：$`\nabla_\theta\mathcal L=\mathbb E\big[w(u)\,\alpha_u\,(s_{\mathrm{fake}}-s_{\mathrm{real}})\,\partial G_\theta/\partial\theta\big]`$，密度自身对 $`\theta`$ 的依赖期望为零 | [21 Score distillation](21-score-distillation.md)的 SDS 与 VSD 是同一个式子 |
| 两个分布要先加噪再比较：支撑重叠了，模式之间的比例误差才看得见 | 21 章的噪声范围；[18 视频 DiT](18-video-dit.md) 里 Self Forcing 的损失 |
| fake score 用普通的去噪回归在线学；它必须比学生更新得快，否则学生会冲过目标来回振荡 | 读 DMD2 及其后续的训练配方 |
| 最优判别器 logit 的梯度等于 $`s_{\mathrm{real}}-s_{\mathrm{fake}}`$，所以对抗损失与分布匹配给出同一个方向，差别在“谁来估计” | 看懂 ADD、LADD、SDXL-Lightning 的损失组合 |
| ADD 的蒸馏项等于把 $`s_{\mathrm{fake}}`$ 换成单个样本的 score，它自己会让多样性塌缩，由对抗项补上 | 21 章解释 SDS 为什么过饱和、缺多样性 |

## 先用大白话说一遍

老师画一张图要几十笔，学生想一笔画成。上一章的办法是让学生临摹老师的**每一笔**：同一张草稿，老师画成什么，学生也得画成什么。这很难，因为一笔要模仿几十笔的结果，稍有偏差就糊。

这一章放宽要求：不管哪张草稿对应哪张画，只要学生的**一堆画**和老师的一堆画整体上分不出来就行。

怎么知道整体上差在哪？请两位向导。第一位熟悉老师的画，看到一张画就说“往这边改会更像老师的”。第二位熟悉学生最近的画，会说“往这边改会更像学生自己的”。让学生**听第一位的，反着听第二位的**：靠近老师常画的地方，离开自己扎堆的地方。两位向导的意见抵消时，两堆画就一样了。

第二位向导不可少。只听第一位，学生的画会全部挤成老师最常画的那一张。第二位还得随时更新，因为学生一直在变。

另一种做法是请一位评委来分辨真假，照着评委的意见改。本章会证明，理想评委的意见正好等于两位向导意见之差。

## 1. 动机：不追随轨迹，只对齐分布

### 1.1 上一章留下的难处

扩散模型的采样是一条确定的 ODE 轨迹：每个噪声 $`z`$ 对应一个终点 $`y(z)`$。轨迹蒸馏让学生复现这个对应关系。它有两个代价。

**对应关系本身很难拟合。** 两个相邻的 $`z`$ 可能流向完全不同的图像，映射 $`z\mapsto y(z)`$ 在分界处极陡。网络拟合不了的部分被平方误差取平均，图像就模糊。这与 03 章 §9.2、11 章里“回归给出条件均值”是同一个现象。

**这个要求超出了目的。** 生成只要求样本来自正确的分布，哪个 $`z`$ 变成哪张图无关紧要。

所以把目标换成：

```math
\min_\theta\ D\big(p_{\mathrm{fake}},\ p_{\mathrm{real}}\big),\qquad p_{\mathrm{fake}}=G_\theta(z)\ \text{的分布}.
```

学生可以自选一个更容易的对应关系，只要总体分布对得上。

### 1.2 在主线图中的位置

```text
概率路径 p_u   ：教师训练时用的加噪路径，这里只用来“看”两个分布的差别
由谁刻画       ：两个 score，一个冻结（教师），一个在线学（学生分布）
怎么学         ：score 之差直接当作学生的梯度；或由判别器给出同一个方向
怎么走         ：一步 G_θ(z)，或两到四步
```

学生 $`G_\theta`$ 就是 03 章的 GAN 生成器。新条件是手里有一个训练好的扩散模型，它知道 $`p_{\mathrm{real}}`$ 在**每个噪声水平上的 score**。

![DMD 的训练流程：噪声 z 经学生变成样本 x_0，加噪得到 x_u，同时送进冻结的教师和在线训练的 fake 网络；两个 score 之差沿红色虚线更新学生，学生样本沿绿色虚线训练 fake 网络](../assets/book16-pipeline.png)

红色虚线更新学生（§2 推导），绿色虚线更新 fake 网络（§4 推导）。

## 2. 核心推导：KL 的梯度是两个 score 之差

### 2.1 先看不加噪声的情形

**想要什么。** 我们想最小化学生分布到真实分布的 KL 散度。可是两个密度都算不出来，$`D_{\mathrm{KL}}`$ 的**数值**没法求。好在训练只需要它对 $`\theta`$ 的**梯度**，而梯度里只剩下两个 score。

用反向 KL（reverse KL），即期望取在学生分布上：

```math
D_{\mathrm{KL}}(p_{\mathrm{fake}}\Vert p_{\mathrm{real}})=\mathbb E_{x\sim p_{\mathrm{fake}}}\big[\log p_{\mathrm{fake}}(x)-\log p_{\mathrm{real}}(x)\big].
```

**第一步，重参数化。** $`x\sim p_{\mathrm{fake}}`$ 等价于 $`z\sim\mathcal N(0,I)`$、$`x=G_\theta(z)`$。把期望换到 $`z`$ 上，期望所用的分布就不含 $`\theta`$ 了。为了看清 $`\theta`$ 出现在哪里，把学生密度写成 $`p^\theta_{\mathrm{fake}}`$：

```math
D_{\mathrm{KL}}=\mathbb E_z\big[\log p^{\theta}_{\mathrm{fake}}(G_\theta(z))-\log p_{\mathrm{real}}(G_\theta(z))\big].
```

**第二步，数一数 $`\theta`$ 出现在几处。** 一共三处：第一项里的样本位置 $`G_\theta(z)`$；第一项里密度函数自己的上标 $`\theta`$；第二项里的样本位置。教师密度 $`p_{\mathrm{real}}`$ 与 $`\theta`$ 无关。对三处分别求导再相加（多元函数的链式法则）：

```math
\nabla_\theta D_{\mathrm{KL}}=\mathbb E_z\Big[\Big(\frac{\partial G_\theta}{\partial\theta}\Big)^{\!\top}\nabla_x\log p_{\mathrm{fake}}(x)\Big]+\underbrace{\mathbb E_z\Big[\nabla_\theta\log p^\theta_{\mathrm{fake}}(x)\Big]}_{\text{密度自身的变化}}-\mathbb E_z\Big[\Big(\frac{\partial G_\theta}{\partial\theta}\Big)^{\!\top}\nabla_x\log p_{\mathrm{real}}(x)\Big],
```

其中 $`x=G_\theta(z)`$。中间一项的求导把 $`x`$ 固定不动，只动密度的形状。

**第三步，中间一项为零。** 把它写回 $`x`$ 上的积分，用 $`\nabla\log p=\nabla p/p`$：

```math
\mathbb E_{x\sim p_{\mathrm{fake}}}\big[\nabla_\theta\log p^\theta_{\mathrm{fake}}(x)\big]=\int p_{\mathrm{fake}}^\theta(x)\,\frac{\nabla_\theta p_{\mathrm{fake}}^\theta(x)}{p_{\mathrm{fake}}^\theta(x)}\,\mathrm dx=\nabla_\theta\int p_{\mathrm{fake}}^\theta(x)\,\mathrm dx=\nabla_\theta 1=0 .
```

最后用到的事实是：密度无论怎么变形，总积分恒为 1。某处升高，别处必然降低，按 $`p_{\mathrm{fake}}`$ 平均后恰好抵消。

**结论。** 合并剩下的两项。为简洁，后文省略转置，直接把 $`\partial G_\theta/\partial\theta`$ 写在右边：

```math
\nabla_\theta D_{\mathrm{KL}}(p_{\mathrm{fake}}\Vert p_{\mathrm{real}})=\mathbb E_z\Big[\big(\nabla_x\log p_{\mathrm{fake}}(x)-\nabla_x\log p_{\mathrm{real}}(x)\big)\,\frac{\partial G_\theta}{\partial\theta}\Big],\qquad x=G_\theta(z).
```

**直觉。** 梯度下降走负方向，所以每个样本沿 $`\nabla\log p_{\mathrm{real}}-\nabla\log p_{\mathrm{fake}}`$ 移动。第一项把样本**拉向**真实密度高的地方。第二项把样本**推离**学生自己扎堆的地方。两者处处抵消时，学生分布不再变化。

归一化常数在取 score 时已经消失（04 章 §1.2），所以散度算不出，梯度却算得出。

### 2.2 加噪之后

**想要什么。** 教师是扩散模型，它给的是**加噪后**分布的 score。所以我们把学生样本也加噪，在每个噪声水平 $`u`$ 上比较，再对 $`u`$ 加权平均：

```math
\mathcal L(\theta)=\mathbb E_{u}\Big[w(u)\,D_{\mathrm{KL}}\big(p_{\mathrm{fake},u}\Vert p_{\mathrm{real},u}\big)\Big].
```

固定一个 $`u`$，重复 §2.1 的三步。唯一的变化是样本位置：现在 $`x_u=\alpha_uG_\theta(z)+\sigma_u\epsilon`$，随机性来自 $`z`$ 和 $`\epsilon`$，两者都与 $`\theta`$ 无关。密度自身的那一项仍然为零，因为 $`p_{\mathrm{fake},u}`$ 的积分也是 1。样本位置的导数多一个系数：

```math
\frac{\partial x_u}{\partial\theta}=\alpha_u\,\frac{\partial G_\theta(z)}{\partial\theta}.
```

代入即得**分布匹配梯度**，本章最重要的一个式子：

```math
\nabla_\theta\mathcal L=\mathbb E_{z,\epsilon,u}\Big[w(u)\,\alpha_u\,\big(s_{\mathrm{fake}}(x_u,u)-s_{\mathrm{real}}(x_u,u)\big)\,\frac{\partial G_\theta(z)}{\partial\theta}\Big].
```

这就是 DMD（Distribution Matching Distillation，2023）的学生更新。Diff-Instruct（2023）从同一个目标出发，把 $`\mathcal L`$ 叫作积分 KL（integral KL，IKL）。

![左：加噪后教师有两个峰，学生只有一个偏右的峰；箭头显示右边的样本向右走，左边的样本向左走。右：真实 score、学生 score 与两者之差；差值在零点附近由负变正](../assets/book16-score-difference.png)

图中 $`u=0.3`$，右图红线是每个样本的移动方向。学生的单峰会在零点附近被**撕开**，分别去填两个峰。单看教师的 score（蓝线）看不到这么强的向左推力，它来自“离开自己扎堆的地方”这一项。

### 2.3 手算一遍

取一维。教师 $`p_{\mathrm{real}}=\mathcal N(0,1)`$，学生 $`G_\theta(z)=\theta+z`$，所以 $`p_{\mathrm{fake}}=\mathcal N(\theta,1)`$。学生只差一个平移 $`\theta`$。取 $`\alpha_u=0.8`$，$`\sigma_u=0.6`$（平方和为 1）。

加噪后方差是 $`0.64\times1+0.36=1`$，所以 $`p_{\mathrm{real},u}=\mathcal N(0,1)`$，$`p_{\mathrm{fake},u}=\mathcal N(0.8\,\theta,1)`$。现在 $`\theta=1`$，抽到 $`z=0.5`$、$`\epsilon=0.5`$：

- 样本 $`x_0=1.5`$，加噪 $`x_u=0.8\times1.5+0.6\times0.5=1.5`$。
- $`s_{\mathrm{fake}}=-(1.5-0.8)=-0.7`$，$`s_{\mathrm{real}}=-1.5`$，差是 $`0.8`$。
- 乘 $`\alpha_u`$，再乘 $`\partial G/\partial\theta=1`$，得梯度 $`0.64`$。

直接算：两个等方差高斯的 KL 是均值差平方的一半，$`D_{\mathrm{KL}}=(0.8\theta)^2/2=0.32\,\theta^2`$，导数 $`0.64\,\theta=0.64`$，相同。这个例子里两个 score 的差不依赖 $`x_u`$，所以一个样本就给出了精确值。

再让学生多一个参数，$`G(z)=\theta+sz`$，取 $`\theta=0`$ 且不加噪，看**宽度** $`s`$ 收到什么力。$`p_{\mathrm{fake}}=\mathcal N(0,s^2)`$，在 $`x=sz`$ 处 $`s_{\mathrm{fake}}=-x/s^2=-z/s`$，$`s_{\mathrm{real}}=-sz`$，而 $`\partial G/\partial s=z`$。用 $`\mathbb E[z^2]=1`$：

```math
\frac{\partial D_{\mathrm{KL}}}{\partial s}=\mathbb E\Big[\Big(-\frac zs+sz\Big)z\Big]=\underbrace{-\frac1s}_{\text{来自 }s_{\mathrm{fake}}}+\underbrace{s}_{\text{来自 }s_{\mathrm{real}}} .
```

$`s=0.5`$ 时是 $`-2+0.5=-1.5`$，梯度下降让 $`s`$ 变大，正确。$`s=1`$ 时两项抵消，停下。

**如果删掉 $`s_{\mathrm{fake}}`$，** 只剩 $`+s`$，$`s`$ 会一直缩到 0：所有样本挤到教师密度的最高点。fake score 就是维持多样性的那股力。

### 2.4 代码：梯度怎样塞进自动微分

式子里的 score 之差是一个**系数**，梯度不穿过它（密度自身那部分已在 §2.1 第三步消掉）。做法是构造一个代理损失（surrogate loss）：把系数停止梯度，与 $`x_0`$ 做内积。它的数值没有意义，梯度恰好是我们要的。

```python
import torch
torch.manual_seed(0)
theta, s = torch.tensor(1.0, requires_grad=True), torch.tensor(0.5, requires_grad=True)
alpha, sigma = 0.8, 0.6                              # 一个固定的噪声水平 u
z, eps = torch.randn(2, 10**6)
x0 = theta + s * z                                   # 学生 G_θ(z)；教师是 N(0, 1)
xu = (alpha * x0 + sigma * eps).detach()             # 加噪；两个 score 只读取它的数值
v = alpha**2 * s.item()**2 + sigma**2                # p_fake,u 的方差
s_real = -xu                                         # p_real,u = N(0, 1)
s_fake = -(xu - alpha * theta.item()) / v            # p_fake,u = N(αθ, v)
loss = (alpha * (s_fake - s_real) * x0).mean()       # 代理损失：梯度只经过 x0
loss.backward()
print(theta.grad.item(), s.grad.item())              # 0.6407 -0.2960
print(alpha**2 * 1.0, alpha**2 * 0.5 * (1 - 1 / v))  # KL 的解析导数：0.64 -0.2954
```

真实代码里两个 score 换成两个网络的输出，其余不变。官方实现写成等价的 $`\tfrac12\Vert x_0-\mathrm{sg}(x_0-\mathrm{grad})\Vert^2`$，$`\mathrm{sg}`$ 是停止梯度；对 $`x_0`$ 求导得到的正是 $`\mathrm{grad}`$。

## 3. 为什么要先加噪

§2.1 的公式不加噪也成立。DMD 一定要加噪，有三个理由，一个比一个重要。

### 3.1 教师只认识加噪的样本

扩散模型学的就是 $`p_{\mathrm{real},u}`$ 的 score，在 $`u\to0`$ 处还学得最差（04 章 §5.2：低密度处没有训练样本，误差不受约束）。训练初期学生的样本不像真图，教师没见过这类输入，回答是外推。加噪之后，学生样本和真实样本落进同一片区域，教师的回答才可靠。

### 3.2 支撑不重叠时，信号是坏的

分布的支撑（support）指它有样本的那片区域。真实图像集中在一个低维曲面附近，学生样本集中在另一个曲面附近，两者几乎不相交。拿最简单的替身算一下：教师是 $`\mathcal N(0,0.05^2)`$，学生是 $`\mathcal N(2,0.05^2)`$。加噪后方差同为 $`v=0.05^2\alpha_u^2+\sigma_u^2`$，间距 $`2\alpha_u`$，所以

```math
D_{\mathrm{KL}}=\frac{(2\alpha_u)^2}{2v},\qquad \lvert s_{\mathrm{real}}-s_{\mathrm{fake}}\rvert=\frac{2\alpha_u}{v}.
```

取 $`\alpha_u=\cos(\pi u/2)`$、$`\sigma_u=\sin(\pi u/2)`$（本章所有数值例子都用这条路径）：

| $`u`$ | 间距 ÷ 标准差 | KL | score 之差 |
| ---: | ---: | ---: | ---: |
| 0 | 40 | 800 | 800 |
| 0.1 | 12.0 | 72.5 | 73.4 |
| 0.5 | 2.0 | 2.0 | 2.8 |
| 0.8 | 0.65 | 0.21 | 0.68 |

$`u=0`$ 时两个分布相隔 40 个标准差，score 之差大得没法用，而且只在两个网络都没见过的区域里取值。$`u=0.5`$ 时两者只差 2 个标准差，梯度温和、方向正确。

### 3.3 不加噪就看不见比例错误

最隐蔽的一条。假设学生已经找到了教师的两个模式，每个模式的形状也对，只是**比例**错了：教师是 0.5 与 0.5，学生是 0.1 与 0.9。

模式隔得很远时，在第 $`k`$ 个模式附近，密度近似为 $`p(x)\approx w_k\,\mathcal N_k(x)`$，其中 $`w_k`$ 是比例，$`\mathcal N_k`$ 是这个模式的形状。取对数再求导：

```math
\nabla_x\log p(x)\approx\nabla_x\log w_k+\nabla_x\log\mathcal N_k(x)=\nabla_x\log\mathcal N_k(x).
```

$`\log w_k`$ 是常数，导数为零。**比例从 score 里消失了**（04 章 §5.3 的同一个现象）。两个 score 在每个模式内部完全相同，差为零，学生停在错误的比例上。

加噪怎样把比例找回来？混合分布的 score 是各模式 score 的加权平均，权重是“这个点来自第 $`k`$ 个模式”的后验概率：

```math
\nabla_x\log p(x)=\sum_kr_k(x)\,\nabla_x\log\mathcal N_k(x),\qquad r_k(x)=\frac{w_k\,\mathcal N_k(x)}{\sum_jw_j\,\mathcal N_j(x)} .
```

不加噪时，右峰处 $`r_{\text{左}}\approx0`$，$`w_k`$ 不起作用。加噪让左峰的尾巴伸到右峰，$`r_{\text{左}}`$ 不再是零，而它的大小与 $`w_{\text{左}}`$ 有关。

**手算。** 两峰在 $`\pm1.5`$，标准差 0.2，取 $`u=0.6`$（$`\alpha_u=0.588`$，$`\sigma_u=0.809`$）。加噪后两峰在 $`\pm0.882`$，方差 $`0.668`$。站在右峰中心：

- 左峰与右峰的密度之比是 $`e^{-1.763^2/(2\times0.668)}=0.098`$。
- 教师的 $`r_{\text{左}}=0.098/1.098=0.089`$；学生的 $`r_{\text{左}}=0.1\times0.098/(0.9+0.0098)=0.011`$。
- 右峰自己的 score 在中心为零，左峰的 score 是 $`-1.763/0.668=-2.64`$。所以 $`s_{\mathrm{real}}-s_{\mathrm{fake}}=(0.089-0.011)\times(-2.64)\approx-0.21`$，向左。

![左：间距为 2 的两个窄高斯，KL 与 score 之差随噪声增大从 800 迅速下降。中：教师两峰等高，学生右峰占九成。右：四个噪声水平上的 score 之差；在橙色带内，u=0.05 和 0.4 时为零，u=0.6 和 0.85 时为负](../assets/book16-why-noise.png)

右图的橙带是学生样本集中的位置。$`u=0.05`$ 时，力只存在于两峰之间没有样本的空地上，橙带里是 0。$`u=0.6`$ 时右峰中心的力正是刚算出的 $`-0.21`$，$`u=0.85`$ 时是 $`-0.26`$，都把多出来的样本推向左峰。**大噪声负责比例与布局，小噪声负责细节**，这与扩散采样“先粗后细”一致。

### 3.4 加噪会不会改变最优解

不会。如果在某个 $`0\lt u\lt1`$ 处 $`s_{\mathrm{fake}}`$ 与 $`s_{\mathrm{real}}`$ 处处相等，那么两个对数密度只差一个常数，归一化又要求常数为零，于是 $`p_{\mathrm{fake},u}=p_{\mathrm{real},u}`$。

加高斯噪声是与高斯核做卷积，相当于把频谱乘上一个高斯。这个因子处处不为零，可以除回去，所以加噪后的分布相同，干净的分布也相同。加噪只改变**走向最优解的路**。

## 4. fake score 从哪里来

### 4.1 一个现成的工具：去噪回归

学生分布的 score 没有现成的，而且学生每更新一步它就变一次。办法很直接：**学生样本也是数据，给它训练一个扩散模型。** 从学生抽 $`x_0=G_\theta(z)`$，停止梯度，然后做标准的噪声预测：

```math
\mathcal L_{\mathrm{fake}}(\psi)=\mathbb E_{z,\epsilon,u}\Big[\lambda(u)\,\big\Vert\epsilon_\psi(x_u,u)-\epsilon\big\Vert^2\Big],\qquad x_u=\alpha_u\,\mathrm{sg}(G_\theta(z))+\sigma_u\epsilon .
```

**为什么它给出的就是 $`s_{\mathrm{fake}}`$。** 重述 04 章的两个事实。第一，平方误差的最优解是条件均值，$`\epsilon_\psi^*(x,u)=\mathbb E[\epsilon\mid x_u=x]`$。第二，边缘分布的 score 是条件 score 的后验平均（04 章 §3.2）：

```math
\nabla_x\log p_{\mathrm{fake},u}(x)=\mathbb E\big[\nabla_{x_u}\log p(x_u\mid x_0)\,\big|\,x_u=x\big]=\mathbb E\Big[-\frac{x_u-\alpha_ux_0}{\sigma_u^2}\,\Big|\,x_u=x\Big]=-\frac{\mathbb E[\epsilon\mid x_u=x]}{\sigma_u},
```

最后一步用 $`x_u-\alpha_ux_0=\sigma_u\epsilon`$。两者合起来：

```math
s_{\mathrm{fake}}(x,u)=-\frac{\epsilon_\psi^*(x,u)}{\sigma_u},\qquad s_{\mathrm{real}}(x,u)\approx-\frac{\epsilon_\phi(x,u)}{\sigma_u}.
```

代回分布匹配梯度，score 之差就是**两个噪声预测之差**：

```math
\nabla_\theta\mathcal L=\mathbb E\Big[\frac{w(u)\,\alpha_u}{\sigma_u}\,\big(\epsilon_\phi(x_u,u)-\epsilon_\psi(x_u,u)\big)\,\frac{\partial G_\theta}{\partial\theta}\Big].
```

顺序反过来了，因为 score 与噪声预测差一个负号。fake 网络从教师的权重初始化：它一开始就懂得怎样去噪自然图像，只需学会学生与真实图像的差别。

### 4.2 为什么 fake 要更新得更快

**问题。** 推导假设 $`s_{\mathrm{fake}}`$ 是当前学生的 score。实际的 $`\epsilon_\psi`$ 总是落后一点。落后会造成什么？

用 §2.3 的一维例子，把系统写到最小。教师均值是 0。学生的均值是 $`\theta`$。fake 网络心里的学生均值是 $`\psi`$，它可能过时。§2.3 算过 $`s_{\mathrm{real}}=-x_u`$；fake 网络给出的是 $`-(x_u-\alpha_u\psi)`$。两者相减，$`x_u`$ 抵消，学生看到的差是 $`\alpha_u\psi`$，而正确的值是 $`\alpha_u\theta`$。把公共系数并进学习速度，两边的更新是

```math
\dot\theta=-a\,\psi,\qquad \dot\psi=b\,(\theta-\psi).
```

$`a`$ 是学生的学习速度，$`b`$ 是 fake 追赶学生的速度，点表示对训练时间求导。

**推导。** 想知道 $`\psi`$ 会不会振荡，就消去 $`\theta`$，得到只含 $`\psi`$ 的方程。对第二式再求一次导，$`\ddot\psi=b(\dot\theta-\dot\psi)=-ab\,\psi-b\dot\psi`$，得到一个熟悉的方程：

```math
\ddot\psi+b\,\dot\psi+ab\,\psi=0 .
```

这是带阻尼的弹簧。代入 $`\psi=e^{\kappa\tau}`$（$`\tau`$ 是训练时间），$`\kappa=\tfrac12\big(-b\pm\sqrt{b^2-4ab}\big)`$。根号内为负时解会振荡，所以

```math
\text{不振荡}\iff b\ge4a .
```

**fake 至少要比学生快四倍**，学生才会平稳地走到终点。$`b\lt4a`$ 时，学生照着过时的意见继续走，冲过目标再折返。$`b=0`$（fake 冻结）时，$`\dot\theta=-a\psi`$ 是常数，学生沿一个方向一直走下去，永不停止。

![三种更新节奏下学生均值与 fake 估计的均值。左：fake 冻结在 0.5，学生匀速穿过 0 继续走。中：配一次 fake 更新，学生冲过 0 到 −0.15 再折返。右：配五次，学生平稳地趋于 0](../assets/book16-two-time-scale.png)

图中两边的单步学习率都是 0.1。中间一幅的前两步可以手算，从 $`\theta=1,\psi=0`$ 开始：先 $`\psi=0+0.1\times(1-0)=0.1`$，再 $`\theta=1-0.1\times0.1=0.99`$；然后 $`\psi=0.1+0.1\times0.89=0.189`$，$`\theta=0.99-0.0189\approx0.971`$。右图每次学生更新配 5 次 fake 更新，等效的追赶速度是 $`1-0.9^5=0.41`$，刚好超过 $`4\times0.1=0.4`$。

### 4.3 双时间尺度更新

**双时间尺度更新**（two time-scale update rule，TTUR）就是上面结论的做法：让内层的估计比外层的学生走得快。实现方式有两种，提高 fake 的学习率，或者每次学生更新配多次 fake 更新。DMD2 比较过两者：每次配 5 次更新，优于把学习率提高到 5 倍（论文附录 C）。

原版 DMD 每轮两边各更新一次，靠 §5 的回归损失稳住训练。DMD2（2024）指出不稳定来自 fake 网络没有准确估计学生分布，改用 TTUR，并因此去掉了回归损失。它在 ImageNet 与 SDXL 上每次学生更新配 5 次 fake 更新，在 SD v1.5 上配 10 次。例外是一步 SDXL 模型：它仍先用 1 万对噪声与图像做短期的回归预训练，再进入分布匹配（论文附录 F）。

四倍这个阈值属于一维线性模型，真实网络的数值不同，机制相同。这与 03 章 §7.1 讲的“判别器要跟得上生成器”完全平行：fake 网络就是这里的判别器。

一轮训练写成代码：

```python
for _ in range(5):                                       # 内层：fake 追上当前学生
    x0 = G(torch.randn(B, d)).detach()
    u, eps = sample_u(B), torch.randn(B, d)
    loss_fake = ((eps_psi(alpha(u) * x0 + sigma(u) * eps, u) - eps) ** 2).mean()
    opt_psi.zero_grad(); loss_fake.backward(); opt_psi.step()

x0 = G(torch.randn(B, d))                                # 外层：学生走一步
with torch.no_grad():
    u, eps = sample_u(B), torch.randn(B, d)
    xu = alpha(u) * x0 + sigma(u) * eps
    xhat_real = (xu - sigma(u) * eps_phi(xu, u)) / alpha(u)      # 教师认为的干净图
    xhat_fake = (xu - sigma(u) * eps_psi(xu, u)) / alpha(u)      # fake 认为的干净图
    norm = (x0 - xhat_real).abs().mean(dim=1, keepdim=True)      # §4.4 的归一化
    grad = (xhat_fake - xhat_real) / norm
loss_G = (grad * x0).sum(1).mean()
opt_theta.zero_grad(); loss_G.backward(); opt_theta.step()
```

### 4.4 归一化权重 $`w(u)`$

代码里用的是两个**干净图估计**之差，而不是 score 之差。先看两者的关系。

**推导。** Tweedie 公式（04 章 §3.3）说，后验均值 $`\hat x_0=(x_u+\sigma_u^2s)/\alpha_u`$。两个网络面对同一个 $`x_u`$，相减时 $`x_u`$ 抵消：

```math
\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}=\frac{\sigma_u^2}{\alpha_u}\big(s_{\mathrm{fake}}-s_{\mathrm{real}}\big)
\quad\Longrightarrow\quad
w(u)\,\alpha_u\big(s_{\mathrm{fake}}-s_{\mathrm{real}}\big)=w(u)\,\frac{\alpha_u^2}{\sigma_u^2}\,\big(\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}\big).
```

系数 $`\alpha_u^2/\sigma_u^2`$ 正是信噪比。

**不加权会怎样。** 若 $`w=1`$，图像空间里同样大小的分歧，在 $`u=0.1`$ 处被放大 $`39.9`$ 倍，在 $`u=0.9`$ 处被缩小到 $`0.025`$ 倍，两者差 1600 倍左右。梯度几乎全部来自小噪声，而 §3.3 说明负责布局和比例的恰恰是大噪声。

**DMD 的选择。** 按论文附录的伪代码（Algorithm 2）与官方代码，归一化分两步：

1. 用 $`\sigma_u^2/\alpha_u^2`$ 抵消信噪比，梯度变成图像单位的 $`\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}`$。
2. 再除以每个样本自己的误差尺度，即 $`x_0-\hat x_{\mathrm{real}}`$ 的平均绝对值。噪声大时教师的估计离 $`x_0`$ 远，分歧自然也大，除掉以后各噪声水平的梯度大小相近。

合起来：

```math
\mathrm{grad}=\frac{\hat x_{\mathrm{fake}}(x_u,u)-\hat x_{\mathrm{real}}(x_u,u)}{\mathrm{mean}\,\lvert x_0-\hat x_{\mathrm{real}}(x_u,u)\rvert} .
```

论文正文的式 (8) 是 $`w=\frac{\sigma_u^2}{\alpha_u}\big/\mathrm{mean}\,\lvert x_0-\hat x_{\mathrm{real}}\rvert`$，代入上面的换算式，得到的梯度比代码多一个因子 $`\alpha_u`$；伪代码的注释说明了这处差别。分母依赖具体样本，所以这不再严格是某个 $`w(u)`$ 加权的 KL，但平衡点不变：分子处处为零时梯度仍为零。去掉归一化，步长会随 $`u`$ 剧烈起伏，学习率很难调。

### 4.5 引导放在哪里

文生图的教师要配合 classifier-free guidance（CFG，10 章）才有好的图文一致性。做法是把 $`s_{\mathrm{real}}`$ 换成引导后的 score，$`s_{\mathrm{fake}}`$ 不加引导。DMD2 的 SDXL 配置中，教师一侧的引导强度是 8，fake 一侧是 1。

这样学生一步就能产生“带引导”的图像，推理时不再需要两个分支。代价是学生对齐的是被引导锐化的分布，多样性低于原始数据。

## 5. 反向 KL 的脾气与回归正则

### 5.1 反向 KL 追逐模式

**问题。** 学生能力有限，不能完全复现教师时，反向 KL 会牺牲什么？

看期望取在哪里。反向 KL 是 $`\mathbb E_{p_{\mathrm{fake}}}[\log(p_{\mathrm{fake}}/p_{\mathrm{real}})]`$，只检查学生**去过**的地方。

- 学生在教师密度几乎为零处放了样本：$`\log(p_{\mathrm{fake}}/p_{\mathrm{real}})`$ 极大，重罚。
- 学生漏掉教师的一个模式：那里 $`p_{\mathrm{fake}}\approx0`$，对期望没有贡献，几乎不罚。

所以它宁可漏掉模式，也不画出不像的东西，称为**追逐模式**（mode-seeking）。前向 KL $`\mathbb E_{p_{\mathrm{real}}}[\log(p_{\mathrm{real}}/p_{\mathrm{fake}})]`$ 相反：漏掉任何真实样本都要重罚，宁可把模式之间的空地也盖上，称为**覆盖模式**（mode-covering）。

**手算。** 教师是两个互不重叠、各占一半的模式，学生精确复现其中一个。在学生去过的地方 $`p_{\mathrm{fake}}=2p_{\mathrm{real}}`$，所以反向 KL 是 $`\log2=0.693`$，一个很小的数；前向 KL 是无穷大。丢掉一半的数据，反向 KL 只收 0.69 nat。

![左：教师为双峰，反向 KL 下最优的单个高斯落在右峰上，前向 KL 下最优的单个高斯又宽又矮，盖住两峰和中间。右：固定宽度的学生在不同位置上的反向 KL；不加噪时两峰处各有一个极小、中间有高墙，u=0.5 以上只剩中间一个极小](../assets/book16-kl-direction.png)

左图是数值结果。教师的两个峰在 $`\pm1.5`$，标准差 0.4，学生只能画一个高斯：

| 学生 | 反向 KL | 前向 KL |
| --- | ---: | ---: |
| 盖住一个峰，$`\mathcal N(1.5,0.4^2)`$ | **0.693** | 13.37 |
| 横跨两峰，$`\mathcal N(0,1.55^2)`$ | 1.765 | **0.663** |

右图说明加噪的作用。不加噪时（红线），KL 在右峰是 0.69，在两峰正中是 4.65，中间隔着一堵高约 4 的墙，停在右峰的学生出不来。$`u=0.5`$ 时墙消失了，$`m=0`$ 处的 0.342 低于 $`m=1.5`$ 处的 0.493：大噪声下两个峰融成一片，死守一个峰不再是局部最优，学生会受到朝向另一个峰的力。所以 §3 的加噪也**减轻**了追逐模式，但没有根除它。

### 5.2 回归正则

**做法。** DMD（2023）加了一个锚。训练前先用教师的确定性采样器算好一批配对 $`(z_i,y_i)`$，$`y_i`$ 是从噪声 $`z_i`$ 出发的 ODE 终点。训练时要求学生在这些 $`z_i`$ 上接近 $`y_i`$：

```math
\mathcal L_G=\mathcal L_{\mathrm{DM}}+\lambda_{\mathrm{reg}}\,\mathbb E_{(z,y)}\big[d\big(G_\theta(z),\,y\big)\big],
```

$`d`$ 取 LPIPS（一种用预训练网络特征计算的感知距离）。

**为什么它能防止丢模式。** 配对里的 $`z`$ 覆盖整个高斯，$`y`$ 覆盖教师的所有模式。漏掉一个模式，对应的那批 $`z`$ 立刻产生大误差。回归损失的梯度来自**远处的正确答案**，不像 score 之差只看脚下。

**分工。** 回归管大布局与覆盖，单用会模糊（§1.1）；分布匹配管细节与真实感，单用会丢模式。DMD 在 ImageNet 64×64 上的一步 FID（越低越好，14 章）是 2.62；去掉回归升到 5.61，去掉分布匹配升到 9.21。它的零样本 COCO-30k 一步 FID 是 11.49。

### 5.3 二维实验：三种力各自的作用

数据是半径 2 的圆上八个高斯团，标准差 0.1。教师是训练过的小 MLP。学生是一步 MLP，初始时全部样本堆在 $`(1.4,0)`$ 附近，靠近右侧那个团，专门考验“会不会丢模式”。

![五幅散点图。教师的样本落在八个圆圈里；去掉 fake score 的学生缩成右团旁的一个小点；只用小噪声的 DMD 大多停在右团，少量样本漏向上方；加回归正则，或放宽噪声范围，都覆盖八个团，团间有样本连成的桥](../assets/book16-distill-2d.png)

| 学生（样本按最近的团归类） | 占样本 1% 以上的团 | 最大团的占比（应为 12.5%） | 落在任一团 3 倍标准差内的样本 |
| --- | ---: | ---: | ---: |
| 教师，100 步 ODE | 8 | 16.7% | 98% |
| 没有 fake score，$`u\in[0.02,0.95]`$ | 1 | 100% | 0% |
| DMD，只用 $`u\in[0.02,0.2]`$ | 3 | 91% | 81% |
| 同上，加回归正则 | 8 | 16.3% | 71% |
| DMD，$`u\in[0.02,0.8]`$ | 8 | 14.6% | 51% |

- **没有 fake score，** 样本缩成一个点（标准差不到 0.01），与 §2.3 的手算一致。这个点甚至不在团里：小噪声拉它去右团，大噪声拉它去全体数据的均值，它停在中间。
- **只用小噪声，** 学生困在右团。换两个种子，最大团的占比是 99.5% 与 87%。这个结果依赖学习率：学生的学习率从 $`3\times10^{-4}`$ 提高到 $`10^{-3}`$ 时，三个种子都到达八个团，但比例仍偏，最大团占 20%–30%。
- **加回归正则，** 八个团全部回来。**只放宽噪声范围，** 不用回归也覆盖八个团，比例还最均匀。这是 DMD2 能去掉回归的一个线索。

最后一列也值得看。学生是连续函数，要把连成一块的高斯噪声分到八个孤立的团，中间必然拉出“桥”。桥上的点对应图像里不伦不类的样本。多走几步（§8）或加上判别器（§6）都在对付它。

## 6. 用判别器得到同一个方向

### 6.1 恒等式

**想要什么。** 换一个办法得到 score 之差。判别器只需要两边的**样本**，不需要任何 score。

在加噪后的样本上训练一个判别器。给定 $`u`$，它要分辨 $`x_u`$ 来自真实数据还是来自学生。$`h_\xi(x_u,u)`$ 是 logit，过 sigmoid 后是“为真”的概率 $`D`$。重述 03 章 §3.1：逐点最大化 $`p_{\mathrm{real},u}\log D+p_{\mathrm{fake},u}\log(1-D)`$，得 $`D^*=p_{\mathrm{real},u}/(p_{\mathrm{real},u}+p_{\mathrm{fake},u})`$，换成 logit：

```math
h^*(x,u)=\log\frac{D^*}{1-D^*}=\log p_{\mathrm{real},u}(x)-\log p_{\mathrm{fake},u}(x).
```

对 $`x`$ 求导：

```math
\nabla_xh^*(x,u)=s_{\mathrm{real}}(x,u)-s_{\mathrm{fake}}(x,u).
```

**最优判别器 logit 的梯度就是 score 之差。** 符号与 03 章 §7.2 一致：真的减假的，是样本应当移动的方向；分布匹配梯度里是假的减真的，因为那是要下降的梯度。

**生成器损失。** 取 $`\mathcal L_{\mathrm{adv}}=-\mathbb E[w(u)\,h_\xi(x_u,u)]`$，即让 logit 变大（hinge 与 WGAN 的生成器一侧）。对 $`\theta`$ 求导，用 $`\partial x_u/\partial\theta=\alpha_u\,\partial G_\theta/\partial\theta`$：

```math
\nabla_\theta\mathcal L_{\mathrm{adv}}=-\mathbb E\Big[w(u)\,\alpha_u\,\nabla_xh_\xi\,\frac{\partial G_\theta}{\partial\theta}\Big]
\ \xrightarrow{\ h_\xi=h^*\ }\
\mathbb E\Big[w(u)\,\alpha_u\,(s_{\mathrm{fake}}-s_{\mathrm{real}})\,\frac{\partial G_\theta}{\partial\theta}\Big].
```

与 §2.2 的分布匹配梯度**逐项相同**。若用非饱和损失 $`-\log D`$，每个样本前多一个权重 $`1-D`$（03 章 §4.1），方向不变，对应的散度略有不同。

**手算。** 沿用 §2.3：$`p_{\mathrm{real},u}=\mathcal N(0,1)`$，$`p_{\mathrm{fake},u}=\mathcal N(0.8,1)`$。$`h^*(x)=-\tfrac12x^2+\tfrac12(x-0.8)^2=-0.8x+0.32`$，斜率 $`-0.8`$。乘 $`-\alpha_u`$ 得 $`0.64`$，与 §2.3 相同。

![固定噪声水平下，精确的 score 之差、判别器 logit 的梯度、两个去噪网络的差三条曲线几乎重合；橙色阴影是学生样本的密度](../assets/book16-logit-vs-score.png)

图用的是 §2.2 的例子。红色虚线来自一个做真假分类的 MLP，绿色点线来自两个做去噪回归的 MLP。按学生样本密度加权的均方根误差是 0.088 与 0.081，而曲线自身的量级是 2.8。

### 6.2 同一个方向，两种估计

| | 两个 score 网络（DMD） | 判别器（扩散 GAN） |
| --- | --- | --- |
| 学什么 | 两个**向量场**，相减 | 一个**标量**，求导 |
| 训练方式 | 去噪回归，稳定 | 二分类，博弈 |
| “真”的一侧来自 | 教师网络，不需要真实数据 | 真实数据，不需要教师 |
| 继承教师的误差吗 | 会 | 不会 |
| 估计不准时 | 两个大数相减，差的相对误差大 | 分类损失只约束 $`h`$ 的值，梯度可以任意陡，要加正则 |

### 6.3 DMD2：两者相加

DMD2 去掉回归，加上判别器：

```math
\mathcal L_G=\mathcal L_{\mathrm{DM}}+\lambda_{\mathrm{adv}}\,\mathcal L_{\mathrm{adv}} .
```

既然方向相同，为什么还要两个？因为“真”的来源不同。$`\mathcal L_{\mathrm{DM}}`$ 对齐的是**教师**，教师的错误学生照单全收。判别器看的是**真实图像**，它把学生往真实数据拉，因此学生可以超过教师（练习 3 算出两者相加后的平衡点）。DMD2 的生成器对抗项用非饱和损失 $`-\log D`$，即 §6.1 多一个权重 $`1-D`$ 的那种。

论文在 ImageNet 64×64 上的一步模型给出了各部分的量级（Table 1、Table 3 与附录 F.2）：

| 配置 | FID | 迭代数 |
| --- | ---: | ---: |
| 只有分布匹配，无回归、无 TTUR、无判别器 | 3.48（DMD 论文自己测得 5.61） | — |
| 加 TTUR | 2.61 | 约 400k |
| 再加判别器，从头训练 | 1.51 | 约 200k |
| 从第二行的模型出发，加判别器继续训练 | 1.28 | 再加约 150k |

第二行与原版 DMD 的 2.62 持平：TTUR 确实替下了回归损失。后两行是判别器带来的提升，都好于教师 EDM 用 ODE 采样的 2.32（511 次网络调用）；教师改用 SDE 采样是 1.36，只有最后一行超过它。工程上判别器也很省：它复用 fake 网络的主干，只多一个小的分类头，输入同样是加噪后的样本。

## 7. ADD：对抗损失加 score 蒸馏

### 7.1 方法

ADD（Adversarial Diffusion Distillation，2023，SDXL-Turbo 背后的方法）与 DMD 同月出现，学生损失有两项：

```math
\mathcal L_{\mathrm{ADD}}=\underbrace{\mathcal L_{\mathrm{adv}}(x_0)}_{\text{看起来像真图}}+\lambda_{\mathrm{distill}}\,\underbrace{\mathbb E_{\epsilon,u}\Big[c(u)\,\big\Vert x_0-\mathrm{sg}\big(\hat x_{\mathrm{real}}(x_u,u)\big)\big\Vert^2\Big]}_{\text{教师认为它合理}},\qquad x_u=\alpha_u\,\mathrm{sg}(x_0)+\sigma_u\epsilon .
```

$`x_0`$ 是学生的输出，$`c(u)`$ 是权重，论文取 $`\lambda_{\mathrm{distill}}=2.5`$。三个组成部分：

- **学生的输入** 是加了噪的真实图像，噪声水平从 4 个固定值里均匀抽取，其中包括纯噪声。推理时从纯噪声走一到四步。
- **判别器** 看的是干净的像素图。它用冻结的 DINOv2 特征加上若干个可训练的小头，损失是 hinge 形式，配 R1 惩罚（压低真实样本处判别器的梯度，03 章 §6.4）；梯度对每个小头的输入特征求，不对像素求。冻结特征让判别器一开始就懂图像，并且难以过拟合。
- **蒸馏项** 把学生的输出加噪，让教师去噪一步，再要求学生靠近教师的答案。

### 7.2 蒸馏项其实是什么

**想要什么。** 把蒸馏项的梯度写成 score 之差的样子，就能看出它与 DMD 差在哪里。

**推导。** 对 $`\tfrac12\Vert x_0-\mathrm{sg}(\hat x_{\mathrm{real}})\Vert^2`$ 求 $`x_0`$ 的梯度，得 $`x_0-\hat x_{\mathrm{real}}`$。用 Tweedie 公式和 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$：

```math
x_0-\hat x_{\mathrm{real}}=x_0-\frac{\alpha_ux_0+\sigma_u\epsilon+\sigma_u^2s_{\mathrm{real}}}{\alpha_u}=\frac{\sigma_u^2}{\alpha_u}\Big(\underbrace{-\frac{\epsilon}{\sigma_u}}_{\text{单个样本的 score}}-s_{\mathrm{real}}(x_u,u)\Big).
```

第一项 $`-\epsilon/\sigma_u`$ 是条件分布 $`p(x_u\mid x_0)=\mathcal N(\alpha_ux_0,\sigma_u^2I)`$ 在 $`x_u`$ 处的 score。与 §4.4 的 $`\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}=\frac{\sigma_u^2}{\alpha_u}(s_{\mathrm{fake}}-s_{\mathrm{real}})`$ 对照：

> **ADD 的蒸馏项就是分布匹配梯度，只是把 $`s_{\mathrm{fake}}`$ 换成了“学生分布只有当前这一个样本”时的 score。**

每个样本都以为自己就是整个学生分布，不知道其他样本在哪里，也就没有互相推开的力。

**手算。** 教师 $`\mathcal N(0,1)`$，$`\alpha_u=0.8`$，$`\sigma_u=0.6`$，此时 $`\hat x_{\mathrm{real}}=\alpha_ux_u`$。对 $`\epsilon`$ 取平均，位于 $`x_0`$ 的样本收到的梯度是：

- ADD 蒸馏项：$`x_0-\alpha_u^2x_0=\sigma_u^2x_0=0.36\,x_0`$。每个样本**各自**被拉向 0，分布缩成一点。
- 分布匹配，学生是 $`\mathcal N(\theta,1)`$：$`\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}=\frac{\sigma_u^2}{\alpha_u}\cdot\alpha_u\theta=0.36\,\theta`$。所有样本收到**同一个**力，整体平移，形状不变。

两个结果只差一个字母（$`x_0`$ 对 $`\theta`$），一个塌缩，一个不塌缩。

### 7.3 所以判别器在补什么

蒸馏项单独使用会让样本挤向教师的高密度处，图像平滑、过饱和、千篇一律。判别器的梯度是 $`s_{\mathrm{real}}-s_{\mathrm{fake}}`$（§6.1），里面**含有**真正的 $`-s_{\mathrm{fake}}`$。它补上缺失的推力，也负责锐利的纹理。

论文的消融与此一致（Table 1d，单步）：只留蒸馏项，FID 是 315.6；只留对抗项是 20.8；两者合用是 20.6，CLIP 分数从 0.315 升到 0.319。单独的对抗项已经接近合用。两项都留、但学生改用随机初始化时，FID 是 293.6（Table 1c）。这就是 03 章 §9.4 的规律：对抗损失要配一个锚，这里的锚是预训练权重，教师再补一点图文一致性。

后续工作沿这条线调整了判别器的位置。LADD（2024）把判别器搬进潜空间，用预训练扩散模型的特征代替 DINOv2，免去解码到像素的开销；它还用教师生成的图像代替真实图像，并因此去掉了蒸馏项，用于蒸馏 SD3。SDXL-Lightning（2024）沿渐进蒸馏（15 章 §2）逐级减步，把其中的平方损失换成对抗损失；判别器同时看到起点 $`x_u`$，学生必须走教师的轨迹，覆盖由此得到保证；每一级末尾再去掉这个条件微调，消除两个形体粘连的伪影。它的判别器同样在潜空间，主干取自 SDXL 的 U-Net 编码器。

## 8. 多步学生与反向模拟

### 8.1 从一步到几步

一步生成很难画对细节。让学生走两到四步，质量明显提高，代价仍然很低。取一列递减的时刻 $`u_1\gt u_2\gt\dots\gt u_K`$，$`u_1`$ 接近纯噪声。学生现在多一个输入 $`u`$，每一步先猜干净图，再加噪到下一个时刻：

```math
\hat x^{(k)}=G_\theta\big(x_{u_k},u_k\big),\qquad x_{u_{k+1}}=\alpha_{u_{k+1}}\hat x^{(k)}+\sigma_{u_{k+1}}\epsilon^{(k)},\qquad \epsilon^{(k)}\sim\mathcal N(0,I).
```

这与一致性模型的多步采样形式相同（15 章 §3.4）。DMD2 的四步 SDXL 模型在 1000 级日程上取时刻 999、749、499、249。

训练时随机选一步 $`k`$，把这一步的输出当作 $`x_0`$，送进前面的损失。问题是：**这一步的输入从哪里来？**

### 8.2 训练与推理的输入不一致

最省事的办法是拿真实图像加噪：$`x_{u_k}=\alpha x_0^{\mathrm{data}}+\sigma\epsilon`$。ADD 就是这样做的。可是推理时，第二步的输入来自学生自己第一步的输出，没有真实图像那么好。学生没见过自己的错误，自然不会改正。

**手算。** 数据是 $`\mathcal N(0,1)`$。第一步的学生多样性不足，输出是 $`\mathcal N(0,0.8^2)`$。第二步的噪声水平是 $`\alpha=0.8,\sigma=0.6`$，第二步的学生是一个线性函数 $`\hat x=c\,x_u`$，要学 $`c`$ 使输出方差为 1。

- **用真实图像加噪训练：** $`x_u`$ 的方差是 $`0.64\times1+0.36=1`$，学到 $`c=1`$。
- **推理时：** $`x_u`$ 的方差是 $`0.64\times0.64+0.36=0.770`$，输出标准差是 $`0.877`$。第一步的缺陷原样漏了过来。
- **用自己的输出训练：** 训练时见到的方差就是 $`0.770`$，学到 $`c=1/0.877=1.14`$，输出标准差恰好是 1。**第二步学会了纠正第一步。**

### 8.3 反向模拟

DMD2 的办法叫**反向模拟**（backward simulation）：训练时按推理的流程，从纯噪声开始用当前学生真的走 $`k-1`$ 步，得到第 $`k`$ 步的输入。

```python
k = randint(1, K)                                  # 这次训练第 k 步
x = torch.randn(B, d)                              # 从纯噪声出发，不用真实图像
with torch.no_grad():                              # 前 k-1 步只负责产生输入
    for j in range(1, k):
        xhat = G(x, u[j])
        x = alpha(u[j + 1]) * xhat + sigma(u[j + 1]) * torch.randn(B, d)
x0 = G(x, u[k])                                    # 只有这一步带梯度，x0 送进 §4.3 的损失
```

梯度只穿过最后一次调用，反向传播的显存与一步学生相同，多出的前向计算最多 $`K-1`$ 次。四步 SDXL 的消融里，去掉反向模拟，FID 从 19.32 变差到 20.66（论文 Table 4）。

**为什么要用分布层面的损失。** 学生自己走出来的 $`x_{u_k}`$ 不对应任何一张真实图像，没有配对的答案可供回归；分布层面的损失不需要配对。Self Forcing（2025，18 章 §9.9）把同一个想法用到自回归视频：模型先自己滚出一段视频，再对整段做分布匹配。

## 9. 三条路线放在一起

| | 轨迹蒸馏（15 章） | 分布匹配（§2–§5） | 对抗（§6–§7） |
| --- | --- | --- | --- |
| 要求学生 | 每个 $`z`$ 的终点与教师相同 | 输出的分布与教师相同 | 输出的分布与真实数据分不开 |
| 监督信号 | 教师轨迹上的点 | 两个 score 之差 | 判别器 logit 的梯度 |
| 需要真实图像 | 可以不要 | 不要 | 要（LADD 改用教师生成的图像） |
| 覆盖 | 好，由配对保证 | 反向 KL 偏向丢模式，靠大噪声、TTUR 或回归缓解 | 最弱，需要锚 |
| 训练稳定性 | 稳定 | 中等，取决于 fake 是否跟得上 | 需要正则 |
| 能否超过教师 | 一般不能 | 一般不能 | 用真实图像训练时能 |
| 代表 | 渐进蒸馏、一致性模型、MeanFlow | Diff-Instruct、DMD、SiD | ADD、LADD |

混合是常态：DMD 是第二列加一点第一列（回归），DMD2 是第二列加第三列，SDXL-Lightning 是第一列加第三列。读新论文时，先问它从哪几列各取了什么。

**怎么选。** 要保留“噪声到图像”的对应关系（插值、反演），用轨迹蒸馏；只有教师、没有真实数据，用分布匹配；有数据且追求一到四步的最高观感，用分布匹配加对抗。

## 10. 预告：把学生换成一个 3D 场景

分布匹配梯度里，$`G_\theta`$ 可以是任何对参数可微的“造图机器”。换成可微渲染器：$`\theta`$ 是 3D 场景的参数，$`z`$ 是随机相机，$`x_0=G_\theta(z)`$ 是渲染出的图。同一个式子就变成“用 2D 扩散模型优化 3D”，即 21 章的 score distillation。

用 §4.1 的噪声形式写出来，三种方法只差一个位置上的符号（21 章的权重 $`w(u)`$ 等于这里的整个系数 $`w(u)\,\alpha_u/\sigma_u`$，见 21 章 §7.8）：

```math
\nabla_\theta=\mathbb E\Big[\frac{w(u)\,\alpha_u}{\sigma_u}\,\big(\epsilon_\phi(x_u,u)-\boxed{\,?\,}\big)\,\frac{\partial G_\theta}{\partial\theta}\Big].
```

| 方框里填 | 对学生分布的假设 | 方法 |
| --- | --- | --- |
| 刚加进去的噪声 $`\epsilon`$ | 只有当前这一个样本 | SDS（DreamFusion）；ADD 的蒸馏项，差一个权重 |
| 在线训练的 $`\epsilon_\psi`$，数据是渲染图 | 真实的渲染分布 | VSD（ProlificDreamer） |
| 在线训练的 $`\epsilon_\psi`$，数据是一步生成器的样本 | 真实的学生分布 | DMD |

历史顺序是 SDS（2022）在先，VSD（2023）把 $`\epsilon`$ 换成学出来的 score，Diff-Instruct 与 DMD（2023）再把 3D 场景换成一步生成器。§5.3 里缩成一点的学生，在 3D 里的对应物就是过平滑、过饱和的物体。

## 11. 论文谱系与阅读指引

### 11.1 谱系

| 时间 | 论文 | 级别 | 面对的问题 | 关键想法 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2022-09、2023-05 | DreamFusion（[2209.14988](https://arxiv.org/abs/2209.14988)）、ProlificDreamer（[2305.16213](https://arxiv.org/abs/2305.16213)） | 21 章必读 | 用 2D 先验优化 3D | SDS；VSD 在线学渲染分布的 score | 每个场景单独优化 |
| 2023-05 | Luo et al., Diff-Instruct（[2305.18455](https://arxiv.org/abs/2305.18455)） | 应读 | 把扩散模型的知识传给任意生成器 | 沿扩散过程积分的 KL（IKL），score 之差 | 质量与多步教师有差距 |
| 2023-11 | Sauer et al., ADD（[2311.17042](https://arxiv.org/abs/2311.17042)） | **必读** | 少步模型模糊 | DINOv2 判别器 + score 蒸馏 | 像素空间判别器昂贵，分辨率受限 |
| 2023-11 | Yin et al., DMD（[2311.18828](https://arxiv.org/abs/2311.18828)） | **必读** | 一步学生对不齐分布 | 两个 score 之差 + 回归正则 | 回归需要大量预计算配对，且受教师限制 |
| 2024-02 | Lin et al., SDXL-Lightning（[2402.13929](https://arxiv.org/abs/2402.13929)） | 了解 | 覆盖与锐利的取舍 | 渐进蒸馏 + 潜空间判别器 | — |
| 2024-03 | Sauer et al., LADD（[2403.12015](https://arxiv.org/abs/2403.12015)） | 了解 | ADD 难以扩到高分辨率 | 用扩散模型自己的特征做判别器；用教师生成的图像训练 | — |
| 2024-04 | Zhou et al., SiD（[2404.04057](https://arxiv.org/abs/2404.04057)） | 了解 | 不用真实数据的一步蒸馏 | 用 Fisher 散度代替 KL，靠三个 score 恒等式得到可算的损失 | — |
| 2024-05 | Yin et al., DMD2（[2405.14867](https://arxiv.org/abs/2405.14867)） | 应读 | DMD 的回归代价与不稳定 | TTUR、GAN 损失、反向模拟 | 三个网络同时在显存里 |
| 2025-02 | Xu et al., f-distill（[2502.15681](https://arxiv.org/abs/2502.15681)） | 了解 | 反向 KL 追逐模式 | 推广到一般 f-散度，score 之差乘一个密度比权重（练习 5） | 需要估计密度比 |
| 2025-06 | Huang et al., Self Forcing（[2506.08009](https://arxiv.org/abs/2506.08009)） | 18 章 | 自回归视频的误差累积 | 自己滚出视频再做分布匹配 | — |

### 11.2 必读：DMD（2311.18828）

**顺序。** 先看方法总图（Figure 2），对照 §1.2 的流程图认出三个网络；再读第 3.2 节的分布匹配损失，这是全文核心，式 (2) 是 §2.1 的结论，式 (7) 是 §2.2 的分布匹配梯度；最后读第 3.3 节的回归损失（式 (9)）与 Algorithm 1。

**逐项对照。**

- 论文从 KL 的定义（式 (1)）出发，直接给出梯度形式，附录 F 只推了加噪后的链式法则。中间略去的一步，即密度自身对 $`\theta`$ 的依赖期望为零，在本章 §2.1 第三步。
- 权重因子（式 (8)）的动机是让不同噪声水平的梯度大小相近。论文用 score 写，代码用干净图写；用 §4.4 的换算式对照，两者差一个 $`\alpha_u`$。
- 消融实验（第 4.2 节，Table 2 与 Figure 5）里看两件事：去掉分布匹配，图像失去真实感和结构；去掉回归，训练不稳定并出现模式丢失。对照 §5.3 的第三、四行。

### 11.3 必读：ADD（2311.17042）

先看训练流程图（Figure 2）与第 3.1 节，注意学生的输入来自加噪的真实图像；再读第 3.2 节的对抗损失（式 (2)、(3)）与第 3.3 节的 score 蒸馏损失（式 (4)）。读的时候问三个问题。

1. 判别器的输入是干净图还是加噪图？ADD 用干净图，靠冻结特征来稳定训练；DMD2 用加噪图。对照 §3.2 的支撑问题。
2. 蒸馏损失的梯度里，fake 一侧是什么？用 §7.2 的推导代入，会得到 $`-\epsilon/\sigma_u`$。这就是 SDS 的形式（21 章），论文附录 A 给出了使两者相等的权重 $`c(u)`$。
3. 消融表（Table 1d）中，只留对抗或只留蒸馏各损失了什么？对照 §7.3。

### 11.4 应读论文怎么读

- **DMD2：** 读引言列出的几项改动，每一项对应本章一节：去掉回归与 TTUR（论文第 4.1、4.2 节，本章 §4.3），GAN 损失（论文第 4.3 节，本章 §6.3），多步学生与反向模拟（论文第 4.4、4.5 节，本章 §8）。附录 C 的亮度曲线就是 §4.2 所说的振荡。官方代码可以对着 §4.3 的伪代码看。
- **Diff-Instruct：** 只读 IKL 的定义（定义 3.1）与梯度定理（定理 3.3）。这个定理就是 §2.2 的式子，早于 DMD 半年。

## 12. 练习

**练习 1（推导）。** 教师 $`\mathcal N(0,1)`$，学生 $`G(z)=\theta+sz`$，噪声水平满足 $`\alpha_u^2+\sigma_u^2=1`$，$`w(u)=1`$。用分布匹配公式推出 $`\theta`$ 与 $`s`$ 的梯度，并与 KL 的直接求导核对。$`u`$ 接近 1 时，宽度 $`s`$ 的梯度有多大？

<details><summary>提示与答案</summary>

提示：$`p_{\mathrm{fake},u}=\mathcal N(\alpha_u\theta,v)`$，$`v=\alpha_u^2s^2+\sigma_u^2`$。

记 $`\delta=x_u-\alpha_u\theta=\alpha_usz+\sigma_u\epsilon`$，均值 0，方差 $`v`$，且 $`\mathbb E[\delta z]=\alpha_us`$。score 之差是 $`-\delta/v+x_u=\delta(1-1/v)+\alpha_u\theta`$。

对 $`\theta`$：$`\partial G/\partial\theta=1`$，梯度 $`\alpha_u\mathbb E[\delta(1-1/v)+\alpha_u\theta]=\alpha_u^2\theta`$。对 $`s`$：$`\partial G/\partial s=z`$，梯度 $`\alpha_u\cdot\alpha_us\,(1-1/v)=\alpha_u^2s(1-1/v)`$。

直接法：$`D_{\mathrm{KL}}=\tfrac12(v+\alpha_u^2\theta^2-1-\log v)`$，$`\partial v/\partial s=2\alpha_u^2s`$，所以 $`\partial_\theta=\alpha_u^2\theta`$，$`\partial_s=\tfrac12(1-1/v)\cdot2\alpha_u^2s`$，一致。

$`u\to1`$ 时 $`v-1=\alpha_u^2(s^2-1)`$，所以 $`1-1/v\approx\alpha_u^2(s^2-1)`$，$`s`$ 的梯度约为 $`\alpha_u^4s(s^2-1)`$，比均值的梯度 $`\alpha_u^2\theta`$ 小得更快。大噪声主要纠正位置。

</details>

**练习 2（推导）。** 在练习 1 的设定里，把 $`s_{\mathrm{fake}}`$ 换成 $`-\epsilon/\sigma_u`$（SDS 与 ADD 蒸馏项的做法）。$`\theta`$ 与 $`s`$ 的平衡点在哪里？

<details><summary>提示与答案</summary>

提示：系数现在是 $`-\epsilon/\sigma_u+x_u`$，$`\epsilon`$ 与 $`z`$ 独立且均值为零。

对 $`\theta`$：$`\alpha_u\mathbb E[-\epsilon/\sigma_u+\alpha_u(\theta+sz)+\sigma_u\epsilon]=\alpha_u^2\theta`$，与正确答案相同。对 $`s`$：乘上 $`z`$ 再取期望，只有 $`\alpha_usz\cdot z`$ 留下，得 $`\alpha_u^2s`$。平衡点是 $`\theta=0`$、$`s=0`$，所有样本落在教师的峰顶。

与练习 1 相比，缺的是 $`-\alpha_u^2s/v`$ 这一项。它来自 $`s_{\mathrm{fake}}`$，是唯一让 $`s`$ 变大的力。均值对、方差塌缩，正是 score distillation 过平滑的最小模型。

</details>

**练习 3（推导）。** 学生同时受两个力：权重 1 的分布匹配（真的一侧是教师 $`p_{\mathrm T}`$），权重 $`\lambda`$ 的对抗损失（真的一侧是数据 $`p_{\mathrm{data}}`$，判别器最优，生成器损失取 $`-h`$）。只看一个噪声水平，学生停在什么分布上？$`\lambda\to\infty`$ 时呢？

<details><summary>提示与答案</summary>

提示：令每个样本受到的合力为零。

合力是 $`(s_{\mathrm T}-s_{\mathrm{fake}})+\lambda(s_{\mathrm{data}}-s_{\mathrm{fake}})=0`$，解出 $`s_{\mathrm{fake}}=\dfrac{s_{\mathrm T}+\lambda s_{\mathrm{data}}}{1+\lambda}`$。score 的加权平均对应密度的加权几何平均：

$`p_{\mathrm{fake}}\propto p_{\mathrm T}^{1/(1+\lambda)}\,p_{\mathrm{data}}^{\lambda/(1+\lambda)}`$。

$`\lambda=0`$ 时等于教师，$`\lambda\to\infty`$ 时等于真实数据。只要 $`\lambda\gt0`$，学生就比教师更接近数据，这解释了 DMD2 为什么能超过教师。

</details>

**练习 4（诊断）。** 你在训练一个一步 DMD 学生，没有回归项，每次学生更新配 1 次 fake 更新。前几千步图像变好，之后整体色调开始周期性地偏蓝、偏黄，fake 网络的去噪损失也随之起伏。原因是什么？给出两种修法，并说明怎样确认诊断。

<details><summary>提示与答案</summary>

提示：对照 §4.2 的三幅图。

色调是整体均值，对应一维例子里的 $`\theta`$。来回摆动说明 fake 网络落后，学生照着过时的 score 冲过目标再折返。学生移动得快时 fake 的训练数据变了，损失随之升高。

修法：增加每轮的 fake 更新次数；或提高 fake 学习率、降低学生学习率。两者都让追赶速度与学生速度之比变大。

确认：冻结学生，只训练 fake 网络。如果去噪损失继续明显下降，说明之前确实没跟上。

</details>

**练习 5（推导，延伸）。** 把反向 KL 换成一般的 f-散度 $`D_f=\int p_{\mathrm{fake}}(x)\,f(r(x))\,\mathrm dx`$，$`r=p_{\mathrm{real}}/p_{\mathrm{fake}}`$。证明样本移动的方向仍是 $`s_{\mathrm{real}}-s_{\mathrm{fake}}`$，只多一个权重 $`r^2f''(r)`$。前向 KL 的权重是什么，为什么它不容易丢模式？

<details><summary>提示与答案</summary>

提示：先把 $`D_f`$ 对密度 $`p_{\mathrm{fake}}(x)`$ 逐点求导，再问样本移动时这个量怎样变。

被积函数是 $`p_{\mathrm{fake}}f(p_{\mathrm{real}}/p_{\mathrm{fake}})`$，对 $`p_{\mathrm{fake}}`$ 求导得 $`V(x)=f(r)-rf'(r)`$。在 $`x`$ 处多放一点质量，散度就增加 $`V(x)`$，所以样本 $`x=G_\theta(z)`$ 收到的梯度是 $`\nabla_xV`$：

$`\nabla_xV=f'(r)\nabla r-f'(r)\nabla r-rf''(r)\nabla r=-rf''(r)\nabla r`$。

又因为 $`\nabla r=r\nabla\log r=r(s_{\mathrm{real}}-s_{\mathrm{fake}})`$，所以 $`\nabla_\theta D_f=-\mathbb E\big[r^2f''(r)\,(s_{\mathrm{real}}-s_{\mathrm{fake}})\,\partial G_\theta/\partial\theta\big]`$。

反向 KL 是 $`f(r)=-\log r`$，$`f''=1/r^2`$，权重恒为 1，回到 §2.1。前向 KL 是 $`f(r)=r\log r`$，$`f''=1/r`$，权重是 $`r`$。学生缺样本的地方 $`r`$ 很大，那里仅有的几个样本受力被放大，会更快地向缺失的模式移动。$`r`$ 可以由判别器给出，$`r=e^{h^*}`$。

</details>

**练习 6（反事实）。** 有人觉得在线训练 fake 网络太贵，提议：“fake 网络从教师初始化，干脆冻结不训练。”会发生什么？如果改成“每隔 1 万步把 fake 网络在当前学生上训练到收敛，中间冻结”呢？

<details><summary>提示与答案</summary>

提示：第一问把 $`\epsilon_\psi=\epsilon_\phi`$ 代进梯度（设教师不加引导）。第二问看 §4.2 左图。

第一问：两个网络相同，梯度恒为零，学生完全不动。教师初始化只是起点，信号全部来自 fake 网络**后来学到的差别**。

第二问：刚收敛时方向正确。冻结期间 $`\psi`$ 固定，学生沿同一方向匀速前进，走过头也不会停。除非学习率极低，否则会大幅振荡。所以要少量多次地更新 fake。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`D_{\mathrm{KL}}=\mathbb E_z[\log p^\theta_{\mathrm{fake}}(G_\theta(z))-\log p_{\mathrm{real}}(G_\theta(z))]`$，$`\theta`$ 出现三处 | $`\int\nabla_\theta p_{\mathrm{fake}}=0`$ 消掉一处 → $`\mathbb E[(s_{\mathrm{fake}}-s_{\mathrm{real}})\,\partial G_\theta/\partial\theta]`$；加噪后多乘 $`\alpha_u`$ |
| 模式附近 $`p\approx w_k\mathcal N_k`$ | $`\nabla\log w_k=0`$，比例看不见 → 必须加大噪声 |
| 学生样本当数据，做去噪回归 | $`s_{\mathrm{fake}}=-\epsilon_\psi/\sigma_u`$；梯度变成 $`\epsilon_\phi-\epsilon_\psi`$ |
| $`\dot\theta=-a\psi`$，$`\dot\psi=b(\theta-\psi)`$ | 阻尼弹簧，$`b\ge4a`$ 不振荡 → TTUR |
| Tweedie：$`\hat x_0=(x_u+\sigma_u^2s)/\alpha_u`$ | $`\hat x_{\mathrm{fake}}-\hat x_{\mathrm{real}}=\frac{\sigma_u^2}{\alpha_u}(s_{\mathrm{fake}}-s_{\mathrm{real}})`$ → 归一化权重 |
| 反向 KL 的期望取在 $`p_{\mathrm{fake}}`$ 上 | 漏掉一半模式只罚 $`\log2`$ → 回归正则、大噪声或判别器 |
| $`h^*=\log p_{\mathrm{real},u}-\log p_{\mathrm{fake},u}`$ | $`\nabla h^*=s_{\mathrm{real}}-s_{\mathrm{fake}}`$ → 对抗与分布匹配同方向 |
| $`x_0-\hat x_{\mathrm{real}}`$，代入 Tweedie | ADD 蒸馏项 $`=\frac{\sigma_u^2}{\alpha_u}(-\epsilon/\sigma_u-s_{\mathrm{real}})`$ → 与 SDS 同构，会塌缩 |

## 一段话总结

少步生成的第二条路线只要求学生输出的分布与教师一致，不管轨迹。把反向 KL 穿过一步生成器求导，密度自身对参数的依赖平均为零，剩下的是两个 score 之差：样本被拉向真实分布，同时被推离学生自己的分布。比较要在加噪之后进行，两个分布才会重叠，模式之间的比例才看得见。真实一侧的 score 由冻结的教师给出，学生一侧的 score 由一个在线训练的去噪网络给出，后者必须更新得更快，否则学生会振荡。反向 KL 倾向于丢模式，DMD 用配对回归来补；DMD2 改用双时间尺度更新，再加判别器。最优判别器 logit 的梯度恰好等于 score 之差，只是“真”的一侧来自真实数据，所以学生可以超过教师。ADD 的蒸馏项把学生的 score 换成单个样本的 score，自己会塌缩，由对抗项补上推力。学生走多步时，用反向模拟让训练看到的输入与推理一致。把一步生成器换成可微渲染器，这套公式就成了 21 章的 score distillation。

## 来源

- Yin et al., *One-step Diffusion with Distribution Matching Distillation*, CVPR 2024，[arXiv:2311.18828](https://arxiv.org/abs/2311.18828)。
- Yin et al., *Improved Distribution Matching Distillation for Fast Image Synthesis*, NeurIPS 2024，[arXiv:2405.14867](https://arxiv.org/abs/2405.14867)。官方代码：[tianweiy/DMD2](https://github.com/tianweiy/DMD2)；§2.4、§4.3–§4.5、§8 的部分实现细节来自该仓库。
- Sauer et al., *Adversarial Diffusion Distillation*, ECCV 2024，[arXiv:2311.17042](https://arxiv.org/abs/2311.17042)。
- Sauer et al., *Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation*, 2024，[arXiv:2403.12015](https://arxiv.org/abs/2403.12015)。
- Lin et al., *SDXL-Lightning: Progressive Adversarial Diffusion Distillation*, 2024，[arXiv:2402.13929](https://arxiv.org/abs/2402.13929)。
- Luo et al., *Diff-Instruct: A Universal Approach for Transferring Knowledge From Pre-trained Diffusion Models*, NeurIPS 2023，[arXiv:2305.18455](https://arxiv.org/abs/2305.18455)。
- Zhou et al., *Score identity Distillation: Exponentially Fast Distillation of Pretrained Diffusion Models for One-Step Generation*, 2024，[arXiv:2404.04057](https://arxiv.org/abs/2404.04057)。
- Xu, Nie & Vahdat, *One-step Diffusion Models with f-Divergence Distribution Matching*, 2025，[arXiv:2502.15681](https://arxiv.org/abs/2502.15681)。
- 图与数字：`scripts/figures/book16_figures.py`（解析曲线与一维实验，约 1 分钟）和 `scripts/figures/book16_distill.py`（§5.3 的二维蒸馏，单核约 2 分钟；另两个种子用 `--seed 2`、`--seed 3`，学生学习率用 `--lr-g`），均从仓库根目录运行。

上一章：[15 轨迹蒸馏与一致性模型](15-trajectory-distillation.md)。下一章：[17 视频扩散基础](17-video-diffusion.md)。
