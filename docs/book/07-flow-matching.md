# 07 · Flow matching 与 rectified flow

**先修：** 条件期望与高斯分布（[01 概率工具](01-probability-tools.md)）；连续归一化流与瞬时变量替换（[02 似然模型](02-likelihood-models.md)）；score 与去噪的关系（[04 Score 与 Langevin](04-score-langevin.md)）；Fokker–Planck 方程与概率流 ODE（[06 SDE 统一视角](06-sde-probability-flow.md)）。用到时会就地复述结论。符号见[符号表](../notation.md)：本章时间 $`t\in[0,1]`$，**0 是噪声、1 是数据**，与 DDPM 的时间方向相反。

**本章的记号。**

| 符号 | 含义 |
| --- | --- |
| $`x\sim p_{\mathrm{data}}`$，$`\epsilon\sim\mathcal N(0,I)`$ | 数据样本；噪声样本 |
| $`x_t`$，$`p_t`$ | 时刻 $`t`$ 的随机状态，它的密度；$`p_0=\mathcal N(0,I)`$，$`p_1=p_{\mathrm{data}}`$ |
| $`y`$ | 空间中一个固定位置；$`x_t=y`$ 读作“路径在时刻 $`t`$ 经过 $`y`$” |
| $`v_t(y\mid x)`$ | 条件速度：已知终点是数据 $`x`$ 时，在 $`y`$ 处该走多快 |
| $`v_t(y)`$ | 边缘速度：不知道终点时，在 $`y`$ 处该走多快；不强调自变量时简写成 $`v`$ |
| $`v_\theta(x_t,t)`$ | 用来拟合边缘速度的网络 |

字母上方的点表示对时间求导，$`\dot x_t=\mathrm dx_t/\mathrm dt`$。05、06、08 章把干净数据写作 $`x_0`$；本章 $`t=0`$ 是噪声，所以数据不带下标，噪声一律写 $`\epsilon`$。如果你的笔记用 $`\epsilon-x_0`$ 作速度，[§4.1](#41-两个损失) 有两行对照。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 连续性方程 $`\partial_tp_t+\nabla\cdot(p_tv)=0`$：速度场怎样搬运密度 | 09 章所有 ODE 采样器；15 章沿轨迹蒸馏 |
| 边缘速度是条件速度的后验平均：$`v_t(y)=\mathbb E[x-\epsilon\mid x_t=y]`$，它搬运的正是边缘路径 $`p_t`$ | 08 章各种预测目标都是同一类条件期望 |
| 条件 FM 损失与边缘 FM 损失只差一个与 $`\theta`$ 无关的常数，梯度相同 | 现代图像、视频模型的训练目标（08、12、18 章） |
| 高斯路径上 $`v`$、$`\hat x`$、$`\hat\epsilon`$、score 互相线性换算；FM 的 ODE 就是同一路径的概率流 ODE | 08 章参数化与加权；09 章 DDIM 与 Euler 的关系 |
| 耦合决定轨迹弯不弯：rectification 保持边缘、不增加传输成本；reflow 与 minibatch OT 都在换耦合 | 15、16 章少步生成 |

每节末尾给出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

我们想把一团随机噪声点搬成数据的形状。办法是给空间里每个位置、每个时刻立一块路牌，写着“在这里该往哪走、走多快”。生成时，从随机位置出发，一路照路牌走。

路牌怎么学？随机抽一个噪声点和一个数据点，连一条直线。沿途每个位置都得到一条建议：朝这个数据点走。许多直线会经过同一个位置，给出的建议互相矛盾。网络用平方误差去拟合这些建议，学到的就是它们的**平均**。

本章最重要的结论是：照着平均路牌走，整团点在每个时刻的分布，与所有人各走各的直线时一模一样。所以终点的分布就是数据分布。

代价是平均之后的路会拐弯：开始时方向不明，走近了才看清该去哪边。路越弯，求解时步数越多。后半章讲怎样换一种“谁配谁”的连线方式，让路变直。

## 1. 动机：能不能直接学速度场

全书主线是把简单分布沿一条概率路径 $`p_t`$ 运输到数据分布。04–06 章的做法是：先定一个加噪 SDE，它决定了路径；网络学 score $`\nabla\log p_t`$；生成时解反向 SDE 或概率流 ODE。06 章结尾已经看到，生成其实只需要一个确定性的 ODE

```math
\frac{\mathrm d x_t}{\mathrm dt}=v_t(x_t),\qquad x_t\big|_{t=0}=\epsilon\sim\mathcal N(0,I).
```

这里 $`v_t`$ 是速度场，也就是“路牌”。SDE 只是得到它的一种途径。本章换一条更短的路：

1. **路径自己定。** 不从 SDE 出发，直接规定样本怎样从噪声走到数据，例如走直线 $`x_t=(1-t)\epsilon+tx`$。
2. **直接回归速度。** 网络 $`v_\theta(x_t,t)`$ 回归这条直线的速度 $`x-\epsilon`$。
3. **解 ODE 生成。**

在主线图里，本章改的是“由谁刻画路径”（从 score 换成速度场）和“怎么学”（从去噪回归换成速度回归）两格；“怎么走”仍是 ODE 求解，留给 [09 采样器](09-samplers.md)。

这个方案有三个要回答的问题，对应本章的三块内容：

- 每个训练样本对 $`(\epsilon,x)`$ 给出的速度 $`x-\epsilon`$ 各不相同，同一个位置上会收到互相矛盾的标签。网络学到的是什么？它为什么恰好能生成数据？（§2–§4）
- 它和扩散模型是什么关系？（§5）
- 条件路径是直线，学到的 ODE 轨迹却是弯的。怎样让它变直，从而少走几步？（§6–§8）

02 章的连续归一化流也学一个 ODE，但用最大似然训练，每次参数更新都要解一遍 ODE 并估计散度。Flow matching 的监督信号来自我们自己规定的路径，$`x_t`$ 和速度都有闭式，训练不解 ODE，所以能扩展到大模型。

## 2. 连续性方程：速度场怎样搬运密度

**问题。** 给定速度场 $`v_t(y)`$，让每个粒子按 $`\dot x_t=v_t(x_t)`$ 运动。粒子的密度 $`p_t`$ 怎样随时间变化？有了这个关系，才能检查“某个速度场是否真的把噪声搬成数据”。

### 2.1 一维：数盒子里的质量

取一个小区间 $`[a,b]`$，里面的概率质量是 $`M(t)=\int_a^bp_t(y)\,\mathrm dy`$。粒子既不产生也不消失，所以 $`M`$ 的变化只能来自两端的进出。

看左端点 $`a`$。在很短的时间 $`\mathrm dt`$ 内，速度为 $`v_t(a)`$ 的粒子移动 $`v_t(a)\,\mathrm dt`$，所以越过 $`a`$ 进入区间的，正是原来位于 $`a`$ 左侧、宽度 $`v_t(a)\,\mathrm dt`$ 的薄层里的粒子，质量为 $`p_t(a)\,v_t(a)\,\mathrm dt`$。右端点用同样的数法，流出 $`p_t(b)\,v_t(b)\,\mathrm dt`$（速度为负时式子自动变号，流入变成流出）。乘积 $`p_tv`$ 叫**概率流**（flux）：单位时间穿过一点的质量。于是

```math
\frac{\mathrm dM}{\mathrm dt}=p_t(a)v_t(a)-p_t(b)v_t(b)=-\int_a^b\partial_y\big(p_t(y)\,v_t(y)\big)\,\mathrm dy .
```

第二个等号是微积分基本定理。左边按定义等于 $`\int_a^b\partial_tp_t(y)\,\mathrm dy`$。两个积分对任意区间 $`[a,b]`$ 都相等，所以被积函数处处相等：

```math
\partial_tp_t(y)=-\partial_y\big(p_t(y)\,v_t(y)\big).
```

**代入数字。** 盒子是 $`[0,\,0.1]`$。左端密度 0.40、速度 1.0，右端密度 0.39、速度 0.8。每单位时间流入 $`0.40\times1.0=0.400`$，流出 $`0.39\times0.8=0.312`$，净增 0.088。除以盒宽 0.1，盒内平均密度以 0.88 的速率上升。前面的车慢下来，后面的车跟上来，中间就变挤。

![左：一维密度曲线下的一个小盒子，左边界流入 p·v，右边界流出 p·v，盒内质量的变化等于二者之差。右：高斯到高斯的直线路径在 t=0.4 时，密度的时间导数与负的概率流散度两条曲线完全重合](../assets/book07-continuity.png)

右图是一次数值核对：噪声 $`\mathcal N(0,1)`$、数据 $`\mathcal N(1.5,0.5^2)`$、直线路径，用 §3 的速度场算 $`-\partial_y(p_tv)`$，与对 $`p_t`$ 直接做时间差分的结果重合。

### 2.2 多维：散度

$`D`$ 维时把区间换成一个小区域 $`\Omega`$，“两端的进出”换成穿过边界 $`\partial\Omega`$ 的净流出 $`\oint_{\partial\Omega}p_tv\cdot n\,\mathrm dS`$（$`n`$ 是外法向）。散度定理把边界积分变成体积分 $`\int_\Omega\nabla\cdot(p_tv)\,\mathrm dy`$，其中散度 $`\nabla\cdot w=\sum_i\partial w_i/\partial y_i`$ 对任意向量场 $`w`$ 定义。同样的论证给出**连续性方程**（continuity equation）：

```math
\partial_tp_t(y)+\nabla\cdot\big(p_t(y)\,v_t(y)\big)=0 .
```

**直觉：** 某处密度下降的速率，等于概率流从那里向外发散的速率。$`\nabla\cdot(p_tv)>0`$ 的地方流出多于流入，密度下降。

这个方程可以双向使用：

- **正向：** 粒子按 $`v`$ 运动，密度就满足连续性方程。
- **反向：** 如果一族密度 $`p_t`$ 和一个速度场 $`v`$ 满足连续性方程，那么从 $`p_0`$ 采样、按 $`v`$ 解 ODE，时刻 $`t`$ 的样本就服从 $`p_t`$。这时说 **$`v`$ 生成 $`p_t`$**。适用条件：$`v`$ 对位置局部 Lipschitz，ODE 的解存在且唯一。

§3 用的是反向：验证速度场和一条两端正确的路径满足连续性方程，就证明了它能把噪声变成数据。

**与 02 章的关系。** 02 章的瞬时变量替换公式说：跟着一个粒子走，它所在处的对数密度按 $`-\nabla\cdot v`$ 变化。从连续性方程三步就能得到它。先用乘积求导 $`\nabla\cdot(p_tv)=v\cdot\nabla p_t+p_t\nabla\cdot v`$，连续性方程变成 $`\partial_tp_t+v\cdot\nabla p_t=-p_t\nabla\cdot v`$。再对 $`p_t(x_t)`$ 用链式法则并代入 $`\dot x_t=v`$：$`\tfrac{\mathrm d}{\mathrm dt}p_t(x_t)=\partial_tp_t+v\cdot\nabla p_t`$，正是左边。最后除以 $`p_t`$：

```math
\frac{\mathrm d}{\mathrm dt}\log p_t(x_t)=-\nabla\cdot v_t(x_t).
```

例如一维的 $`v(y)=y`$：$`\nabla\cdot v=1`$，粒子间距按 $`e^t`$ 拉大，密度按 $`e^{-t}`$ 下降。两个公式是同一个守恒律：连续性方程站在固定位置看，瞬时变量替换跟着粒子看。

**速度场不唯一。** 给 $`v`$ 加上任何满足 $`\nabla\cdot(p_tw)=0`$ 的场 $`w`$，连续性方程照样成立。例如二维标准高斯上绕原点的匀速旋转：每个粒子都在动，密度不变。同一条概率路径可以由很多速度场生成，它们的边缘相同，粒子的去向不同。这是 §6 讨论“耦合”的伏笔。

**推导起点：** 区间 $`[a,b]`$ 内的质量 $`M(t)`$，它的变化率等于左端流入减右端流出。

## 3. 从条件路径到边缘速度场

### 3.1 条件路径：一对端点一条直线

抽一对端点 $`(\epsilon,x)`$。“谁和谁配成一对”由联合分布 $`\pi`$ 决定，它叫**耦合**（coupling）。先设二者独立，即 $`\pi=\mathcal N(0,I)\times p_{\mathrm{data}}`$；§6 起换成别的耦合。用直线把它们连起来：

```math
x_t=(1-t)\,\epsilon+t\,x,\qquad \frac{\mathrm dx_t}{\mathrm dt}=x-\epsilon .
```

固定这一对端点时，速度是常数 $`x-\epsilon`$，称为**条件速度**；“条件”指以端点为条件。

另一种等价的看法是只固定数据 $`x`$、让 $`\epsilon`$ 随机。这时 $`x_t\mid x\sim\mathcal N(tx,(1-t)^2I)`$：一个高斯团，中心从 0 滑向 $`x`$，宽度从 1 缩到 0。把 $`\epsilon=(x_t-tx)/(1-t)`$ 代入 $`x-\epsilon`$，条件速度可以写成位置的函数

```math
x-\epsilon=\frac{x-x_t}{1-t}\quad\Longrightarrow\quad v_t(y\mid x):=\frac{x-y}{1-t},
```

即“从位置 $`y`$ 出发，用剩余时间 $`1-t`$ 匀速赶到 $`x`$ 所需的速度”。例如 $`\epsilon=-1`$、$`x=2`$、$`t=0.75`$：位置是 $`0.25\times(-1)+0.75\times2=1.25`$，两种写法都给出 $`2-(-1)=3=(2-1.25)/0.25`$。Flow Matching 论文用的是这种写法（论文记作 $`u_t(x\mid x_1)`$），本章两种都用：沿一条给定的路径看是 $`\dot x_t=x-\epsilon`$，站在固定位置看是 $`v_t(y\mid x)`$。

### 3.2 边缘路径

网络看不到端点，只看到 $`(x_t,t)`$。把所有端点对积掉，$`x_t`$ 的分布是

```math
p_t(y)=\int p_{\mathrm{data}}(x)\,\mathcal N\big(y;\,tx,\,(1-t)^2I\big)\,\mathrm dx .
```

这是 01 章“条件是高斯、边缘是混合”的同一结构：每个数据点贡献一个高斯团，叠加起来。两端正确：$`t=0`$ 时每个团都是 $`\mathcal N(0,I)`$，所以 $`p_0=\mathcal N(0,I)`$；$`t=1`$ 时每个团缩成 $`x`$ 处的点质量，所以 $`p_1=p_{\mathrm{data}}`$。$`p_t`$ 称为**边缘路径**。

### 3.3 推导：哪个速度场生成边缘路径

**结论。** 定义**边缘速度场**为经过同一位置的所有条件速度的平均：

```math
v_t(y)=\mathbb E\big[\,x-\epsilon\ \big|\ x_t=y\,\big].
```

它与边缘路径 $`p_t`$ 满足连续性方程，因此生成 $`p_t`$。

**推导。** 要证明的是 $`(p_t,v_t)`$ 满足 §2 的连续性方程。直接对密度求导不方便（点质量没有密度），所以换一个量来盯：任取一个光滑、在远处为零的**测试函数** $`\varphi`$，看期望 $`\mathbb E[\varphi(x_t)]`$ 怎样随时间变化。$`\varphi`$ 可以取成“在某个小区域里接近 1、外面是 0”的鼓包，这时期望就是该区域里的概率。所以知道了所有 $`\varphi`$ 的期望，就知道了分布。

第一步，对时间求导。$`x_t`$ 对 $`t`$ 可导，链式法则给出 $`\tfrac{\mathrm d}{\mathrm dt}\varphi(x_t)=\nabla\varphi(x_t)\cdot(x-\epsilon)`$，求导与期望交换次序：

```math
\frac{\mathrm d}{\mathrm dt}\mathbb E\big[\varphi(x_t)\big]=\mathbb E\big[\nabla\varphi(x_t)\cdot(x-\epsilon)\big].
```

第二步，用全期望公式 $`\mathbb E[A]=\mathbb E\big[\mathbb E[A\mid x_t]\big]`$，把端点的速度换成只依赖位置的速度。先以 $`x_t`$ 为条件取期望，此时 $`\nabla\varphi(x_t)`$ 是已知量，可以提到条件期望外面：

```math
\mathbb E\big[\nabla\varphi(x_t)\cdot(x-\epsilon)\big]
=\mathbb E\Big[\nabla\varphi(x_t)\cdot\mathbb E\big[x-\epsilon\mid x_t\big]\Big]
=\mathbb E\big[\nabla\varphi(x_t)\cdot v_t(x_t)\big].
```

第三步，把对 $`x_t`$ 的期望写成对密度 $`p_t`$ 的积分，再分部积分把导数从 $`\varphi`$ 挪到 $`p_tv_t`$ 上。多维的分部积分就是对 $`\nabla\cdot(\varphi\,p_tv_t)=\nabla\varphi\cdot p_tv_t+\varphi\,\nabla\cdot(p_tv_t)`$ 两边在全空间积分；$`\varphi`$ 在远处为零，左边积分为零，于是

```math
\mathbb E\big[\nabla\varphi(x_t)\cdot v_t(x_t)\big]=\int\nabla\varphi(y)\cdot v_t(y)\,p_t(y)\,\mathrm dy=-\int\varphi(y)\,\nabla\cdot\big(p_t(y)\,v_t(y)\big)\,\mathrm dy .
```

第四步，第一步的左边按定义是 $`\tfrac{\mathrm d}{\mathrm dt}\int\varphi(y)p_t(y)\,\mathrm dy=\int\varphi(y)\,\partial_tp_t(y)\,\mathrm dy`$。合起来，

```math
\int\varphi(y)\,\Big[\partial_tp_t(y)+\nabla\cdot\big(p_t(y)\,v_t(y)\big)\Big]\,\mathrm dy=0\quad\text{对所有 }\varphi\text{ 成立},
```

所以方括号处处为零，这就是连续性方程。

**直觉：** 分布只关心“此刻有多少质量以什么平均速度穿过这里”，不关心每个粒子各自要去哪。一半粒子以 $`+3`$、一半以 $`-1`$ 穿过同一点，与所有粒子都以 $`+1`$ 穿过，净流量相同，密度的变化也相同。

整个推导只用了路径对 $`t`$ 可导和全期望公式，没有用到直线、高斯或独立性。**对任何可导的条件路径和任何耦合，“条件速度的后验平均”都生成对应的边缘路径。** 后面换路径（§5）、换耦合（§6–§8）时不必重推。

### 3.4 直觉：后验平均

“以 $`x_t=y`$ 为条件”的含义是：在所有经过 $`(y,t)`$ 的条件路径里，按它们出现的概率加权。写成对数据的积分，用 §3.1 的第二种写法；后面的权重由 Bayes 公式给出（先验乘似然，再归一化）：

```math
v_t(y)=\int v_t(y\mid x)\ p(x\mid x_t=y)\,\mathrm dx=\int\frac{x-y}{1-t}\ p(x\mid x_t=y)\,\mathrm dx,\qquad
p(x\mid x_t=y)=\frac{p_{\mathrm{data}}(x)\,\mathcal N\big(y;\,tx,\,(1-t)^2I\big)}{p_t(y)} .
```

后验 $`p(x\mid x_t=y)`$ 回答“站在 $`y`$，我最终可能去哪些数据点”。$`t`$ 接近 0 时高斯团很宽，所有数据点的后验权重接近先验，速度指向数据的整体均值；$`t`$ 接近 1 时团很窄，后验集中到离 $`y/t`$ 最近的数据点，速度指向它。下图中间一格是八高斯数据上 $`t=0.5`$ 的一个位置：近处两个模式各占 0.46 和 0.43 的权重，边缘速度指向二者之间。

![左：二维八高斯上独立配对的 150 条条件直线，互相交叉。中：t=0.5 时一个位置上，去各模式的条件速度按后验权重 0.46、0.43、0.06、0.05 加权，黑色箭头是它们的平均即边缘速度。右：同一批噪声沿边缘速度场积分出的 ODE 轨迹，轨迹弯折后汇入各个模式，不再是左图的直线](../assets/book07-paths-2d.png)

**手算一个位置。** 一维，数据等概率取 $`\pm1.5`$，站在 $`y=0.35`$、$`t=0.45`$。

- 两个高斯团的中心是 $`\pm1.5\times0.45=\pm0.675`$，标准差都是 $`1-t=0.55`$。
- $`y`$ 到两个中心的距离是 0.325 和 1.025，似然正比于 $`e^{-(0.325/0.55)^2/2}=0.840`$ 和 $`e^{-(1.025/0.55)^2/2}=0.176`$。归一化后，去 $`+1.5`$ 的权重是 0.827，去 $`-1.5`$ 的是 0.173。
- 两个条件速度是 $`(1.5-0.35)/0.55=2.09`$ 和 $`(-1.5-0.35)/0.55=-3.36`$。
- 边缘速度是 $`0.827\times2.09-0.173\times3.36\approx1.15`$。

用蒙特卡洛核对：统计所有在 $`t=0.45`$ 经过 $`0.35`$ 附近的条件路径。

```python
import numpy as np
rng = np.random.default_rng(0)
m = np.array([-1.5, 1.5])                          # 数据：等概率取两个点
x = rng.choice(m, size=2_000_000)
eps = rng.normal(size=x.size)                      # 噪声，与数据独立
t, x_query = 0.45, 0.35
x_t = (1 - t) * eps + t * x
near = np.abs(x_t - x_query) < 0.01                # 经过 (x_query, t) 附近的条件路径
print((x - eps)[near].mean())                      # 1.138：条件速度 x - ε 的经验平均

logw = -0.5 * (x_query - t * m) ** 2 / (1 - t) ** 2   # 后验 ∝ N(x_query; t m_k, (1-t)^2)
w = np.exp(logw - logw.max()); w /= w.sum()        # [0.173, 0.827]
v_cond = (m - x_query) / (1 - t)                   # [-3.36, 2.09]：v_t(y|x = m_k)
print(w @ v_cond)                                  # 1.145：后验平均 v_t(y)
```

没有任何一条条件路径的速度是 1.14，它只是平均。

### 3.5 条件路径交叉，边缘轨迹不交叉

把一维例子画在时空图上（横轴 $`t`$，纵轴位置），一条路径是一条曲线。

![左：一维时空图上的条件直线，去 +1.5 的蓝线与去 −1.5 的橙线大量交叉；黑点处两族直线的后验权重为 0.82 和 0.18，黑箭头是加权平均斜率。右：同一批起点沿边缘速度场的 ODE 轨迹，全部弯曲且互不相交，上半部分的起点去 +1.5，下半部分去 −1.5](../assets/book07-crossing-1d.png)

**条件路径会交叉。** 每对端点有自己的 ODE $`\dot x_t=x-\epsilon`$，不同的对之间没有约束。左图的黑点处，同一时刻、同一位置有两个不同的速度（图中的数据模式带一点宽度，权重与上面的手算略有出入）。

**边缘 ODE 的轨迹不会交叉。** 边缘 ODE 只有一个速度场。若两条轨迹在某时刻到达同一位置，它们从那一刻起满足同一个方程、同一个初值，由 ODE 解的唯一性，二者是同一条轨迹（向前向后都是）。所以在时空图上不同轨迹不相交。在二维平面图上，两条轨迹可以在**不同时刻**经过同一位置，那不算交叉。

不交叉的代价是**弯曲**。左图的黑点处，直线要么向上要么向下；边缘轨迹只能取平均方向，等走到后验明确偏向一边时再加速拐过去。右图的轨迹在 $`t\approx0.3`$ 之前几乎是平的（速度指向数据均值 0，把高斯向中心收拢），之后才分向两边。

**配对被改写了。** 左图里从上方出发的噪声可以去 $`-1.5`$（橙线从上往下穿）；右图里上半部分的噪声全部去 $`+1.5`$。两张图在每个时刻的边缘分布完全相同，但“哪个噪声对应哪个数据”不同。训练用的耦合是独立的，ODE 生成的耦合是确定性的。§6 的 rectified flow 利用的就是这一点。

### 3.6 能算到底的例子：高斯到高斯

这个例子把速度场和轨迹都写成公式，用来看清“条件路径直、边缘轨迹弯”。噪声 $`\epsilon\sim\mathcal N(0,I)`$，数据 $`x\sim\mathcal N(m,s^2I)`$，二者独立。

先求 $`x_t`$ 的分布。它是独立高斯的线性组合，所以 $`x_t\sim\mathcal N(tm,\,q_tI)`$，其中方差 $`q_t=(1-t)^2+t^2s^2`$。

再求 $`v_t(y)=\mathbb E[x-\epsilon\mid x_t=y]`$。$`(x-\epsilon,\,x_t)`$ 联合高斯，条件均值公式是 $`\mathbb E[A\mid B=y]=\mathbb E[A]+\tfrac{\mathrm{Cov}(A,B)}{\mathrm{Var}(B)}(y-\mathbb E[B])`$。这里 $`\mathbb E[A]=m`$；逐坐标的协方差是 $`\mathrm{Cov}(x-\epsilon,\,tx+(1-t)\epsilon)=ts^2-(1-t)`$，恰好等于 $`\tfrac12\dot q_t`$。代入得

```math
v_t(y)=m+\frac{\dot q_t}{2q_t}\,(y-tm).
```

这个线性 ODE 可以解出来。猜测粒子在团里的相对位置不变，即 $`r_t=(x_t-tm)/\sqrt{q_t}`$（减去团的中心、除以团的宽度）是常数。对它求导并代入 $`\dot x_t=v_t(x_t)`$：

```math
\dot r_t=\frac{\dot x_t-m}{\sqrt{q_t}}-\frac{\dot q_t}{2q_t}\cdot\frac{x_t-tm}{\sqrt{q_t}}=\frac{1}{\sqrt{q_t}}\Big[\frac{\dot q_t}{2q_t}(x_t-tm)-\frac{\dot q_t}{2q_t}(x_t-tm)\Big]=0 .
```

所以 $`r_t`$ 沿轨迹不变，等于初值 $`r_0=\epsilon`$（$`q_0=1`$）。从噪声 $`\epsilon`$ 出发的轨迹和它的终点是

```math
x_t=tm+\sqrt{q_t}\,\epsilon,\qquad x_t\big|_{t=1}=m+s\,\epsilon .
```

**代入数字。** $`m=1.5,\ s=0.5`$，从 $`\epsilon=1`$ 出发。终点是 $`1.5+0.5=2`$。中点 $`t=0.5`$ 时 $`q_t=0.25+0.0625=0.3125`$，$`x_t=0.75+0.559=1.309`$；从 1 到 2 的直线中点是 1.5，轨迹确实偏离了直线。

三点观察，后面都会用到：

- 终点映射 $`\epsilon\mapsto m+s\epsilon`$ 是平移加缩放，确实把 $`\mathcal N(0,I)`$ 变成 $`\mathcal N(m,s^2I)`$。
- 轨迹是弯的：$`\sqrt{q_t}`$ 不是 $`t`$ 的一次函数。$`s=1,m=0`$ 时两端分布相同，轨迹却先收缩到 $`\sqrt{1/2}`$ 倍再放大回来。条件路径是直线，边缘轨迹不是。
- 从 $`t=0`$ 走一步 Euler（步长 1）：$`\epsilon+v_0(\epsilon)=\epsilon+(m-\epsilon)=m`$，其中 $`v_0(y)=m-y`$ 由 $`q_0=1`$、$`\dot q_0=-2`$ 得到。所有样本落在数据均值上。$`t=0`$ 时什么信息都没有，后验平均只能指向均值；一步生成需要别的办法（§6、15 章）。

**推导起点：** $`\tfrac{\mathrm d}{\mathrm dt}\mathbb E[\varphi(x_t)]=\mathbb E[\nabla\varphi(x_t)\cdot(x-\epsilon)]`$，然后用全期望公式和分部积分。

## 4. 条件 flow matching：可以算的损失

### 4.1 两个损失

既然 $`v`$ 生成 $`p_t`$，最直接的训练目标是让网络回归它（$`t\sim\mathrm{Uniform}[0,1]`$，$`x_t\sim p_t`$）：

```math
L_{\mathrm{FM}}(\theta)=\mathbb E_{t,\,x_t}\big\Vert v_\theta(x_t,t)-v_t(x_t)\big\Vert^2 .
```

但 $`v`$ 是对整个数据分布的后验平均，算不出来。**条件 flow matching**（conditional flow matching, CFM）把目标换成单个样本对的条件速度：

```math
L_{\mathrm{CFM}}(\theta)=\mathbb E_{t,\,(\epsilon,x)}\big\Vert v_\theta(x_t,t)-(x-\epsilon)\big\Vert^2,\qquad x_t=(1-t)\epsilon+tx .
```

这个损失里每一项都能采样。

**对照：噪声方向的写法。** SD3 论文和不少笔记让时间从数据走向噪声，$`x_u=(1-u)x_0+u\epsilon`$，把速度定义为 $`\mathbb E[\epsilon-x_0\mid x_u]`$。这个速度在有的笔记里记作 $`u`$；本书的 $`u`$ 是时间，所以这里写成 $`w`$，网络写成 $`w_\theta`$。令 $`u=1-t`$，$`x_0`$ 就是本章的 $`x`$，两行换算完毕：

```math
\begin{aligned}
x_u&=(1-u)\,x_0+u\,\epsilon=t\,x+(1-t)\,\epsilon=x_t,\qquad w_u(y)=\mathbb E[\epsilon-x_0\mid x_u=y]=-v_t(y),\\ \Vert w_\theta-(\epsilon-x_0)\Vert^2&=\Vert(-w_\theta)-(x-\epsilon)\Vert^2=\Vert v_\theta-(x-\epsilon)\Vert^2,\qquad v_\theta(y,t):=-w_\theta(y,1-t).
\end{aligned}
```

状态相同，损失相同，网络输出差一个负号。采样时 $`u`$ 从 1 降到 0，一步是 $`x_{u-h}=x_u-h\,w`$，与本章的 $`x_{t+h}=x_t+h\,v`$ 是同一步。例如 $`x_0=2,\ \epsilon=-1`$：噪声方向的标签是 $`-3`$，本章的标签是 $`+3`$，走 $`h=0.1`$ 都让状态增加 0.3。

### 4.2 推导：两个损失只差一个常数

我们想用算得出的 $`L_{\mathrm{CFM}}`$ 代替算不出的 $`L_{\mathrm{FM}}`$，所以要证明二者对 $`\theta`$ 的梯度相同。办法是展开平方，逐项比较。固定 $`t`$。条件速度沿用 §3.1 的记号 $`\dot x_t=x-\epsilon`$，并省略 $`v_\theta(x_t,t)`$、$`v_t(x_t)`$ 的自变量，分别写作 $`v_\theta`$、$`v_t`$：

```math
\begin{aligned}
\mathbb E\Vert v_\theta-v_t\Vert^2&=\mathbb E\Vert v_\theta\Vert^2-2\,\mathbb E\big[v_\theta\cdot v_t\big]+\mathbb E\Vert v_t\Vert^2,\\ \mathbb E\Vert v_\theta-\dot x_t\Vert^2&=\mathbb E\Vert v_\theta\Vert^2-2\,\mathbb E\big[v_\theta\cdot\dot x_t\big]+\mathbb E\Vert\dot x_t\Vert^2 .
\end{aligned}
```

逐项比较：

- **第一项相同。** $`v_\theta(x_t,t)`$ 只依赖 $`x_t`$，对 $`(\epsilon,x)`$ 取期望与对 $`x_t\sim p_t`$ 取期望是一回事。
- **交叉项相同。** 这是关键一步，用的仍是全期望公式：先以 $`x_t`$ 为条件，$`v_\theta(x_t,t)`$ 是已知量，提到条件期望外面，剩下的 $`\mathbb E[\dot x_t\mid x_t]`$ 按定义就是 $`v_t(x_t)`$：

```math
\mathbb E\big[v_\theta(x_t,t)\cdot\dot x_t\big]
=\mathbb E\Big[\mathbb E\big[v_\theta(x_t,t)\cdot\dot x_t\ \big|\ x_t\big]\Big]
=\mathbb E\Big[v_\theta(x_t,t)\cdot\mathbb E\big[\dot x_t\mid x_t\big]\Big]
=\mathbb E\big[v_\theta(x_t,t)\cdot v_t(x_t)\big].
```

- **第三项不同，但都不含 $`\theta`$。**

两式相减，再对 $`t`$ 取期望：

```math
L_{\mathrm{CFM}}(\theta)=L_{\mathrm{FM}}(\theta)+\underbrace{\mathbb E_t\Big[\mathbb E\Vert\dot x_t\Vert^2-\mathbb E\Vert v_t(x_t)\Vert^2\Big]}_{C,\ \text{与 }\theta\text{ 无关}},
\qquad\nabla_\theta L_{\mathrm{CFM}}=\nabla_\theta L_{\mathrm{FM}} .
```

**在一个位置上核对。** 沿用 §3.4 的手算：标签以 0.827 的概率是 $`2.09`$，以 0.173 的概率是 $`-3.36`$，均值 1.145，方差 4.26。网络在这里输出 $`a`$ 时，

```math
\underbrace{0.827\,(a-2.09)^2+0.173\,(a+3.36)^2}_{\text{CFM}}=\underbrace{(a-1.145)^2}_{\text{FM}}+\underbrace{4.26}_{\text{常数}} .
```

取 $`a=0`$，左边是 $`3.61+1.95=5.57`$，右边是 $`1.31+4.26=5.57`$。$`a`$ 怎么变，常数都不变，最低点都在 $`a=1.145`$。

**直觉：** 平方损失的最优预测是条件均值。互相矛盾的标签 $`x-\epsilon`$ 不改变最优解，只增加梯度的方差。DDPM 的噪声回归（05 章）和去噪 score matching（04 章）是同一个论证。

### 4.3 损失降不到零

常数 $`C`$ 是“标签自相矛盾的程度”。把 §4.2 的交叉项技巧里的 $`v_\theta`$ 换成 $`v_t`$，得 $`\mathbb E[v_t\cdot\dot x_t]=\mathbb E\Vert v_t\Vert^2`$，代入平方展开：

```math
\mathbb E\Vert\dot x_t-v_t\Vert^2=\mathbb E\Vert\dot x_t\Vert^2-2\,\mathbb E[v_t\cdot\dot x_t]+\mathbb E\Vert v_t\Vert^2=\mathbb E\Vert\dot x_t\Vert^2-\mathbb E\Vert v_t\Vert^2 .
```

右边对 $`t`$ 平均后正是 $`C`$，所以

```math
C=\mathbb E_t\,\mathbb E\big\Vert (x-\epsilon)-v_t(x_t)\big\Vert^2 ,
```

即条件速度围绕其后验平均的方差。$`L_{\mathrm{FM}}\ge0`$，所以 **$`L_{\mathrm{CFM}}\ge C`$：即使网络完美，CFM 损失也停在 $`C`$**。

**能算出来的例子。** 一维，噪声和数据都是 $`\mathcal N(0,1)`$。永远输出 0 的网络，损失是 $`\mathbb E(x-\epsilon)^2=2`$。完美的网络，损失是 $`C=\int_0^1\tfrac{\mathrm dt}{(1-t)^2+t^2}=\tfrac\pi2\approx1.57`$（被积函数的推导见练习 4）。从什么都没学到完全学会，损失只降了 0.43。

下面的八高斯训练中，损失（坐标平均）从约 3 降到约 1.8 就不再下降，样本却越来越好。**损失的绝对值不衡量生成质量**，不同耦合、不同路径之间的损失也不可比。

$`C`$ 的大小衡量条件路径交叉得多厉害：路径完全不交叉时，每个位置只有一条路径经过，$`C=0`$。§7 换耦合的目的之一就是减小它。

### 4.4 最小代码

```python
import torch
from genai_study.toy import TimeMLP, sample_data          # 二维八高斯与带时间输入的 MLP

torch.manual_seed(0)
v_theta = TimeMLP()
opt = torch.optim.Adam(v_theta.parameters(), lr=1e-3)
for step in range(4000):
    x = sample_data(256, torch.default_generator)        # 数据 x ~ p_data
    eps = torch.randn_like(x)                            # 噪声 ε ~ N(0, I)，与 x 独立
    t = torch.rand(256)                                  # t ~ U[0, 1]
    x_t = (1 - t[:, None]) * eps + t[:, None] * x        # x_t = (1 - t) ε + t x
    loss = (v_theta(x_t, t) - (x - eps)).pow(2).mean()   # 回归条件速度 x - ε
    opt.zero_grad(); loss.backward(); opt.step()

x = torch.randn(2048, 2)                                 # 从 p_0 = N(0, I) 出发
with torch.no_grad():
    for k in range(100):                                 # Euler：x ← x + v Δt，Δt = 1/100
        x = x + v_theta(x, torch.full((2048,), k / 100)) / 100
```

单线程 CPU 上约 3 秒。这次运行（`scripts/figures/book07_snippets.py`）结束时损失为 1.79，90.9% 的样本落在某个模式中心的 $`3\sigma`$ 半径内，八个模式都被覆盖；真实数据的这一比例是 98.9%。完整的实验流程、指标定义和多种子结果见[实践章节](../chapters/_archive/03-flow-matching.md)与[实测报告](../experiment-report.md)。

两个容易写错的地方：路径写成 $`(1-t)x+t\epsilon`$ 而目标仍是 $`x-\epsilon`$，符号就反了（练习 2）；采样循环忘记除以步数，每步位移就大了 100 倍。

### 4.5 设计取舍

**为什么用平方损失。** §4.2 的论证依赖“平方损失的最优解是条件均值”，而生成边缘路径的正是条件均值。换成 L1，最优解变成条件中位数，它不满足连续性方程（练习 3）。对不同的 $`t`$ 乘不同的权重、或者非均匀地采样 $`t`$，不改变逐点的最优解，只改变有限容量的网络把精力花在哪里；这是 [08 章](08-parameterization-weighting.md)的主题。

**为什么选直线。** 任何两端正确的可导路径都行（§3.3 的推导不挑路径）。直线的条件速度不随时间变化，并且两端严格到达 $`\mathcal N(0,I)`$ 和数据。DDPM 的线性日程在终点还残留一点数据（$`\sqrt{\bar\alpha_T}\approx0.006`$），这个问题在 08 章讨论。

**端点。** $`t\to1`$ 时条件高斯团缩成点质量，写成位置函数的条件速度 $`v_t(y\mid x)=(x-y)/(1-t)`$ 发散；而训练时 $`y=x_t`$，分子 $`x-x_t=(1-t)(x-\epsilon)`$ 同步变小，回归目标 $`x-\epsilon`$ 的大小与 $`t`$ 无关，训练不受影响。Flow Matching 论文为了让条件路径在 $`t=1`$ 仍有密度，把终点方差留为 $`\sigma_{\min}^2>0`$，路径是 $`x_t=(1-(1-\sigma_{\min})t)\epsilon+tx`$，目标是 $`x-(1-\sigma_{\min})\epsilon`$；本章取 $`\sigma_{\min}=0`$。

**推导起点：** 展开 $`\Vert v_\theta-(x-\epsilon)\Vert^2`$，交叉项 $`\mathbb E[v_\theta(x_t,t)\cdot(x-\epsilon)]`$ 先以 $`x_t`$ 为条件取期望。

## 5. 高斯路径：flow matching 与扩散的换算

**问题。** 扩散模型学 $`\hat\epsilon`$ 或 score，解概率流 ODE；flow matching 学 $`v`$，解 $`\dot x=v`$。它们是两种模型，还是同一种模型的两种写法？

### 5.1 一般的高斯路径

把直线推广为

```math
x_t=\alpha_t\,x+\sigma_t\,\epsilon,\qquad \alpha_0=0,\ \sigma_0=1,\ \alpha_1=1,\ \sigma_1=0 .
```

$`\alpha_t`$ 是数据的系数，$`\sigma_t`$ 是噪声的系数。直线路径是 $`\alpha_t=t,\ \sigma_t=1-t`$。扩散模型的路径也是这种形式，只是时间反着走：05 章的 $`\sqrt{\bar\alpha}`$、$`\sqrt{1-\bar\alpha}`$ 就是这里的 $`\alpha`$、$`\sigma`$（方差保持，$`\alpha^2+\sigma^2=1`$），06 章的扩散时间 $`u`$ 与本章的关系是 $`u=1-t`$。

对 $`t`$ 求导，条件速度是 $`\dot\alpha_tx+\dot\sigma_t\epsilon`$。§3.3 的结论对任何可导路径成立，所以边缘速度是它的后验平均。记两个后验均值

```math
\hat x(y,t)=\mathbb E[x\mid x_t=y],\qquad\hat\epsilon(y,t)=\mathbb E[\epsilon\mid x_t=y],
```

由期望的线性性，

```math
v_t(y)=\dot\alpha_t\,\hat x+\dot\sigma_t\,\hat\epsilon .
```

对路径定义 $`x_t=\alpha_tx+\sigma_t\epsilon`$ 两边同样以 $`x_t=y`$ 为条件取期望，得到第二个方程

```math
y=\alpha_t\,\hat x+\sigma_t\,\hat\epsilon .
```

两个线性方程、两个未知量 $`\hat x,\hat\epsilon`$。所以 **在给定的 $`(y,t)`$ 上，$`v`$、$`\hat x`$、$`\hat\epsilon`$ 三者知道任意一个就知道另外两个**。直觉上，位置 $`y`$ 已知，只要再知道其中的“数据成分”，剩下的就是“噪声成分”，速度也随之确定。

### 5.2 接上 score

04 章的结论是 $`\nabla\log p_t(y)=-\hat\epsilon(y,t)/\sigma_t`$：score 指向“去掉噪声”的方向。这里重推一遍：$`p_t(y)=\int p_{\mathrm{data}}(x)\,\mathcal N(y;\alpha_tx,\sigma_t^2I)\,\mathrm dx`$，对 $`y`$ 求梯度，高斯密度的梯度是 $`-\tfrac{y-\alpha_tx}{\sigma_t^2}`$ 乘以它自己，再除以 $`p_t(y)`$，积分就变成后验期望：

```math
\nabla\log p_t(y)=-\mathbb E\!\left[\frac{y-\alpha_tx}{\sigma_t^2}\ \Big|\ x_t=y\right]=-\frac{\hat\epsilon(y,t)}{\sigma_t},
```

最后一步用了 $`y-\alpha_tx=\sigma_t\epsilon`$。记 $`s=\nabla\log p_t`$。

现在把 $`v`$ 用 $`y`$ 和 $`s`$ 表示，目的是与 06 章的概率流 ODE 逐项对照。由 $`y=\alpha_t\hat x+\sigma_t\hat\epsilon`$ 解出 $`\hat x=(y-\sigma_t\hat\epsilon)/\alpha_t`$，代入 $`v=\dot\alpha_t\hat x+\dot\sigma_t\hat\epsilon`$，再代入 $`\hat\epsilon=-\sigma_ts`$：

```math
\begin{aligned}
v_t(y)&=\frac{\dot\alpha_t}{\alpha_t}\,y+\Big(\dot\sigma_t-\frac{\dot\alpha_t}{\alpha_t}\sigma_t\Big)\hat\epsilon\\ &=\frac{\dot\alpha_t}{\alpha_t}\,y+\sigma_t^2\Big(\frac{\dot\alpha_t}{\alpha_t}-\frac{\dot\sigma_t}{\sigma_t}\Big)\,s(y,t)\\ &=\frac{\dot\alpha_t}{\alpha_t}\,y+\frac{\sigma_t^2}{2}\,\dot\ell_t\,s(y,t),\qquad\ell_t=\log\frac{\alpha_t^2}{\sigma_t^2}.
\end{aligned}
```

$`\ell_t`$ 是对数信噪比；最后一行用了 $`\ell_t=2\log\alpha_t-2\log\sigma_t`$，所以 $`\tfrac12\dot\ell_t=\dot\alpha_t/\alpha_t-\dot\sigma_t/\sigma_t`$。

**这就是概率流 ODE。** 06 章在扩散时间 $`u`$（数据到噪声）下写出它：

```math
\frac{\mathrm dx}{\mathrm du}=f(u)\,x-\frac12g(u)^2s,\qquad f=\frac{\mathrm d}{\mathrm du}\log\alpha,\qquad g^2=\frac{\mathrm d\sigma^2}{\mathrm du}-2f\sigma^2 .
```

$`f`$ 是信号的缩放率，$`g`$ 是加噪强度，后两式来自 06 章 §2.3。分两步换到本章的写法。

第一步，整理 $`g^2`$。用 $`\tfrac{\mathrm d\sigma^2}{\mathrm du}=2\sigma^2\tfrac{\mathrm d}{\mathrm du}\log\sigma`$，

```math
g^2=2\sigma^2\Big(\frac{\mathrm d}{\mathrm du}\log\sigma-\frac{\mathrm d}{\mathrm du}\log\alpha\Big)=-\sigma^2\frac{\mathrm d\ell}{\mathrm du}.
```

第二步，换回 $`t=1-u`$，每个对 $`u`$ 的导数变号：$`-f=\dot\alpha_t/\alpha_t`$，$`g^2=\sigma_t^2\,\dot\ell_t`$，速度也变号。于是

```math
\frac{\mathrm dx}{\mathrm dt}=-\frac{\mathrm dx}{\mathrm du}=-f\,x+\frac12g^2s=\frac{\dot\alpha_t}{\alpha_t}\,x+\frac{\sigma_t^2}{2}\,\dot\ell_t\,s .
```

与上面逐项相同。**在同一条高斯路径上，flow matching 的边缘 ODE 与扩散的概率流 ODE 是同一个方程。** 06 章从 SDE 出发、经过 Fokker–Planck 方程得到它；本章从条件路径出发、经过后验平均得到它。

### 5.3 直线路径上的换算表

代入 $`\alpha_t=t,\ \sigma_t=1-t`$（此时 $`\dot\alpha_t=1,\ \dot\sigma_t=-1`$），两个方程是 $`v=\hat x-\hat\epsilon`$ 和 $`y=t\hat x+(1-t)\hat\epsilon`$：

| 已知 | 换算 |
| --- | --- |
| $`v`$ → 去噪结果 | $`\hat x=y+(1-t)\,v`$ |
| $`v`$ → 噪声 | $`\hat\epsilon=y-t\,v`$ |
| $`v`$ → score | $`s=-\hat\epsilon/(1-t)=(t\,v-y)/(1-t)`$ |
| $`\hat\epsilon`$ → $`v`$ | $`v=(y-\hat\epsilon)/t`$ |
| $`\hat x`$ → $`v`$ | $`v=(\hat x-y)/(1-t)`$ |
| score → $`v`$ | $`v=y/t+\tfrac{1-t}{t}\,s`$ |

第一行的读法：从当前位置沿当前速度匀速走完剩余时间 $`1-t`$，到达的就是对数据的最优猜测。

**代入数字。** 仍用 §3.4 的位置 $`y=0.35,\ t=0.45,\ v=1.145`$。第一行给出 $`\hat x=0.35+0.55\times1.145=0.98`$，与直接用后验权重算的 $`0.827\times1.5-0.173\times1.5=0.98`$ 一致。第二行给出 $`\hat\epsilon=0.35-0.45\times1.145=-0.165`$，于是 $`s=0.165/0.55=0.30`$。验算路径方程：$`0.45\times0.98+0.55\times(-0.165)=0.35=y`$。

```python
def from_velocity(x_t, v, t):          # 直线路径 x_t = t x + (1 - t) ε
    x_hat = x_t + (1 - t) * v          # E[x | x_t]
    eps_hat = x_t - t * v              # E[ε | x_t]
    score = -eps_hat / (1 - t)         # ∇ log p_t(x_t)
    return x_hat, eps_hat, score
```

在一个三成分高斯混合上（解析的 $`v`$、解析的后验、对 $`\log p_t`$ 做中心差分），这三个输出与直接计算的结果相差分别为 $`2\times10^{-16}`$、$`4\times10^{-16}`$、$`3\times10^{-10}`$。

同样的代换作用在回归目标上：固定 $`x_t`$ 时 $`x-\epsilon=(x_t-\epsilon)/t`$，所以 $`\Vert v_\theta-(x-\epsilon)\Vert^2=\Vert\epsilon_\theta-\epsilon\Vert^2/t^2`$，其中 $`\epsilon_\theta=x_t-tv_\theta`$。**直线路径上的 CFM 损失是按 $`1/t^2`$ 加权的噪声预测损失。** 各种参数化之间差的就是这样一个随时间变化的权重，系统的比较在 [08 章](08-parameterization-weighting.md)。

### 5.4 不同的高斯路径只差时间重标与缩放

直线路径和 VP 路径看上去是两条不同的路径。这一小节说明它们是同一条路径的两种刻度。把同一对 $`(\epsilon,x)`$ 分别代入两条路径 A、B：

```math
x^A_t=\alpha^A_tx+\sigma^A_t\epsilon,\qquad x^B_\tau=\alpha^B_\tau x+\sigma^B_\tau\epsilon .
```

对每个 $`t`$，取 $`\tau`$ 使两者信噪比相同，$`\alpha^B_\tau/\sigma^B_\tau=\alpha^A_t/\sigma^A_t`$。那么 $`(\alpha^B_\tau,\sigma^B_\tau)`$ 与 $`(\alpha^A_t,\sigma^A_t)`$ 成比例，设比例为 $`c`$：

```math
x^B_\tau=c\,x^A_t,\qquad c=\frac{\sigma^B_\tau}{\sigma^A_t}=\frac{\alpha^B_\tau}{\alpha^A_t}.
```

逐样本成立。例如 $`x=2,\ \epsilon=-1`$：直线路径在 $`t=0.5`$ 处是 $`0.5\times2-0.5=0.5`$；VP 路径上信噪比相同的点系数都是 0.707，状态是 $`0.707\times2-0.707=0.707`$，正好是 $`c=1.414`$ 倍。

**两条路径在匹配的时刻只差一个整体缩放**，所以给定状态后 $`x`$ 和 $`\epsilon`$ 的后验完全相同，$`\hat x`$、$`\hat\epsilon`$ 也相同。

边缘 ODE 的轨迹也只差这个缩放。设 $`x_t`$ 是 A 的一条轨迹，把 $`\tau`$、$`c`$ 都看成 $`t`$ 的函数，对 $`c\,x_t`$ 求导，代入 $`x_t=\alpha^A\hat x+\sigma^A\hat\epsilon`$ 与 $`\dot x_t=\dot\alpha^A\hat x+\dot\sigma^A\hat\epsilon`$，合并成乘积的导数：

```math
\frac{\mathrm d(c\,x_t)}{\mathrm dt}=\dot c\,x_t+c\,\dot x_t=\frac{\mathrm d(c\,\alpha^A)}{\mathrm dt}\,\hat x+\frac{\mathrm d(c\,\sigma^A)}{\mathrm dt}\,\hat\epsilon=\frac{\mathrm d\alpha^B_\tau}{\mathrm dt}\,\hat x+\frac{\mathrm d\sigma^B_\tau}{\mathrm dt}\,\hat\epsilon .
```

右边就是 B 的边缘速度（按 $`t`$ 计时），所以 $`c\,x_t`$ 是 B 的轨迹。两端 $`c=1`$（噪声端 $`\sigma^A=\sigma^B=1`$，数据端 $`\alpha^A=\alpha^B=1`$），起点和终点都重合。由此，在高斯噪声、独立耦合下，所有高斯路径定义了**同一个从噪声到数据的映射**。

从 VP 路径（$`\alpha^2+\sigma^2=1`$）换到直线路径（系数和为 1）：$`c=1/(\alpha+\sigma)`$，对应的直线时间是 $`t=\alpha/(\alpha+\sigma)`$。

![左：直线路径、VP cosine、VP 线性 β 三种日程的数据系数与噪声系数。中：三者的 log SNR 随 t 的变化，直线路径与 cosine 接近，线性 β 日程在大部分时间里信噪比更低。右：把各日程自己的时间换算成 SNR 相同的直线路径时间，cosine 接近对角线，线性 β 明显偏离](../assets/book07-fm-diffusion.png)

于是一个训练好的 VP 噪声预测网络可以直接当作直线路径的速度场来用：

```python
def velocity_from_vp_eps(eps_vp, x_t, t):
    r = (t**2 + (1 - t) ** 2) ** 0.5
    alpha, sigma = t / r, (1 - t) / r              # 同一 SNR 的 VP 系数，alpha² + sigma² = 1
    eps_hat = eps_vp(x_t / r, alpha, sigma)        # VP 坐标下的同一个点：y = x_t / r
    return (x_t - eps_hat) / t                     # §5.3：v = (x_t - ε_hat) / t
```

用解析的 VP 噪声预测代入，它与解析的直线路径速度相差 $`9\times10^{-16}`$。

**那么 FM 与扩散到底差在哪。** 在高斯噪声、独立耦合的设定下，二者学的是同一个后验、生成用的是同一个 ODE。实际的差别有三处，都不在本章展开：

| 差别 | 内容 | 去哪一章 |
| --- | --- | --- |
| 回归哪个量、怎样加权 | $`v`$、$`\hat\epsilon`$、$`\hat x`$ 的损失只差时间权重，但有限容量的网络对权重很敏感 | [08](08-parameterization-weighting.md) |
| 时间怎样采样 | 等价于另一种加权 | [08](08-parameterization-weighting.md) |
| ODE 在哪个坐标下离散化 | 同一条轨迹在不同坐标下曲率不同，同样的步数误差不同 | [09](09-samplers.md) |

关于第三点，代入 $`x_t=t\hat x+(1-t)\hat\epsilon`$ 与 $`v=\hat x-\hat\epsilon`$，直线路径上的一步 Euler 是 $`x_{t+h}=x_t+hv=(t+h)\hat x+(1-t-h)\hat\epsilon`$：保持当前对 $`\hat x`$ 和 $`\hat\epsilon`$ 的估计不变，把系数换成下一时刻的。这正是确定性 DDIM 的更新形式，09 章从这里继续。

Flow matching 真正多出来的自由度是非高斯的源分布和非独立的耦合，§6–§8 讨论它们。连续时间下的系数核对见[阅读卡](../readings/diffusion-flow-bridge.md)。

**推导起点：** $`v=\dot\alpha_t\hat x+\dot\sigma_t\hat\epsilon`$ 与 $`y=\alpha_t\hat x+\sigma_t\hat\epsilon`$ 两个线性方程，加上 $`s=-\hat\epsilon/\sigma_t`$。

## 6. Rectified flow：让轨迹变直

**问题。** 轨迹越弯，ODE 求解器需要的步数越多。§3.6 的例子里一步 Euler 把所有样本送到均值。条件路径明明是直线，能不能让学到的轨迹也是直线？

### 6.1 Rectification：换耦合，不换边缘

§3.5 已经看到，沿边缘 ODE 走一遍，会把独立耦合改写成一个确定性耦合：每个噪声点有唯一的终点。这一小节给这个操作起个名字，并证明它不会让配对变差。下面 $`x_t`$ 是训练用直线上的点，$`z_t`$ 是 ODE 轨迹上的点。

输入一个耦合 $`\pi`$：$`(\epsilon,x)\sim\pi`$，边缘分别是 $`\mathcal N(0,I)`$ 和 $`p_{\mathrm{data}}`$。

1. 用 $`\pi`$ 的直线路径训练速度场，$`v_t(y)=\mathbb E_\pi[x-\epsilon\mid x_t=y]`$。
2. 从 $`z_0=\epsilon`$ 出发解 ODE $`\dot z_t=v_t(z_t)`$，得到 $`z_1`$。
3. 输出新耦合 $`\pi'=\mathrm{Law}(z_0,z_1)`$，即起点与终点的联合分布。

这一步称为 **rectification**，得到的 ODE 是 **rectified flow**。它有三条性质。

**性质一：边缘不变。** $`z_t`$ 与 $`x_t`$ 在每个时刻同分布；特别地 $`z_1\sim p_{\mathrm{data}}`$，$`\pi'`$ 仍是噪声与数据之间的耦合。这就是 §3.3（那里的推导对任意耦合成立）。

**性质二：传输成本不增。** 成本函数 $`c`$ 给一段位移打分（与 §5.4 的比例 $`c`$ 无关）。对任意凸的 $`c`$，例如 $`c(a)=\Vert a\Vert^2`$：

```math
\mathbb E\big[c(z_1-z_0)\big]\le\mathbb E\big[c(x-\epsilon)\big].
```

思路是拿沿途速度当桥梁，一边比位移，一边比原来的直线。分三步。第一步，位移是速度的时间平均，$`z_1-z_0=\int_0^1v_t(z_t)\,\mathrm dt`$；对凸函数，“平均的函数值不超过函数值的平均”（Jensen 不等式，对时间 $`t\in[0,1]`$ 上的均匀分布）：

```math
c(z_1-z_0)=c\Big(\int_0^1v_t(z_t)\,\mathrm dt\Big)\le\int_0^1c\big(v_t(z_t)\big)\,\mathrm dt .
```

第二步，两边取期望。$`z_t`$ 与 $`x_t`$ 同分布（性质一），而 $`c(v_t(\cdot))`$ 只是位置的函数，所以 $`\mathbb E\,c(v_t(z_t))=\mathbb E\,c(v_t(x_t))`$。

第三步，$`v_t(x_t)=\mathbb E[x-\epsilon\mid x_t]`$，再用一次 Jensen（这次是条件期望）：$`c\big(\mathbb E[x-\epsilon\mid x_t]\big)\le\mathbb E\big[c(x-\epsilon)\mid x_t\big]`$。取期望并对 $`t`$ 积分，右边就是 $`\mathbb E[c(x-\epsilon)]`$（它不依赖 $`t`$）。三步连起来即得结论。

**直觉：** 两处 Jensen 对应两种“浪费”。第三步的不等号在条件路径交叉处是严格的：互相交叉的路径在交叉点被平均掉，平均后的速度比原来各自的速度短。第一步的不等号在轨迹弯曲时是严格的：弯路的位移比路程短（严格指 $`c`$ 严格凸的情形）。

**代入数字。** 一维，两端都是 $`\mathcal N(0,1)`$。独立耦合的成本是 $`\mathbb E(x-\epsilon)^2=1+1=2`$。§3.6 取 $`m=0,\ s=1`$，终点是 $`z_1=\epsilon=z_0`$，新成本是 0：来回的运输全部抵消了。

**性质三：不交叉的耦合是不动点。** 如果 $`\pi`$ 的直线互不交叉（每个 $`(y,t)`$ 至多有一条直线经过），后验平均里只有一项，$`v_t(x_t)=x-\epsilon`$。ODE 沿着原来的直线匀速走，$`z_1=x`$，耦合不变。这样的耦合称为**直的**（straight）。对直的耦合，一步 Euler 就是精确解：$`z_0+v_0(z_0)=\epsilon+(x-\epsilon)=x`$。

### 6.2 Reflow：把 rectification 迭代起来

独立耦合的直线大量交叉，所以第一次 rectification 得到的轨迹是弯的（§3.5）。但输出的新耦合 $`(z_0,z_1)`$ 比输入好：ODE 轨迹在时空中不交叉，把交叉的配对解开了。用新耦合再做一次：

```math
(\epsilon,x)\ \xrightarrow{\ \text{训练 + 解 ODE}\ }\ (z_0,z_1)\ \xrightarrow{\ \text{连直线，再训练 + 解 ODE}\ }\ (z_0',z_1')\ \to\cdots
```

这叫 **reflow**。第 $`k`$ 次训练得到的模型称为 $`k`$-rectified flow。新一轮的训练数据是上一轮模型生成的配对，不再用真实数据：

```python
z0 = torch.randn(50_000, 2)                        # 新的源端点
z1 = z0.clone()
with torch.no_grad():
    for k in range(100):                           # 用上一轮的 v_theta 解 ODE，得到终点 z1
        z1 = z1 + v_theta(z1, torch.full((len(z1),), k / 100)) / 100
# 下一轮：从 (z0[i], z1[i]) 里抽 batch（两端用同一个索引 i），
# 代替 §4.4 循环里的 (eps, x)，其余不变。
```

衡量轨迹有多直，用**直度**（straightness）：轨迹上的瞬时速度偏离“起点到终点的弦”多少，

```math
\mathrm{Str}=\int_0^1\mathbb E\big\Vert(z_1-z_0)-v_t(z_t)\big\Vert^2\,\mathrm dt ,
```

$`\mathrm{Str}=0`$ 当且仅当每条轨迹都是匀速直线：被积函数非负，积分为零要求速度 $`\dot z_t=v_t(z_t)`$ 在每个时刻都等于弦 $`z_1-z_0`$。

**一条恒等式把三个量连起来。** 取平方成本。§4.3 说条件速度的平方均值等于 $`C`$ 加上边缘速度的平方均值；对时间平均再做一次同样的方差分解，边缘速度的平方均值等于 $`\mathrm{Str}`$ 加上弦长的平方均值。合起来：

```math
\underbrace{\mathbb E\Vert x-\epsilon\Vert^2}_{\text{原来的成本}}=\underbrace{C}_{\text{交叉}}+\underbrace{\mathrm{Str}}_{\text{弯曲}}+\underbrace{\mathbb E\Vert z_1-z_0\Vert^2}_{\text{新的成本}} .
```

$`C`$ 和 $`\mathrm{Str}`$ 就是性质二里两种“浪费”的数值。上面 $`\mathcal N(0,1)`$ 到 $`\mathcal N(0,1)`$ 的例子是 $`2=1.57+0.43+0`$。

![左：独立耦合训练出的第 1 轮模型，ODE 轨迹先聚拢再拐向各个模式，明显弯曲。中：reflow 一次后的模型，轨迹接近直线。右：只走一步 Euler 时，第 1 轮模型的样本全部落在原点附近，reflow 后的样本大多落在八个模式上](../assets/book07-reflow.png)

八高斯上的实测（三个模型同一网络、同样 4000 次更新；命令 `scripts/figures/book07_reflow_ot.py`，单线程 CPU，固定种子，4096 个评估样本）：

| | 第 1 轮（独立耦合） | reflow 一次 |
| --- | --- | --- |
| 直度 $`\mathrm{Str}`$ | 1.43 | 0.004 |
| 生成配对的成本 $`\mathbb E\Vert z_1-z_0\Vert^2`$ | 0.96 | 0.94 |
| 1 步 Euler，落在模式 $`3\sigma`$ 内的比例 | 0.0% | 70.9% |
| 4 步 | 65.1% | 79.0% |
| 100 步 | 90.7% | 84.7% |

读这张表：

- 独立耦合的成本是 $`\mathbb E\Vert x-\epsilon\Vert^2=\mathbb E\Vert x\Vert^2+\mathbb E\Vert\epsilon\Vert^2\approx4+2=6`$。一次 rectification 把它降到 0.96，大部分成本下降发生在第一轮。用恒等式核对：交叉项 $`C\approx3.5`$（解析速度场的蒙特卡洛估计），$`3.5+1.43+0.96\approx5.9`$，与 6 的小差距来自拟合与抽样误差。
- 第 1 轮模型一步 Euler 的结果是 0%：样本全在原点附近（右图红点），正是 §3.6 算出的“落在数据均值上”。reflow 一次后，一步就有 71%。
- **100 步时 reflow 反而更差**（84.7% 对 90.7%）。第 2 轮模型学的是第 1 轮模型的输出分布，第 1 轮的拟合误差和 ODE 离散误差被继承下来，再叠加自己的误差。

### 6.3 Reflow 做了什么、没做什么

**它拉直轨迹。** 一维时一次 rectification 就到达不动点，理由分两步。ODE 轨迹在时空图上不交叉，所以两个粒子的上下顺序始终不变：$`z_0\lt z_0'`$ 推出 $`z_1\lt z_1'`$。把这样的配对连成直线，两条直线的间距 $`(1-t)(z_0'-z_0)+t(z_1'-z_1)`$ 始终为正，直线也不交叉，耦合就是直的。高维时 ODE 轨迹不交叉不保证它们的弦不交叉，需要迭代；论文证明 $`K`$ 轮中最好的一轮直度为 $`O(1/K)`$。实践中一次 reflow 已经拿到大部分收益。

**它不保证最优传输。** 直的耦合只要求直线互不交叉，不要求总成本最小。例子：二维里 $`x=J\epsilon`$，$`J`$ 是 90° 旋转，例如 $`(1,0)`$ 配 $`(0,1)`$。直线互不交叉、匀速，是 rectification 的不动点。每对的成本是 $`2\Vert\epsilon\Vert^2`$，平均为 4；而两端都是 $`\mathcal N(0,I)`$，恒等配对的成本为 0。推导与数值核对见[阅读卡](../readings/reflow-coupling.md)。

**它有成本。** 每轮要用完整的多步 ODE 生成大量配对（上面用了 5 万对、每对 100 次网络调用），并且误差逐轮累积。

**它与蒸馏的分工。** reflow 换的是耦合，网络仍然学瞬时速度。蒸馏让网络直接学“从起点跳到终点”。Rectified Flow 论文先 reflow 把轨迹拉直，再蒸馏成一步；轨迹越直，这个跳跃越容易学。蒸馏在 [15 章](15-trajectory-distillation.md)。

**术语（2024 年的用法）。** 大规模文生图模型里说的“rectified flow”通常只指“直线路径 + 速度预测、训练一次”，不做 reflow。SD3（2024，[2403.03206](https://arxiv.org/abs/2403.03206)）就是这样，少步版本靠蒸馏得到（15、16 章）。

**推导起点：** $`z_1-z_0=\int_0^1v_t(z_t)\,\mathrm dt`$，对时间平均和条件期望各用一次 Jensen。

## 7. 耦合：minibatch 最优传输

**问题。** reflow 要先训练一个模型、再生成配对。能不能在第一轮训练时就用更好的耦合？

### 7.1 最优传输耦合的直线不交叉

在所有边缘正确的耦合里，使 $`\mathbb E_\pi\Vert x-\epsilon\Vert^2`$ 最小的那个叫**最优传输耦合**（optimal transport, OT），记作 $`\pi^*`$。我们想证明它的直线互不交叉，这样网络在每个位置只收到一种标签。证明分两步。

第一步，最优耦合里任取两对 $`(\epsilon,x)`$ 与 $`(\epsilon',x')`$，交换配对不能更省，否则它就不是最优：

```math
\Vert x-\epsilon\Vert^2+\Vert x'-\epsilon'\Vert^2\le\Vert x'-\epsilon\Vert^2+\Vert x-\epsilon'\Vert^2 .
```

展开平方，两边的 $`\Vert x\Vert^2`$、$`\Vert x'\Vert^2`$、$`\Vert\epsilon\Vert^2`$、$`\Vert\epsilon'\Vert^2`$ 相消，剩下 $`-2(x\cdot\epsilon+x'\cdot\epsilon')\le-2(x'\cdot\epsilon+x\cdot\epsilon')`$，移项并因式分解：

```math
(\epsilon-\epsilon')\cdot(x-x')\ge0 .
```

第二步，假设两条直线在某个 $`t\in(0,1)`$ 相交：$`(1-t)\epsilon+tx=(1-t)\epsilon'+tx'`$，即 $`(1-t)(\epsilon-\epsilon')=-t(x-x')`$。两边与 $`x-x'`$ 做内积：

```math
(\epsilon-\epsilon')\cdot(x-x')=-\frac{t}{1-t}\,\Vert x-x'\Vert^2 ,
```

除非 $`x=x'`$（此时由相交条件 $`\epsilon=\epsilon'`$，两对是同一对），右边为负，与第一步矛盾。

**直觉与数字：** 两条线交叉时，把终点对调总代价一定更小。一维取噪声 0 和 1，数据 3 和 2。配成 $`0\to3,\ 1\to2`$，两条线在 $`t=0.5`$ 相交于 1.5，总成本是 $`9+1=10`$；对调成 $`0\to2,\ 1\to3`$，不再相交，总成本是 $`4+4=8`$。

所以用 $`\pi^*`$ 训练时：每个 $`(y,t)`$ 只有一条直线经过，$`v=x-\epsilon`$，损失下限 $`C=0`$，ODE 轨迹是匀速直线，一步 Euler 精确（§6.1 性质三）。

### 7.2 Minibatch 近似

全局的 $`\pi^*`$ 算不出来。**Minibatch OT** 在每个 batch 内部解一个小的配对问题：抽 $`B`$ 个噪声、$`B`$ 个数据，找排列 $`\rho`$ 使 $`\sum_i\Vert x_{\rho(i)}-\epsilon_i\Vert^2`$ 最小，然后照常训练。$`B`$ 很小时可以直接枚举全部 $`B!`$ 个排列，代码就是定义本身：

```python
import itertools, torch
cost = torch.cdist(eps, x).pow(2)                                   # cost[i, j] = |ε_i - x_j|²
perms = torch.tensor(list(itertools.permutations(range(len(x)))))   # 全部 B! 个排列，B ≤ 8 时可枚举
rho = perms[cost[torch.arange(len(x)), perms].sum(1).argmin()]      # ρ = argmin Σ_i cost[i, ρ(i)]
x = x[rho]                                                          # 配对后照常构造 x_t 与目标 x - ε
```

$`B`$ 为几十到几百时换成 Hungarian 算法，复杂度 $`O(B^3)`$，得到同一个最优排列。本章的图和表用 `scripts/figures/book07_common.py` 里三十行的 NumPy 实现 `assignment(cost)`，在 64 个样本的组内求解。

**为什么仍然正确。** 重新配对只改变“谁配谁”，不改变这个 batch 里有哪些噪声、哪些数据。所以 batch 配对诱导的耦合 $`\pi_B`$ 的两个边缘仍是 $`\mathcal N(0,I)`$ 和 $`p_{\mathrm{data}}`$。§3.3 对任何耦合成立，所以学到的边缘速度仍然把噪声运到数据；变的只是中间的路径和轨迹的形状。

![左：一个 batch 的 64 对独立配对，连线互相交叉。中：同一个 batch 用最优配对重新连线，每个噪声点连到附近的模式，几乎没有交叉。右：用 OT 配对训练出的模型的 ODE 轨迹，比独立耦合的轨迹直得多](../assets/book07-coupling.png)

八高斯上，同样的网络和训练预算（batch 256，OT 在 64 个样本的组内求解）：

| | 独立耦合 | minibatch OT | reflow 一次 |
| --- | --- | --- | --- |
| 训练配对的 batch 平均 $`\Vert x-\epsilon\Vert^2`$ | 6.1 | 1.1 | — |
| 直度 $`\mathrm{Str}`$ | 1.43 | 0.041 | 0.004 |
| 1 步 Euler，$`3\sigma`$ 内比例 | 0.0% | 39.5% | 70.9% |
| 2 步 | 3.1% | 72.3% | 75.0% |
| 8 步 | 82.3% | 85.9% | 82.1% |
| 100 步 | 90.7% | 88.6% | 84.7% |
| 100 步 energy distance（越低越好） | 0.0067 | 0.0036 | 0.0071 |

![左：三种耦合训练的模型在 1 到 100 步 Euler 下落在模式 3σ 内的比例，独立耦合在 1、2 步时接近 0，minibatch OT 与 reflow 在少步时高得多，100 步时三者接近。右：energy distance，minibatch OT 在 2 步以上最低](../assets/book07-nfe.png)

少步时，更直的轨迹优势明显；步数足够时，三者的差别来自拟合误差而不是轨迹形状。这是二维玩具上的单种子结果，用来说明机制。

### 7.3 取舍

- **与 reflow 相比：** 不需要先训练模型再生成配对，不继承上一轮的误差；但只是 $`\pi^*`$ 的近似，轨迹不如 reflow 直（$`\mathrm{Str}`$ 为 0.041 对 0.004）。
- **Batch 大小。** $`B\to\infty`$ 时 $`\pi_B\to\pi^*`$。精确配对的代价是 $`O(B^3)`$，在几百的 batch 上相对网络前向可以忽略。高维数据里随机点两两之间的距离几乎相等，小 batch 的最优配对接近随机配对，收益随维度升高而缩小。
- **条件生成。** 配对让 $`\epsilon`$ 依赖 $`x`$，而 $`x`$ 与条件 $`c`$（类别、文本）相关，于是训练时“给定 $`c`$ 的噪声分布”不再是 $`\mathcal N(0,I)`$；采样时却从 $`\mathcal N(0,I)`$ 出发。这个失配使 minibatch OT 不能直接套到条件生成上。Cheng & Schwing（2025，[2503.10636](https://arxiv.org/abs/2503.10636)）分析了这个失配，做法是在配对成本里加一项条件之间的距离，让配对只在条件相近的样本之间发生。

**推导起点：** 最优耦合里交换两对的终点不能更省 ⇒ $`(\epsilon-\epsilon')\cdot(x-x')\ge0`$；再假设两条直线相交。

## 8. Stochastic interpolants：统一视角

到这里出现了三个可以独立选择的东西：**路径**（直线，或一般的 $`\alpha_t,\sigma_t`$）、**耦合**（独立、reflow、OT）、以及**采样时用 ODE 还是 SDE**。Stochastic interpolants 把它们放进一个框架。

### 8.1 Interpolant

两端可以是任意两个分布。源端样本仍记作 $`\epsilon`$（这一节里它不必是高斯），目标端样本是 $`x`$，$`(\epsilon,x)\sim\pi`$ 是任意耦合。**Stochastic interpolant** 是

```math
x_t=I(t,\epsilon,x)+\gamma_t\,z,\qquad z\sim\mathcal N(0,I)\ \text{与}\ (\epsilon,x)\ \text{独立},
```

其中 $`I(0,\epsilon,x)=\epsilon`$，$`I(1,\epsilon,x)=x`$，$`\gamma_0=\gamma_1=0`$。$`I`$ 规定怎样在两端之间插值；$`\gamma_tz`$ 在中途加入额外的噪声，两端消失；这里的 $`z`$ 是新抽的噪声，与 §6 的轨迹 $`z_t`$ 无关。例如 $`\gamma_t=\sqrt{t(1-t)}`$，中点处在直线上再加标准差 0.5 的抖动。本章前面的设定是它的特例：$`\epsilon`$ 取高斯，$`I=(1-t)\epsilon+tx`$，$`\gamma\equiv0`$。

它的速度场与本章完全一致：$`v_t(y)=\mathbb E[\dot x_t\mid x_t=y]`$（论文记作 $`b`$）满足连续性方程（§3.3 的推导原样适用），用平方回归学习（§4.2）。

### 8.2 推导：同一条路径，一族采样器

训练只学到一个速度场。这一小节说明，采样时可以自由选择加多少噪声，结果的分布不变。

**结论。** 设 $`v_t`$ 生成 $`p_t`$，$`s=\nabla\log p_t`$。对任意噪声强度 $`\kappa_t\ge0`$，SDE

```math
\mathrm dx_t=\big[v_t(x_t)+\kappa_t\,s(x_t,t)\big]\,\mathrm dt+\sqrt{2\kappa_t}\,\mathrm dW_t,\qquad x_t\big|_{t=0}\sim p_0
```

在每个时刻的边缘分布都是 $`p_t`$。

**推导。** 06 章的 Fokker–Planck 方程说，SDE $`\mathrm dx=a\,\mathrm dt+\sqrt{2\kappa}\,\mathrm dW`$ 的密度满足 $`\partial_tp=-\nabla\cdot(pa)+\kappa\,\Delta p`$：漂移项就是连续性方程，扩散项多出一个 Laplace 算子 $`\Delta=\nabla\cdot\nabla`$。把 $`a=v+\kappa s`$ 代入，检验 $`p_t`$ 是不是解：

```math
\begin{aligned}
-\nabla\cdot\big(p_t(v+\kappa s)\big)+\kappa\,\Delta p_t&=-\nabla\cdot(p_tv)-\kappa\,\nabla\cdot\big(p_t\nabla\log p_t\big)+\kappa\,\Delta p_t\\ &=-\nabla\cdot(p_tv)-\kappa\,\nabla\cdot\nabla p_t+\kappa\,\Delta p_t\\ &=-\nabla\cdot(p_tv)=\partial_tp_t .
\end{aligned}
```

第二行用了 $`p\nabla\log p=\nabla p`$；最后一个等号是 $`v`$ 满足的连续性方程。

**直觉：** 噪声把粒子往外扩散，沿 score 方向的额外漂移把它们往高密度处拉回来，两者对密度的影响恰好抵消。这一对“噪声 + score 漂移”就是 04 章的 Langevin 动力学，它保持 $`p_t`$ 不变；叠加在运输 $`v`$ 上，边缘路径不变。

**代入数字。** 取 $`p_t=\mathcal N(0,1)`$、$`v=0`$、$`\kappa=1`$，score 是 $`-x`$，走一小步 $`\mathrm dt=0.01`$。漂移把 $`x`$ 变成 $`0.99x`$，方差降到 0.980；噪声的方差是 $`2\kappa\,\mathrm dt=0.02`$，把它补回 1.000。每个粒子都动了，分布没变。

$`\kappa_t`$ 的几种取法：

- $`\kappa_t=0`$：flow matching 的 ODE。
- 高斯路径、$`\kappa_t=\tfrac12g^2`$（$`g`$ 是 06 章的扩散系数）：扩散模型的反向时间 SDE。概率流 ODE 与反向 SDE 的漂移正好差 $`\tfrac12g^2s`$。
- 其他 $`\kappa_t`$：介于两者之间或噪声更强的采样器。06 章 §5.3 用随机性参数 $`\eta`$ 写同一族，对应 $`\kappa_t=\tfrac12\eta^2g^2`$。

对高斯源、独立耦合，score 可以由 $`v`$ 换算（§5.3），所以**一个速度网络给出一整族采样器**，$`\kappa_t`$ 在采样时再选。取 $`\kappa_t=c\,(1-t)`$，则 $`\kappa_ts=-c\,\hat\epsilon`$，没有除以零的地方：

```python
for k in range(steps):
    t, dt = k / steps, 1 / steps
    v = marginal_velocity(x, t, means, std)        # 解析的 v；实际使用时换成 v_theta
    eps_hat = x - t * v                            # §5.3
    # dx = (v + κ s) dt + sqrt(2 κ) dW，κ_t = c (1 - t)，所以 κ s = -c ε_hat
    x = x + (v - c * eps_hat) * dt + np.sqrt(2 * c * (1 - t) * dt) * rng.normal(size=x.shape)
```

在一维三成分混合（均值 0.133、方差 1.626）上取 $`c=0,1,3`$，10 万个样本、500 步，终点的均值分别为 0.127、0.133、0.140，方差为 1.615、1.622、1.619：三个采样器到达同一个分布。

**取舍。** SDE 的噪声能修正前面步骤累积的误差，代价是需要更多步；ODE 是确定性的，适合少步求解，并且给出噪声到样本的一一映射（15 章蒸馏的对象）。具体的求解器在 [09 章](09-samplers.md)。源分布不是高斯时（例如图像到图像），score 不能从 $`v`$ 换算，需要 $`\gamma_t>0`$ 并另学一个去噪器 $`\mathbb E[z\mid x_t]`$，score 为 $`-\mathbb E[z\mid x_t]/\gamma_t`$。

### 8.3 一张表看全章

| 方法 | 源分布 | 耦合 | 路径 | 采样 |
| --- | --- | --- | --- | --- |
| 扩散（04–06 章） | 高斯 | 独立 | VP / VE 高斯路径 | SDE 或概率流 ODE |
| Flow Matching | 高斯 | 独立 | 任意高斯路径，推荐直线 | ODE |
| Rectified Flow | 任意 | 独立，再用 reflow 更新 | 直线 | ODE |
| Minibatch OT-CFM | 任意 | batch 内最优配对 | 直线 | ODE |
| Stochastic Interpolants | 任意 | 任意 | $`I(t,\epsilon,x)+\gamma_tz`$ | 任意 $`\kappa_t`$ 的 SDE / ODE |

读一篇新的 flow 类论文时，先问它改的是这张表的哪一列。

**推导起点：** Fokker–Planck 方程 $`\partial_tp=-\nabla\cdot(pa)+\kappa\Delta p`$，代入 $`a=v+\kappa\nabla\log p`$。

## 9. 论文谱系与阅读指引

### 9.1 谱系

**前史。** 连续归一化流（Neural ODE 2018、FFJORD 2018，见 02 章）学一个 ODE，但用最大似然训练，训练中要解 ODE，规模上不去。Score SDE（2020，06 章）发现扩散模型里藏着一个确定性的概率流 ODE，并且训练不需要解它。留下的问题：能不能绕开 SDE，直接、免模拟地训练任意路径的 ODE？2022 年 9–10 月，三篇论文独立给出了同一个答案。

| 时间 | 论文 | 分级 | 面对的问题 | 关键想法 | 关键公式（本章记号） | 留下的问题 |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-09 | Liu, Gong, Liu, *Flow Straight and Fast: Rectified Flow*（[2209.03003](https://arxiv.org/abs/2209.03003)） | 必读 | 两个分布之间的运输（生成与图像翻译），希望轨迹直、步数少 | 回归直线插值的速度；rectification 保持边缘、不增凸成本；reflow 迭代拉直，再蒸馏成一步 | $`\min_v\int_0^1\mathbb E\Vert(x-\epsilon)-v_t(x_t)\Vert^2\mathrm dt`$；直度 $`\mathrm{Str}`$ | reflow 的成本与误差累积；直 ≠ 最优传输 |
| 2022-09 | Albergo, Vanden-Eijnden, *Building Normalizing Flows with Stochastic Interpolants*（[2209.15571](https://arxiv.org/abs/2209.15571)） | 应读 | 在任意两个密度之间建立免模拟训练的连续流 | interpolant $`x_t=I_t(\epsilon,x)`$ 的速度是条件期望，用二次目标学习 | $`v_t=\mathbb E[\partial_tI_t\mid x_t]`$ | 只有 ODE；与扩散的 SDE 是什么关系 |
| 2022-10 | Lipman et al., *Flow Matching for Generative Modeling*（[2210.02747](https://arxiv.org/abs/2210.02747)） | 必读 | 免模拟地训练连续归一化流，并且不局限于扩散路径 | 条件路径与条件速度；边缘速度是后验平均；CFM 与 FM 梯度相同；高斯条件路径的一般公式，直线路径优于扩散路径 | $`L_{\mathrm{CFM}}`$；$`v_t(y)=\int v_t(y\mid x)\,p(x\mid x_t=y)\,\mathrm dx`$ | 独立耦合下轨迹仍弯；参数化与加权怎么选 |
| 2023-02 | Tong et al., *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*（[2302.00482](https://arxiv.org/abs/2302.00482)） | 应读 | 独立耦合使目标方差大、轨迹弯 | 把条件变量推广为端点对 $`(\epsilon,x)`$，耦合可任选；用 batch 内 OT 配对 | $`(\epsilon,x)\sim\pi^*_B`$（batch 内 OT 耦合），条件速度 $`x-\epsilon`$ | batch OT 的偏差；高维与条件生成下的效果 |
| 2023-03 | Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions*（[2303.08797](https://arxiv.org/abs/2303.08797)） | 应读 | 流与扩散各自的理论能否统一 | interpolant 加入潜噪声 $`\gamma_tz`$；速度与 score 各用一个二次目标；同一路径上任意扩散强度的 SDE | $`\mathrm dx=(v_t+\kappa s)\mathrm dt+\sqrt{2\kappa}\,\mathrm dW`$ | 路径、耦合、$`\kappa`$ 怎样选最好 |
| 2023-04 | Pooladian et al., *Multisample Flow Matching*（[2304.14772](https://arxiv.org/abs/2304.14772)） | 了解 | 同上（与 OT-CFM 同期） | minibatch 耦合保持边缘，降低梯度方差、拉直轨迹 | — | 同上 |
| 2024-12 | Lipman et al., *Flow Matching Guide and Code*（[2412.06264](https://arxiv.org/abs/2412.06264)） | 应读 | 两年间的变体需要统一的讲法和参考实现 | 统一记号的教程，覆盖连续、离散与流形上的 flow matching，附 PyTorch 库 | — | — |

**之后的走向（前沿，截至 2024 年）。** 直线路径加速度预测成为大规模图像与视频模型的默认训练目标，时间采样与加权的设计见 08 章（SD3，[2403.03206](https://arxiv.org/abs/2403.03206)）；同一网络上系统比较路径、预测目标与 ODE/SDE 采样的是 SiT（[2401.08740](https://arxiv.org/abs/2401.08740)）；把 reflow 与蒸馏用到文生图的是 InstaFlow（[2309.06380](https://arxiv.org/abs/2309.06380)，15 章）。

### 9.2 必读：Flow Matching（2210.02747）

**记号对照。** 时间方向与本章相同（0 是噪声，1 是数据）。

| 论文 | 本章 |
| --- | --- |
| $`x_0\sim p(x_0)=\mathcal N(0,I)`$ | $`\epsilon`$ |
| $`x_1\sim q(x_1)`$ | $`x\sim p_{\mathrm{data}}`$ |
| $`\psi_t(x_0)`$（条件流） | $`x_t`$ |
| $`p_t(x\mid x_1)`$，$`\mu_t(x_1)`$，$`\sigma_t(x_1)`$ | 条件路径 $`\mathcal N(\alpha_tx,\sigma_t^2I)`$，$`\mu_t=\alpha_tx`$ |
| $`u_t(x\mid x_1)`$ | 条件速度 $`v_t(y\mid x)`$，直线路径为 $`(x-y)/(1-t)`$ |
| $`u_t(x)`$ | 边缘速度 $`v_t(y)`$ |
| $`v_t(x)`$（带参数 $`\theta`$） | 网络 $`v_\theta(x_t,t)`$ |
| $`\sigma_{\min}`$ | 本章取 0 |

最容易看错的两处：论文的 $`u`$ 是目标速度、$`v`$ 是网络；论文的 $`x`$ 是位置（本章的 $`y`$）。

**阅读顺序。**

1. **§2**（式 1–4）：连续归一化流的记号。已读 02 章可以扫过。
2. **§3 开头与 §3.1**：式 (5) 是 FM 目标；式 (6) 边缘路径，式 (8) 边缘速度，定理 1 说它生成边缘路径，对应本章 §3。论文的证明（附录 A）直接对密度验证连续性方程（附录 B 式 26）；本章用测试函数的写法，结论相同。
3. **§3.2**：式 (9) CFM 目标，定理 2 说两者梯度相同，对应本章 §4.2。论文的证明把交叉项写成积分再交换次序，与本章的全期望公式是同一步。
4. **§4**：式 (10)–(11) 高斯条件路径及其条件流，式 (14) 把 CFM 写成对噪声（论文的 $`x_0`$，本章的 $`\epsilon`$）的期望，定理 3 的式 (15) 是一般高斯路径的条件速度 $`u_t(x\mid x_1)=\tfrac{\sigma_t'(x_1)}{\sigma_t(x_1)}\big(x-\mu_t(x_1)\big)+\mu_t'(x_1)`$。把 $`\mu_t=tx_1,\ \sigma_t=1-t`$ 代入得 $`\tfrac{-1}{1-t}(x-tx_1)+x_1=\tfrac{x_1-x}{1-t}`$，就是本章的 $`v_t(y\mid x)=(x-y)/(1-t)`$。
5. **§4.1**：Example I 把 VE、VP 扩散路径写成条件速度（式 16–19），对应本章 §5；Example II 是直线路径（式 20–23），式 (23) 就是本章 §4.1 的损失。

**可以先跳过：** §6 的实验细节；附录 C（似然计算，02 章已讲）；附录 D（扩散路径条件速度的推导）。

**一个容易误读的名字。** 论文把直线路径叫“OT 路径”，指的是**条件**路径 $`\mathcal N(0,I)\to\mathcal N(x_1,\sigma_{\min}^2I)`$（论文记号，$`x_1`$ 是一个数据点）是这两个高斯之间的最优传输位移。它不表示边缘 ODE 是噪声到数据的最优传输：独立耦合下边缘轨迹是弯的（本章 §3.5、§3.6）。

### 9.3 必读：Rectified Flow（2209.03003）

**记号对照。** 时间方向与本章相同。

| 论文 | 本章 |
| --- | --- |
| $`X_0\sim\pi_0`$，$`X_1\sim\pi_1`$ | $`\epsilon`$，$`x`$（论文允许 $`\pi_0`$ 是任意分布） |
| $`X_t=tX_1+(1-t)X_0`$ | $`x_t`$ |
| $`v^X(x,t)=\mathbb E[X_1-X_0\mid X_t=x]`$ | $`v_t(y)`$ |
| $`S(Z)`$ | 直度 $`\mathrm{Str}`$（本书的 $`S`$ 是信噪比） |
| $`Z_t`$，$`(Z_0,Z_1)`$ | ODE 的解 $`z_t`$，rectified 耦合 |
| $`Z^k`$（$`k`$-rectified flow） | 第 $`k`$ 轮模型 |

**阅读顺序。**

1. **§2.1**：式 (1) 是训练目标，Algorithm 1 把训练、采样、reflow、蒸馏写在一个框里。先读这一页。
2. **§2.2**：式 (2) 最优速度是条件期望，式 (3) 直度（论文记作 $`S(Z)`$，本章写 $`\mathrm{Str}`$）；配合该节的示意图看“交叉被解开”。
3. **§3.1**：定义 3.1、3.2（什么样的过程可以 rectify），定理 3.3 边缘保持。它的证明（式 10）就是本章 §3.3 的测试函数推导，可以对照着读。
4. **§3.2**：定理 3.5 凸成本不增，对应本章 §6.1 性质二，证明同样是两次 Jensen。
5. **§3.3–§3.4**：定理 3.6 给出“直的耦合”的等价刻画，定理 3.7 是直度的 $`O(1/K)`$ 界；§3.4 讨论直与最优的区别，一维情形（引理 3.9、定理 3.10）正是本章 §6.3 的单调性论证。

**可以先跳过：** §2.3 的非线性扩展与 §3.5（把概率流 ODE 看成弯曲插值的 rectified flow，命题 3.11；本章 §5 用另一种方式讲了同一件事）；§5 的实验。

### 9.4 应读论文怎么读

- **OT-CFM（2302.00482）。** 读 §3：§3.1 把条件变量一般化为 $`z`$（式 8–10），§3.2.2 是独立耦合（式 14–15），§3.2.3 是 OT 耦合（式 17）。记号：论文的 $`x_0`$ 是源（本章的 $`\epsilon`$）、$`x_1`$ 是目标（本章的 $`x`$），条件路径带一个小方差 $`\sigma^2`$。§3.2.4 的 Schrödinger bridge 版本可以先跳过。
- **Stochastic Interpolants（2303.08797）。** 篇幅很长，读 §2.1–§2.3：定义 2.1（interpolant，式 2.1），定理 2.6（输运方程与速度 $`b`$，式 2.9–2.10），定理 2.8（score 与潜噪声的关系，式 2.14），推论 2.10（带扩散系数 $`\epsilon(t)`$ 的 Fokker–Planck 方程），推论 2.18（ODE 与正反向 SDE）。记号：论文的 $`x_0,x_1`$ 是本章的 $`\epsilon,x`$，$`b`$ 是本章的 $`v_t`$，$`\rho`$ 是 $`p_t`$，$`\epsilon(t)`$ 是本章的 $`\kappa_t`$（本章的 $`\epsilon`$ 是噪声样本，不要混淆），$`\gamma(t)z`$ 是潜噪声项。§5 把扩散、去噪方法与 rectified flow 写成特例。
- **Building Normalizing Flows with Stochastic Interpolants（2209.15571）。** 上一篇的前身，只有 ODE。它与 Flow Matching、Rectified Flow 同期独立提出同一类目标，读摘要与 §2 的目标函数就够了。
- **Flow Matching Guide and Code（2412.06264）。** 当作参考手册：开头的速览与“Flow Matching”一章对应本章 §2–§5，记号是 $`X_0`$ 源、$`X_1`$ 数据、$`X_t=\alpha_tX_1+\sigma_tX_0`$。离散与流形部分到 19 章再读。

## 10. 练习

**练习 1（推导）。** 噪声 $`\mathcal N(0,1)`$，数据是单个点 $`x=m`$。写出边缘速度场，解出 ODE 轨迹，说明轨迹是不是直线。

<details><summary>提示与答案</summary>

提示：只有一个数据点时，后验没有不确定性。

答案：每个位置只有一条条件路径经过，所以

$`v_t(y)=(m-y)/(1-t)`$。

分离变量：$`\tfrac{\mathrm d}{\mathrm dt}\big[(m-x_t)/(1-t)\big]=\big[-\dot x_t(1-t)+(m-x_t)\big]/(1-t)^2=0`$，所以 $`(m-x_t)/(1-t)`$ 等于初值 $`m-\epsilon`$，解为 $`x_t=(1-t)\epsilon+tm`$，是匀速直线，也可以由 §3.6 取 $`s=0`$ 得到（此时 $`\sqrt{q_t}=1-t`$）。数据只有一个点时条件路径不交叉，耦合是直的；弯曲来自多个数据点的条件路径交叉。

</details>

**练习 2（反事实）。** 把路径写成 $`x_t=(1-t)x+t\epsilon`$，回归目标仍写 $`x-\epsilon`$，采样仍从 $`t=0`$ 积到 $`t=1`$。损失会下降吗？采样得到什么？

<details><summary>提示与答案</summary>

提示：对新路径求导，看真实的条件速度是什么。

答案：新路径的导数是 $`\epsilon-x`$，目标的符号反了。损失照样下降，因为网络仍在拟合一个确定的条件期望，学到的是

$`-\mathbb E[\dot x_t\mid x_t]`$。

采样时从高斯噪声出发，但这条路径在 $`t=0`$ 的边缘是数据分布，起点分布就不对；即使起点正确，速度也指向反方向。损失下降不说明路径、目标和采样方向互相一致，要分别核对两端和导数。正确的噪声方向写法是目标也改成 $`\epsilon-x`$，并从 $`t=1`$ 积到 $`t=0`$（§4.1 的对照）。

</details>

**练习 3（反事实）。** 把 CFM 的平方损失换成 L1 损失。在 §3.4 的一维两点例子里，$`(y,t)=(0.35,0.45)`$ 处网络的最优输出是多少？这个场还能生成边缘路径吗？

<details><summary>提示与答案</summary>

提示：L1 损失的最优预测是条件中位数。

答案：条件速度以 0.83 的概率取 $`+2.09`$，以 0.17 的概率取 $`-3.36`$，中位数是 $`+2.09`$，而条件均值是 $`1.14`$。§3.3 的推导在第二步需要的正是条件均值：只有它能让

$`\mathbb E[\nabla\varphi(x_t)\cdot(x-\epsilon)]=\mathbb E[\nabla\varphi(x_t)\cdot v_t(x_t)]`$

对所有测试函数成立。中位数场不满足连续性方程，沿它积分得不到 $`p_t`$。平方损失在这里是推导的一部分，不是随手的选择。

</details>

**练习 4（诊断）。** 同事报告：“flow matching 的训练损失从 3 降到 1.8 就不动了，换更大的网络、训练更久也一样，是不是没收敛？”怎样判断？

<details><summary>提示与答案</summary>

提示：§4.3。

答案：CFM 损失有下限 $`C`$，等于条件速度围绕后验平均的方差，与网络无关。高斯到高斯（$`m`$ 任意，$`s=1`$）时，每个坐标上 $`\mathrm{Var}(x-\epsilon)=2`$、$`\mathrm{Cov}(x-\epsilon,x_t)=t-(1-t)=2t-1`$，联合高斯的条件方差是 $`\mathrm{Var}(A)-\mathrm{Cov}(A,B)^2/\mathrm{Var}(B)`$，所以

$`\mathrm{Var}(x-\epsilon\mid x_t)=2-\dfrac{(2t-1)^2}{q_t}=\dfrac{2q_t-(2t-1)^2}{q_t}=\dfrac1{q_t}`$，

最后一步用了 $`2q_t=4t^2-4t+2`$。它在 $`t=1/2`$ 时等于 2，对 $`t`$ 平均是 $`\pi/2\approx1.57`$。判断是否收敛要看生成样本的指标，或者在能算出 $`v`$ 的玩具问题上直接比较 $`v_\theta`$ 与 $`v`$；也可以固定一批 $`(x_t,t)`$，看网络输出是否还在变化。

</details>

**练习 5（诊断）。** reflow 一次之后，1 步采样的质量大幅提高，100 步采样的质量却下降了。原因是什么？有哪些补救办法？

<details><summary>提示与答案</summary>

提示：第 2 轮模型的训练目标分布是什么？

答案：第 2 轮的“数据”是第 1 轮模型用有限步 ODE 生成的 $`z_1`$，它的分布已经带有第 1 轮的拟合误差与离散误差；第 2 轮再叠加自己的拟合误差。多步采样时轨迹形状不再是瓶颈，累积的分布误差就显现出来（§6.2 的表：90.7% 降到 84.7%）。补救：生成配对时用更准的求解器和更多步；第 1 轮训练得更充分；只 reflow 一次；或者改用不依赖生成配对的方法（minibatch OT，或 15 章的蒸馏）。

</details>

**练习 6（推导）。** 证明直线路径上 CFM 损失也可以写成对 $`\hat x`$ 误差的加权：$`\Vert v_\theta-(x-\epsilon)\Vert^2=\Vert x_\theta-x\Vert^2/(1-t)^2`$，其中 $`x_\theta=x_t+(1-t)v_\theta`$ 是由速度网络换算出的数据预测。与 §5.3 的 $`1/t^2`$ 加权对比，说明速度损失在两端分别强调什么。

<details><summary>提示与答案</summary>

提示：固定 $`x_t`$，把 $`\epsilon`$ 用 $`x_t`$ 和 $`x`$ 表示。

答案：由 $`\epsilon=(x_t-tx)/(1-t)`$ 得

$`x-\epsilon=(x-x_t)/(1-t)`$，

而 $`v_\theta=(x_\theta-x_t)/(1-t)`$，相减即得。同一个速度损失，写成噪声误差时权重是 $`1/t^2`$，在噪声端（$`t\to0`$）很大；写成数据误差时权重是 $`1/(1-t)^2`$，在数据端（$`t\to1`$）很大。速度预测在两端都不退化。由 $`v=\hat x-\hat\epsilon`$：噪声端 $`x_t\approx\epsilon`$，噪声已知，网络要猜的是数据，$`v\approx\mathbb E[x]-x_t`$；数据端 $`x_t\approx x`$，数据已知，网络要猜的是噪声，$`v\approx x_t-\hat\epsilon`$。08 章用信噪比把这类权重统一起来。

</details>

**练习 7（推导）。** 用 §8.2 的结论验证一个平稳例子：$`p_t=\mathcal N(0,1)`$ 对所有 $`t`$ 成立，$`v=0`$。写出 SDE，并说明它为什么保持 $`\mathcal N(0,1)`$。

<details><summary>提示与答案</summary>

提示：标准高斯的 score 是 $`-y`$。

答案：SDE 为

$`\mathrm dx=-\kappa\,x\,\mathrm dt+\sqrt{2\kappa}\,\mathrm dW`$，

即 Ornstein–Uhlenbeck 过程。它的方差 $`V`$ 满足 $`\dot V=-2\kappa V+2\kappa`$，$`V=1`$ 是不动点，均值 0 也是不动点，所以 $`\mathcal N(0,1)`$ 保持不变。$`\kappa`$ 越大，单个粒子动得越剧烈，分布却不变：这就是“同一条边缘路径，不同的粒子动力学”。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次十分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| 区间 $`[a,b]`$ 内的质量 $`M(t)`$，变化率 = 流入 − 流出 | $`\partial_tp_t+\nabla\cdot(p_tv)=0`$；展开得 $`\tfrac{\mathrm d}{\mathrm dt}\log p_t(x_t)=-\nabla\cdot v`$ |
| $`\tfrac{\mathrm d}{\mathrm dt}\mathbb E[\varphi(x_t)]=\mathbb E[\nabla\varphi(x_t)\cdot(x-\epsilon)]`$ | 全期望公式 + 分部积分 ⇒ $`v_t(y)=\mathbb E[x-\epsilon\mid x_t=y]`$ 生成 $`p_t`$；对任何路径和耦合成立 |
| 展开 $`\Vert v_\theta-(x-\epsilon)\Vert^2`$，交叉项以 $`x_t`$ 为条件 | $`L_{\mathrm{CFM}}=L_{\mathrm{FM}}+C`$；$`C`$ 是条件速度的方差，损失降不到零 |
| 一个速度场的 ODE，解唯一 | 边缘轨迹在时空中不交叉；条件直线交叉 ⇒ 边缘轨迹弯曲、配对被改写 |
| $`v=\dot\alpha_t\hat x+\dot\sigma_t\hat\epsilon`$，$`y=\alpha_t\hat x+\sigma_t\hat\epsilon`$，$`s=-\hat\epsilon/\sigma_t`$ | 直线路径：$`\hat x=y+(1-t)v`$，$`\hat\epsilon=y-tv`$；$`v_t=\tfrac{\dot\alpha_t}{\alpha_t}y+\tfrac{\sigma_t^2}{2}\dot\ell_ts`$ 即概率流 ODE |
| 两条高斯路径，在 SNR 相同的时刻比较 | 只差整体缩放 $`c`$ 与时间重标；VP → 直线：$`t=\alpha/(\alpha+\sigma)`$ |
| $`z_1-z_0=\int_0^1v_t(z_t)\,\mathrm dt`$，两次 Jensen | rectification 不增凸传输成本；不交叉的耦合是不动点，一步 Euler 精确 |
| 最优耦合里交换两对不能更省 | $`(\epsilon-\epsilon')\cdot(x-x')\ge0`$ ⇒ OT 耦合的直线不交叉 |
| Fokker–Planck 方程，代入漂移 $`v+\kappa\nabla\log p_t`$ | 任意 $`\kappa_t\ge0`$ 的 SDE 边缘都是 $`p_t`$；$`\kappa=0`$ 是 FM，$`\kappa=\tfrac12g^2`$ 是反向 SDE |

## 一段话总结

Flow matching 直接规定从噪声到数据的条件路径（最简单是直线 $`x_t=(1-t)\epsilon+tx`$），让网络用平方损失回归条件速度 $`x-\epsilon`$。平方损失的最优解是条件均值，所以网络学到经过每个位置的条件速度的后验平均；这个边缘速度场与边缘路径满足连续性方程，沿它解 ODE 就把噪声变成数据，训练中不需要解 ODE。在高斯路径上，速度、去噪结果、噪声预测和 score 是同一个后验的线性换算，flow matching 的 ODE 就是扩散的概率流 ODE；二者的实际差别在参数化、加权和离散化坐标（08、09 章）。条件直线会交叉而边缘轨迹不能交叉，所以独立耦合下的轨迹是弯的。Reflow 把耦合换成 ODE 生成的配对，minibatch OT 在训练时直接用更好的配对，二者都保持边缘、拉直轨迹。Stochastic interpolants 把路径、耦合和采样噪声强度看成三个独立的旋钮。

## 来源

- Lipman, Chen, Ben-Hamu, Nickel, Le, *Flow Matching for Generative Modeling*, ICLR 2023，[arXiv:2210.02747](https://arxiv.org/abs/2210.02747)：§3 式 (5)–(9)、定理 1–2；§4 式 (10)–(15)、定理 3；§4.1 式 (16)–(23)；附录 A、B。
- Liu, Gong, Liu, *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023，[arXiv:2209.03003](https://arxiv.org/abs/2209.03003)：§2 式 (1)–(3)、Algorithm 1；§3 定理 3.3、3.5、3.6、3.7，引理 3.9，定理 3.10。
- Albergo, Vanden-Eijnden, *Building Normalizing Flows with Stochastic Interpolants*, ICLR 2023，[arXiv:2209.15571](https://arxiv.org/abs/2209.15571)。
- Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants: A Unifying Framework for Flows and Diffusions*, 2023，[arXiv:2303.08797](https://arxiv.org/abs/2303.08797)：§2 定义 2.1、定理 2.6–2.8、推论 2.10 与 2.18。
- Tong et al., *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*, TMLR 2024，[arXiv:2302.00482](https://arxiv.org/abs/2302.00482)：§3 式 (8)–(17)。
- Pooladian et al., *Multisample Flow Matching: Straightening Flows with Minibatch Couplings*, ICML 2023，[arXiv:2304.14772](https://arxiv.org/abs/2304.14772)。
- Lipman et al., *Flow Matching Guide and Code*, 2024，[arXiv:2412.06264](https://arxiv.org/abs/2412.06264)。
- Cheng, Schwing, *The Curse of Conditions: Analyzing and Improving Optimal Transport for Conditional Flow-Based Generation*, 2025，[arXiv:2503.10636](https://arxiv.org/abs/2503.10636)：§7.3 的条件失配。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*（SD3）, ICML 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)：§6.3 的术语用法。
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021，[arXiv:2011.13456](https://arxiv.org/abs/2011.13456)：概率流 ODE（06 章）。

图与数字：`scripts/figures/book07_analytic.py`（解析图，固定 NumPy 种子）、`scripts/figures/book07_reflow_ot.py`（三个二维模型的训练与 §6、§7 的表，单线程 CPU 约 70 秒）、`scripts/figures/book07_snippets.py`（正文代码块及其引用的数字）。二维实验的完整流程见[实践章节](../chapters/_archive/03-flow-matching.md)；reflow 的解析例见[阅读卡](../readings/reflow-coupling.md)。

上一章：[06 SDE 统一视角与概率流 ODE](06-sde-probability-flow.md)。下一章：[08 参数化、噪声日程与损失加权](08-parameterization-weighting.md)。
