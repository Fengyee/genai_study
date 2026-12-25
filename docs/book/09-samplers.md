# 09 · 采样器

**先修：** [05 DDPM](05-ddpm.md) 的一步加噪闭式、后验 $`q(x_{t-1}\mid x_t,x_0)`$ 与祖先采样；[06 SDE 统一视角](06-sde-probability-flow.md) 的概率流 ODE 与“反向 SDE = 概率流 ODE + Langevin”；[08 参数化](08-parameterization-weighting.md) 中 $`\epsilon`$、$`x_0`$、score、速度之间的线性换算。Taylor 展开和一阶线性常微分方程的解法在用到的地方就地写出。符号见[符号表](../notation.md)，本章新增记号集中在 [§1](#1-记号与一个算得出真解的例子)。

**在主线图中的位置：** 主线是“把简单分布沿概率路径运输到数据分布”。04–08 章回答了路径由谁刻画（score、速度场）和怎么学。本章回答 **“怎么走”**：网络已经训练好并且冻结，路径也已经定下，剩下的问题是用尽量少的网络调用把这条路径积出来。本章不改路径、不改网络，只改数值积分方法。把多步压成一两步需要重新训练，属于 [15 章](15-trajectory-distillation.md)；采样时改变方向本身（引导）属于 [10 章](10-conditioning-guidance.md)。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| DDIM：只要求边缘 $`q(x_u\mid x_0)`$ 不变，就能构造一族带方差参数 $`\eta`$ 的正向过程，同一个网络可以跳步、可以确定地采样 | 10 章引导采样的默认采样器；15 章蒸馏的教师轨迹；21 章 SDS 中的一步去噪 |
| $`\eta=0`$ 的 DDIM 是概率流 ODE 在坐标 $`(\bar\sigma,\bar x)=(\sigma/\alpha,\,x/\alpha)`$ 下的 Euler 步；flow matching 的 Euler 步是同一个更新式 | 07 章 rectified flow 的采样；15 章一致性模型沿这条 ODE 定义 |
| Euler 局部误差 $`O(h^2)`$、全局一阶；Heun 局部 $`O(h^3)`$、全局二阶 | 读任何采样器论文时判断“几阶、每步几次网络调用” |
| 概率流 ODE 是半线性的；常数变易法把线性部分精确积掉，剩下一个指数加权的 $`\epsilon_\theta`$ 积分；一阶近似即 DDIM，二阶即 DPM-Solver-2 | 实际系统里的 DPM-Solver++、UniPC 等默认采样器 |
| 轨迹曲率集中在低噪声端，所以网格在低噪声端加密；随机采样能纠正累积误差，代价是更多步数 | 13 章高分辨率下的日程平移；14 章评价时固定采样配置 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

训练好的网络像一个只会指方向的向导：给它一张带噪图，它告诉你“这里面的噪声大概长这样”。从纯噪声走到图像，就是反复问路、反复挪步。每问一次都要跑一遍大网络，所以问题是：最少问几次？

DDPM 问 1000 次，每次挪一小步，还要随机晃一下。本章换个看法：路本来就是一条确定的曲线，向导给的是脚下的切线方向。采样于是变成一个老问题——用几段折线逼近一条曲线。

省段数有三个办法：换一张地图，让曲线尽量直；每一步多看一眼，把拐弯也算进去；直的地方迈大步，弯的地方迈小步。弯都集中在快走到图像的那一段。

最后还有一个选择：路上要不要故意加点新噪声。加了能冲掉之前走偏的部分，代价是多走几步。

## 动机：同一个网络，1000 步还是 20 步

DDPM 的祖先采样（05 章）要走完全部 $`T=1000`$ 步，每步调用一次网络。慢的原因在推导方式：反向过程是作为“每步只加一点噪声的马尔可夫链”的逆推出来的，高斯反向核只在步长很小时成立，所以步数被正向链的长度绑定。

06 章给出了另一种看法：与扩散过程边缘分布相同的概率流 ODE。ODE 的解由初值唯一确定，积分步数是数值方法的选择，和训练时的 $`T`$ 无关。于是问题变成一个数值分析问题：

> 给定一个只能通过网络调用来求值的向量场，用最少的调用次数（NFE，number of function evaluations）把 ODE 从噪声端积到数据端。

生成样本的误差有三个来源：网络没学准（模型误差）、起点分布与真实 $`p_T`$ 的差别、数值积分的离散误差。本章只处理第三个。为了把它单独量出来，全章用一个 score 有闭式的例子：模型误差为零，精确解可以算到 $`10^{-11}`$，每个采样器的误差都是纯粹的离散误差。

本章的顺序：先从 DDPM 一侧推出 DDIM（§2），再说明它就是 ODE 的 Euler 步（§3）；然后是 ODE 数值方法的阶（§4）和利用方程结构的指数积分器（§5）；接着是步长怎么分配（§6）；核心实验把所有采样器放在一张误差–步数图上（§7）；最后讨论要不要在采样中注入噪声（§8）。

## 1. 记号与一个算得出真解的例子

### 1.1 记号

本章用[符号表](../notation.md)的两套时间。

- **离散步 $`t`$**（§2）：$`t\in\{1,\ldots,T\}`$，$`x_0`$ 是数据，信号系数写 $`\sqrt{\bar\alpha_t}`$，与 05 章相同。
- **扩散时间 $`u`$**（§3 起）：$`u\in[0,1]`$，$`u=0`$ 是数据，$`u`$ 增大噪声增大，与 06、08 章相同。高斯路径写成

```math
x_u=\alpha_u\,x_0+\sigma_u\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
```

离散 DDPM 是它在 $`u=t/T`$ 处的取值：$`\alpha_u=\sqrt{\bar\alpha_t}`$，$`\sigma_u=\sqrt{1-\bar\alpha_t}`$。对 $`u`$ 的导数写成 $`\dot\alpha,\dot\sigma`$（06 章写 $`\alpha'`$）。

采样从噪声端走向数据端。**两套时间下，一步更新都是从当前时刻走到一个更早的时刻 $`s`$**：离散时 $`s\lt t`$，连续时 $`s\lt u`$。DDIM、DPM-Solver 论文把连续时间也写作 $`t`$，对照阅读时把它们的 $`t`$ 读成本章的 $`u`$。

| 记号 | 含义 |
| --- | --- |
| $`\epsilon_\theta(x_u,u)`$ | 噪声预测网络；08 章的换算给出 score $`\nabla\log p_u=-\epsilon_\theta/\sigma_u`$ |
| $`x_\theta(x_u,u)=(x_u-\sigma_u\epsilon_\theta)/\alpha_u`$ | 数据预测，即对 $`\mathbb E[x_0\mid x_u]`$ 的估计（04 章 Tweedie 公式）；由 $`\epsilon_\theta`$ 换算而来，05、08 章把这个量写作 $`\hat x_0`$ |
| $`\bar x=x_u/\alpha_u`$，$`\bar\sigma=\sigma_u/\alpha_u`$ | DDIM 坐标：把数据系数归一后的状态和噪声级，$`\bar x=x_0+\bar\sigma\epsilon`$；$`\bar\sigma=S^{-1/2}=e^{-\ell/2}`$，$`S`$ 与 $`\ell=\log S`$ 是 08 章的信噪比与对数信噪比 |
| $`\tilde\sigma_t`$ | DDIM 一步中新注入噪声的标准差（原文记作 $`\sigma_t`$），由 $`\eta`$ 控制 |
| $`h`$ | 一步的步长，量在哪个坐标上随小节而定：§4 是 $`\bar\sigma`$ 的变化量（采样时为负），§5 是 $`\lambda`$ 的增量（为正），§6 是 $`\bar\sigma`$ 变化量的绝对值 |
| NFE | 网络调用次数；比较采样器的横轴 |

**全章共用的一组手算数字。** 当前时刻 $`\alpha_u=0.6`$、$`\sigma_u=0.8`$（即 $`\bar\alpha_t=0.36`$），目标时刻 $`\alpha_s=0.8`$、$`\sigma_s=0.6`$（即 $`\bar\alpha_s=0.64`$）。状态 $`x_u=1`$，网络输出 $`\epsilon_\theta=0.5`$。于是数据预测 $`x_\theta=(1-0.8\times0.5)/0.6=1`$，DDIM 坐标 $`\bar x_u=1/0.6=1.667`$，噪声级从 $`\bar\sigma_u=0.8/0.6=1.333`$ 降到 $`\bar\sigma_s=0.6/0.8=0.75`$。后面每得到一个更新式，都用它算一遍。

$`(\bar\sigma,\bar x)`$ 坐标下，路径就是“数据加上标准差为 $`\bar\sigma`$ 的噪声”，这正是 EDM 论文采用的写法（它把 $`\bar\sigma`$ 直接记作 $`\sigma`$）。[理论衔接阅读卡](../readings/diffusion-flow-bridge.md)把同一个量记作 $`\rho`$；本章把 $`\rho`$ 留给 EDM 的网格指数（§6）。半对数信噪比 $`\lambda=\ell/2`$ 是 §5 开头定义的局部记号。

### 1.2 oracle：高斯混合数据的精确噪声预测

我们要一个“已知标准答案”的网络，这样采样器的误差才不会和网络误差混在一起。数据是高斯混合时，score 能直接写出来。取一维数据为三成分高斯混合

```math
p_{\mathrm{data}}(x_0)=\sum_{k=1}^{3}w_k\,\mathcal N(x_0;\,\mu_k,\,c_k^2),\qquad
w=(0.40,\,0.35,\,0.25),\ \ \mu=(-0.6,\,0.2,\,0.7),\ \ c=(0.15,\,0.02,\,0.06).
```

整体标准差约 $`0.54`$，三个成分宽度差一个量级，最窄的只有 $`0.02`$。在 $`\bar x=x_0+\bar\sigma\epsilon`$ 下，每个成分各自与噪声卷积（独立高斯之和，方差相加），边缘分布仍是混合：

```math
p_{\bar\sigma}(\bar x)=\sum_k w_k\,\mathcal N\big(\bar x;\,\mu_k,\;c_k^2+\bar\sigma^2\big).
```

对它求 $`\log`$ 的导数。把第 $`k`$ 项记作 $`f_k`$，由链式法则 $`\nabla\log\sum_k f_k=\sum_k (f_k/\sum_j f_j)\,\nabla\log f_k`$。权重 $`r_k=f_k/\sum_jf_j`$ 是 $`\bar x`$ 属于第 $`k`$ 个成分的后验概率（responsibility），高斯的 $`\nabla\log f_k`$ 是 $`-(\bar x-\mu_k)/(c_k^2+\bar\sigma^2)`$，于是

```math
\nabla_{\bar x}\log p_{\bar\sigma}(\bar x)=-\sum_k r_k(\bar x)\,\frac{\bar x-\mu_k}{c_k^2+\bar\sigma^2},
\qquad
\epsilon^*(\bar x,\bar\sigma)=-\bar\sigma\,\nabla_{\bar x}\log p_{\bar\sigma}(\bar x)
=\bar\sigma\sum_k r_k(\bar x)\,\frac{\bar x-\mu_k}{c_k^2+\bar\sigma^2}.
```

$`\epsilon^*`$ 就是一个训练到完美的噪声预测网络会输出的值。

**单个高斯的情形。** 数据为 $`\mathcal N(0,c^2)`$ 时只剩一项，$`\epsilon^*=\bar\sigma\bar x/(c^2+\bar\sigma^2)`$。噪声远大于数据（$`\bar\sigma\gg c`$）时它约为 $`\bar x/\bar\sigma`$，即“看到的全是噪声”；噪声远小于数据时它趋于 0。§4–§6 和 §8 的手算都用这个式子。

```python
import numpy as np
W, MU, C = np.array([.40, .35, .25]), np.array([-.6, .2, .7]), np.array([.15, .02, .06])

def eps_star(xbar, sbar):                       # xbar: (n,), sbar: 标量 \bar\sigma
    var = C**2 + sbar**2                        # 每个成分加噪后的方差 c_k^2 + \bar\sigma^2
    diff = xbar[:, None] - MU                   # \bar x - \mu_k
    logr = np.log(W) - 0.5 * np.log(var) - 0.5 * diff**2 / var
    r = np.exp(logr - logr.max(axis=1, keepdims=True))
    r /= r.sum(axis=1, keepdims=True)           # 后验概率 r_k
    return sbar * (r * diff / var).sum(axis=1)  # \epsilon^* = -\bar\sigma * score
```

**全章实验的设定。**

- **噪声范围**取 EDM 的默认值 $`\bar\sigma\in[0.002,\,80]`$。所有采样器从同一批初始噪声 $`\bar x=80\,z`$（$`z\sim\mathcal N(0,1)`$）出发，积到 $`\bar\sigma=0.002`$。
- **误差**是终点与参考解之差的平均绝对值。参考解是在 $`\log\bar\sigma`$ 上等距走 2000 步的四阶 Runge–Kutta（步数加倍后变化 $`4\times10^{-12}`$）。
- **VP 路径的时间 $`u`$** 用连续线性日程 $`\log\alpha_u=-\tfrac14(\beta_1-\beta_0)u^2-\tfrac12\beta_0u`$、$`\sigma_u=\sqrt{1-\alpha_u^2}`$，$`\beta_0=0.1`$、$`\beta_1=20`$（DDPM 日程的连续版本，见 06 章 §3.1）。

## 2. DDIM：换一个正向过程，网络不用重训

### 2.1 问题与关键观察

想跳步：从 $`x_t`$ 直接到 $`x_{t-50}`$。DDPM 的反向核 $`q(x_{t-1}\mid x_t,x_0)`$ 是从马尔可夫正向链用贝叶斯公式推出来的，换步长就得重新推。

关键观察在训练目标里。05 章的简化损失

```math
L_{\mathrm{simple}}=\mathbb E_{t,x_0,\epsilon}\,\big\Vert\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\Vert^2
```

对每个 $`t`$ 只用到了**边缘** $`q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)`$，从没用到不同时刻之间的联合分布 $`q(x_{1:T}\mid x_0)`$。所以任何一个联合分布，只要每个时刻的边缘和 DDPM 相同，都对应同一个训练好的 $`\epsilon_\theta`$。打个比方：训练只检查每个时刻的“快照”对不对，不检查相邻快照怎么连成一段影片。DDIM 的做法是：快照（边缘）不动，重新设计连接方式（联合分布）。

### 2.2 推导：保持边缘的反向条件分布

我们要找出所有“从 $`x_t`$ 走到 $`x_{t-1}`$、并且不破坏快照”的走法。

直接指定反向条件 $`q_{\tilde\sigma}(x_{t-1}\mid x_t,x_0)`$，要求它是 $`x_t`$ 和 $`x_0`$ 的线性高斯：

```math
x_{t-1}=c_0\,x_0+c_t\,x_t+\tilde\sigma_t\,z,\qquad z\sim\mathcal N(0,I)\ \text{与}\ x_t\ \text{独立}.
```

$`c_0,c_t,\tilde\sigma_t`$ 是三个待定系数（与 §1.2 的成分宽度 $`c_k`$ 无关）。

目标：**若** $`x_t\mid x_0\sim\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)`$，**则** $`x_{t-1}\mid x_0\sim\mathcal N(\sqrt{\bar\alpha_{t-1}}x_0,(1-\bar\alpha_{t-1})I)`$。$`x_{t-1}`$ 是高斯变量的线性组合，仍是高斯，只需匹配均值和方差。

均值（期望的线性性）：

```math
\mathbb E[x_{t-1}\mid x_0]=c_0\,x_0+c_t\sqrt{\bar\alpha_t}\,x_0\ \overset{!}{=}\ \sqrt{\bar\alpha_{t-1}}\,x_0
\quad\Longrightarrow\quad c_0=\sqrt{\bar\alpha_{t-1}}-c_t\sqrt{\bar\alpha_t}.
```

方差（$`x_t`$ 与 $`z`$ 独立，方差相加）：

```math
\mathrm{Var}[x_{t-1}\mid x_0]=c_t^2(1-\bar\alpha_t)+\tilde\sigma_t^2\ \overset{!}{=}\ 1-\bar\alpha_{t-1}
\quad\Longrightarrow\quad c_t=\sqrt{\frac{1-\bar\alpha_{t-1}-\tilde\sigma_t^2}{1-\bar\alpha_t}}.
```

两个方程、三个未知数，$`\tilde\sigma_t`$ 是剩下的自由参数，取值范围 $`0\le\tilde\sigma_t^2\le1-\bar\alpha_{t-1}`$。代回去并整理：

```math
q_{\tilde\sigma}(x_{t-1}\mid x_t,x_0)=\mathcal N\!\Big(\sqrt{\bar\alpha_{t-1}}\,x_0+\sqrt{1-\bar\alpha_{t-1}-\tilde\sigma_t^2}\;\cdot\frac{x_t-\sqrt{\bar\alpha_t}\,x_0}{\sqrt{1-\bar\alpha_t}},\ \ \tilde\sigma_t^2I\Big).
```

从 $`q(x_T\mid x_0)`$ 取正确的边缘出发，对 $`t=T,T-1,\ldots`$ 逐步用上面的“若…则…”，归纳得到所有时刻的边缘都与 DDPM 相同。

**读法。** 分式 $`(x_t-\sqrt{\bar\alpha_t}x_0)/\sqrt{1-\bar\alpha_t}`$ 正是 $`x_t`$ 里含的那份噪声 $`\epsilon`$。所以这个条件分布说的是

```math
x_{t-1}=\underbrace{\sqrt{\bar\alpha_{t-1}}\,x_0}_{\text{数据部分}}+\underbrace{\sqrt{1-\bar\alpha_{t-1}-\tilde\sigma_t^2}\;\epsilon}_{\text{沿用 }x_t\text{ 里的旧噪声}}+\underbrace{\tilde\sigma_t\,z}_{\text{新噪声}},
```

噪声总方差 $`(1-\bar\alpha_{t-1}-\tilde\sigma_t^2)+\tilde\sigma_t^2=1-\bar\alpha_{t-1}`$ 始终正确，$`\tilde\sigma_t`$ 只决定其中多少是旧的、多少是新的。

**“非马尔可夫”指什么。** 这个联合分布对应的正向条件 $`q_{\tilde\sigma}(x_t\mid x_{t-1},x_0)`$ 由贝叶斯公式得到，一般依赖 $`x_0`$，正向过程不再是马尔可夫链。采样用不到它，所以不需要写出来。

### 2.3 生成过程，以及为什么不用重训

生成时没有 $`x_0`$。把 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ 里的 $`\epsilon`$ 换成网络输出，解出数据预测来代替它：

```math
x_\theta(x_t,t)=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},
```

代入 $`q_{\tilde\sigma}(x_{t-1}\mid x_t,x_0=x_\theta)`$，此时“旧噪声”就是 $`\epsilon_\theta`$ 本身：

```math
x_{t-1}=\sqrt{\bar\alpha_{t-1}}\;x_\theta(x_t,t)+\sqrt{1-\bar\alpha_{t-1}-\tilde\sigma_t^2}\;\epsilon_\theta(x_t,t)+\tilde\sigma_t\,z.
```

这是 DDIM 的采样公式（原文式 (12)）。$`x_\theta`$ 是所有可能 $`x_0`$ 的平均，不是真正的那个 $`x_0`$，所以有限步数下边缘会有偏差。固定 $`\eta`$（§2.4）时，这个偏差随步长变小而消失；§3 说明 $`\eta=0`$ 时它就是解 ODE 的离散误差。

**训练目标。** 还要确认：换了过程，原来的网络仍然是最优的。对这族过程写变分下界（05 章的 ELBO），$`t\gt 1`$ 的每一项比较“知道真 $`x_0`$ 的一步”和“用 $`x_\theta`$ 代替的一步”：$`D_{\mathrm{KL}}\big(q_{\tilde\sigma}(x_{t-1}\mid x_t,x_0)\,\Vert\,q_{\tilde\sigma}(x_{t-1}\mid x_t,x_\theta)\big)`$。取 $`\tilde\sigma_t\gt0`$，分三步算：

1. 两个高斯协方差同为 $`\tilde\sigma_t^2I`$，KL 等于均值差的平方除以 $`2\tilde\sigma_t^2`$。
2. 均值是 $`c_0x_0+c_tx_t`$，两边 $`x_t`$ 相同，所以均值差是 $`c_0\,(x_0-x_\theta)`$。
3. $`x_0`$ 与 $`x_\theta`$ 由同一个 $`x_t`$ 换算而来，相减得 $`x_0-x_\theta=\tfrac{\sqrt{1-\bar\alpha_t}}{\sqrt{\bar\alpha_t}}(\epsilon_\theta-\epsilon)`$。

合起来：

```math
D_{\mathrm{KL}}=\underbrace{\frac{c_0^2\,(1-\bar\alpha_t)}{2\,\tilde\sigma_t^2\,\bar\alpha_t}}_{\gamma_t}\ \big\Vert\epsilon-\epsilon_\theta(x_t,t)\big\Vert^2 .
```

这是带权重 $`\gamma_t`$ 的噪声回归。不同 $`\tilde\sigma`$ 只改变各个 $`t`$ 的权重；$`L_{\mathrm{simple}}`$ 是所有权重取 1 的情形。每个 $`t`$ 的最优解都是 $`\epsilon_\theta=\mathbb E[\epsilon\mid x_t]`$，与权重无关，所以用 $`L_{\mathrm{simple}}`$ 训练的网络对整族过程都是最优的（原文定理 1；严格成立的条件是网络在不同 $`t`$ 之间不共享参数，共享参数时权重影响的是有限容量如何分配，见 08 章）。

**直觉：** 网络学的是“从 $`x_t`$ 估计它里面的噪声”，这只和单个时刻的边缘有关；相邻时刻怎么衔接是采样时才决定的事。

### 2.4 参数 $`\eta`$：从 DDPM 到确定性采样

$`\tilde\sigma_t`$ 每步都能自由选，不方便调。DDIM 把它写成“DDPM 用的标准差”乘一个旋钮 $`\eta`$：

```math
\tilde\sigma_t(\eta)=\eta\,\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\,\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}.
```

**$`\eta=1`$ 是 DDPM。** 此时 $`\tilde\sigma_t^2=\tfrac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t=\tilde\beta_t`$，正是 05 章的后验方差（这里 $`\beta_t=1-\bar\alpha_t/\bar\alpha_{t-1}`$）。方差对上了，再核对均值中 $`x_t`$ 的系数 $`c_t`$。先算 $`c_t^2`$ 的分子：

```math
1-\bar\alpha_{t-1}-\tilde\beta_t=(1-\bar\alpha_{t-1})\Big(1-\frac{\beta_t}{1-\bar\alpha_t}\Big)
=(1-\bar\alpha_{t-1})\,\frac{(1-\beta_t)-\bar\alpha_t}{1-\bar\alpha_t}
=\frac{(1-\bar\alpha_{t-1})^2\,(1-\beta_t)}{1-\bar\alpha_t},
```

最后一步用了 $`\bar\alpha_t=(1-\beta_t)\bar\alpha_{t-1}`$，所以 $`(1-\beta_t)-\bar\alpha_t=(1-\beta_t)(1-\bar\alpha_{t-1})`$。除以 $`1-\bar\alpha_t`$ 再开方，得 $`c_t=\sqrt{1-\beta_t}\,(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)`$，与 05 章 DDPM 后验均值里 $`x_t`$ 的系数一致。$`x_0`$ 的系数由边缘约束唯一确定，自然也一致。均值和方差都相同，$`\eta=1`$ 的 DDIM 就是祖先采样。

**$`\eta=0`$ 是确定性采样。** $`\tilde\sigma_t=0`$，不再注入新噪声：

```math
x_{t-1}=\sqrt{\bar\alpha_{t-1}}\;x_\theta(x_t,t)+\sqrt{1-\bar\alpha_{t-1}}\;\epsilon_\theta(x_t,t).
```

读法：把 $`x_t`$ 拆成“预测的数据”和“预测的噪声”，再按 $`t-1`$ 时刻的系数重新合成。样本由初始噪声 $`x_T`$ 唯一决定，$`x_T`$ 成了样本的潜变量：对它插值得到语义连续的图像，反向积分可以把图像编码回 $`x_T`$。这一性质是后面蒸馏（15 章）和图像编辑的基础。

### 2.5 跳步

§2.2 的推导只用了两个时刻的边缘，没有用到它们相邻。把 $`t-1`$ 换成任意更早的时刻 $`s\lt t`$，推导逐字成立：

```math
x_s=\sqrt{\bar\alpha_s}\;x_\theta(x_t,t)+\sqrt{1-\bar\alpha_s-\tilde\sigma^2}\;\epsilon_\theta(x_t,t)+\tilde\sigma\,z,
\qquad
\tilde\sigma(\eta)=\eta\,\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\,\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.
```

于是可以只在 $`N`$ 个选定的时刻上采样，$`N`$ 可以远小于 $`T`$（原文把步数记作 $`S`$）。训练不变，因为这些时刻的边缘本来就在训练分布里。

**手算一步。** 用 §1.1 的数字，$`x_\theta=1`$：

- $`\eta=0`$：$`x_s=0.8\times1+0.6\times0.5=1.1`$。
- $`\eta=1`$：$`\tilde\sigma^2=\tfrac{0.36}{0.64}\big(1-\tfrac{0.36}{0.64}\big)=0.246`$，旧噪声的系数是 $`\sqrt{0.36-0.246}=0.337`$，所以 $`x_s=0.8+0.337\times0.5+0.496\,z=0.969+0.496\,z`$。

噪声总方差都是 $`0.36`$。$`\eta=1`$ 时其中约三分之二是新抽的。

```python
def ddim_step(x, ab_t, ab_s, eps, eta=0.0, z=0.0):          # 从 t 到 s，ab 即 \bar\alpha
    x0 = (x - np.sqrt(1 - ab_t) * eps) / np.sqrt(ab_t)                      # x_theta
    std = eta * np.sqrt((1 - ab_s) / (1 - ab_t) * (1 - ab_t / ab_s))        # \tilde\sigma(eta)
    return np.sqrt(ab_s) * x0 + np.sqrt(1 - ab_s - std**2) * eps + std * z
```

下图用 oracle 在 200 步上运行 $`\eta=0`$ 与 $`\eta=1`$：轨迹的样子完全不同，终点分布几乎相同。

![左：eta=0 的 14 条轨迹光滑且互不交叉，由起点决定。中：eta=1 的轨迹每步抖动、相互交叉。右：两者各 2 万个终点的直方图都贴近三峰数据密度，中间窄峰高度超出纵轴范围](../assets/book09-ddim-eta.png)

**设计取舍。** 步数很少时 $`\eta=0`$ 明显更好：每步注入的新噪声要靠后续步骤去掉，步数不够就留在样本里。DDIM 原文表 1 在 CIFAR-10 和 CelebA 上对 10、20、50、100 步都观察到 $`\eta=0`$ 的 FID 最好，1000 步时 DDPM 的大方差变体才领先。随机性在什么时候有益，§8 用 oracle 定量回答。

**推导起点：** 设 $`x_{t-1}=c_0\,x_0+c_t\,x_t+\tilde\sigma_t z`$，要求 $`x_{t-1}\mid x_0`$ 的均值为 $`\sqrt{\bar\alpha_{t-1}}x_0`$、方差为 $`1-\bar\alpha_{t-1}`$。

## 3. $`\eta=0`$ 的 DDIM 是概率流 ODE 的 Euler 步

### 3.1 推导：换坐标

$`\eta=0`$ 的更新是从概率论推出来的，06 章的概率流 ODE 是从 SDE 推出来的。这里证明两者是同一件事，之后就能搬用全部 ODE 数值方法。

从这里起换到扩散时间 $`u`$（§1.1）：把 §2.5 跳步公式里的 $`\sqrt{\bar\alpha_t},\sqrt{1-\bar\alpha_t}`$ 写成 $`\alpha_u,\sigma_u`$，目标时刻的系数写成 $`\alpha_s,\sigma_s`$，$`s\lt u`$。$`\eta=0`$ 的 DDIM 一步是

```math
x_s=\alpha_s\,x_\theta+\sigma_s\,\epsilon_\theta,\qquad x_\theta=\frac{x_u-\sigma_u\epsilon_\theta}{\alpha_u},\qquad \epsilon_\theta=\epsilon_\theta(x_u,u).
```

代入 $`x_\theta`$，两边除以 $`\alpha_s`$：

```math
\frac{x_s}{\alpha_s}=\frac{x_u}{\alpha_u}-\frac{\sigma_u}{\alpha_u}\,\epsilon_\theta+\frac{\sigma_s}{\alpha_s}\,\epsilon_\theta
\quad\Longleftrightarrow\quad
\boxed{\ \bar x_s=\bar x_u+(\bar\sigma_s-\bar\sigma_u)\,\epsilon_\theta(x_u,u)\ }
```

这是常微分方程

```math
\frac{d\bar x}{d\bar\sigma}=\epsilon_\theta
```

以 $`\bar\sigma`$ 为自变量的一步显式 Euler：新状态 = 旧状态 + 步长 × 起点处的导数。

**手算核对。** 用 §1.1 的数字：$`\bar x_s=1.667+(0.75-1.333)\times0.5=1.375`$，乘回 $`\alpha_s=0.8`$ 得 $`x_s=1.1`$，与 §2.5 的 $`\eta=0`$ 结果相同。

**这个 ODE 就是概率流 ODE。** 先复述 06 章的两个结果：

- 加噪过程写成 $`dx=f(u)x\,du+g(u)\,dw`$（$`dw`$ 是无穷小的高斯噪声）：$`f`$ 控制信号怎么缩，$`g`$ 控制噪声加得多快。与它边缘相同的概率流 ODE 是 $`\tfrac{dx}{du}=f(u)\,x-\tfrac12g^2(u)\,\nabla\log p_u(x)`$。
- $`f,g`$ 由 $`\alpha,\sigma`$ 决定：$`\dot\alpha=f\alpha`$，$`\tfrac{d\sigma^2}{du}=2f\sigma^2+g^2`$（06 章 §2.3）。解出 $`f=\dot\alpha/\alpha`$，$`g^2=2\sigma\dot\sigma-2f\sigma^2`$。

代入 $`\nabla\log p_u=-\epsilon_\theta/\sigma`$：

```math
\frac{dx}{du}=f\,x+\frac{g^2}{2\sigma}\,\epsilon_\theta .
```

接下来看 $`\bar x`$ 和 $`\bar\sigma`$ 各自随 $`u`$ 变多快，再相除把 $`u`$ 消掉。对 $`\bar x=x/\alpha`$ 求导，用商的求导法则和 $`\dot\alpha=f\alpha`$：

```math
\frac{d\bar x}{du}=\frac{\dot x}{\alpha}-\frac{x\,\dot\alpha}{\alpha^2}=\frac{\dot x-f\,x}{\alpha}=\frac{g^2}{2\alpha\sigma}\,\epsilon_\theta .
```

线性项 $`f\,x`$ 被坐标变换消掉了。对 $`\bar\sigma=\sigma/\alpha`$ 做同样的计算，再代入 $`g^2`$ 的表达式：

```math
\frac{d\bar\sigma}{du}=\frac{\dot\sigma-f\,\sigma}{\alpha}=\frac{2\sigma\dot\sigma-2f\sigma^2}{2\alpha\sigma}=\frac{g^2}{2\alpha\sigma}.
```

两式相除，$`\tfrac{d\bar x}{d\bar\sigma}=\epsilon_\theta`$。所以 $`\eta=0`$ 的 DDIM 与概率流 ODE 是同一条轨迹的离散与连续版本；DDIM 的特别之处只在于它选了 $`(\bar\sigma,\bar x)`$ 这组坐标来做 Euler。

**直觉：** $`\bar x=x_0+\bar\sigma\epsilon`$，噪声水平每降低一点，就从状态里减去同样份数的噪声方向。把 Euler 步一直走到 $`\bar\sigma=0`$，得到 $`\bar x-\bar\sigma\epsilon_\theta=x_\theta`$，所以**轨迹的切线永远指向当前的数据预测**。手算例子里就是 $`1.667-1.333\times0.5=1=x_\theta`$。预测不变，轨迹就是直线；预测一变，轨迹就转弯。

```python
sbar = lambda ab: np.sqrt((1 - ab) / ab)                    # \bar\sigma = sigma / alpha
ab_t, ab_s = 0.30, 0.55
x = np.random.default_rng(0).standard_normal(5)
eps = eps_star(x / np.sqrt(ab_t), sbar(ab_t))               # oracle 噪声预测
euler = x / np.sqrt(ab_t) + (sbar(ab_s) - sbar(ab_t)) * eps # \bar\sigma 坐标的一步 Euler
print(np.abs(ddim_step(x, ab_t, ab_s, eps) / np.sqrt(ab_s) - euler).max())   # 3.3e-16
```

### 3.2 两组坐标下的同一批轨迹

![左：VP 坐标下 15 条轨迹在大 u 处几乎水平，在小 u 一侧急剧弯向三个模式。中：DDIM 坐标下同一批轨迹在 0 到 80 的噪声范围内近似为汇聚到原点附近的直线。右：放大到噪声水平小于 1.5，轨迹在这里弯曲并分流到位于 -0.6、0.2、0.7 的三个模式](../assets/book09-coordinates.png)

同一个 ODE 的同一批解。中图显示在 $`\bar\sigma`$ 很大的区域，轨迹是直线：那里 $`\bar x\approx\bar\sigma\epsilon`$，数据的细节相对噪声可以忽略，$`\epsilon_\theta\approx\bar x/\bar\sigma`$ 沿轨迹不变，Euler 步无论多大都几乎没有误差。右图显示弯曲全部发生在 $`\bar\sigma`$ 与数据尺度可比的区域：轨迹在这里决定去哪个模式。这是 §6 讨论网格时的基本事实。

### 3.3 flow matching 的 Euler 步是同一个更新

把 $`\eta=0`$ 的更新写成“拆开再合成”的形式

```math
x_s=\alpha_s\,x_\theta+\sigma_s\,\epsilon_\theta ,
```

它对任何 $`(\alpha,\sigma)`$ 路径都有定义：保持当前对数据和噪声的估计不变，把系数换成下一时刻的。07 章在线性路径上已经看到这个形式，这里补上另一半。

线性（rectified flow）路径在扩散时间下是 $`\alpha_u=1-u`$、$`\sigma_u=u`$，即 $`x_u=(1-u)\,x_0+u\,\epsilon`$；07 章的流时间是 $`1-u`$。08 章 §2 给出这条路径上的速度标签 $`v=x_0-\epsilon`$，方向沿生成方向（$`u`$ 减小），所以 $`\tfrac{dx_u}{du}=-v`$，网络的速度预测与另外两个预测的关系是 $`v_\theta=x_\theta-\epsilon_\theta`$、$`x_u=(1-u)\,x_\theta+u\,\epsilon_\theta`$。从 $`u`$ 到 $`s\lt u`$ 的 Euler 步是 $`x_u+(s-u)\cdot(-v_\theta)`$：

```math
x_u+(u-s)\,v_\theta=(1-u)\,x_\theta+u\,\epsilon_\theta+(u-s)(x_\theta-\epsilon_\theta)=(1-s)\,x_\theta+s\,\epsilon_\theta=\alpha_s\,x_\theta+\sigma_s\,\epsilon_\theta .
```

右端正是线性路径上的 DDIM 更新。

**手算核对。** 取 $`u=0.8\to s=0.4`$，$`x_\theta=1`$、$`\epsilon_\theta=0.5`$。当前状态 $`0.2\times1+0.8\times0.5=0.6`$，速度 $`v_\theta=0.5`$。Euler 得 $`0.6+0.4\times0.5=0.8`$；重新合成得 $`0.6\times1+0.4\times0.5=0.8`$。纯噪声起点 $`u=1`$ 处 $`\alpha=0`$，除以 $`\alpha`$ 的 $`(\bar\sigma,\bar x)`$ 写法失效，速度写法照常可用。

所以 rectified flow 模型“在时间上做 Euler”与“做 DDIM”是一回事；[二维 flow 实验](../chapters/_archive/03-flow-matching.md)和[图像 flow 实验](../chapters/07-image-flow-lab.md)里的 Euler 采样器就是这个更新，那里的步数对比实验可以直接用本章的误差阶来解读。不同模型族的差别在路径（$`\alpha,\sigma`$ 怎么随时间变）和网格（时间节点放在哪），更新式本身相同。

**推导起点：** $`x_s=\alpha_sx_\theta+\sigma_s\epsilon_\theta`$，两边除以 $`\alpha_s`$；以及 $`\tfrac{dx}{du}=fx+\tfrac{g^2}{2\sigma}\epsilon_\theta`$，对 $`x/\alpha`$ 和 $`\sigma/\alpha`$ 求导；线性路径上把 $`x_u=(1-u)x_\theta+u\epsilon_\theta`$ 代入 $`x_u+(u-s)v_\theta`$。

## 4. Euler 与 Heun：局部误差的阶

既然采样是解 ODE，就可以问：换更好的数值方法，同样的 NFE 能准多少。这一节用一般记号 $`\tfrac{dy}{ds}=F(y,s)`$：$`y`$ 是状态，$`s`$ 是自变量，$`F`$ 是斜率，$`h`$ 是步长（可正可负）。对采样而言 $`y=\bar x`$、$`s=\bar\sigma`$、$`F=\epsilon_\theta`$；本节的 $`s`$ 只是自变量的名字，不是 §1.1 的目标时刻。下标表示偏导，如 $`F_s=\partial F/\partial s`$。推导按标量写，向量情形把 $`F_y`$ 换成 Jacobian。

### 4.1 精确解的 Taylor 展开

要衡量一步走得多准，先写出精确解走一步是什么样，再逐项比较。

沿精确解，$`y'=F(y(s),s)`$。$`s`$ 变化时，$`F`$ 的两个自变量都在变，所以任何函数 $`G(y(s),s)`$ 对 $`s`$ 的导数是 $`G_s+G_yF`$。对 $`F`$ 用一次得 $`y''`$；再对 $`F_s`$ 和 $`F_yF`$ 各用一次，相加得 $`y'''`$：

```math
y''=F_s+F_y\,y'=F_s+F_yF,\qquad
y'''=F_{ss}+2F_{sy}F+F_{yy}F^2+F_y\,(F_s+F_yF),
```

所以

```math
y(s+h)=y+h\,y'+\frac{h^2}{2}\,y''+\frac{h^3}{6}\,y'''+O(h^4).
```

### 4.2 Euler：局部 $`O(h^2)`$，全局一阶

Euler 步 $`y_{\mathrm E}=y+h\,F(y,s)`$ 只保留了展开的前两项，与精确解相减：

```math
y(s+h)-y_{\mathrm E}=\frac{h^2}{2}\,y''+O(h^3).
```

这是**局部截断误差**：从精确的点出发走一步产生的误差。它正比于 $`h^2`$ 和轨迹的二阶导数（曲率）；轨迹是直线时 Euler 没有误差。

**从局部到全局。** 把区间走完需要 $`N\propto1/\lvert h\rvert`$ 步，每步新增 $`O(h^2)`$ 的误差。旧误差在后续步骤中会被放大或缩小，但放大倍数有界：若 $`F`$ 对 $`y`$ 的 Lipschitz 常数为 $`L`$，一步之内两条相邻轨迹的距离至多放大 $`(1+\lvert h\rvert L)`$ 倍，走完全程至多放大 $`(1+\lvert h\rvert L)^N\le e^{L\cdot\text{区间长度}}`$ 倍，与 $`h`$ 无关。于是全局误差是 $`N\cdot O(h^2)=O(h)`$：**局部 $`p+1`$ 阶，全局 $`p`$ 阶**。Euler 是一阶方法，步数翻倍误差减半。

### 4.3 Heun：局部 $`O(h^3)`$，全局二阶

Heun 方法先用 Euler 预测终点，再用起点和预测终点两处斜率的平均走一步：

```math
\tilde y=y+h\,F(y,s),\qquad
y_{\mathrm H}=y+\frac h2\Big[F(y,s)+F(\tilde y,\,s+h)\Big].
```

每步两次函数求值。我们要证明这个平均恰好补上了 Euler 漏掉的 $`\tfrac{h^2}{2}y''`$。把第二个斜率在 $`(y,s)`$ 处做二元 Taylor 展开，位移是 $`(\tilde y-y,\ h)=(hF,\ h)`$：

```math
\begin{aligned}
F(\tilde y,s+h)&=F+h\,(F_s+F_yF)+\frac{h^2}{2}\,(F_{ss}+2F_{sy}F+F_{yy}F^2)+O(h^3)\\ &=y'+h\,y''+\frac{h^2}{2}\,\big(y'''-F_y\,y''\big)+O(h^3),
\end{aligned}
```

第二行用了 §4.1 的两个恒等式：$`F_s+F_yF=y''`$，以及 $`y'''`$ 的前三项等于 $`y'''-F_yy''`$。代回 Heun 的更新：

```math
y_{\mathrm H}=y+h\,y'+\frac{h^2}{2}\,y''+\frac{h^3}{4}\,\big(y'''-F_y\,y''\big)+O(h^4).
```

与精确解相比，$`h`$ 和 $`h^2`$ 两项完全一致，差别从 $`h^3`$ 开始：

```math
y_{\mathrm H}-y(s+h)=h^3\Big(\frac{y'''}{12}-\frac{F_y\,y''}{4}\Big)+O(h^4).
```

局部误差 $`O(h^3)`$，按 §4.2 的论证全局误差 $`O(h^2)`$：步数翻倍，误差降到四分之一。

**直觉：** Euler 假设斜率在一步之内不变；Heun 用两端斜率的平均（梯形公式），相当于让斜率在一步内线性变化，于是把曲率造成的 $`h^2`$ 误差抵消掉。

**手算一步。** 数据取 $`\mathcal N(0,1)`$，斜率是 $`F=\bar\sigma\bar x/(1+\bar\sigma^2)`$（§1.2），精确解是 $`\bar x=\sqrt{1+\bar\sigma^2}`$（§6.2 推导，代入即可验证）。从 $`\bar\sigma=1`$、$`\bar x=1.414`$ 走到 $`\bar\sigma=0.5`$，$`h=-0.5`$，正确答案是 $`\sqrt{1.25}=1.118`$。

- Euler：起点斜率 $`1.414/2=0.707`$，得 $`1.414-0.5\times0.707=1.061`$，误差 $`0.057`$。
- Heun：预测终点 $`1.061`$ 处的斜率是 $`0.5\times1.061/1.25=0.424`$，平均斜率 $`0.566`$，得 $`1.414-0.283=1.131`$，误差 $`0.013`$。
- Euler 走两个半步（与 Heun 同为两次调用）：得 $`1.089`$，误差 $`0.029`$，正好约为一步 Euler 的一半。

把单步步长减半（走到 $`0.75`$），Euler 的单步误差从 $`0.057`$ 降到 $`0.0126`$，Heun 从 $`0.0133`$ 降到 $`0.0016`$，接近理论的 $`1/4`$ 和 $`1/8`$。

```python
def euler_step(xbar, s, s_next, eps):
    return xbar + (s_next - s) * eps(xbar, s)

def heun_step(xbar, s, s_next, eps):
    d = eps(xbar, s)                                  # 起点斜率 F(y, s)
    x_pred = xbar + (s_next - s) * d                  # Euler 预测 \tilde y
    return xbar + (s_next - s) * 0.5 * (d + eps(x_pred, s_next))   # 两端斜率的平均
```

![左：从噪声水平 0.6 一步走到 0.1，精确轨迹先降后升；Euler 沿起点斜率直线走到 0.45，偏离终点约 0.17；Heun 用两端斜率平均落在 0.60，偏离约 0.02。右：对数坐标下单步误差随步长变化，Euler 的点贴着斜率 2 的参考线，Heun 贴着斜率 3 的参考线](../assets/book09-local-error.png)

左图是一条轨迹；右图是 oracle 上 2000 个起点的平均，都从 $`\bar\sigma=0.6`$ 出发走一步：步长从 $`0.05`$ 减半到 $`0.025`$，Euler 的误差从 $`7.2\times10^{-4}`$ 降到 $`1.75\times10^{-4}`$（约 $`1/4`$），Heun 从 $`3.8\times10^{-5}`$ 降到 $`4.6\times10^{-6}`$（约 $`1/8`$），与 $`h^2`$、$`h^3`$ 一致。最右端步长 $`0.4`$ 时两者误差相近：阶数描述的是 $`h\to0`$ 的行为，步长大到跨过轨迹的一整个弯时，高阶方法没有优势。

**设计取舍。** 高阶方法每步要多次调用网络，比较必须在相同 NFE 下进行：Heun 走 $`N`$ 步的成本等于 Euler 走 $`2N`$ 步。当 NFE 很小（每步很大）时，一阶方法可能反而更准，§7 的图里可以直接看到这个交叉。EDM 的确定性采样器（原文 Algorithm 1）就是 $`(\bar\sigma,\bar x)`$ 坐标下的 Heun；它让最后一步走到 $`\bar\sigma=0`$ 并在这一步退回 Euler，因为 $`\bar\sigma=0`$ 处斜率 $`(\bar x-x_\theta)/\bar\sigma`$ 是 $`0/0`$。总 NFE 为 $`2N-1`$。

**推导起点：** $`y'=F(y,s)`$ 对 $`s`$ 求导两次；把 $`F(y+hF,\,s+h)`$ 在 $`(y,s)`$ 处展开。

## 5. 半线性结构与指数积分器

**本节的局部记号。** DPM-Solver 系列用半对数信噪比

```math
\lambda_u=\log\frac{\alpha_u}{\sigma_u}=\frac{\ell_u}{2},\qquad \bar\sigma_u=e^{-\lambda_u},
```

$`\ell_u=\log(\alpha_u^2/\sigma_u^2)`$ 是全书的对数信噪比。$`\lambda`$ 是“信号比噪声强多少”的对数刻度，采样时增大；一步 $`u\to s`$ 的步长记作 $`h=\lambda_s-\lambda_u\gt0`$。全书其余地方 $`\lambda`$ 表示损失权重，只有本章 §5–§7 例外。“$`\lambda`$ 均匀网格”就是 $`\log\bar\sigma`$ 上等距的网格。

### 5.1 问题：方程里有一部分根本不需要近似

在原坐标下，概率流 ODE 是

```math
\frac{dx}{du}=\underbrace{f(u)\,x}_{\text{线性，系数已知}}+\underbrace{\frac{g^2(u)}{2\sigma_u}\,\epsilon_\theta(x,u)}_{\text{非线性，只能调用网络}} .
```

这种“线性项 + 非线性项”的方程叫**半线性**（semi-linear）。通用求解器（对 $`u`$ 直接做 Euler 或 Runge–Kutta）把右端整体当黑箱，线性项和已知的系数 $`g^2/2\sigma`$ 也被离散近似了，白白引入误差。线性部分可以解析求解；只有 $`\epsilon_\theta`$ 沿轨迹的变化是真正未知的。

### 5.2 推导：常数变易法

目标是把 $`x_s`$ 写成“精确的线性部分 + 一个只含 $`\epsilon_\theta`$ 的积分”。

**第一步，解线性部分。** 去掉 $`\epsilon_\theta`$ 项的方程 $`\dot x=f(u)x`$ 的解是 $`x_s=x_u\exp\!\big(\int_u^sf(\tau)\,d\tau\big)`$（$`\tau`$ 是积分哑变量）。由 $`f=\dot\alpha/\alpha=\tfrac{d}{du}\log\alpha`$，这个指数等于 $`\alpha_s/\alpha_u`$。

**第二步，常数变易。** 设完整方程的解为 $`x(u)=\alpha(u)\,y(u)`$，即把第一步解里的常数换成待定函数。代入方程：$`\dot\alpha y+\alpha\dot y=f\alpha y+\tfrac{g^2}{2\sigma}\epsilon_\theta`$，而 $`\dot\alpha=f\alpha`$，两边的线性项抵消，剩下

```math
\frac{dy}{du}=\frac{g^2(u)}{2\,\alpha_u\,\sigma_u}\,\epsilon_\theta .
```

$`y`$ 就是 §3 的 $`\bar x`$，这里从解方程的角度重新得到了它。从 $`u`$ 积到 $`s`$ 再乘回 $`\alpha_s`$：

```math
x_s=\frac{\alpha_s}{\alpha_u}\,x_u+\alpha_s\int_u^s\frac{g^2(\tau)}{2\,\alpha_\tau\,\sigma_\tau}\,\epsilon_\theta(x_\tau,\tau)\,d\tau .
```

**第三步，换元到 $`\lambda`$。** 积分里的 $`g,\alpha,\sigma`$ 都来自噪声日程，换个变量就能全部消掉。$`\lambda=\log\alpha-\log\sigma`$，所以 $`\tfrac{d\lambda}{du}=\tfrac{\dot\alpha}{\alpha}-\tfrac{\dot\sigma}{\sigma}`$。把它代入 §3.1 的 $`g^2`$：

```math
g^2=2\sigma\dot\sigma-2\sigma^2\frac{\dot\alpha}{\alpha}=2\sigma^2\Big(\frac{\dot\sigma}{\sigma}-\frac{\dot\alpha}{\alpha}\Big)=-2\sigma^2\,\frac{d\lambda}{du}.
```

于是 $`\tfrac{g^2}{2\alpha\sigma}\,d\tau=-\tfrac{\sigma}{\alpha}\,d\lambda=-e^{-\lambda}\,d\lambda`$。$`\lambda`$ 关于 $`u`$ 单调，可以作为积分变量，记 $`\hat\epsilon_\theta(\lambda)`$ 为沿轨迹在 $`\lambda`$ 处的噪声预测：

```math
\boxed{\ x_s=\frac{\alpha_s}{\alpha_u}\,x_u-\alpha_s\int_{\lambda_u}^{\lambda_s}e^{-\lambda}\,\hat\epsilon_\theta(\lambda)\,d\lambda\ }
```

这是**精确**的（DPM-Solver 命题 3.1）。噪声日程只在端点的 $`\alpha,\sigma,\lambda`$ 里出现，积分里只剩已知的权重 $`e^{-\lambda}`$（就是 $`\bar\sigma`$）和网络输出。

**直觉：** 网络输出可以看成 $`\lambda`$ 的一条慢变曲线。用常数、直线去近似这条曲线，乘上 $`e^{-\lambda}`$ 后的积分都有闭式。这就是**指数积分器**（exponential integrator）：线性部分精确积，只近似 $`\hat\epsilon_\theta(\lambda)`$。

### 5.3 一阶：就是 DDIM

把 $`\hat\epsilon_\theta(\lambda)`$ 近似为起点处的常数 $`\epsilon_\theta(x_u,u)`$。剩下的积分

```math
\int_{\lambda_u}^{\lambda_s}e^{-\lambda}\,d\lambda=e^{-\lambda_u}-e^{-\lambda_s}=e^{-\lambda_s}\,(e^{h}-1),\qquad h=\lambda_s-\lambda_u ,
```

乘以 $`\alpha_s`$ 并用 $`\alpha_se^{-\lambda_s}=\sigma_s`$：

```math
x_s=\frac{\alpha_s}{\alpha_u}\,x_u-\sigma_s\,(e^{h}-1)\,\epsilon_\theta(x_u,u).
```

这是 DPM-Solver-1。它与 DDIM 完全相同：$`\sigma_s(e^h-1)=\alpha_s(\bar\sigma_u-\bar\sigma_s)`$，两边除以 $`\alpha_s`$ 就回到 §3 的 $`\bar x_s=\bar x_u+(\bar\sigma_s-\bar\sigma_u)\epsilon_\theta`$。用 §1.1 的数字再算一次：$`e^h=\bar\sigma_u/\bar\sigma_s=1.778`$（$`h=0.575`$），$`x_s=\tfrac{0.8}{0.6}\times1-0.6\times0.778\times0.5=1.333-0.233=1.1`$，第三次得到同一个数。三个名字，一个更新式：

> DDIM（$`\eta=0`$）＝ $`(\bar\sigma,\bar x)`$ 坐标下的 Euler ＝ 一阶指数积分器（DPM-Solver-1）。

**它在什么数据上精确。** 误差只来自 $`\epsilon_\theta`$ 沿轨迹的变化。拿它和“对原方程在 $`u`$ 上直接做 Euler”相比，两个极端各有胜负：

- **数据是单点 $`x_0=\mu`$，DDIM 精确。** 轨迹是 $`x_u=\alpha_u\mu+\sigma_u\epsilon`$，$`\epsilon`$ 沿轨迹不变，一步就到。直接 Euler 还要近似 $`\alpha_u,\sigma_u`$ 这两条已知的曲线，有误差。
- **数据是 $`\mathcal N(0,1)`$ 且走 VP 路径，直接 Euler 精确。** 边缘方差 $`\alpha_u^2+\sigma_u^2=1`$，所有时刻都是 $`\mathcal N(0,1)`$，score 是 $`-x`$，$`\epsilon^*=\sigma_ux`$。VP-SDE 有 $`f=-\tfrac12\beta`$、$`g^2=\beta`$（06 章 §3.1），原方程右端为 $`(-\tfrac{\beta}{2}+\tfrac{\beta}{2})x=0`$，轨迹是常数。同一条轨迹在 DDIM 坐标下是 $`\bar x=x/\alpha_u\propto\sqrt{1+\bar\sigma^2}`$（用 $`1/\alpha_u^2=1+\bar\sigma^2`$），是弯的。

下图对数据 $`\mathcal N(0,c^2)`$ 扫描 $`c`$（16 步，$`\lambda`$ 均匀网格）：

![数据为均值 0、标准差 c 的高斯时两种一阶离散的 16 步误差。DDIM 的误差与 c 成正比，c 趋于 0 时趋于 0。对 VP 方程在 u 上直接 Euler 的误差在 c 等于 1 处降到 0，在 c 很小时保持在 0.003 左右。两条曲线在 c 约 0.1 处相交](../assets/book09-exponential-integrator.png)

| 数据标准差 $`c`$ | 0 | 0.03 | 0.1 | 0.5 | 1 |
| --- | --- | --- | --- | --- | --- |
| 在 $`u`$ 上直接 Euler | $`2.5\times10^{-3}`$ | $`5.8\times10^{-3}`$ | $`1.2\times10^{-2}`$ | $`2.7\times10^{-2}`$ | 0 |
| DDIM | 0 | $`3.7\times10^{-3}`$ | $`1.2\times10^{-2}`$ | $`6.1\times10^{-2}`$ | $`1.2\times10^{-1}`$ |

两者都是一阶方法，常数取决于数据尺度。DDIM 坐标里没有内置的尺度：把数据放大 $`k`$ 倍，轨迹和误差都放大 $`k`$ 倍，相对误差不变（表中 DDIM 一行与 $`c`$ 成正比）。VP 路径内置了一个尺度 1：数据方差等于 1 时边缘不随时间变，离 1 越远，$`x_u`$ 在时间上变化越大。所以数据标准差接近 1 时直接 Euler 的常数更小，数据集中在远小于 1 的范围时 DDIM 更小。

§1.2 的混合数据不是高斯，同样的规律仍然成立。把混合数据整体缩放 $`k`$ 倍（16 步，$`\lambda`$ 均匀网格），误差除以数据标准差：

| 数据标准差（$`k`$） | 0.027（0.05） | 0.11（0.2） | 0.27（0.5） | 0.54（1） | 1.00（1.85） | 1.62（3） |
| --- | --- | --- | --- | --- | --- | --- |
| 在 $`u`$ 上直接 Euler | 0.131 | 0.074 | 0.055 | 0.043 | 0.037 | 0.053 |
| DDIM | 0.107 | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 |

DDIM 的相对误差恒为 0.10（最小的 $`k`$ 处略高，因为数据尺度已接近终点噪声级 $`0.002`$）；直接 Euler 在标准差为 1 附近最小，标准差降到 0.03 时反而比 DDIM 差。本章原始的混合数据标准差是 $`0.54`$，落在直接 Euler 有利的一侧，§7 的图里它比 DDIM 准约 2.4 倍。实际的像素或潜变量通常归一化到单位量级，所以真实模型上也会出现这个现象。

那为什么还要用指数积分器？它的价值不在一阶的常数，而在把问题化成了“近似一个慢变函数 $`\hat\epsilon_\theta(\lambda)`$ 的积分”。更新式与噪声日程无关、可以任意跳步，高阶推广也只需对这一个函数做多项式近似。

### 5.4 二阶：DPM-Solver-2

一阶法把网络输出当常数，二阶法把它当直线。先算出“直线”应该贡献多少，再想办法用一次额外的网络调用得到斜率。

**展开。** 把 $`\hat\epsilon_\theta`$ 在 $`\lambda_u`$ 处展开到一阶：

```math
\hat\epsilon_\theta(\lambda)=\hat\epsilon_\theta(\lambda_u)+(\lambda-\lambda_u)\,\hat\epsilon_\theta'(\lambda_u)+O\big((\lambda-\lambda_u)^2\big).
```

代入精确解，需要第二个积分。令 $`\xi=\lambda-\lambda_u`$，分部积分给出 $`\int_0^h\xi e^{-\xi}d\xi=\big[-\xi e^{-\xi}\big]_0^h+\int_0^he^{-\xi}d\xi=-he^{-h}+1-e^{-h}=1-(1+h)e^{-h}`$：

```math
\int_{\lambda_u}^{\lambda_s}e^{-\lambda}(\lambda-\lambda_u)\,d\lambda=e^{-\lambda_u}\big[1-(1+h)e^{-h}\big]=e^{-\lambda_s}\,(e^{h}-1-h),
```

最后一步用了 $`e^{-\lambda_u}=e^{-\lambda_s}e^{h}`$。于是

```math
x_s=\frac{\alpha_s}{\alpha_u}\,x_u-\sigma_s\,(e^h-1)\,\hat\epsilon_\theta(\lambda_u)-\sigma_s\,(e^h-1-h)\,\hat\epsilon_\theta'(\lambda_u)+O(h^3).
```

余项是 $`O(h^3)`$：被略去的项至多是 $`\xi^2`$ 的常数倍，而 $`\int_0^h\xi^2e^{-\xi}d\xi\le\int_0^h\xi^2d\xi=h^3/3`$。

**用一次额外的网络调用代替导数。** $`\hat\epsilon_\theta'`$ 是网络输出沿轨迹的导数（状态和噪声水平同时在变），不能直接算。DPM-Solver-2 取 $`\lambda`$ 的中点 $`\lambda_r=\lambda_u+h/2`$，先用一阶公式走半步，再用中点处的网络输出走整步：

```math
\begin{aligned}
x_r&=\frac{\alpha_r}{\alpha_u}\,x_u-\sigma_r\,(e^{h/2}-1)\,\epsilon_\theta(x_u,u),\\ x_s&=\frac{\alpha_s}{\alpha_u}\,x_u-\sigma_s\,(e^h-1)\,\epsilon_\theta(x_r,r).
\end{aligned}
```

**为什么是二阶。** 分两步核对。(i) $`x_r`$ 是一阶方法走半步的结果，与精确轨迹上的点相差 $`O(h^2)`$（§4.2 的局部误差）；网络对输入 Lipschitz 连续，所以 $`\epsilon_\theta(x_r,r)=\hat\epsilon_\theta(\lambda_r)+O(h^2)=\hat\epsilon_\theta(\lambda_u)+\tfrac h2\hat\epsilon_\theta'(\lambda_u)+O(h^2)`$。(ii) 代入第二行，$`\hat\epsilon_\theta'`$ 的系数是 $`-\sigma_s(e^h-1)\tfrac h2`$，精确展开里是 $`-\sigma_s(e^h-1-h)`$。两者按 $`h`$ 展开：

```math
(e^h-1)\,\frac h2=\frac{h^2}{2}+\frac{h^3}{4}+\cdots,\qquad e^h-1-h=\frac{h^2}{2}+\frac{h^3}{6}+\cdots,
```

$`h^2`$ 项相同，差别是 $`O(h^3)`$；(i) 中的 $`O(h^2)`$ 误差乘上系数 $`(e^h-1)=O(h)`$ 也是 $`O(h^3)`$。所以局部误差 $`O(h^3)`$，全局二阶（DPM-Solver 定理 3.2）。

**直觉：** 这是数值分析里的中点法，只是“中点”取在 $`\lambda`$ 上，并且线性部分用精确系数。除以 $`\alpha`$ 换到 DDIM 坐标后，两行分别是 $`\bar x_r=\bar x_u+(\bar\sigma_r-\bar\sigma_u)\epsilon_\theta(x_u,u)`$ 和 $`\bar x_s=\bar x_u+(\bar\sigma_s-\bar\sigma_u)\epsilon_\theta(x_r,r)`$，其中 $`\bar\sigma_r=\sqrt{\bar\sigma_u\bar\sigma_s}`$ 是几何中点。与 Heun 相比：同一个 ODE、同一组坐标，Heun 平均两端斜率，DPM-Solver-2 只用中点斜率。

**手算一步。** 仍用 §4.3 的 $`\mathcal N(0,1)`$ 数据，从 $`\bar\sigma=1`$、$`\bar x=1.414`$ 走到 $`\bar\sigma=0.25`$，正确答案 $`\sqrt{1.0625}=1.031`$。几何中点是 $`\sqrt{1\times0.25}=0.5`$，走半步到 $`1.061`$，那里的斜率是 $`0.424`$（两个数都在 §4.3 算过）。用它走整步：$`1.414-0.75\times0.424=1.096`$，误差 $`0.065`$。DDIM 一步得 $`1.414-0.75\times0.707=0.884`$，误差 $`0.147`$。

```python
def dpm_solver_2(x, a_u, sig_u, a_s, sig_s, eps):     # 从 u 到 s；eps(x, alpha, sigma)
    lam_u, lam_s = np.log(a_u / sig_u), np.log(a_s / sig_s)
    h = lam_s - lam_u
    lam_r = lam_u + h / 2                             # lambda 的中点
    a_r, sig_r = 1 / np.sqrt(1 + np.exp(-2 * lam_r)), 1 / np.sqrt(1 + np.exp(2 * lam_r))  # VP: a^2 + sig^2 = 1
    x_r = a_r / a_u * x - sig_r * (np.exp(h / 2) - 1) * eps(x, a_u, sig_u)     # 一阶公式走半步
    return a_s / a_u * x - sig_s * (np.exp(h) - 1) * eps(x_r, a_r, sig_r)      # 用中点处的输出走整步
```

### 5.5 数据预测形式与多步法：DPM-Solver++

**换成数据预测。** 同一个精确解也可以用 $`x_\theta`$ 来写，被积分的就变成一个有界的量。在 DDIM 坐标下 $`\tfrac{d\bar x}{d\bar\sigma}=\epsilon_\theta`$，而 $`\bar\sigma=e^{-\lambda}`$，所以 $`\tfrac{d\bar x}{d\lambda}=-e^{-\lambda}\epsilon_\theta`$。考虑另一个归一化 $`x/\sigma=\bar x\,e^{\lambda}`$，乘积求导：

```math
\frac{d}{d\lambda}\Big(\frac{x}{\sigma}\Big)=e^{\lambda}\bar x+e^{\lambda}\frac{d\bar x}{d\lambda}=e^{\lambda}\big(\bar x-e^{-\lambda}\epsilon_\theta\big)=e^{\lambda}\,x_\theta ,
```

最后一步用了 $`x_\theta=\bar x-\bar\sigma\epsilon_\theta`$。从 $`\lambda_u`$ 积到 $`\lambda_s`$：

```math
x_s=\frac{\sigma_s}{\sigma_u}\,x_u+\sigma_s\int_{\lambda_u}^{\lambda_s}e^{\lambda}\,\hat x_\theta(\lambda)\,d\lambda .
```

这是 DPM-Solver++ 的出发点（原文命题 4.1）。把 $`\hat x_\theta`$ 取为常数，$`\int e^\lambda d\lambda=e^{\lambda_s}(1-e^{-h})`$，$`\sigma_se^{\lambda_s}=\alpha_s`$：

```math
x_s=\frac{\sigma_s}{\sigma_u}\,x_u+\alpha_s\,(1-e^{-h})\,x_\theta(x_u,u).
```

它仍是 DDIM：代入 $`x_\theta=(x_u-\sigma_u\epsilon_\theta)/\alpha_u`$ 和 $`\alpha_se^{-h}=\alpha_u\sigma_s/\sigma_u`$，$`x_u`$ 的系数合并为 $`\alpha_s/\alpha_u`$，$`\epsilon_\theta`$ 的系数是 $`-(\alpha_s\sigma_u/\alpha_u-\sigma_s)=-\sigma_s(e^h-1)`$，与 §5.3 相同。从二阶开始才不同，因为“$`\epsilon_\theta`$ 在一步内线性变化”和“$`x_\theta`$ 在一步内线性变化”是两个不同的近似。

**为什么换。** 强引导（10 章）下网络输出被放大，$`\epsilon`$ 形式的高阶外推容易把样本推出数据范围；$`x_\theta`$ 本身就在数据空间，可以直接做阈值截断，高阶项外推的是一个有界量。动机与实验见 DPM-Solver++ §3–§4，引导本身留给 10 章。

**多步法（2M）。** 单步二阶方法每步要两次网络调用。多步法改用**上一步已经算过的** $`x_\theta`$ 来估计斜率，每步只需一次新调用。设上一步步长为 $`h_{\mathrm{prev}}`$，当前步长为 $`h`$。用过去两个点的差分估计 $`x_\theta`$ 对 $`\lambda`$ 的斜率，再线性外推半步，到达当前区间的中点：

```math
D=x_\theta(u)+\frac h2\cdot\frac{x_\theta(u)-x_\theta(u_{\mathrm{prev}})}{h_{\mathrm{prev}}}
=\Big(1+\frac{1}{2r}\Big)\,x_\theta(u)-\frac{1}{2r}\,x_\theta(u_{\mathrm{prev}}),\qquad r=\frac{h_{\mathrm{prev}}}{h}.
```

这里 $`x_\theta(u)`$ 是 $`x_\theta(x_u,u)`$ 的简写，$`r`$ 是步长比（不再是 §5.4 的中点时刻）。把 $`D`$ 放进一阶公式：

```math
x_s=\frac{\sigma_s}{\sigma_u}\,x_u+\alpha_s\,(1-e^{-h})\,D .
```

它和 §5.4 的中点法是同一个想法，只是中点处的值靠外推得到，不靠额外的网络调用。第一步没有历史，退回一阶。

**手算一步。** 用 §1.1 的数字，$`1-e^{-h}=1-0.75/1.333=0.4375`$。不外推时 $`D=x_\theta=1`$，$`x_s=0.75\times1+0.8\times0.4375\times1=1.1`$，仍是 DDIM。若上一步的预测是 $`0.8`$ 且 $`r=1`$，预测正在上升，$`D=1.5\times1-0.5\times0.8=1.1`$，$`x_s=1.135`$。

```python
def dpmpp_2m_step(x, x0_cur, x0_prev, a_s, sig_u, sig_s, h, h_prev):
    r = h_prev / h
    D = (1 + 0.5 / r) * x0_cur - 0.5 / r * x0_prev   # x_theta 外推到区间中点
    return sig_s / sig_u * x + a_s * (1 - np.exp(-h)) * D
```

**设计取舍。** 同为二阶，多步法 $`N`$ 次调用走 $`N`$ 步，单步法只能走 $`N/2`$ 步，步长小一半意味着误差常数小约四倍，所以少步时多步法通常更省。代价是外推依赖相邻步长比 $`r`$ 温和；网格步长变化剧烈时外推不可靠，§7 会看到这一点。

**推导起点：** 设 $`x=\alpha(u)\,y(u)`$ 代入 $`\dot x=fx+\tfrac{g^2}{2\sigma}\epsilon_\theta`$；再用 $`g^2=-2\sigma^2\,d\lambda/du`$ 换元。

## 6. 步数网格：把步子花在轨迹弯的地方

### 6.1 问题

采样器决定一步怎么走，网格 $`\bar\sigma_0\gt\bar\sigma_1\gt\cdots\gt\bar\sigma_N`$ 决定每步走多远。噪声水平跨越 $`0.002`$ 到 $`80`$ 近五个数量级，节点怎么放比用哪个二阶方法影响更大。

### 6.2 推导：曲率在哪里

§4.2 说 Euler 一步的误差约是 $`\tfrac12h^2\lvert\bar x''\rvert`$，$`\bar x''=d^2\bar x/d\bar\sigma^2`$ 是轨迹在 DDIM 坐标下的曲率。知道曲率在哪里大，就知道步子该在哪里小。用一个能算到底的例子：数据为 $`\mathcal N(0,c^2)`$，$`\epsilon^*=\bar\sigma\bar x/(c^2+\bar\sigma^2)`$（§1.2）。把 ODE 里的 $`\bar x`$ 和 $`\bar\sigma`$ 分到两边再积分：

```math
\frac{d\bar x}{\bar x}=\frac{\bar\sigma\,d\bar\sigma}{c^2+\bar\sigma^2}
\quad\Longrightarrow\quad
\bar x(\bar\sigma)=K\sqrt{c^2+\bar\sigma^2},
```

$`K`$ 由初值决定。求两次导：

```math
\frac{d\bar x}{d\bar\sigma}=\frac{K\bar\sigma}{\sqrt{c^2+\bar\sigma^2}},\qquad
\frac{d^2\bar x}{d\bar\sigma^2}=\frac{K\,c^2}{(c^2+\bar\sigma^2)^{3/2}} .
```

- $`\bar\sigma\gg c`$：曲率 $`\approx Kc^2/\bar\sigma^3`$，按三次方衰减，轨迹是直线 $`\bar x\approx K\bar\sigma`$；
- $`\bar\sigma\ll c`$：曲率 $`\approx K/c`$，保持在最大值。

取 $`c=K=1`$：$`\bar\sigma=0.1,\,1,\,10`$ 处的曲率是 $`0.99,\,0.35,\,0.001`$。**曲率集中在 $`\bar\sigma`$ 不超过数据尺度 $`c`$ 的区域**，更高的噪声水平上轨迹几乎是直的。

噪声极低的一段曲率虽大，但总长只有 $`\bar\sigma`$ 那么短，也用不了几步。取步长正比于噪声级，$`h=a\bar\sigma`$，一步的误差是 $`\tfrac12a^2\bar\sigma^2\bar x''\propto\bar\sigma^2/(c^2+\bar\sigma^2)^{3/2}`$，两头都趋于 0，在 $`\bar\sigma=\sqrt2\,c`$ 处最大。所以最费步数的是噪声级与数据尺度相当的那一段。

真实数据有多个尺度（整体布局、物体、纹理），弯曲发生在多个噪声水平上，最细的尺度决定了网格要密到多低的 $`\bar\sigma`$。下图左是 oracle 上实测的曲率：$`\bar\sigma`$ 低于最窄成分的宽度 $`0.02`$ 后逐渐进入平台，高过数据的整体尺度后按 $`\bar\sigma^{-3}`$ 下降，从 $`\bar\sigma=0.01`$ 到 $`\bar\sigma=80`$ 相差七个数量级。

**最优步长分布。** 总步数固定为 $`N`$，怎么分配才能让各步误差之和最小？用 $`n(\bar\sigma)`$ 表示单位 $`\bar\sigma`$ 上放多少个节点，步长 $`h=1/n`$，曲率的绝对值记作 $`\kappa(\bar\sigma)`$。各步局部误差之和为

```math
\sum_i\tfrac12h_i^2\kappa_i\ \approx\ \int\tfrac12\,h\,\kappa\,d\bar\sigma=\frac12\int\frac{\kappa(\bar\sigma)}{n(\bar\sigma)}\,d\bar\sigma,
\qquad\text{约束}\ \int n(\bar\sigma)\,d\bar\sigma=N .
```

（把求和写成积分用了“每个步长 $`h_i`$ 覆盖长度 $`h_i`$ 的区间”。）用 Lagrange 乘子 $`\nu`$ 处理约束，对每个 $`\bar\sigma`$ 处的 $`n`$ 求导并令其为零：$`-\kappa/(2n^2)+\nu=0`$，所以

```math
n(\bar\sigma)\propto\sqrt{\kappa(\bar\sigma)},\qquad h(\bar\sigma)\propto\kappa(\bar\sigma)^{-1/2}.
```

曲率大的地方步子小。上面 $`c=1`$ 的例子里，$`\bar\sigma=10`$ 处的步子应是 $`\bar\sigma=1`$ 处的 $`\sqrt{0.35/0.001}\approx19`$ 倍。对高噪声端 $`\kappa\propto\bar\sigma^{-3}`$，最优步长 $`h\propto\bar\sigma^{3/2}`$：噪声越大步子越大，而且比正比于 $`\bar\sigma`$ 增长得还快。这个估计没有计入误差向终点传播时的放大或衰减，用来判断趋势足够。

### 6.3 EDM 的 $`\rho`$ 网格

EDM 用一个参数 $`\rho`$ 定义一族网格：让 $`\bar\sigma^{1/\rho}`$ 在两个端点之间均匀分布，

```math
\bar\sigma_i=\Big(\bar\sigma_{\max}^{1/\rho}+\frac{i}{N}\big(\bar\sigma_{\min}^{1/\rho}-\bar\sigma_{\max}^{1/\rho}\big)\Big)^{\rho},\qquad i=0,\ldots,N .
```

（EDM 原文在 $`\bar\sigma_{\min}`$ 之后再加一个终点 $`0`$，所以分母是 $`N-1`$；本章实验统一停在 $`\bar\sigma_{\min}`$。）步长怎么随噪声水平变：$`\bar\sigma^{1/\rho}`$ 对 $`i`$ 是线性的，求导得 $`\tfrac1\rho\bar\sigma^{1/\rho-1}\tfrac{d\bar\sigma}{di}=\text{常数}`$，所以

```math
h(\bar\sigma)=\Big\lvert\frac{d\bar\sigma}{di}\Big\rvert\ \propto\ \bar\sigma^{\,1-1/\rho}.
```

- $`\rho=1`$：$`h`$ 为常数，$`\bar\sigma`$ 上均匀。16 步时步长为 5，最后一步从 $`\bar\sigma=5`$ 直接跳到 $`0.002`$，所有弯曲被一步跨过；
- $`\rho\to\infty`$：$`h\propto\bar\sigma`$，即 $`\log\bar\sigma=-\lambda`$ 上均匀，这是 DPM-Solver 在步数少时用的网格（原文 §3.3）；
- $`\rho=7`$：EDM 的默认值，介于两者之间并接近后者。

看 $`N=2`$ 时唯一的中间节点落在哪里就很清楚：$`\rho=1`$ 是 $`40`$，$`\rho=7`$ 是 $`\big(\tfrac{1.870+0.412}{2}\big)^7=2.5`$，$`\lambda`$ 均匀是 $`\sqrt{80\times0.002}=0.4`$。

与 §6.2 对照：高噪声端的最优步长 $`\propto\bar\sigma^{3/2}`$，指数 $`1-1/\rho`$ 最多到 1，所以高噪声端希望 $`\rho`$ 大。低噪声端相反：曲率平台区（$`\bar\sigma`$ 小于最细的数据尺度）的最优步长是常数，$`\lambda`$ 均匀网格在那里分得过细。两头的得失相抵，$`\rho`$ 大到一定程度后误差不再下降。

![左：对数坐标下轨迹曲率的均方根随噪声水平的变化，在 0.01 以下约为 30，随后下降，在 1 以上按负三次方下降到 1e-6。中：16 步时五种网格的节点位置，rho=1 的节点全部挤在 5 到 80 之间，rho=3、rho=7、lambda 均匀依次向低噪声端展开，VP 线性日程的 u 均匀网格节点集中在 0.2 到 80。右：同为 32 次网络调用时误差随 rho 的变化，DDIM 与 Heun 从 rho=1 到 rho=5 下降一到两个量级后持平，DPM-Solver++(2M) 从 rho=1.5 起持续下降](../assets/book09-grid.png)

右图的实测（同为 32 NFE）：

| 网格 | $`\rho=1`$ | $`\rho=3`$ | $`\rho=7`$ | $`\lambda`$ 均匀 | VP 日程 $`u`$ 均匀 |
| --- | --- | --- | --- | --- | --- |
| DDIM，32 步 | 0.40 | 0.041 | 0.028 | 0.027 | 0.025 |
| Heun，16 步 | 1.67 | 0.067 | 0.026 | 0.025 | 0.045 |
| DPM-Solver++(2M)，32 步 | 0.18 | 0.043 | 0.0077 | 0.0041 | 0.14 |

三点观察：

1. $`\rho=1`$ 对三种方法都最差，对 DDIM 和 Heun 差一到两个数量级。这就是“低噪声端必须加密”。
2. 对 DDIM 和 Heun，$`\rho\ge5`$ 之后差别很小，与上面的分析一致。VP 线性日程的 $`u`$ 均匀网格（DDIM 论文的默认做法）对一阶方法也够用：$`u`$ 上均匀的节点换到 $`\bar\sigma`$ 上本来就向低噪声端集中（中图最下一行），只是最后一步从 $`0.2`$ 直接跳到终点。
3. 多步法对网格最敏感。它的外推希望相邻步长比接近 1，$`\lambda`$ 均匀网格正好满足（$`r=1`$）；$`u`$ 均匀网格在 $`\lambda`$ 上的步长变化剧烈，误差大了三十多倍。

**设计取舍。** EDM 报告 $`\rho=3`$ 使各步截断误差大致相等，但 $`\rho`$ 取 5 到 10 的图像质量明显更好，据此推断低噪声端的误差对感知质量影响更大（EDM §3）。这是在真实网络和 FID 上的经验结论；本章的 oracle 只度量轨迹误差，在这个度量下同样是大 $`\rho`$ 更好。分辨率升高时合适的噪声范围整体平移，网格也要跟着平移，见 [13 章](13-high-resolution-efficiency.md)。

```python
def edm_grid(n, s_min=0.002, s_max=80.0, rho=7.0):
    i = np.arange(n + 1) / n
    return (s_max ** (1 / rho) + i * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho

print(np.round(edm_grid(8), 3))   # [80. 39.017 17.528 7.101 2.515 0.743 0.17 0.026 0.002]
```

**推导起点：** 数据 $`\mathcal N(0,c^2)`$ 时解出 $`\bar x=K\sqrt{c^2+\bar\sigma^2}`$ 并求二阶导；在 $`\int n\,d\bar\sigma=N`$ 下最小化 $`\int\kappa/n\,d\bar\sigma`$。

## 7. 核心实验：误差–步数图

把前面所有采样器放在同一个 oracle 上。设定见 §1.2：4000 个初始噪声，误差是终点与参考解之差的平均绝对值，横轴是 NFE（Heun 和 DPM-Solver-2 每步两次调用）。

![对数坐标下的误差与网络调用次数。左：lambda 均匀网格上五种采样器，DDIM 和对 VP 方程直接 Euler 两条线与斜率 -1 的参考线平行，Heun、DPM-Solver-2、DPM-Solver++(2M) 与斜率 -2 的参考线平行；在 16 次调用及以下 Heun 的误差高于两种一阶方法，DPM-Solver++(2M) 从 8 次调用起一直最低。中：DDIM 在五种网格上，rho=1 远高于其余四条几乎重合的线。右：DPM-Solver++(2M) 在五种网格上，lambda 均匀最低，rho=7 次之，rho=3 和 u 均匀更高，rho=1 不收敛](../assets/book09-error-vs-nfe.png)

$`\lambda`$ 均匀网格上的数字（左图）：

| NFE | 在 $`u`$ 上直接 Euler | DDIM | Heun | DPM-Solver-2 | DPM-Solver++(2M) |
| --- | --- | --- | --- | --- | --- |
| 8 | 0.049 | 0.106 | 0.88 | 0.26 | 0.047 |
| 16 | 0.023 | 0.054 | 0.13 | 0.051 | 0.015 |
| 32 | 0.011 | 0.027 | 0.025 | 0.012 | 0.0041 |
| 64 | 0.0054 | 0.013 | 0.0057 | 0.0031 | 0.0010 |
| 128 | 0.0029 | 0.0067 | 0.0014 | 0.00075 | 0.00027 |
| 256 | 0.0013 | 0.0035 | 0.00029 | 0.00017 | 0.000043 |

作为参照，数据的整体标准差是 $`0.54`$，最窄成分的宽度是 $`0.02`$。

**读图。**

1. **阶数就是斜率。** NFE 从 32 到 256 增大 8 倍：DDIM 的误差降到 $`1/7.7`$，直接 Euler 降到 $`1/8.5`$，都是一阶；Heun 降到 $`1/86`$，DPM-Solver-2 降到 $`1/73`$，DPM-Solver++(2M) 降到 $`1/97`$，对应二阶的 $`8^2=64`$ 上下。§4 和 §5.4 的 Taylor 展开在这里得到验证。
2. **少步时高阶方法没有优势。** 8 NFE 时 Heun 只有 4 步，每步在 $`\lambda`$ 上跨 2.6，误差 $`0.88`$ 比数据的标准差还大；同样的预算 DDIM 走 8 步，误差 $`0.11`$。Heun 与 DDIM 的交叉点在 32 NFE 附近。原因同 §4.3：步长大到跨过轨迹的弯时，高阶展开的前提不成立。
3. **多步法在全范围最省。** DPM-Solver++(2M) 每步一次调用却有二阶精度，16 NFE 时误差 $`0.015`$，比 DDIM 小 3.6 倍，比同为二阶的 DPM-Solver-2 小 3.4 倍；后者要到 32 NFE 才达到相近水平。这解释了它（以及同类的 UniPC）为什么成为实际系统的默认采样器。
4. **同为一阶，坐标决定常数。** 直接 Euler 比 DDIM 准约 2.4 倍，原因在 §5.3：这份数据的整体方差接近 VP 的单位方差。两者斜率相同。
5. **网格的影响不亚于方法。** 中、右两图：$`\rho=1`$ 的 DDIM 到 256 步误差仍有 $`0.12`$，比 $`\lambda`$ 均匀网格的 8 步还差；DPM-Solver++(2M) 在 $`u`$ 均匀网格上 64 步的误差（$`0.031`$）比它在 $`\lambda`$ 均匀网格上 16 步的误差（$`0.015`$）还大。

**适用范围。** 这个实验度量的是纯离散误差：score 精确、一维、用轨迹误差而不是感知指标。真实模型还有网络误差，图像质量的评价（14 章）也不等于轨迹误差；一旦离散误差降到网络误差以下，再加步数就没有收益，这是实际系统里 20 到 50 步就饱和的原因。阶数、交叉点的存在、网格的重要性这三个结论不依赖这些简化；具体的交叉位置和常数依赖数据与模型。真实图像模型上的步数对比见[图像 flow 实验](../chapters/07-image-flow-lab.md)的 `image_solver_study`，那里没有解析真解，比较的是相邻步数方案之间的差。

## 8. 随机采样与确定采样

### 8.1 问题

§2 的 $`\eta`$ 给出了从确定到随机的一族采样器，§7 只比较了确定的那一端。采样过程中要不要注入新噪声？

### 8.2 机制：Langevin 把样本拉回正确的边缘

06 章的结论：反向 SDE 可以拆成“概率流 ODE + 一份 Langevin 动力学”。Langevin 动力学是在固定的噪声水平 $`\bar\sigma`$ 上，一边沿 score 往高密度处走，一边加噪：$`d\bar x=\nabla\log p_{\bar\sigma}(\bar x)\,d\tau+\sqrt{2}\,dw`$（$`\tau`$ 是它自己的时间）。$`p_{\bar\sigma}`$ 是它的不变分布：无论从哪里出发，走久了都会变成 $`p_{\bar\sigma}`$（04 章）。两部分的分工：

- ODE 部分把 $`p_{\bar\sigma}`$ 运输到更低噪声水平的边缘。它是确定的映射，**输入分布有偏差，输出分布就带着这份偏差**。
- Langevin 部分不改变噪声水平，但不管当前分布是什么，都把它往 $`p_{\bar\sigma}`$ 拉。之前步骤累积的误差（离散误差、更高噪声水平上的网络误差）在这里被部分抹掉。

所以随机性的作用是**纠错**。它的代价有两个：注入的噪声要靠后续步骤去掉，等效于需要更多步数；Langevin 自己用的 score 若不准，它收敛到的也不是正确的分布。

### 8.3 EDM 的 churn：先加噪，再确定地走

EDM 的随机采样器（原文 Algorithm 2）把这个机制实现成每步两个动作。当前在 $`\bar\sigma_i`$：

1. **加噪**，把噪声水平抬高到 $`\hat\sigma=(1+\gamma)\,\bar\sigma_i`$：$`\hat x=\bar x_i+\sqrt{\hat\sigma^2-\bar\sigma_i^2}\;z`$；
2. **确定地走**，用 Heun 从 $`\hat\sigma`$ 走到 $`\bar\sigma_{i+1}`$。

**为什么加噪这一步是精确的。** 若 $`\bar x_i\sim p_{\bar\sigma_i}`$，即 $`\bar x_i=x_0+\bar\sigma_i\epsilon`$，再加上独立的 $`\mathcal N(0,(\hat\sigma^2-\bar\sigma_i^2)I)`$，两份独立高斯噪声的方差相加为 $`\hat\sigma^2`$，所以 $`\hat x\sim p_{\hat\sigma}`$。加噪不需要网络，也没有离散误差；它把样本沿正向过程往回推了一小段，后面的确定步再走回来。来回一趟合起来不改变目标边缘，却用新噪声替换掉了一部分旧噪声，这正是 Langevin 的效果。

**手算：误差怎样被冲淡。** 数据为 $`\mathcal N(0,1)`$，在 $`\bar\sigma=1`$ 处正确的方差是 $`2`$。设前面走偏了，样本方差是 $`2.4`$，偏大 20%。

- 只走 ODE：$`\bar x`$ 与 $`\sqrt{1+\bar\sigma^2}`$ 成比例缩放，样本方差和正确方差同比例变小，**20% 的偏差一直保留到终点**。
- 先加方差为 $`1`$ 的噪声，到 $`\hat\sigma=\sqrt2`$：样本方差 $`3.4`$，正确值 $`3`$，偏差降到 13%。再用 ODE 走回 $`\bar\sigma=1`$，偏差仍是 13%。每来回一次，偏差乘 $`2/3`$。

参数（$`S_{\mathrm{churn}}`$ 等是原文的参数名，与信噪比 $`S`$ 无关）：$`\gamma=\min(S_{\mathrm{churn}}/N,\ \sqrt2-1)`$，只在 $`\bar\sigma_i\in[S_{\mathrm{tmin}},S_{\mathrm{tmax}}]`$ 内启用；上限 $`\sqrt2-1`$ 保证新加的噪声方差不超过已有的噪声方差。

```python
def churn_step(xbar, s, s_next, eps, gamma, rng):
    s_hat = s * (1 + gamma)                                           # 抬高后的噪声水平 \hat\sigma
    xbar = xbar + np.sqrt(s_hat**2 - s**2) * rng.standard_normal(xbar.shape)
    return heun_step(xbar, s_hat, s_next, eps)                        # 从 \hat\sigma 确定地走到下一个节点
```

**与 DDIM 的 $`\eta`$ 的关系。** §2.2 的读法是“把预测噪声的一部分换成新噪声”：先确定地走到比目标更低的噪声水平 $`\sqrt{\sigma_s^2-\tilde\sigma^2}`$，再加噪 $`\tilde\sigma`$ 补回目标水平。churn 是先加噪再走，$`\eta\gt0`$ 是先走过头再加噪，两者都是在确定步之间插入一次精确的正向加噪。

### 8.4 实测：随机性什么时候有益

随机采样器没有“同一初始噪声的参考解”，所以这里换一个度量：5 万个样本的终点分布与精确数据分布之间的一维 Wasserstein-1 距离 $`W_1`$（排序后的样本与精确分位数之差的平均绝对值）。起点取精确的 $`p_{\bar\sigma_{\max}}`$，网格为 $`\rho=7`$，churn 取最大值 $`\gamma=\sqrt2-1`$ 并在全程启用。5 万个精确数据样本自身的 $`W_1`$ 约为 $`0.003`$，低于这个水平的差别是统计噪声。

![左：score 精确时四种采样器的 W1 距离随网络调用次数下降，确定性 Heun 在 32 次调用以上最低，加了 churn 的 Heun 和 eta=1 的 DDIM 始终高于各自的确定版本。右：噪声预测整体放大 5% 时，确定性 Heun 与 eta=0 的 DDIM 停在 0.07 左右不再下降，加 churn 的 Heun 降到 0.006，eta=1 的 DDIM 降到 0.015](../assets/book09-stochastic.png)

| NFE | Heun | Heun + churn | DDIM $`\eta=0`$ | DDIM $`\eta=1`$ |
| --- | --- | --- | --- | --- |
| **score 精确** | | | | |
| 16 | 0.097 | 0.222 | 0.056 | 0.087 |
| 64 | 0.0047 | 0.019 | 0.015 | 0.019 |
| 256 | 0.0019 | 0.0035 | 0.0045 | 0.0052 |
| **$`\epsilon`$ 整体放大 5%** | | | | |
| 16 | 0.090 | 0.257 | 0.140 | 0.103 |
| 64 | 0.061 | 0.010 | 0.085 | 0.030 |
| 256 | 0.067 | 0.0062 | 0.072 | 0.015 |

- **score 精确时**，随机性只带来额外的离散误差：每一个 NFE 上随机版本都不如对应的确定版本，16 NFE 时差 1.5 到 2.3 倍。这对应 DDIM 原文表 1 中少步时 $`\eta=0`$ 最好的现象。
- **score 有系统偏差时**（这里把 $`\epsilon^*`$ 整体乘以 1.05，模拟一个处处略微高估 score 的网络），确定性采样器的误差停在 $`0.07`$：步数再多也只是更精确地解一个错误的 ODE。这个偏差能手算：高噪声处 $`\epsilon^*\approx\bar x/\bar\sigma`$，放大 5% 后方程是 $`d\bar x/\bar x=1.05\,d\bar\sigma/\bar\sigma`$，解为 $`\bar x\propto\bar\sigma^{1.05}`$；从 $`80`$ 走到 $`1`$，样本缩成正确值的约 $`80^{-0.05}=0.80`$ 倍，处处 5% 的小错累积成 20% 的偏差。（右图 Heun 在 32 次调用处先低后高，是离散误差与这份偏差部分抵消。）随机采样器在 64 NFE 以上明显更低：256 NFE 时 churn 把误差降到确定性 Heun 的十分之一，$`\eta=1`$ 的 DDIM 降到 $`\eta=0`$ 的五分之一。原因是每个噪声水平上的 Langevin 把样本拉回该水平的（近似正确的）边缘，高噪声水平上累积的偏差不再传下去。它的平台 $`0.006`$ 来自 Langevin 自身用的也是偏差 5% 的 score。
- 16 NFE 时 churn 在两种情形下都最差：纠错需要足够多的步数才能兑现。

**设计取舍。**

| | 确定采样（ODE） | 随机采样（SDE、churn、$`\eta\gt0`$） |
| --- | --- | --- |
| 少步（几十 NFE 以内） | 更准 | 注入的噪声来不及去掉 |
| 多步且网络有误差 | 误差停在网络误差累积的水平 | 能纠正累积误差，质量上限更高 |
| 噪声到样本的映射 | 确定：可插值、可反演、可蒸馏（15 章） | 不确定 |
| 调参 | 无 | $`S_{\mathrm{churn}}`$、启用区间等需按模型搜索 |

EDM §4 在真实网络上的结论与此一致：随机性纠正早先步骤的误差，但加噪去噪的反复会损失细节，最优的随机强度依赖具体模型。当前以少步为目标的系统基本都用确定采样；随机采样留在追求最高质量且不在意步数的场合。

**推导起点：** 独立高斯噪声方差相加；Langevin 动力学的不变分布。

## 论文谱系与阅读指引

按时间顺序。每篇：面对的问题 → 关键想法 → 关键公式 → 留下的问题。

### 必读

**DDIM** — Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021，[arXiv:2010.02502](https://arxiv.org/abs/2010.02502)（2020 年 10 月）。

- **问题：** DDPM 采样要 1000 步，步数被马尔可夫正向链绑定。
- **关键想法：** 训练目标只依赖边缘 $`q(x_t\mid x_0)`$；构造边缘相同的非马尔可夫正向过程族，同一个网络对应一族生成过程，其中确定的一支可以大幅跳步。
- **关键公式：** 式 (7) 的 $`q_\sigma(x_{t-1}\mid x_t,x_0)`$；式 (12) 的采样更新；§5 式 (16) 的 $`\eta`$。
- **留下的问题：** 确定性 DDIM 作为 ODE 求解器只有一阶；为什么选 $`x/\sqrt\alpha`$ 这组坐标没有解释。前者由 DPM-Solver、DEIS 接着解决，后者由 EDM 和 DPM-Solver 从不同角度回答。
- **阅读顺序：** 先读 §3.1（式 (7)，对应本章 §2.2）和 §4.1（式 (12)，本章 §2.3）；接着 §4.2 跳步（本章 §2.5）与 §4.3（式 (13) 是 Euler 形式，式 (14) 是 ODE，本章 §3.1）；然后看 §5.1 的表 1（$`\eta\in\{0,0.2,0.5,1\}`$ 与步数 $`S\in\{10,20,50,100,1000\}`$ 的 FID）。§3.2 的定理 1 知道结论即可，证明在附录 B；附录 A 的离散情形可以跳过。
- **符号对照：** 原文的 $`\alpha_t`$ 是累积量，即本书的 $`\bar\alpha_t`$（原文附录 C.2 说明了与 DDPM 记号的对应）；原文的 $`\sigma_t`$ 是本章的 $`\tilde\sigma_t`$；式 (14) 中的 $`\sigma=\sqrt{1-\alpha}/\sqrt\alpha`$ 和 $`\bar x=x/\sqrt\alpha`$ 是本章的 $`\bar\sigma`$ 和 $`\bar x`$；式 (9) 的 $`f_\theta^{(t)}`$ 是本章的 $`x_\theta`$。

**DPM-Solver** — Lu, Zhou, Bao, Chen, Li & Zhu, *DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps*, NeurIPS 2022，[arXiv:2206.00927](https://arxiv.org/abs/2206.00927)（2022 年 6 月）。

- **问题：** 通用 ODE 求解器把概率流 ODE 当黑箱，十几步时误差很大。
- **关键想法：** 方程是半线性的，线性部分用常数变易法精确积掉；换元到 $`\lambda`$ 后剩下指数加权的 $`\epsilon_\theta`$ 积分，对 $`\epsilon_\theta`$ 做 Taylor 展开得到任意阶求解器。
- **关键公式：** 式 (2.7) 的 ODE；命题 3.1 式 (3.4) 的精确解；式 (3.7) 的一阶更新；Algorithm 1 的 DPM-Solver-2。
- **留下的问题：** 噪声预测形式的高阶方法在强引导下不稳定；单步法每步多次调用。由 DPM-Solver++ 接着解决。
- **阅读顺序：** §2.2（式 (2.7)）→ §3.1 全文（式 (3.1) 常数变易、式 (3.3) 换元、式 (3.4)，对应本章 §5.2）→ §3.2 的 Taylor 展开、式 (3.7) 和 Algorithm 1（本章 §5.3、§5.4）→ §4.1 “DDIM as DPM-Solver-1”。§3.3 的步长日程记住结论：步数少（NFE 不超过 20）时用 $`\lambda`$ 均匀网格，否则用自适应步长。定理 3.2 的证明（附录 B）、三阶方法（Algorithm 2）和附录 C、D 的算法与实现细节可以先跳过。
- **符号对照：** 原文的连续时间 $`t`$ 是本章的 $`u`$，$`\alpha_t,\sigma_t,\lambda_t`$ 即本章的 $`\alpha_u,\sigma_u,\lambda_u`$。原文的一步是从 $`s`$ 到 $`t`$（$`t\lt s`$），本章是从 $`u`$ 到 $`s`$（$`s\lt u`$），$`s`$ 的角色相反；$`h`$ 都是正的 $`\lambda`$ 增量。原文网格 $`t_0=T\gt\cdots\gt t_M`$，中间点记作 $`s_i`$，对应本章的 $`r`$。

### 应读

**EDM（采样部分）** — Karras, Aittala, Aila & Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)（2022 年 6 月）。

- **问题：** 采样器、日程、网格、参数化的设计在各篇论文里纠缠在一起，无法单独评估。
- **关键想法：** 把所有模型统一写成“数据加标准差为 $`\sigma`$ 的噪声”，即本章的 $`(\bar\sigma,\bar x)`$ 坐标；在这组坐标下轨迹切线指向去噪结果，弯曲主要出现在中间的噪声水平（对应 §6.2 的 $`\bar\sigma\approx\sqrt2\,c`$）；采样用 Heun 加 $`\rho=7`$ 网格；随机采样写成“加噪 + 确定步”。
- **关键内容：** §3 “Improvements to deterministic sampling”（离散化与高阶方法、网格公式、轨迹曲率三小段）与 Algorithm 1；§4 “Stochastic sampling” 与 Algorithm 2；表 1 汇总各家设计。
- **留下的问题：** Heun 每步两次调用；随机采样的参数要按模型搜索。预条件化与训练部分（§5）属于 [08 章](08-parameterization-weighting.md)。
- **符号对照：** 原文的 $`\sigma`$ 是本章的 $`\bar\sigma`$，原文取 $`\sigma(t)=t`$、$`s(t)=1`$，所以它的时间变量 $`t`$ 也等于 $`\bar\sigma`$（不是本章的 $`u`$）；去噪器 $`D_\theta(x;\sigma)`$ 是本章的 $`x_\theta`$，切线 $`(x-D_\theta)/\sigma`$ 是 $`\epsilon_\theta`$。

**DPM-Solver++** — Lu, Zhou, Bao, Chen, Li & Zhu, *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models*，[arXiv:2211.01095](https://arxiv.org/abs/2211.01095)（2022 年 11 月）。

- **问题：** 强引导下高阶求解器不稳定，样本超出数据范围。
- **关键想法：** 对数据预测 $`x_\theta`$ 而不是 $`\epsilon_\theta`$ 写指数积分器，可以配合阈值截断；用多步法复用历史求值，每步一次调用达到二阶。
- **关键内容：** 命题 4.1 式 (8) 的数据预测形式精确解（本章 §5.5）；Algorithm 1（2S，§4.1）与 Algorithm 2（2M，§4.2 从单步到多步）；§3 讲高阶求解器在引导下的困难；§6.1 说明一阶情形就是 DDIM。
- **留下的问题：** 更高阶、以及用校正步进一步降低误差，由 UniPC 等接着做。

### 了解

- **DEIS** — Zhang & Chen, *Fast Sampling of Diffusion Models with Exponential Integrator*, ICLR 2023，[arXiv:2204.13902](https://arxiv.org/abs/2204.13902)（2022 年 4 月）。与 DPM-Solver 同期独立提出用指数积分器利用半线性结构；高阶项用历史 $`\epsilon_\theta`$ 的多项式外推得到（多步法）。DDIM 是它用零次多项式外推时的特例（原文命题 2）。
- **UniPC** — Zhao, Bai, Rao, Zhou & Lu, *UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models*, NeurIPS 2023，[arXiv:2302.04867](https://arxiv.org/abs/2302.04867)（2023 年 2 月）。在任意已有求解器后面加一个校正步（UniC）：新点上的网络输出反正要为下一步计算，用它回头修正当前步，不增加 NFE 而把阶数提高一阶（原文定理 3.1）；面向 5–10 NFE 的采样。

### 谱系一览

```text
DDPM 祖先采样 (2020, 1000 步)                 Score SDE: 概率流 ODE (2020, 06 章)
        │  保持边缘，重构联合分布                       │  通用 ODE 求解器，黑箱
        ▼                                              ▼
DDIM (2020.10): η 族，跳步，确定采样 ──── 是该 ODE 的一阶离散 ────┐
        │                                                         │
        │ 为什么是这组坐标？能否高阶？                               │
        ├──────────────► EDM (2022.06): (σ̄, x̄) 坐标 + Heun + ρ 网格 + churn
        ├──────────────► DEIS (2022.04) / DPM-Solver (2022.06): 半线性 → 指数积分器 → 高阶
        │                         │ 强引导不稳定，单步法调用多
        │                         ▼
        │                DPM-Solver++ (2022.11): 数据预测 + 多步
        │                         │
        │                         ▼
        │                UniPC (2023.02): 不增加调用的校正步
        ▼
求解器把 NFE 压到 10–20；再往下要改训练：15 章（轨迹蒸馏）、16 章（分布匹配）
```

## 练习

**练习 A（推导：单点数据）。** 数据是单点 $`x_0=\mu`$。(1) 写出 $`\epsilon^*(x_u,u)`$ 并证明 DDIM 从任意 $`u`$ 一步走到任意 $`s`$ 都是精确的。(2) 此时对 $`\tfrac{dx}{du}=fx+\tfrac{g^2}{2\sigma}\epsilon^*`$ 在 $`u`$ 上做一步 Euler 精确吗？

<details><summary>提示</summary>

边缘是 $`\mathcal N(\alpha_u\mu,\sigma_u^2)`$，对它求 score。

</details>

<details><summary>答案</summary>

(1) score 为 $`-(x_u-\alpha_u\mu)/\sigma_u^2`$，所以 $`\epsilon^*=(x_u-\alpha_u\mu)/\sigma_u`$，$`x_\theta=(x_u-\sigma_u\epsilon^*)/\alpha_u=\mu`$。沿精确轨迹 $`x_u=\alpha_u\mu+\sigma_u e`$（$`e`$ 为常数），$`\epsilon^*=e`$ 不随 $`u`$ 变。DDIM 给出 $`x_s=\alpha_s\mu+\sigma_s e`$，正是精确轨迹在 $`s`$ 处的值，步长任意。

(2) 不精确。Euler 给出 $`x_u+(s-u)\,(\dot\alpha_u\mu+\dot\sigma_u e)`$，这是把 $`\alpha(\cdot)`$ 和 $`\sigma(\cdot)`$ 各自线性外推，误差为 $`\tfrac12(s-u)^2(\ddot\alpha\mu+\ddot\sigma e)`$ 量级。只有 $`\alpha,\sigma`$ 都是 $`u`$ 的线性函数时才精确，例如 flow matching 的线性路径，这与 §3.3 的结论一致。

</details>

**练习 B（推导：换一个二阶方法）。** 显式中点法 $`y_{\mathrm M}=y+h\,F\big(y+\tfrac h2F(y,s),\ s+\tfrac h2\big)`$。仿照 §4.3 证明它的局部误差是 $`O(h^3)`$，并写出 $`h^3`$ 项的系数。

<details><summary>提示</summary>

把内层的 $`F`$ 在 $`(y,s)`$ 处展开，位移是 $`(\tfrac h2F,\ \tfrac h2)`$。

</details>

<details><summary>答案</summary>

展开得 $`F(y+\tfrac h2F,s+\tfrac h2)=y'+\tfrac h2y''+\tfrac{h^2}{8}(y'''-F_yy'')+O(h^3)`$，其中二阶项用了 §4.1 的恒等式 $`F_{ss}+2F_{sy}F+F_{yy}F^2=y'''-F_yy''`$。

于是 $`y_{\mathrm M}=y+hy'+\tfrac{h^2}{2}y''+\tfrac{h^3}{8}(y'''-F_yy'')+O(h^4)`$。

与精确解相减：$`y_{\mathrm M}-y(s+h)=h^3\big(-\tfrac{1}{24}y'''-\tfrac18F_yy''\big)+O(h^4)`$。

$`h`$ 和 $`h^2`$ 项与精确解一致，局部 $`O(h^3)`$、全局二阶，与 Heun 同阶而常数不同。DPM-Solver-2 是它在 $`\lambda`$ 上、带精确线性系数的版本。

</details>

**练习 C（反事实：$`\tilde\sigma_t`$ 取到上限）。** §2.2 中 $`\tilde\sigma_t^2`$ 的上限是 $`1-\bar\alpha_{t-1}`$。取到上限时采样更新变成什么？这样的采样器有什么问题？

<details><summary>答案</summary>

此时 $`c_t=0`$，“旧噪声”的系数为零：$`x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,x_\theta(x_t,t)+\sqrt{1-\bar\alpha_{t-1}}\,z`$。每一步都是：预测干净数据，丢掉当前的全部噪声，再用全新的噪声加噪到 $`t-1`$ 水平。

若 $`x_\theta`$ 换成真实 $`x_0`$，边缘仍然正确。但 $`x_\theta`$ 是后验均值 $`\mathbb E[x_0\mid x_t]`$，是许多可能数据的平均，比真实数据更集中；把平均值重新加噪得到的分布不是 $`p_{t-1}`$。

**加步数也救不回来。** 取数据 $`\mathcal N(0,1)`$，用 $`\bar\sigma`$ 坐标：$`x_\theta=\bar x/(1+\bar\sigma^2)`$，所以一步把方差 $`V`$ 变成 $`V/(1+\bar\sigma^2)^2+\bar\sigma_s^2`$。步子无限密时 $`\bar\sigma_s\to\bar\sigma`$，$`V`$ 停在不动点 $`(1+\bar\sigma^2)^2/(2+\bar\sigma^2)`$，$`\bar\sigma\to0`$ 时是 $`1/2`$，而数据方差是 $`1`$。原因是每步注入的噪声没有随步长一起变小；固定 $`\eta`$ 时 $`\tilde\sigma`$ 随步长趋于 0，才有正确的极限。

它对应 $`\eta\gt1`$ 的一端；一致性模型的多步采样（15 章）正是这种“去噪到底再重新加噪”的结构，那里的网络输出的是轨迹端点而不是后验均值，所以可行。

</details>

**练习 D（诊断：二阶方法反而更差）。** 同事把采样器从 DDIM 16 步换成 Heun 8 步（NFE 相同），期望二阶方法更准，结果样本质量下降。用 §7 的数字解释，并给出两个不增加 NFE 的改法。

<details><summary>答案</summary>

§7 的表中 16 NFE 时 DDIM 误差 0.054，Heun 0.13。Heun 的 8 步在 $`\lambda`$ 上每步跨 1.3，一步之内跨过了轨迹的弯，Taylor 展开的高阶项不小，二阶的渐近优势没有兑现；交叉点在 32 NFE 附近。

改法一：换成多步二阶方法 DPM-Solver++(2M)，16 次调用走 16 步，误差 0.015。改法二：保持 Heun 但检查网格，避免把步数浪费在轨迹已经是直线的高噪声端（$`\rho`$ 取 7 左右或 $`\lambda`$ 均匀）。

</details>

**练习 E（诊断：指标选错）。** 把 §7 的误差指标从平均绝对误差换成均方根误差，DDIM 在 $`\lambda`$ 均匀网格上从 16 步到 256 步：平均绝对误差从 0.054 降到 0.0035（15 倍，一阶），均方根误差只从 0.088 降到 0.015（5.7 倍）。方法没变，为什么斜率变了？

<details><summary>提示</summary>

看 §3.2 右图中两个模式之间的轨迹。16 步时有 3.6% 的样本误差超过 0.3。

</details>

<details><summary>答案</summary>

模式之间存在分界：分界两侧相邻的初始噪声流向不同的模式。离分界足够近的样本，任意小的数值误差都会让它落进另一个模式，终点误差是模式间距的量级（约 0.5 到 0.8），与步长无关。这类样本的比例正比于轨迹误差，即 $`O(h)`$。

平均绝对误差 ≈ 比例 × 间距 + 其余样本的 $`O(h)`$ 误差，仍是 $`O(h)`$。均方根误差 ≈ $`\sqrt{\text{比例}\times\text{间距}^2}=O(\sqrt h)`$，被少数翻转的样本主导，斜率接近 $`-1/2`$。

教训：多模态数据上，逐样本的终点误差是重尾的，平方类指标度量的是“翻转了多少样本”而不是求解器的阶。看分布层面的质量时这反而无害，翻转的样本仍然落在某个模式里；所以 §8 比较分布时改用 $`W_1`$。

</details>

**练习 F（反事实：只在高噪声端加 churn）。** 设网络只在高噪声水平上有偏差，低噪声水平上准确。churn 应该加在哪个噪声范围？如果网络只在最低的噪声水平上有偏差呢？

<details><summary>答案</summary>

第一种情形：加在偏差区间之下、模式尚未完全分开的中等噪声水平。Langevin 在这些水平上用的 score 是准的，能把高噪声端累积的偏差拉回正确的边缘。若等到噪声水平低到各模式已经分开，Langevin 在模式之间混合极慢，分错的质量拉不回来。EDM 把 churn 限制在区间 $`[S_{\mathrm{tmin}},S_{\mathrm{tmax}}]`$ 内正是出于这个考虑。

第二种情形：churn 无法纠正。纠错靠的是当前及之后噪声水平上的 score 准确；最后一段的偏差之后没有更低的噪声水平来纠正它，在那里加 churn 只会让样本收敛到有偏 score 定义的分布。这时该改进的是网络在低噪声端的训练（08 章的损失加权）。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`x_{t-1}=c_0\,x_0+c_t\,x_t+\tilde\sigma_tz`$，要求 $`x_{t-1}\mid x_0`$ 的边缘不变 | $`c_0,c_t`$ 的表达式；$`x_{t-1}=\sqrt{\bar\alpha_{t-1}}x_\theta+\sqrt{1-\bar\alpha_{t-1}-\tilde\sigma_t^2}\,\epsilon_\theta+\tilde\sigma_tz`$；$`\eta=1`$ 回到 DDPM，$`\eta=0`$ 确定；$`t-1`$ 可换成任意 $`s\lt t`$ |
| 两个同方差高斯的 KL，均值差 $`c_0(x_0-x_\theta)`$ | 每个 $`t`$ 都是加权的噪声回归，最优解与权重无关，网络不用重训 |
| $`x_s=\alpha_sx_\theta+\sigma_s\epsilon_\theta`$，两边除以 $`\alpha_s`$ | $`\bar x_s=\bar x_u+(\bar\sigma_s-\bar\sigma_u)\epsilon_\theta`$，即 $`d\bar x/d\bar\sigma=\epsilon_\theta`$ 的 Euler 步；切线指向 $`x_\theta`$ |
| $`\dot x=fx+\tfrac{g^2}{2\sigma}\epsilon_\theta`$，对 $`x/\alpha`$、$`\sigma/\alpha`$ 求导 | 同一个 ODE $`d\bar x/d\bar\sigma=\epsilon_\theta`$；线性路径上 flow matching 的 Euler 步与 DDIM 相同 |
| $`y'=F(y,s)`$，展开 $`y(s+h)`$ 与 $`F(y+hF,s+h)`$ | Euler 局部 $`\tfrac{h^2}{2}y''`$、全局一阶；Heun 局部 $`h^3(\tfrac{y'''}{12}-\tfrac{F_yy''}{4})`$、全局二阶 |
| 设 $`x=\alpha(u)y(u)`$；$`g^2=-2\sigma^2\,d\lambda/du`$ | $`x_s=\tfrac{\alpha_s}{\alpha_u}x_u-\alpha_s\int_{\lambda_u}^{\lambda_s}e^{-\lambda}\hat\epsilon_\theta\,d\lambda`$；常数近似得 $`-\sigma_s(e^h-1)\epsilon_\theta`$ 即 DDIM；线性近似得 $`-\sigma_s(e^h-1-h)\hat\epsilon_\theta'`$，中点求值得 DPM-Solver-2 |
| $`\tfrac{d}{d\lambda}(x/\sigma)`$，用 $`x_\theta=\bar x-\bar\sigma\epsilon_\theta`$ | $`x_s=\tfrac{\sigma_s}{\sigma_u}x_u+\sigma_s\int e^{\lambda}\hat x_\theta\,d\lambda`$；一阶仍是 DDIM；2M 用上一步的 $`x_\theta`$ 外推到中点 |
| 数据 $`\mathcal N(0,c^2)`$，解 $`d\bar x/d\bar\sigma=\bar\sigma\bar x/(c^2+\bar\sigma^2)`$ | $`\bar x=K\sqrt{c^2+\bar\sigma^2}`$，曲率 $`Kc^2/(c^2+\bar\sigma^2)^{3/2}`$ 集中在 $`\bar\sigma\lesssim c`$；最优 $`h\propto\kappa^{-1/2}`$；$`\rho`$ 网格 $`h\propto\bar\sigma^{1-1/\rho}`$ |
| $`\bar x=x_0+\bar\sigma\epsilon`$ 再加独立噪声 | churn 的加噪步精确到达 $`p_{\hat\sigma}`$；随机性纠正累积误差，代价是步数 |

## 一段话总结

采样是在冻结的网络上解概率流 ODE，训练时的步数不约束采样步数。DDIM 从 DDPM 一侧到达这个结论：训练目标只依赖每个时刻的边缘，于是可以换一个边缘相同的过程，得到带参数 $`\eta`$ 的一族采样器。$`\eta=1`$ 是祖先采样；$`\eta=0`$ 是确定的、可以跳步的更新 $`x_s=\alpha_sx_\theta+\sigma_s\epsilon_\theta`$。这个更新同时是 $`d\bar x/d\bar\sigma=\epsilon_\theta`$ 的 Euler 步、一阶指数积分器，以及线性路径上 flow matching 的 Euler 步。提高精度有两条路：通用的高阶方法（Heun）；只近似 $`\epsilon_\theta`$ 或 $`x_\theta`$ 沿 $`\lambda`$ 变化的指数积分器（DPM-Solver 系列），其多步版本每步一次调用就有二阶精度。轨迹的弯集中在噪声水平不高于数据尺度的低噪声端，网格要在那里加密，这对误差的影响不亚于方法的阶。随机采样在步间插入精确的加噪，能冲淡累积误差，但需要更多步数；少步场景用确定采样。求解器能把 NFE 压到十几步，再往下需要重新训练，那是 15、16 章的内容。

## 来源

本章的推导在正文完整给出。七张图由 `scripts/figures/book09_figures.py` 生成，表格数字由 `scripts/figures/book09_oracle.py` 打印，两者从仓库根目录运行，固定随机种子，CPU 上各约 20 秒。数据是 §1.2 的一维高斯混合，score 为闭式；误差–步数实验用 4000 个初始噪声，$`W_1`$ 实验用 5 万个样本。用到的节号与公式号见上面的阅读指引。

- Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021，[arXiv:2010.02502](https://arxiv.org/abs/2010.02502)。
- Lu et al., *DPM-Solver*, NeurIPS 2022，[arXiv:2206.00927](https://arxiv.org/abs/2206.00927)。
- Lu et al., *DPM-Solver++*，[arXiv:2211.01095](https://arxiv.org/abs/2211.01095)。
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)：表 1 的默认参数（$`\sigma_{\min}=0.002`$、$`\sigma_{\max}=80`$、$`\rho=7`$）。
- Zhang & Chen, *Fast Sampling of Diffusion Models with Exponential Integrator*, ICLR 2023，[arXiv:2204.13902](https://arxiv.org/abs/2204.13902)。
- Zhao et al., *UniPC*, NeurIPS 2023，[arXiv:2302.04867](https://arxiv.org/abs/2302.04867)。
- Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021，[arXiv:2011.13456](https://arxiv.org/abs/2011.13456)：概率流 ODE，见 [06 章](06-sde-probability-flow.md)。

上一章：[08 参数化、噪声日程与损失加权](08-parameterization-weighting.md)。下一章：[10 条件生成与引导](10-conditioning-guidance.md)。
