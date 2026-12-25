# 08 · 参数化、噪声日程与损失加权

**先修：** [05 DDPM](05-ddpm.md) 的一步加噪闭式与 ε 预测简化损失；[04 Score 与 Langevin](04-score-langevin.md) 的去噪 score matching 与 Tweedie 公式；[06 SDE 统一视角](06-sde-probability-flow.md) 的 SNR 视角（ELBO 只依赖 SNR 端点与加权）；[07 Flow matching](07-flow-matching.md) 的线性路径与条件速度。用到的概率工具只有独立变量的方差相加与条件期望，见 [01 概率工具](01-probability-tools.md)。符号见[符号表](../notation.md)。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 同一条高斯路径上，ε、$`x_0`$、$`v`$、score、FM 速度五种回归目标两两线性换算；任一目标的 MSE 等于 $`x_0`$ 误差乘以一个只依赖噪声水平的系数 | 读任何一篇论文的训练目标；[09 采样器](09-samplers.md)把网络输出换成 ODE 的右端 |
| 各目标的隐式权重（$`S=\alpha^2/\sigma^2`$ 是信噪比）：$`x_0`$ 为 $`1`$，ε 为 $`S`$，$`v`$ 为 $`1+S`$，线性路径的 FM 速度为 $`(1+\sqrt S)^2`$ | [15 轨迹蒸馏](15-trajectory-distillation.md)、[16 分布匹配蒸馏](16-distribution-matching.md)里选择蒸馏损失的坐标 |
| $`v`$ 预测在两端都不退化；EDM 的 $`c_{\mathrm{skip}},c_{\mathrm{out}},c_{\mathrm{in}}`$ 由“输入与目标单位方差、误差放大最小”三个要求解出 | [12 网络架构](12-architectures.md)的输入输出约定；[15 章](15-trajectory-distillation.md)一致性模型沿用 EDM 的预条件化 |
| 终端 SNR（最后一个时间步的信噪比）不为零时，训练与采样的起点不一致，泄漏量按 $`S_T\cdot D`$ 放大；修正方法是把日程平移到零终端 SNR 并改用 $`v`$ 预测 | [09 章](09-samplers.md)的起始时间步；[10 章](10-conditioning-guidance.md)的引导缩放；[13 章](13-high-resolution-efficiency.md)的分辨率平移 |
| 时间步采样密度 $`\rho`$ 与显式权重 $`\lambda`$ 只通过乘积 $`\rho\lambda`$ 进入目标；换到 $`\log S`$ 坐标后，一份训练配方化成一条曲线 $`w_\epsilon(\ell)`$ | 比较 DDPM、EDM、SD3 等配方；[17](17-video-diffusion.md)、[18](18-video-dit.md) 章视频模型的时间步采样 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总在一起。

## 先用大白话说一遍

训练扩散模型，就是往干净图片里掺噪声，再让网络把两者分开。输入是“图片加噪声”，猜出其中一个，另一个做减法就有了。所以让网络猜图片、猜噪声，还是猜两者的某种差，信息上完全等价。

不等价的是**打分**。同一次猜错，按图片算可能错得很小，按噪声算可能错得很大，取决于此刻噪声有多重。选择猜什么，就悄悄规定了哪些噪声水平的错误更要紧。

把训练想成一场考试：每个噪声水平是一道题，配方决定每道题占几分。把某道题的分值加倍，和把这道题多考一遍，效果相同。本章把各种选择都折算到同一张图上：横轴是噪声轻重，纵轴是这道题的分值，一份训练配方就是一条曲线。

剩下的一件事是统一单位：让每道题的输入和答案数值大小相近，网络才好学。这就是预条件化。

## 动机：路径定了，还剩三个旋钮

全书主线图里，“怎么学”一格写的是“去噪回归 / 速度回归”。05 章用网络预测噪声 ε，07 章用网络预测速度，04 章预测 score。这三章各自推导时，路径、回归目标和损失权重是捆在一起出现的。本章把它们拆开：**固定一条高斯路径**，只问三个问题。

1. **网络输出什么？** ε、$`x_0`$、$`v`$、score、速度，哪个作为回归目标。
2. **不同噪声水平的损失各乘多少？** 显式权重 $`\lambda`$。
3. **训练时噪声水平怎么抽？** 时间步采样密度 $`\rho`$，以及把时间映射到噪声水平的噪声日程（noise schedule）。

这三个旋钮不改变“正确答案”：网络容量无限、训练到最优时，任何一种选择学到的都是同一个后验均值 $`\mathbb E[x_0\mid x_u]`$，即看到带噪图 $`x_u`$ 之后对干净图的平均猜测。它们改变的是容量和步数有限时，网络把力气花在哪些噪声水平上，以及输出误差在换算和采样时被放大多少倍。实际差别很大：

- Stable Diffusion 1.x 难以生成很暗或很亮的图，原因在噪声日程的终点（§6）。
- SD3（2024）比较了 61 种配方，综合排名第一的是把时间步从均匀采样换成 logit-normal 的 rectified flow（§7）。
- EDM（2022）重新设计输入输出缩放、权重和噪声水平的采样分布，在 CIFAR-10 上把 FID 降到 1.79（类条件）与 1.97（无条件），每张图 35 次网络调用（§5）。

本章的结论是：这三个旋钮可以合并成**两件事**。第一件是上面说的“分值曲线”，记作 $`w_\epsilon(\ell)`$，横轴 $`\ell`$ 是对数信噪比；回归目标、$`\lambda`$、$`\rho`$ 和日程都只通过它影响“优化的是什么”。第二件是网络原始输出的尺度与误差放大倍数，它决定“优化得顺不顺”，由参数化和预条件化负责。

## 1. 统一写法：一条高斯路径，一个 SNR

### 1.1 路径

本章所有模型共用一种带噪样本的写法：

```math
x_u=\alpha_u\,x_0+\sigma_u\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\quad \epsilon\ \text{与}\ x_0\ \text{独立}.
```

$`u\in[0,1]`$ 是[符号表](../notation.md)的扩散时间：$`u=0`$ 是数据，$`u=1`$ 是噪声。$`\alpha_u>0`$ 是数据幅度，随 $`u`$ 减小；$`\sigma_u>0`$ 是噪声幅度，随 $`u`$ 增大。除 FM 速度外，本章的公式只通过 $`(\alpha_u,\sigma_u)`$ 依赖时间，所以下文在不引起歧义时省略下标，写 $`\alpha,\sigma`$；对 $`u`$ 的导数写成 $`\dot\alpha=d\alpha_u/du`$、$`\dot\sigma=d\sigma_u/du`$。

| 模型 | $`\alpha_u`$ | $`\sigma_u`$ | 约束 | 原章节的时间与 $`u`$ 的关系 |
| --- | --- | --- | --- | --- |
| DDPM（[05 章](05-ddpm.md)） | $`\sqrt{\bar\alpha_t}`$ | $`\sqrt{1-\bar\alpha_t}`$ | $`\alpha^2+\sigma^2=1`$，方差保持（VP） | 离散步 $`t\in\{1,\ldots,T\}`$，$`u=t/T`$ |
| 线性路径 FM / rectified flow（[07 章](07-flow-matching.md)） | $`1-u`$ | $`u`$ | $`\alpha+\sigma=1`$ | 07 章的流时间 $`t=1-u`$（$`t=0`$ 是噪声） |
| EDM / NCSN（方差爆炸，VE） | $`1`$ | $`\bar\sigma`$ | 直接用噪声级 $`\bar\sigma`$ 作时间 | $`\bar\sigma=0`$ 是数据 |

离散 DDPM 小节（§6.2–6.4）沿用 05 章的写法：信号系数写 $`\sqrt{\bar\alpha_t}`$，$`\alpha_t`$ 只表示单步系数 $`1-\beta_t`$。VE 一行的 $`\bar\sigma`$ 带横线，是为了与 VP 的 $`\sigma_u`$ 区分。

### 1.2 SNR 是唯一有内容的坐标

定义名义信噪比（signal-to-noise ratio）及其对数：

```math
S_u=\frac{\alpha_u^2}{\sigma_u^2},\qquad \ell_u=\log S_u .
```

$`S`$ 大是数据端，$`S`$ 小是噪声端。“名义”指它只看日程系数；某一维数据的方差是 $`s^2`$ 时，这一维真实的信号方差比噪声方差是 $`S s^2`$。

把 $`x_u`$ 除以 $`\alpha_u`$：

```math
\frac{x_u}{\alpha_u}=x_0+\frac{\sigma_u}{\alpha_u}\,\epsilon=x_0+S_u^{-1/2}\epsilon .
```

右边只含 $`S_u`$。两条路径在各自某个时刻的 $`S`$ 相等时，它们的带噪样本只差一个已知的整体缩放 $`\alpha`$，包含的关于 $`x_0`$ 的信息完全相同。**所以不同路径的差别只有两处：同一个 $`S`$ 被安排在哪个时间（日程），以及输入被缩放了多少（$`\alpha`$）。** 这就是后面所有权重都画在 $`\log S`$ 轴上的原因。

**算一个数。** VP 路径取 $`(\alpha,\sigma)=(0.6,0.8)`$，$`\sqrt S=0.75`$。线性路径要达到同样的 $`S`$，解 $`(1-u)/u=0.75`$ 得 $`u=4/7`$，$`(\alpha,\sigma)=(3/7,4/7)`$。取 $`x_0=2,\epsilon=1`$，两条路径的带噪样本是 $`2.0`$ 与 $`10/7`$；各自除以 $`\alpha`$，都得到 $`10/3=2+\tfrac43\cdot1`$。

右边的噪声标准差记作

```math
\bar\sigma=\frac{\sigma_u}{\alpha_u}=S_u^{-1/2},\qquad \frac{x_u}{\alpha_u}=x_0+\bar\sigma\,\epsilon .
```

$`\bar\sigma`$ 是 VE / EDM 坐标的噪声级：任何高斯路径除以 $`\alpha_u`$ 后都变成“数据加标准差为 $`\bar\sigma`$ 的噪声”。EDM 论文把这个量直接写作 $`\sigma`$。

**推导起点：** $`x_u=\alpha\,x_0+\sigma\epsilon`$，两边除以 $`\alpha`$。

## 2. 五种回归目标及其换算

### 2.1 五个目标都是 $`x_0`$ 与 $`\epsilon`$ 的线性组合

固定一个训练样本 $`(x_0,\epsilon)`$ 和时间 $`u`$。常见的五个回归目标都能写成 $`c_x\,x_0+c_\epsilon\,\epsilon`$，两个系数 $`c_x,c_\epsilon`$ 表示目标里数据和噪声各占多少：

| 目标 | 定义 | 写成 $`c_x\,x_0+c_\epsilon\,\epsilon`$ | 出处 |
| --- | --- | --- | --- |
| 干净数据 | $`x_0`$ | $`c_x=1,\ c_\epsilon=0`$ | 去噪器，EDM 的 $`D_\theta`$ |
| 噪声 | $`\epsilon`$ | $`c_x=0,\ c_\epsilon=1`$ | [05 章](05-ddpm.md) |
| 条件 score | $`\nabla_{x_u}\log q(x_u\mid x_0)=-\epsilon/\sigma`$ | $`c_x=0,\ c_\epsilon=-1/\sigma`$ | [04 章](04-score-langevin.md) |
| $`v`$（VP 标签） | $`V_{\mathrm{VP}}=\alpha\,\epsilon-\sigma\,x_0`$ | $`c_x=-\sigma,\ c_\epsilon=\alpha`$ | Progressive Distillation |
| FM 速度 | $`v=-\dot\alpha_u\,x_0-\dot\sigma_u\,\epsilon`$ | $`c_x=-\dot\alpha,\ c_\epsilon=-\dot\sigma`$ | [07 章](07-flow-matching.md) |

条件 score 一行来自 $`q(x_u\mid x_0)=\mathcal N(\alpha\,x_0,\sigma^2I)`$：对高斯取对数再对 $`x_u`$ 求梯度得 $`-(x_u-\alpha\,x_0)/\sigma^2`$，代入 $`x_u-\alpha\,x_0=\sigma\epsilon`$ 即 $`-\epsilon/\sigma`$。

FM 速度是条件路径沿**生成方向**的时间导数。07 章的流时间是 $`t=1-u`$，由链式法则 $`\tfrac{d}{dt}=-\tfrac{d}{du}`$，所以

```math
v=\frac{d x_u}{dt}=-\frac{d x_u}{du}=-\dot\alpha_u\,x_0-\dot\sigma_u\,\epsilon .
```

线性路径 $`\alpha_u=1-u,\ \sigma_u=u`$ 有 $`\dot\alpha=-1,\dot\sigma=1`$，给出 $`v=x_0-\epsilon`$，与 07 章一致。

**手算样本（§2、§3 一直用它）。** VP 路径，$`(\alpha,\sigma)=(0.6,0.8)`$，一维数据 $`x_0=2`$，噪声 $`\epsilon=1`$。输入是 $`x_u=1.2+0.8=2`$。各目标的真值：条件 score 为 $`-1/0.8=-1.25`$，$`V_{\mathrm{VP}}=0.6\times1-0.8\times2=-1`$。

符号约定：$`v`$ 预测（VP 路径）的标签写作 $`V_{\mathrm{VP}}`$、预测写作 $`\widehat v_{\mathrm{VP}}`$；不带下标的 $`v`$ 是 FM 的回归标签，$`\hat v`$ 是它的预测。$`u`$ 在全书只表示时间。

### 2.2 推导：从任一预测换回 $`\hat x_0`$ 与 $`\hat\epsilon`$

网络看到 $`x_u`$ 和 $`u`$，输出某个目标 $`y=c_x\,x_0+c_\epsilon\,\epsilon`$ 的预测 $`\hat y`$。“这个预测隐含的 $`\hat x_0`$ 和 $`\hat\epsilon`$ 是多少”由两个要求确定：隐含的两个量必须重新合成网络看到的输入，并且合成它输出的目标。

```math
\alpha\,\hat x_0+\sigma\,\hat\epsilon=x_u,\qquad c_x\,\hat x_0+c_\epsilon\,\hat\epsilon=\hat y .
```

这是关于 $`(\hat x_0,\hat\epsilon)`$ 的二元线性方程组，用消元法解：

- 第一式乘 $`c_\epsilon`$，减去第二式乘 $`\sigma`$，$`\hat\epsilon`$ 消掉：$`(\alpha c_\epsilon-\sigma c_x)\,\hat x_0=c_\epsilon x_u-\sigma\hat y`$。
- 第二式乘 $`\alpha`$，减去第一式乘 $`c_x`$，$`\hat x_0`$ 消掉：$`(\alpha c_\epsilon-\sigma c_x)\,\hat\epsilon=\alpha\hat y-c_x x_u`$。

两式左边是同一个系数，即方程组的行列式，记作 $`\Delta`$。除过去：

```math
\hat x_0=\frac{c_\epsilon\,x_u-\sigma\,\hat y}{\Delta},\qquad \hat\epsilon=\frac{\alpha\,\hat y-c_x\,x_u}{\Delta},\qquad \Delta=\alpha c_\epsilon-\sigma c_x .
```

把五组 $`(c_x,c_\epsilon)`$ 代进去，就是换算表：

| 网络输出 | $`\Delta`$ | 隐含的 $`\hat x_0`$ | 隐含的 $`\hat\epsilon`$ |
| --- | --- | --- | --- |
| $`\hat x_0`$ | $`-\sigma`$ | $`\hat x_0`$ | $`(x_u-\alpha\hat x_0)/\sigma`$ |
| $`\hat\epsilon`$ | $`\alpha`$ | $`(x_u-\sigma\hat\epsilon)/\alpha`$ | $`\hat\epsilon`$ |
| score $`\hat s`$ | $`-\alpha/\sigma`$ | $`(x_u+\sigma^2\hat s)/\alpha`$ | $`-\sigma\hat s`$ |
| $`\widehat v_{\mathrm{VP}}`$ | $`\alpha^2+\sigma^2`$ | $`(\alpha x_u-\sigma\widehat v_{\mathrm{VP}})/(\alpha^2+\sigma^2)`$ | $`(\sigma x_u+\alpha\widehat v_{\mathrm{VP}})/(\alpha^2+\sigma^2)`$ |
| FM 速度 $`\hat v`$ | $`\sigma\dot\alpha-\alpha\dot\sigma`$ | $`-(\dot\sigma x_u+\sigma\hat v)/\Delta`$ | $`(\alpha\hat v+\dot\alpha x_u)/\Delta`$ |

三行值得单独读一遍。

- **score 行**就是 04 章的 Tweedie 公式：$`\hat x_0=(x_u+\sigma^2\hat s)/\alpha`$。
- **$`v`$ 行**在 VP 路径上 $`\alpha^2+\sigma^2=1`$，化为 $`\hat x_0=\alpha x_u-\sigma\widehat v_{\mathrm{VP}}`$、$`\hat\epsilon=\sigma x_u+\alpha\widehat v_{\mathrm{VP}}`$。
- **FM 行**在线性路径上 $`\dot\alpha=-1,\dot\sigma=1`$，$`\Delta=-\sigma-\alpha=-1`$，化为 $`\hat x_0=x_u+u\,\hat v`$、$`\hat\epsilon=x_u-(1-u)\,\hat v`$。离数据端还剩 $`u`$ 的时间，沿预测速度走完就是 $`\hat x_0`$；离噪声端有 $`1-u`$，倒着走回去就是 $`\hat\epsilon`$。

用手算样本核对 $`v`$ 行：网络若恰好输出真值 $`-1`$，则 $`\hat x_0=0.6\times2-0.8\times(-1)=2`$，$`\hat\epsilon=0.8\times2+0.6\times(-1)=1`$，正是原来的 $`(x_0,\epsilon)`$。

五种目标之间的任意两两换算，都可以经过 $`(\hat x_0,\hat\epsilon)`$ 中转。换算存在的条件是 $`\Delta\neq0`$，即系数向量 $`(c_x,c_\epsilon)`$ 与 $`(\alpha,\sigma)`$ 不平行。平行时目标只是 $`x_u`$ 的倍数，网络已经看到了 $`x_u`$，这样的目标不提供新信息。

**直觉：** $`x_0`$ 与 $`\epsilon`$ 是两个未知量，$`x_u`$ 是它们的一个已知线性组合，所以只剩一个自由度。网络输出任何一个与 $`x_u`$ 不平行的线性组合，都恰好补上这一个自由度。五种参数化是同一个自由度的五种坐标。

### 2.3 VP 路径上的几何：$`v`$ 是转过 90° 的方向

VP 路径满足 $`\alpha^2+\sigma^2=1`$，可以写 $`\alpha=\cos\varphi,\ \sigma=\sin\varphi`$，$`\varphi\in[0,\pi/2]`$。于是

```math
\begin{pmatrix}x_u\\ V_{\mathrm{VP}}\end{pmatrix}=\begin{pmatrix}\cos\varphi&\sin\varphi\\ -\sin\varphi&\cos\varphi\end{pmatrix}\begin{pmatrix}x_0\\ \epsilon\end{pmatrix}.
```

这是一个旋转矩阵。$`(x_u,V_{\mathrm{VP}})`$ 是把 $`(x_0,\epsilon)`$ 这组基转过角度 $`\varphi`$ 得到的新基，旋转的逆就是 §2.2 表中 $`v`$ 行的两个式子。同时

```math
\frac{d x_u}{d\varphi}=-\sin\varphi\,x_0+\cos\varphi\,\epsilon=V_{\mathrm{VP}} ,
```

$`\varphi`$ 从数据端的 $`0`$ 增大到噪声端的 $`\pi/2`$，与 $`u`$ 同向。所以 **$`V_{\mathrm{VP}}`$ 是 VP 路径以角度 $`\varphi`$ 为时间时的速度**，方向指向噪声端；按生成方向计的 FM 速度是 $`-V_{\mathrm{VP}}`$。“$`v`$”这个名字（velocity）来源于此。它与 07 章的速度预测是同一类目标，区别是路径为圆弧而非直线。两者差的负号在平方误差里消失，不影响下面的任何权重。

![左图在以 x0 系数和 ε 系数为坐标的平面上画出四个箭头：x0 沿横轴，ε 沿纵轴，x_u 位于单位圆弧上与横轴夹角 φ，V_VP 与 x_u 垂直；右图显示换算误差放大倍数随 log SNR 的变化：ε 预测换 x0 的放大倍数 σ/α 在噪声端升到几百，x0 预测换 ε 的放大倍数 α/σ 在数据端升到几百，v 预测的两条曲线始终不超过 1](../assets/book08-rotation.png)

左图：$`x_0`$ 预测只看横轴方向，ε 预测只看纵轴方向，$`v`$ 预测看的是与当前输入 $`x_u`$ 垂直的方向。$`\varphi\to0`$（数据端）时 $`V_{\mathrm{VP}}\to\epsilon`$；$`\varphi\to\pi/2`$（噪声端）时 $`V_{\mathrm{VP}}\to-x_0`$。右图留到 §4 用。

### 2.4 代码：换算与误差比例

下面的代码对两条路径各取一个噪声水平，从一个带误差的 $`\hat x_0`$ 出发，按换算表得到其余预测，并打印各目标 MSE 与 $`x_0`$ MSE 之比。比值的理论值在 §3 推导。

```python
import torch
torch.manual_seed(0)
mse = lambda a, b: (a - b).square().mean().item()
x0, eps = torch.randn(2, 4096)                    # 一个样本的 x_0 和 ε
for alpha, sigma in [(0.6, 0.8), (0.3, 0.7)]:     # VP 路径；线性路径
    x_u = alpha * x0 + sigma * eps
    x0_hat = x0 + 0.1 * torch.randn(4096)         # 任意一个带误差的 x_0 预测
    eps_hat = (x_u - alpha * x0_hat) / sigma      # 由 α x̂_0 + σ ε̂ = x_u 解出
    S, base = alpha**2 / sigma**2, mse(x0_hat, x0)
    print(f"S={S:.4f}  eps: {mse(eps_hat, eps) / base:.4f} vs {S:.4f}")
    print(f"  score: {mse(-eps_hat / sigma, -eps / sigma) / base:.4f} vs {S / sigma**2:.4f}")
    v_hat, v = alpha * eps_hat - sigma * x0_hat, alpha * eps - sigma * x0
    print(f"  V_VP : {mse(v_hat, v) / base:.4f} vs {(alpha**2 + sigma**2)**2 / sigma**2:.4f}")
    print(f"  x0-eps: {mse(x0_hat - eps_hat, x0 - eps) / base:.4f} vs {(alpha + sigma)**2 / sigma**2:.4f}")
```

输出：第一组 $`S=0.5625`$，四个比值依次为 0.5625、0.8789、1.5625、3.0625；第二组 $`S=0.1837`$，依次为 0.1837、0.3748、0.6865、2.0408，每个都等于同一行右边的公式值。$`\hat x_0`$ 的误差是随手加的，比值却只由 $`(\alpha,\sigma)`$ 决定，§3 说明原因。

**推导起点：** $`\alpha\hat x_0+\sigma\hat\epsilon=x_u`$ 与 $`c_x\hat x_0+c_\epsilon\hat\epsilon=\hat y`$ 联立。

## 3. 每种 MSE 都是 $`x_0`$ 误差乘以一个 SNR 的函数

### 3.1 推导

目标：网络犯了一次错，这次错误用五种目标分别打分，得分之间差多少倍？

记 $`\delta x_0=\hat x_0-x_0`$、$`\delta\epsilon=\hat\epsilon-\epsilon`$，前缀 $`\delta`$ 在本章表示“预测减真值”。隐含预测与真值都满足同一个合成关系：

```math
\alpha\,\hat x_0+\sigma\,\hat\epsilon=x_u=\alpha\,x_0+\sigma\,\epsilon .
```

两式相减，$`x_u`$ 消掉：

```math
\alpha\,\delta x_0+\sigma\,\delta\epsilon=0\quad\Longrightarrow\quad \delta\epsilon=-\frac{\alpha}{\sigma}\,\delta x_0 .
```

这就是“只有一个自由度”的误差版本：$`\hat x_0`$ 偏了多少，$`\hat\epsilon`$ 就必须反向偏 $`\alpha/\sigma`$ 倍。对任一目标 $`y=c_x\,x_0+c_\epsilon\epsilon`$，由线性性

```math
\hat y-y=c_x\,\delta x_0+c_\epsilon\,\delta\epsilon=\Big(c_x-\frac{c_\epsilon\,\alpha}{\sigma}\Big)\delta x_0=-\frac{\Delta}{\sigma}\,\delta x_0 .
```

两边取平方范数：

```math
\Vert\hat y-y\Vert^2=w_y\,\Vert\hat x_0-x_0\Vert^2,\qquad w_y=\frac{\Delta^2}{\sigma^2}=\frac{(\alpha c_\epsilon-\sigma c_x)^2}{\sigma^2}.
```

这是一个**逐样本的恒等式**，不需要取期望，也不依赖网络好坏。$`w_y`$ 只依赖噪声水平，称为该目标的**隐式权重**：对目标 $`y`$ 做无权重 MSE，等价于对 $`x_0`$ 误差乘上 $`w_y`$ 的加权 MSE。

**算一个数。** 沿用手算样本，网络输出 $`\widehat v_{\mathrm{VP}}=-0.9`$，真值是 $`-1`$。换算得 $`\hat x_0=1.2+0.72=1.92`$、$`\hat\epsilon=1.6-0.54=1.06`$，所以 $`\delta x_0=-0.08`$、$`\delta\epsilon=0.06`$，恰好满足 $`\delta\epsilon=-0.75\,\delta x_0`$。同一次错误的三个得分是：

| 按什么打分 | 平方误差 | 除以 $`x_0`$ 的平方误差 |
| --- | --- | --- |
| $`x_0`$ | $`0.08^2=0.0064`$ | $`1`$ |
| ε | $`0.06^2=0.0036`$ | $`0.5625=S`$ |
| $`v`$ | $`0.1^2=0.0100`$ | $`1.5625=1+S`$ |

最后一列与 §2.4 代码的第一组输出相同。下面把各目标的 $`\Delta`$ 代进 $`w_y=\Delta^2/\sigma^2`$，得到一般公式。

- **$`x_0`$：** $`\Delta=-\sigma`$，$`w=1`$。
- **ε：** $`\Delta=\alpha`$，$`w=\alpha^2/\sigma^2=S`$。
- **score：** $`\Delta=-\alpha/\sigma`$，$`w=\alpha^2/\sigma^4=S/\sigma^2`$。VP 路径上 $`1/\sigma^2=(\alpha^2+\sigma^2)/\sigma^2=1+S`$，所以 $`w=S(1+S)`$。
- **$`v`$：** $`\Delta=\alpha^2+\sigma^2`$，$`w=(\alpha^2+\sigma^2)^2/\sigma^2`$。VP 路径上 $`w=1/\sigma^2=1+S`$。
- **FM 速度：** $`\Delta=\sigma\dot\alpha-\alpha\dot\sigma`$。线性路径上 $`\Delta=-1`$，$`w=1/\sigma^2`$；又因为 $`\alpha+\sigma=1`$ 给出 $`1/\sigma=(\alpha+\sigma)/\sigma=1+\alpha/\sigma=1+\sqrt S`$，所以 $`w=(1+\sqrt S)^2`$。

FM 速度在一般路径上还有一个紧凑写法，它能显示权重与日程快慢的关系。把 $`\Delta`$ 提出 $`\alpha\sigma`$：$`\Delta=\alpha\sigma\,(\dot\alpha/\alpha-\dot\sigma/\sigma)`$，而 $`\dot\ell=\tfrac{d}{du}\log(\alpha^2/\sigma^2)=2(\dot\alpha/\alpha-\dot\sigma/\sigma)`$，所以 $`\Delta=\alpha\sigma\dot\ell/2`$，$`w=\Delta^2/\sigma^2`$ 化为

```math
w_{\mathrm{FM}}=\frac{\alpha^2\,\dot\ell^{\,2}}{4}.
```

速度目标的隐式权重含 $`\dot\ell^2`$：日程在哪里走得快（$`\log S`$ 变化快），速度的数值就大，速度 MSE 在那里的权重也大。其余四个目标的 $`w_y`$ 与日程走得快慢无关。

### 3.2 隐式权重表与图

| 无权重 MSE 的目标 | 隐式权重 $`w_y`$（一般路径） | VP 路径 | 线性路径 |
| --- | --- | --- | --- |
| $`x_0`$ | $`1`$ | $`1`$ | $`1`$ |
| ε | $`S`$ | $`S`$ | $`S`$ |
| score | $`S/\sigma^2`$ | $`S(1+S)`$ | $`S(1+\sqrt S)^2`$ |
| $`v`$ | $`(\alpha^2+\sigma^2)^2/\sigma^2`$ | $`1+S`$ | 不使用 |
| FM 速度 | $`\alpha^2\dot\ell^{\,2}/4`$ | 角度时间下为 $`1+S`$ | $`(1+\sqrt S)^2`$ |

反过来用：想让训练目标等于 $`\lambda_{x}\,\Vert\hat x_0-x_0\Vert^2`$（$`\lambda_x`$ 是乘在 $`x_0`$ 误差上的权重），而网络输出的是目标 $`y`$，就在 $`y`$ 的 MSE 上乘 $`\lambda_x/w_y`$。例如 ε 预测乘 $`\lambda_x/S`$，VP 的 $`v`$ 预测乘 $`\lambda_x/(1+S)=\lambda_x\sigma^2`$。

![左图以 log S 为横轴、对数纵轴画出各目标乘在 x0 误差上的隐式权重：x0 预测是水平线 1；ε 预测是斜率为 1 的直线 S；v 预测 1+S 在噪声端贴着 1、在数据端贴着 S；线性路径 FM 速度 (1+√S)^2 形状与 v 相近、中段略高；VP score S(1+S) 在数据端以两倍斜率上升；Min-SNR-5 在 S 大于 5 后截平。右图为单位方差高斯数据下各目标最优预测器的每维损失：x0 预测从 1 降到 0，ε 预测从 0 升到 1，v 预测恒为 1，FM 速度在 1 与 2 之间、在 log S 等于 0 处取最大值 2](../assets/book08-implicit-weights.png)

左图的读法：

- **ε 预测**在噪声端（$`S\to0`$）权重趋于 0。ε 的无权重损失几乎不约束高噪声下的 $`\hat x_0`$，而采样的前几步恰恰在这里决定全局构图。
- **$`x_0`$ 预测**在所有噪声水平权重相同。与 ε 相比，它把相对权重从数据端挪到了噪声端。
- **$`v`$ 预测** $`1+S`$ 是两者之和：噪声端像 $`x_0`$ 预测（权重 1），数据端像 ε 预测（权重 $`S`$）。Progressive Distillation 把它叫作“SNR+1 加权”。
- **线性路径 FM 速度** $`(1+\sqrt S)^2=1+2\sqrt S+S`$，两端与 $`v`$ 预测相同，中段多出 $`2\sqrt S`$。
- **score** 在数据端按 $`S^2`$ 增长，数值范围最大，这是实践中不直接用无权重 score MSE 的原因；04 章 NCSN 给 score 损失乘 $`\sigma^2`$，正是把它变回 ε 损失。

右图在 §4.3 推导。

### 3.3 权重为什么有影响：有限容量

如果网络能对每个 $`(x_u,u)`$ 独立输出任意值，那么任何处处为正的权重都给出同一个最优解：加权 MSE 在每个 $`u`$ 上分别被条件期望最小化，权重只是在各 $`u`$ 的损失前乘了一个正数，不移动最小值点。权重起作用是因为所有噪声水平**共享同一组参数**，训练步数有限，梯度大的噪声水平会占用更多容量。

一个能手算的例子。两个时刻等概率出现，$`(\alpha,\sigma)`$ 分别为 $`(0.6,0.8)`$ 与 $`(0.8,0.6)`$，样本固定为 $`x_0=2,\epsilon=1`$，$`v`$ 标签分别为 $`V_1=0.6-1.6=-1`$ 与 $`V_2=0.8-1.2=-0.4`$。把网络限制到极端：它对两个时刻只能输出同一个常数 $`\theta`$，两个标签无法同时满足，只能折中。

设第 $`i`$ 个时刻的 $`v`$ 误差带权重 $`\lambda_i`$。目标 $`\sum_i\lambda_i(\theta-V_i)^2`$ 对 $`\theta`$ 求导置零，得加权平均 $`\theta^\star=\sum_i\lambda_iV_i/\sum_i\lambda_i`$。由 §2.2 的 $`v`$ 行，$`\delta\epsilon=\alpha\,\delta v`$、$`\delta x_0=-\sigma\,\delta v`$，所以三种“无权重”损失对应三组 $`\lambda_i`$：

| 无权重损失 | 乘在 $`v`$ 误差上的 $`(\lambda_1,\lambda_2)`$ | 最优常数 $`\theta^\star`$ |
| --- | --- | --- |
| $`v`$ | $`(1,1)`$ | $`-0.7`$ |
| ε | $`\alpha_i^2=(0.36,0.64)`$ | $`-0.36-0.256=-0.616`$ |
| $`x_0`$ | $`\sigma_i^2=(0.64,0.36)`$ | $`-0.64-0.144=-0.784`$ |

同一个受限模型得到三个不同的最优解：ε 损失偏向噪声小的第二个时刻，$`x_0`$ 损失偏向噪声大的第一个时刻。这个例子的可运行版本见阅读卡[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)。

### 3.4 两件事要分开：权重，与网络输出什么

§3.1 的恒等式说明：**让同一个网络输出 $`\hat y`$，再配上匹配的权重 $`\lambda_x/w_y`$，得到的损失作为参数 $`\theta`$ 的函数完全相同**，梯度也相同。所以“ε 预测加权重 $`1/S`$”与“$`x_0`$ 预测无权重”在把换算层算作网络一部分时是同一个优化问题。§3.1 的数字可以核对：$`0.0036/0.5625=0.0064`$。

实际比较不同参数化时，变的是“网络的原始输出层直接表示什么”。这带来两个与权重无关的差别：

1. **目标的尺度。** 原始输出要拟合的量在不同噪声水平下方差是否稳定。
2. **误差放大。** 原始输出的误差换算到采样器真正使用的量时乘了多少。

§4 与 §5 处理这两点；§7 回到权重。

**推导起点：** $`\alpha\hat x_0+\sigma\hat\epsilon=x_u=\alpha\,x_0+\sigma\epsilon`$，两式相减。

## 4. $`v`$ 预测为何在两端都不退化

### 4.1 问题：ε 预测与 $`x_0`$ 预测各有一个坏端点

把噪声端 $`\alpha\to0`$ 和数据端 $`\sigma\to0`$ 代进目标与换算表。

**ε 预测在噪声端退化。** $`\alpha=0`$ 时 $`x_u=\sigma\epsilon`$，标签 $`\epsilon=x_u/\sigma`$ 是输入的已知倍数。网络只需把输入抄到输出，损失就是零，没有学到任何关于数据的东西。而从 $`\hat\epsilon`$ 换回 $`\hat x_0`$ 要除以 $`\alpha`$：

```math
\hat x_0=\frac{x_u-\sigma\hat\epsilon}{\alpha}\quad\Longrightarrow\quad \delta x_0=-\frac{\sigma}{\alpha}\,\delta\epsilon ,
```

网络输出的误差被放大 $`\sigma/\alpha=S^{-1/2}`$ 倍，在 $`\alpha\to0`$ 时发散。DDPM 线性日程的最后一步 $`\alpha=0.00635`$，放大约 157 倍：ε 只错 $`0.01`$，$`\hat x_0`$ 就错 $`1.57`$，而像素的整个范围才是 $`[-1,1]`$。采样的第一步正是从这里出发的。

**$`x_0`$ 预测在数据端退化。** $`\sigma=0`$ 时 $`x_u=\alpha\,x_0`$，标签是输入的已知倍数。换回 $`\hat\epsilon=(x_u-\alpha\hat x_0)/\sigma`$ 时误差放大 $`\alpha/\sigma=S^{1/2}`$ 倍。采样器用的 score 或 ODE 右端在低噪声处对这个量敏感。

### 4.2 推导：$`v`$ 的换算系数有界，两端标签都有内容

VP 路径上，$`v`$ 行的换算是

```math
\hat x_0=\alpha\,x_u-\sigma\,\widehat v_{\mathrm{VP}},\qquad \hat\epsilon=\sigma\,x_u+\alpha\,\widehat v_{\mathrm{VP}} .
```

没有除法。输出误差 $`\delta v`$ 传到 $`\hat x_0`$ 乘 $`\sigma\le1`$，传到 $`\hat\epsilon`$ 乘 $`\alpha\le1`$，在整个路径上都不放大（§2.3 图右的两条绿线）。上面那个 $`0.01`$ 的误差，换到 $`\hat x_0`$ 仍不超过 $`0.01`$。

标签本身在两端分别是

```math
\alpha=0:\ V_{\mathrm{VP}}=-x_0;\qquad \sigma=0:\ V_{\mathrm{VP}}=\epsilon .
```

噪声端输入是纯噪声 $`x_u=\epsilon`$，与 $`x_0`$ 独立，标签 $`-x_0`$ 无法从输入抄出来；最优预测是 $`-\mathbb E[x_0]`$（有条件 $`c`$ 时是 $`-\mathbb E[x_0\mid c]`$），这正是“从纯噪声出发的第一步应该朝数据均值走”。数据端输入是 $`x_0`$，标签 $`\epsilon`$ 与输入独立，最优预测是 0。两端的标签都与输入独立，抄输入没有用。

中间的噪声水平看相关性。设数据每维均值为 0、方差为 $`s^2`$，由 $`x_0`$ 与 $`\epsilon`$ 独立，

```math
\mathrm{Cov}(V_{\mathrm{VP}},x_u)=\mathrm{Cov}(\alpha\epsilon-\sigma x_0,\ \alpha x_0+\sigma\epsilon)=\alpha\sigma-\sigma\alpha\,s^2=\alpha\sigma\,(1-s^2).
```

数据归一化到 $`s=1`$ 时协方差处处为零：标签与输入不相关，把输入乘任何倍数抄到输出都降不了损失。这就是 §2.3 里“垂直”的统计含义。

**直觉：** ε 和 $`x_0`$ 是固定的两个方向，输入 $`x_u`$ 从其中一个转向另一个，总有一端与目标重合。$`v`$ 跟着输入一起转，始终与它垂直，所以没有重合的时刻。

### 4.3 另一个角度：最优损失是否随噪声水平变化

本节算一个下限：网络完美时，各目标还剩多少损失？某个噪声水平的损失天然接近零时，它在总损失里占比很小，容易被训练忽略。

设数据每维是 $`\mathcal N(0,1)`$，路径是 VP。$`(x_0,x_u)`$ 联合高斯，$`\mathrm{Var}(x_u)=\alpha^2+\sigma^2=1`$，$`\mathrm{Cov}(x_0,x_u)=\alpha`$。高斯条件方差公式给出

```math
\mathrm{Var}(x_0\mid x_u)=\mathrm{Var}(x_0)-\frac{\mathrm{Cov}(x_0,x_u)^2}{\mathrm{Var}(x_u)}=1-\alpha^2=\sigma^2 .
```

这是 $`x_0`$ 预测能达到的最小每维 MSE。乘上 §3.2 的隐式权重，得到其余目标的最小损失：

```math
\epsilon:\ S\,\sigma^2=\alpha^2;\qquad v:\ (1+S)\,\sigma^2=\alpha^2+\sigma^2=1 .
```

在 $`(\alpha,\sigma)=(0.6,0.8)`$ 处，三者依次是 $`0.64`$、$`0.36`$、$`1`$。§3.2 图右画的就是这三条曲线：$`x_0`$ 预测的最优损失从 1 降到 0，ε 预测从 0 升到 1，**$`v`$ 预测在所有噪声水平都等于 1**。对单位方差数据，$`v`$ 预测把每个噪声水平变成难度相同的回归任务，没有哪一段因为损失天然接近零而被忽略。

线性路径不满足 $`\alpha^2+\sigma^2=1`$，同一个条件方差公式里 $`\mathrm{Var}(x_u)=\alpha^2+\sigma^2`$ 留在分母：

```math
\mathrm{Var}(x_0\mid x_u)=1-\frac{\alpha^2}{\alpha^2+\sigma^2}=\frac{\sigma^2}{\alpha^2+\sigma^2}=\frac{1}{1+S}.
```

乘上 FM 速度的隐式权重，最优损失是 $`(1+\sqrt S)^2/(1+S)`$：两端等于 1，$`S=1`$ 处取最大值 2，同样两端不退化（图右紫线）。这些数值来自高斯数据；真实数据在低噪声端能把损失降得更低。“两端不趋于零权重、不发散”来自换算系数，对任何数据分布成立。

### 4.4 设计取舍

- **为什么 DDPM 用 ε 预测也能工作？** 线性 $`\beta`$ 日程的终点 $`S_T\approx4\times10^{-5}`$ 不为零，$`\sigma/\alpha`$ 最大约 157，有限；并且祖先采样每步只走一小段，第一步的误差后面还能修正。步数减到个位数时这个放大倍数就成为主要误差来源，Progressive Distillation 因此引入 $`v`$ 预测。
- **为什么不干脆用 $`x_0`$ 预测？** 数据端的误差放大影响低噪声处的 score 精度；并且无权重 $`x_0`$ 损失在数据端最优损失趋于零，高频细节得不到梯度。$`x_0`$ 预测需要配合在数据端升高的权重，例如 Min-SNR 的 $`\min(S,\gamma)`$。
- **数据方差不是 1 怎么办？** $`v`$ 预测的“单位方差”依赖数据已归一化。把这个想法推广到任意数据方差，就是 EDM 的预条件化（§5）。

**推导起点：** 把 $`\alpha=0`$ 与 $`\sigma=0`$ 代进标签和换算表。

## 5. EDM 预条件化：让网络输入与训练目标都是单位方差

### 5.1 问题

EDM（Karras et al., 2022）用 VE 写法：$`x=x_0+n`$（原文把干净数据记作 $`y`$），$`n\sim\mathcal N(0,\bar\sigma^2I)`$，噪声标准差 $`\bar\sigma`$ 的范围是 0.002 到 80（原文写作 $`\sigma`$；本章加横线，与 VP 的 $`\sigma_u`$ 区分）。对应本章记号 $`n=\bar\sigma\epsilon`$、$`\alpha=1`$、$`S=1/\bar\sigma^2`$；本节的 $`x`$ 都指带噪输入。记数据每维的标准差为 $`\sigma_{\mathrm{data}}`$（EDM 对缩放到 $`[-1,1]`$ 的图像取 0.5）。

直接把 $`x`$ 喂给网络并回归某个固定目标，会遇到两个尺度问题：

- 输入的每维方差是 $`\sigma_{\mathrm{data}}^2+\bar\sigma^2`$，标准差从 0.5 变到 80，相差 160 倍；
- 回归噪声 $`n`$ 时目标标准差是 $`\bar\sigma`$，相差四万倍；回归 $`x_0`$ 时目标尺度固定，但在 $`\bar\sigma\to0`$ 时退化成抄输入（§4.1）。

神经网络的初始化、归一化层和优化器都默认输入输出是单位量级。EDM 的做法是不让网络 $`F_\theta`$ 直接当去噪器，而是把它包在四个只依赖 $`\bar\sigma`$ 的系数里：

```math
D_\theta(x;\bar\sigma)=c_{\mathrm{skip}}(\bar\sigma)\,x+c_{\mathrm{out}}(\bar\sigma)\,F_\theta\big(c_{\mathrm{in}}(\bar\sigma)\,x;\ c_{\mathrm{noise}}(\bar\sigma)\big).
```

$`D_\theta`$ 是去噪器，即本章的 $`\hat x_0`$；$`F_\theta`$ 是原始网络。$`c_{\mathrm{in}}`$ 缩放输入，$`c_{\mathrm{skip}}`$ 是一条从输入直通输出的跳连，$`c_{\mathrm{out}}`$ 缩放网络输出，$`c_{\mathrm{noise}}`$ 把 $`\bar\sigma`$ 变成网络的条件输入。§2 的五种参数化都是这个形式的特例：ε 预测是 $`c_{\mathrm{skip}}=1,c_{\mathrm{out}}=-\bar\sigma`$；$`x_0`$ 预测是 $`c_{\mathrm{skip}}=0,c_{\mathrm{out}}=1`$。问题变成：这四个函数应该取什么？

### 5.2 推导

思路是把去噪损失改写成“原始网络 $`F_\theta`$ 在拟合什么”，再要求 $`F_\theta`$ 看到的输入和要拟合的目标都是单位尺度，系数就被解出来了。

训练损失是加权去噪损失

```math
\mathbb E_{\bar\sigma,x_0,n}\Big[\lambda(\bar\sigma)\,\Vert D_\theta(x_0+n;\bar\sigma)-x_0\Vert^2\Big].
```

把 $`D_\theta`$ 的定义代入，提出 $`c_{\mathrm{out}}`$：

```math
D_\theta-x_0=c_{\mathrm{out}}\Big[F_\theta-\underbrace{\frac{x_0-c_{\mathrm{skip}}\,(x_0+n)}{c_{\mathrm{out}}}}_{F^\star}\Big],
```

所以损失等于

```math
\mathbb E_{\bar\sigma,x_0,n}\Big[\underbrace{\lambda(\bar\sigma)\,c_{\mathrm{out}}(\bar\sigma)^2}_{\text{有效权重}}\ \Vert F_\theta(c_{\mathrm{in}}(x_0+n);c_{\mathrm{noise}})-F^\star\Vert^2\Big].
```

$`F^\star`$ 是原始网络真正要拟合的目标。现在提三个要求。下面的 $`\mathrm{Var}`$ 都指每一维的方差，数据已减去均值。

**要求一：网络输入单位方差。** $`x_0`$ 与 $`n`$ 独立，方差相加：

```math
\mathrm{Var}\big[c_{\mathrm{in}}(x_0+n)\big]=c_{\mathrm{in}}^2\,(\sigma_{\mathrm{data}}^2+\bar\sigma^2)=1\quad\Longrightarrow\quad c_{\mathrm{in}}(\bar\sigma)=\frac{1}{\sqrt{\bar\sigma^2+\sigma_{\mathrm{data}}^2}} .
```

**要求二：训练目标单位方差。** 把 $`F^\star`$ 的分子整理成 $`x_0`$ 与 $`n`$ 的组合：$`x_0-c_{\mathrm{skip}}(x_0+n)=(1-c_{\mathrm{skip}})\,x_0-c_{\mathrm{skip}}\,n`$。再用一次独立性：

```math
\mathrm{Var}[F^\star]=\frac{(1-c_{\mathrm{skip}})^2\sigma_{\mathrm{data}}^2+c_{\mathrm{skip}}^2\bar\sigma^2}{c_{\mathrm{out}}^2}=1\quad\Longrightarrow\quad c_{\mathrm{out}}^2=(1-c_{\mathrm{skip}})^2\sigma_{\mathrm{data}}^2+c_{\mathrm{skip}}^2\bar\sigma^2 .
```

这给出 $`c_{\mathrm{out}}`$ 作为 $`c_{\mathrm{skip}}`$ 的函数，$`c_{\mathrm{skip}}`$ 还没定。

**要求三：网络误差被放大得最少。** $`F_\theta`$ 的误差进入 $`D_\theta`$ 时乘 $`c_{\mathrm{out}}`$，所以选 $`c_{\mathrm{skip}}`$ 使 $`c_{\mathrm{out}}^2`$ 最小。对 $`c_{\mathrm{skip}}`$ 求导并置零：

```math
\frac{\partial c_{\mathrm{out}}^2}{\partial c_{\mathrm{skip}}}=-2(1-c_{\mathrm{skip}})\sigma_{\mathrm{data}}^2+2c_{\mathrm{skip}}\bar\sigma^2=0\quad\Longrightarrow\quad c_{\mathrm{skip}}(\bar\sigma)=\frac{\sigma_{\mathrm{data}}^2}{\bar\sigma^2+\sigma_{\mathrm{data}}^2}.
```

$`c_{\mathrm{out}}^2`$ 是 $`c_{\mathrm{skip}}`$ 的开口向上的二次函数，驻点是最小值。代回去，用 $`1-c_{\mathrm{skip}}=\bar\sigma^2/(\bar\sigma^2+\sigma_{\mathrm{data}}^2)`$：

```math
c_{\mathrm{out}}^2=\frac{\bar\sigma^4\sigma_{\mathrm{data}}^2+\sigma_{\mathrm{data}}^4\bar\sigma^2}{(\bar\sigma^2+\sigma_{\mathrm{data}}^2)^2}=\frac{\bar\sigma^2\sigma_{\mathrm{data}}^2}{\bar\sigma^2+\sigma_{\mathrm{data}}^2}\quad\Longrightarrow\quad c_{\mathrm{out}}(\bar\sigma)=\frac{\bar\sigma\,\sigma_{\mathrm{data}}}{\sqrt{\bar\sigma^2+\sigma_{\mathrm{data}}^2}} .
```

第二个等号从分子提出 $`\bar\sigma^2\sigma_{\mathrm{data}}^2`$，剩下的 $`\bar\sigma^2+\sigma_{\mathrm{data}}^2`$ 与分母约掉一次。

**权重。** 有效权重是 $`\lambda\,c_{\mathrm{out}}^2`$。目标已经单位方差，再让各噪声水平的有效权重相等：

```math
\lambda(\bar\sigma)=\frac{1}{c_{\mathrm{out}}(\bar\sigma)^2}=\frac{\bar\sigma^2+\sigma_{\mathrm{data}}^2}{\bar\sigma^2\,\sigma_{\mathrm{data}}^2}.
```

这样初始化时（$`F_\theta`$ 输出接近零）每个噪声水平的损失都约等于 $`\mathrm{Var}[F^\star]=1`$。

**$`c_{\mathrm{noise}}`$。** EDM 取 $`c_{\mathrm{noise}}=\tfrac14\ln\bar\sigma`$，这是经验选择：让条件输入随 $`\log\bar\sigma`$ 线性变化，数值范围适中。它没有上面那样的推导。

三个要求用到的只有数据的方差 $`\sigma_{\mathrm{data}}^2`$ 和独立性，与数据分布的形状无关。

**算三个噪声级。** 取 $`\sigma_{\mathrm{data}}=0.5`$，样本 $`x_0=0.5`$、$`\epsilon=1`$，即 $`x=0.5+\bar\sigma`$：

| $`\bar\sigma`$ | 输入 $`x`$ | $`c_{\mathrm{in}}`$ | $`c_{\mathrm{skip}}`$ | $`c_{\mathrm{out}}`$ | $`\lambda=1/c_{\mathrm{out}}^2`$ | $`F^\star=(x_0-c_{\mathrm{skip}}x)/c_{\mathrm{out}}`$ |
| --- | --- | --- | --- | --- | --- | --- |
| $`0.05`$ | $`0.55`$ | $`1.990`$ | $`0.990`$ | $`0.0498`$ | $`404`$ | $`-0.896`$ |
| $`0.5`$ | $`1.0`$ | $`1.414`$ | $`0.5`$ | $`0.354`$ | $`8`$ | $`0`$ |
| $`5`$ | $`5.5`$ | $`0.199`$ | $`0.0099`$ | $`0.498`$ | $`4.04`$ | $`0.896`$ |

噪声级跨了 100 倍，网络的目标始终是 1 左右的数。噪声级趋于 0 时 $`F^\star\to-\epsilon=-1`$，趋于无穷时 $`F^\star\to x_0/\sigma_{\mathrm{data}}=1`$：网络在“预测噪声”和“预测数据”之间自动切换。

### 5.3 直觉：网络只学线性去噪器剩下的残差

$`c_{\mathrm{skip}}=\sigma_{\mathrm{data}}^2/(\bar\sigma^2+\sigma_{\mathrm{data}}^2)`$ 有一个更直接的读法。如果数据是高斯 $`\mathcal N(0,\sigma_{\mathrm{data}}^2I)`$，最优去噪器恰好是 $`\mathbb E[x_0\mid x]=c_{\mathrm{skip}}\,x`$（与 §4.3 相同的高斯条件期望），对应的后验方差恰好是 $`c_{\mathrm{out}}^2=\bar\sigma^2\sigma_{\mathrm{data}}^2/(\bar\sigma^2+\sigma_{\mathrm{data}}^2)`$。所以

```math
F^\star=\frac{x_0-c_{\mathrm{skip}}\,x}{c_{\mathrm{out}}}=\frac{\text{真值}-\text{最优线性去噪}}{\text{线性去噪的残差标准差}} .
```

**EDM 让跳连承担“只知道数据方差时能做到的最好去噪”，网络只负责线性去噪做不到的部分，并且这部分被标准化到单位方差。** 两端的行为也因此合理（下图左）：

- $`\bar\sigma\ll\sigma_{\mathrm{data}}`$ 时 $`c_{\mathrm{skip}}\to1,\ c_{\mathrm{out}}\to\bar\sigma`$：输入已经很干净，照抄再加一个量级为 $`\bar\sigma`$ 的修正。
- $`\bar\sigma\gg\sigma_{\mathrm{data}}`$ 时 $`c_{\mathrm{skip}}\to0,\ c_{\mathrm{out}}\to\sigma_{\mathrm{data}}`$：输入基本是噪声，被丢掉，网络直接预测 $`x_0`$。

这与 $`v`$ 预测在两端的行为相同。

取 $`\sigma_{\mathrm{data}}=1`$ 时两者完全一致，分输入和目标两步核对。

- **输入。** $`c_{\mathrm{in}}x=(x_0+\bar\sigma\epsilon)/\sqrt{1+\bar\sigma^2}`$。令 $`\alpha_u=1/\sqrt{1+\bar\sigma^2}`$、$`\sigma_u=\bar\sigma/\sqrt{1+\bar\sigma^2}`$，它们满足 $`\alpha_u^2+\sigma_u^2=1`$，所以网络输入就是 VP 的 $`x_u=\alpha_u\,x_0+\sigma_u\epsilon`$。
- **目标。** $`c_{\mathrm{skip}}=1/(1+\bar\sigma^2)`$，$`F^\star`$ 的分子是 $`x_0-(x_0+\bar\sigma\epsilon)/(1+\bar\sigma^2)=(\bar\sigma^2x_0-\bar\sigma\epsilon)/(1+\bar\sigma^2)`$，分母是 $`c_{\mathrm{out}}=\bar\sigma/\sqrt{1+\bar\sigma^2}`$：

```math
F^\star=\frac{\bar\sigma^2x_0-\bar\sigma\epsilon}{1+\bar\sigma^2}\cdot\frac{\sqrt{1+\bar\sigma^2}}{\bar\sigma}=\frac{\bar\sigma\,x_0-\epsilon}{\sqrt{1+\bar\sigma^2}}=\sigma_u\,x_0-\alpha_u\,\epsilon=-V_{\mathrm{VP}} .
```

**EDM 预条件化是 $`v`$ 预测在数据方差不为 1 时的推广**；隐式权重也对得上：$`\Vert F_\theta-F^\star\Vert^2=\Vert\hat x_0-x_0\Vert^2/c_{\mathrm{out}}^2=(S+1/\sigma_{\mathrm{data}}^2)\Vert\hat x_0-x_0\Vert^2`$，$`\sigma_{\mathrm{data}}=1`$ 时就是 $`1+S`$。

![左图以对数横轴画出 σ_data 等于 0.5 时的三个系数：c_skip 从 1 降到 0，c_out 从 0 升到 0.5，c_in 从 2 降到接近 0，三者都在 σ 等于 σ_data 附近转折。右图以双对数坐标比较尺度：原始输入的标准差从 0.5 升到 80，直接回归噪声时目标标准差从 0.002 升到 80；预条件化后的输入和目标在 12 个噪声水平上的实测标准差全部落在 1 上](../assets/book08-edm-precond.png)

### 5.4 代码

```python
import torch
torch.manual_seed(0)
sigma_data, N = 0.5, 200_000
x0 = sigma_data * torch.sign(torch.randn(N))      # 双峰数据，标准差 σ_data
for sigma in [0.01, 0.5, 20.0]:                   # sigma 即噪声级 σ̄
    n = sigma * torch.randn(N)                    # n ~ N(0, σ̄²)
    x = x0 + n                                    # 带噪输入
    total = sigma**2 + sigma_data**2
    c_in = total**-0.5
    c_skip = sigma_data**2 / total
    c_out = sigma * sigma_data * total**-0.5
    F_target = (x0 - c_skip * x) / c_out          # 网络 F_θ 的回归目标 F*
    print(f"sigma={sigma:5.2f}  std(c_in x)={(c_in * x).std():.3f}  std(F*)={F_target.std():.3f}"
          f"  std(x)={x.std():.3f}  std(n)={n.std():.3f}")
```

输出：三个噪声水平上 `std(c_in x)` 为 1.000、1.000、0.998，`std(F*)` 为 1.001、1.000、1.000；未缩放的 `std(x)` 为 0.500、0.707、19.970，`std(n)` 为 0.010、0.500、19.965。数据取的是两点分布而非高斯，单位方差照样成立。

### 5.5 设计取舍

- **换成其他路径怎么用？** 任意高斯路径先除以 $`\alpha_u`$ 化成 VE 坐标（§1.2），输入是 $`x_u/\alpha_u`$，噪声级是 $`\bar\sigma=\sigma_u/\alpha_u`$，再套上面的系数。
- **$`\sigma_{\mathrm{data}}`$ 取错会怎样？** 输入与目标的方差偏离 1，偏离的倍数随噪声水平变化，预条件化只完成了一部分。潜空间模型的缩放因子（[11 章](11-latent-tokenizers.md)）做的是同一件事的另一半：把潜变量缩放到单位方差附近。
- **为什么还要 $`\lambda=1/c_{\mathrm{out}}^2`$ 以外的东西？** 有效权重相等只保证初始损失均衡，不保证每个噪声水平同样值得学。EDM 另外用噪声水平的采样分布 $`\ln\bar\sigma\sim\mathcal N(-1.2,1.2^2)`$ 把训练集中到中等噪声，这属于 §7 的 $`\rho`$。

**推导起点：** 把 $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta`$ 代入 $`\Vert D_\theta-x_0\Vert^2`$，提出 $`c_{\mathrm{out}}`$。

## 6. 噪声日程与终端 SNR

### 6.1 日程是什么，它影响哪里

噪声日程是时间到噪声水平的映射 $`u\mapsto(\alpha_u,\sigma_u)`$。由 §1.2，有内容的部分是 $`u\mapsto\ell_u=\log S_u`$ 这一条单调曲线（下图左）。它在三处起作用：

1. **训练时噪声水平的分布。** 均匀抽 $`u`$ 时，$`\ell`$ 的密度是 $`1/\lvert\dot\ell_u\rvert`$：曲线越平，在那附近停留的时间越长，落在那里的训练样本越多。这是 §7 的内容，结论是日程在训练中的作用可以完全并入 $`\rho`$。
2. **端点。** 曲线两端的 $`\ell`$ 决定训练覆盖的噪声范围。噪声端是否到达 $`S=0`$ 是本节的主题。
3. **采样时的步长分配。** 采样器在 $`u`$ 上取等距网格时，日程决定了每一步跨过多少 $`\log S`$。这属于 [09 章](09-samplers.md)；训练日程与采样网格可以不同。

05 章讲过 cosine 日程的动机（线性 $`\beta`$ 日程后段过快地毁掉信息）。在本章的坐标里，这句话的意思是 cosine 日程的 $`\log S`$ 曲线在中段更平，均匀抽 $`u`$ 时中等噪声水平得到更多样本。在 $`\ell=0`$ 处，线性 $`\beta`$ 日程的 $`\lvert\dot\ell\rvert\approx10.5`$，cosine 是 $`2\pi\approx6.3`$，后者在这里的样本密度约为前者的 1.7 倍。

![左图画出五条 log S 随归一化时间下降的曲线：DDPM 线性 β 日程终点约为负 10，Stable Diffusion 的 scaled-linear 日程终点只到负 5.36（对应终端数据幅度 0.0683），cosine 日程与线性路径在终点急降到负 15 以下，平移缩放后的 SD 日程在终点趋于负无穷。右图是 SD 日程终点全图均值的分布：暗图与亮图各自集中在负 0.034 与正 0.034 附近，标准差约 0.008，两者完全分开；纯噪声起点的均值分布以 0 为中心，落在两者之间](../assets/book08-terminal-snr.png)

### 6.2 问题：终端 SNR 不为零

§6.2–6.4 讨论离散 DDPM 日程，用 05 章的离散步 $`t\in\{1,\ldots,T\}`$ 与 $`\bar\alpha_t`$：信号系数是 $`\sqrt{\bar\alpha_t}`$，噪声系数是 $`\sqrt{1-\bar\alpha_t}`$，信噪比 $`S_t=\bar\alpha_t/(1-\bar\alpha_t)`$。

训练时最后一个时间步的输入是 $`x_T=\sqrt{\bar\alpha_T}\,x_0+\sqrt{1-\bar\alpha_T}\,\epsilon`$；采样时起点是纯噪声 $`\mathcal N(0,I)`$。两者一致要求 $`\bar\alpha_T=0`$，即终端 SNR 为零。$`T=1000`$ 时各离散日程的实际终点：

| 日程 | $`\sqrt{\bar\alpha_T}`$ | $`S_T`$ |
| --- | --- | --- |
| DDPM 线性 $`\beta`$（$`10^{-4}`$ 到 $`0.02`$） | 0.00635 | $`4.0\times10^{-5}`$ |
| Stable Diffusion scaled-linear（$`\sqrt\beta`$ 从 $`\sqrt{0.00085}`$ 线性到 $`\sqrt{0.012}`$） | 0.06827 | $`4.7\times10^{-3}`$ |
| cosine（IDDPM，$`\beta`$ 截断在 0.999） | $`4.9\times10^{-5}`$ | $`2.4\times10^{-9}`$ |

Stable Diffusion 的终点是 $`x_T=0.068\,x_0+0.998\,\epsilon`$。0.5% 的 SNR 看起来可以忽略；§6.3 说明它在高维空间里被放大了四个数量级。

### 6.3 推导：泄漏量按维数放大

名义 SNR 说的是单个像素。单个像素看不清，把一万多个像素平均起来却能看清，就像一份民调里单个回答不可靠，平均值很准。下面算平均之后信噪比涨多少。

看 $`x_T`$ 的全图均值 $`\bar x_T=\tfrac1D\sum_{i=1}^Dx_{T,i}`$，$`D`$ 是总维数。由线性性

```math
\bar x_T=\sqrt{\bar\alpha_T}\;\bar x_0+\sqrt{1-\bar\alpha_T}\;\bar\epsilon,\qquad \bar\epsilon=\frac1D\sum_{i=1}^D\epsilon_i\sim\mathcal N\!\Big(0,\frac1D\Big).
```

这里 $`\bar x_T,\bar x_0,\bar\epsilon`$ 上的横线表示对 $`D`$ 个分量取平均。第二式用了 $`D`$ 个独立标准高斯的平均方差为 $`1/D`$。噪声在求平均时被压低了 $`\sqrt D`$ 倍，而信号 $`\bar x_0`$ 是所有维共有的，不被压低。若数据集中全图均值的方差为 $`\mathrm{Var}(\bar x_0)`$，则**均值这一个方向**上的信噪比是

```math
\mathrm{SNR}_{\text{均值}}=\frac{\bar\alpha_T\,\mathrm{Var}(\bar x_0)}{(1-\bar\alpha_T)/D}=S_T\cdot D\cdot\mathrm{Var}(\bar x_0).
```

Stable Diffusion 的潜变量 $`D=4\times64\times64=16384`$，$`S_T\cdot D=76.7`$。设暗图的均值是 $`-0.5`$、亮图是 $`+0.5`$，即 $`\mathrm{Var}(\bar x_0)=0.25`$，均值方向的信噪比约为 19。换成图上的距离（上图右）：

- 信号把两类图的 $`\bar x_T`$ 推到 $`\pm0.068\times0.5=\pm0.034`$，相距 $`0.068`$；
- 噪声平均后的标准差只有 $`0.998/\sqrt{16384}=0.998/128=0.0078`$。

两类图隔开近 9 个标准差。**在“最后一步”，网络能从输入里几乎确定地读出全图均值。**

训练因此教会网络一条捷径：$`x_T`$ 的均值是多少，输出图像的均值就大致是多少。采样时起点是纯噪声，均值总在 0 附近（图中虚线），网络便总是生成均值居中的图像。这就是 Stable Diffusion 1.x/2.x 难以生成纯黑、纯白或强明暗对比图像的原因。同样的论证适用于任何低频分量：对 $`k\times k`$ 的块做平均，噪声方差降 $`k^2`$ 倍，信号基本不变，所以低频信息在高噪声水平下存活得比名义 SNR 显示的久得多。

DDPM 在 $`32\times32\times3`$ 像素上 $`S_T\cdot D=4.0\times10^{-5}\times3072=0.12`$，泄漏可以忽略。问题在日程原样搬到高维空间时才出现。

### 6.4 修正

Lin et al.（2023）给出一组配套修正，前两项属于本章。

**把日程平移缩放到零终端 SNR。** 保持第一步的信号系数 $`\sqrt{\bar\alpha_1}`$ 不变，让最后一步为零。对 $`\sqrt{\bar\alpha_t}`$ 做一次线性变换：先减去 $`\sqrt{\bar\alpha_T}`$ 使终点为零，再乘一个常数把起点恢复原值，

```math
\sqrt{\bar\alpha_t'}=\big(\sqrt{\bar\alpha_t}-\sqrt{\bar\alpha_T}\big)\,\frac{\sqrt{\bar\alpha_1}}{\sqrt{\bar\alpha_1}-\sqrt{\bar\alpha_T}} .
```

代入 $`t=T`$ 得 $`\bar\alpha_T'=0`$，代入 $`t=1`$ 得 $`\bar\alpha_1'=\bar\alpha_1`$；噪声系数仍是 $`\sqrt{1-\bar\alpha_t'}`$。需要单步 $`\beta_t`$ 时由 $`1-\beta_t'=\bar\alpha_t'/\bar\alpha_{t-1}'`$ 还原。上图左的虚线是变换后的日程，前段与原日程几乎重合，只在末段弯向 $`-\infty`$。

代入 SD 的数值：缩放常数是 $`0.99957/(0.99957-0.06826)=1.0733`$。中点 $`t=500`$ 处 $`0.5269\to(0.5269-0.0683)\times1.0733=0.4923`$，改动很小；$`t=900`$ 处 $`0.1196\to0.0551`$，减半；$`t=1000`$ 处 $`0.0683\to0`$。

```python
import torch
T = 1000
beta = torch.linspace(0.00085**0.5, 0.012**0.5, T, dtype=torch.float64) ** 2   # SD 的 β_t
root = torch.cumprod(1 - beta, 0).sqrt()          # sqrt(ᾱ_t)，t = 1..T
print(root[-1].item(), (root[-1]**2 / (1 - root[-1]**2)).item())      # sqrt(ᾱ_T) 与 S_T
root_new = (root - root[-1]) * root[0] / (root[0] - root[-1])         # 平移再缩放
print(root_new[0].item() == root[0].item(), root_new[-1].item())      # 起点不变，终点为零
```

输出：`0.0682649…`、`0.0046819…`；`True`、`0.0`。

**改用 $`v`$ 预测。** 零终端 SNR 下 $`\bar\alpha_T=0`$，ε 预测在最后一步的标签等于输入，换回 $`\hat x_0`$ 要除以零（§4.1）。$`v`$ 预测在这一步的标签是 $`-x_0`$，有定义也有内容（§4.2）。所以这两项修正必须一起用。

**另外两项**属于相邻章节：采样必须真的从最后一个时间步开始（“trailing”时间步选取，见 [09 章](09-samplers.md)）；零终端 SNR 下引导强度过大容易过曝，需要对引导结果做方差重缩放（见 [10 章](10-conditioning-guidance.md)）。

线性路径的 flow matching 没有这个问题：$`u=1`$ 处 $`\alpha_u=1-u=0`$ 是路径定义的一部分，速度标签 $`x_0-\epsilon`$ 在该点仍含 $`x_0`$，零终端 SNR 与有内容的目标同时成立。

### 6.5 延伸：分辨率越高，日程越要向噪声端平移

§6.3 的论证还有一个推论。同一张图从 $`n`$ 个像素放大到 $`m`$ 个像素（$`n,m`$ 在本小节是像素数），低频内容不变，而每个低频分量由更多像素平均得到，噪声方差按 $`n/m`$ 缩小。要在高分辨率下保持低频分量与低分辨率相同的信噪比，需要把名义 SNR 乘以 $`n/m`$：

```math
\ell^{(m)}=\ell^{(n)}-\log\frac{m}{n}.
```

线性路径上 $`\sigma_u/\alpha_u=u/(1-u)=S^{-1/2}`$，所以 $`\ell`$ 减去 $`\log(m/n)`$ 等价于把 $`u/(1-u)`$ 乘以 $`r=\sqrt{m/n}`$。记低分辨率的时间为 $`u_n`$、高分辨率的时间为 $`u_m`$：

```math
\frac{u_m}{1-u_m}=r\,\frac{u_n}{1-u_n}\quad\Longrightarrow\quad u_m=\frac{r\,u_n}{1+(r-1)\,u_n},\qquad r=\sqrt{\frac mn}.
```

（由 $`u_m(1-u_n)=r\,u_n(1-u_m)`$ 移项得 $`u_m\,(1-u_n+r\,u_n)=r\,u_n`$。）例如边长翻倍，$`m/n=4`$、$`r=2`$，低分辨率的 $`u_n=0.5`$ 对应高分辨率的 $`u_m=1/1.5=0.667`$；$`\ell`$ 从 $`0`$ 变成 $`2\log(0.333/0.667)=-1.386=-\log4`$，与上式一致。这就是 SD3 的时间步平移公式，展开见 [13 章](13-high-resolution-efficiency.md)。

**推导起点：** 对 $`x_T=\sqrt{\bar\alpha_T}\,x_0+\sqrt{1-\bar\alpha_T}\,\epsilon`$ 的 $`D`$ 个分量取平均。

## 7. 采样密度 $`\rho`$ 与权重 $`\lambda`$ 的等价：有效权重

### 7.1 推导：只有乘积 $`\rho\lambda`$ 进入目标

训练循环的每一步做三件事：从密度 $`\rho(u)`$ 抽一个时间，计算目标 $`y`$ 的逐样本 MSE，乘显式权重 $`\lambda(u)`$。记 $`L_y(u)=\mathbb E_{x_0,\epsilon}\Vert\hat y-y\Vert^2`$ 为时刻 $`u`$ 的期望损失。训练目标是

```math
J(\theta)=\mathbb E_{u\sim\rho}\big[\lambda(u)\,L_y(u)\big]=\int\rho(u)\,\lambda(u)\,L_y(u)\,du .
```

第二个等号只是期望的定义。$`\rho`$ 与 $`\lambda`$ 以乘积出现：**多抽某个时间两倍，与把它的损失权重翻倍，定义的是同一个目标函数。** 把均匀采样加权重 $`\lambda=\pi(u)`$ 换成按 $`\pi(u)`$ 采样加权重 1，期望梯度不变（$`\pi`$ 是任一概率密度）。

**算一个数。** 只有两个时刻，损失固定为 $`0.2`$ 和 $`0.6`$，想让第二个时刻的分量是第一个的 3 倍。

| 做法 | 抽样概率 $`\rho`$ | 权重 $`\lambda`$ | 期望 | 单次抽样的两个可能值 | 标准差 |
| --- | --- | --- | --- | --- | --- |
| 靠权重 | $`(\tfrac12,\tfrac12)`$ | $`(1,3)`$ | $`0.1+0.9=1`$ | $`0.2,\ 1.8`$ | $`0.80`$ |
| 靠采样 | $`(\tfrac14,\tfrac34)`$ | $`(2,2)`$ | $`0.1+0.9=1`$ | $`0.4,\ 1.2`$ | $`0.35`$ |

两种做法的 $`\rho\lambda`$ 都是 $`(0.5,1.5)`$，期望相同，差别在**方差**。把权重大的区域直接多抽，每个样本的贡献更均匀；只靠权重时，少数大权重样本主导梯度，噪声更大。所以实践中倾向于把想要的权重尽量放进 $`\rho`$；EDM 的 $`\ln\bar\sigma`$ 正态采样和 SD3 的 logit-normal 采样都是这种做法。

### 7.2 推导：换到 $`\log S`$ 坐标，一份配方化成一条曲线

配方之间还差着不同的回归目标和不同的日程。要让它们可比，得统一计分单位（都用 ε 误差）和横轴（都用 $`\ell=\log S`$）。

第一步，把目标 $`y`$ 的损失换成 ε 误差。由 §3.1，$`\Vert\hat y-y\Vert^2=w_y\Vert\delta x_0\Vert^2`$ 且 $`\Vert\delta\epsilon\Vert^2=S\Vert\delta x_0\Vert^2`$，所以 $`L_y=(w_y/S)\,L_\epsilon`$。

第二步，把积分变量从 $`u`$ 换成 $`\ell=\log S_u`$。$`\ell_u`$ 单调，$`du=d\ell/\lvert\dot\ell_u\rvert`$：

```math
J(\theta)=\int\rho\,\lambda\,\frac{w_y}{S}\,L_\epsilon\,du=\int w_\epsilon(\ell)\,L_\epsilon(\ell)\,d\ell,\qquad w_\epsilon(\ell)=\frac{\rho(u)\,\lambda(u)}{\lvert\dot\ell_u\rvert}\cdot\frac{w_y}{S}\ \Big|_{u=u(\ell)} .
```

$`w_\epsilon(\ell)`$ 称为**有效权重**：每单位 $`\log S`$ 上乘在 ε 误差上的权重。右边四个因子各对应一个旋钮：$`\rho`$ 是时间步采样，$`\lambda`$ 是显式权重，$`1/\lvert\dot\ell\rvert`$ 是日程，$`w_y/S`$ 是回归目标。**四个旋钮只通过它们的乘积影响训练目标。** 两份配方的 $`w_\epsilon(\ell)`$ 相同（且覆盖相同的 $`\ell`$ 范围），它们在期望意义下优化的就是同一个函数。其中 $`\rho/\lvert\dot\ell\rvert`$ 恰好是训练时 $`\ell`$ 的采样密度，所以“日程”与“时间步采样”在训练中是同一个旋钮。

**直觉：** $`w_\epsilon(\ell)`$ 就是开头考试比喻里的分值。一道题的总分 = 考到它的频率（$`\rho/\lvert\dot\ell\rvert`$）× 每次的分值（$`\lambda`$）× 单位换算（$`w_y/S`$）。

用 ε 误差作基准单位的原因来自 [06 章](06-sde-probability-flow.md) §8.2：连续时间 ELBO 的扩散损失是 $`\tfrac12\int\mathbb E\Vert\delta x_0\Vert^2\,dS`$，代入 $`dS=S\,d\ell`$ 与 $`S\Vert\delta x_0\Vert^2=\Vert\delta\epsilon\Vert^2`$ 得 $`\tfrac12\int L_\epsilon\,d\ell`$，即 $`w_\epsilon(\ell)`$ 是常数 $`\tfrac12`$。于是 $`w_\epsilon`$ 的形状直接显示一份配方相对最大似然训练在哪些噪声水平加了权、哪些减了权。换成 $`x_0`$ 误差作单位只需再乘 $`S=e^{\ell}`$。

### 7.3 例：几份常见配方

**ε 预测 + cosine 日程 + 均匀 $`u`$（IDDPM）。** 三个因子是 1：$`\rho=\lambda=1`$，$`w_y/S=1`$，只剩日程因子 $`1/\lvert\dot\ell\rvert`$。记 $`\varphi=\pi u/2`$，$`\alpha_u=\cos\varphi,\ \sigma_u=\sin\varphi`$，$`\ell=-2\log\tan\varphi`$。

1. 求导。$`\tfrac{d}{d\varphi}\log\tan\varphi=\tfrac{1}{\sin\varphi\cos\varphi}=\tfrac{2}{\sin2\varphi}`$，再乘 $`d\varphi/du=\pi/2`$，得 $`\dot\ell=-2\cdot\tfrac{2}{\sin2\varphi}\cdot\tfrac{\pi}{2}=-\tfrac{2\pi}{\sin2\varphi}`$。
2. 把 $`\sin2\varphi`$ 用 $`\ell`$ 表示。$`\tan\varphi=e^{-\ell/2}`$，由 $`\sin2\varphi=2\tan\varphi/(1+\tan^2\varphi)`$ 得 $`\sin2\varphi=2e^{-\ell/2}/(1+e^{-\ell})=2/(e^{\ell/2}+e^{-\ell/2})`$。这个函数叫双曲正割，记作 $`\mathop{\mathrm{sech}}\nolimits(\ell/2)`$。

```math
w_\epsilon(\ell)=\frac{1}{\lvert\dot\ell\rvert}=\frac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits\frac{\ell}{2}.
```

以 $`\ell=0`$ 为中心的钟形，两端按 $`e^{-\lvert\ell\rvert/2}`$ 衰减。

**$`v`$ 预测 + cosine + 均匀 $`u`$。** 只多一个因子 $`w_y/S=(1+S)/S=1+e^{-\ell}`$：

```math
w_\epsilon(\ell)=\frac{1+e^{-\ell}}{\pi\,(e^{\ell/2}+e^{-\ell/2})}=\frac{e^{-\ell/2}\,(e^{\ell/2}+e^{-\ell/2})}{\pi\,(e^{\ell/2}+e^{-\ell/2})}=\frac{e^{-\ell/2}}{\pi}.
```

**FM 速度 + 线性路径 + 均匀 $`u`$（rectified flow）。** $`\alpha_u=1-u,\ \sigma_u=u`$，$`\ell=2\log\tfrac{1-u}{u}`$，$`\dot\ell=-\tfrac{2}{1-u}-\tfrac{2}{u}=-\tfrac{2}{u(1-u)}`$。目标因子 $`w_y/S=(1/\sigma^2)(\sigma^2/\alpha^2)=1/\alpha^2=1/(1-u)^2`$。所以 $`w_\epsilon=\tfrac{u(1-u)}{2}\cdot\tfrac{1}{(1-u)^2}=\tfrac{u}{2(1-u)}=\tfrac12S^{-1/2}`$：

```math
w_\epsilon(\ell)=\frac{e^{-\ell/2}}{2}.
```

**与 $`v`$ 预测加 cosine 日程只差一个常数。** 路径一条是圆弧、一条是直线，目标一个叫 $`v`$、一个叫速度，训练目标却相同。Kingma & Gao（2023）的 Table 1 把这两份配方列在同一个权重 $`e^{-\ell/2}`$ 下。比较“rectified flow 与扩散”时，先对齐 $`w_\epsilon`$，剩下的差别才属于路径和参数化。

**FM 速度 + 线性路径 + logit-normal 采样（SD3，2024）。** SD3 不均匀抽时间，而是让 $`u`$ 服从 logit-normal 分布：先抽 $`g\sim\mathcal N(m,s^2)`$（这里 $`m,s`$ 是分布的两个参数），再取 $`u=1/(1+e^{-g})`$，即 $`\log\tfrac{u}{1-u}=g`$。它在 $`u\in(0,1)`$ 上的密度由变量替换 $`\rho(u)=\mathcal N(g;m,s^2)\,\lvert dg/du\rvert`$ 得到，其中 $`dg/du=\tfrac1u+\tfrac{1}{1-u}=\tfrac{1}{u(1-u)}`$：

```math
\pi_{\mathrm{ln}}(u;m,s)=\frac{1}{s\sqrt{2\pi}}\,\frac{1}{u(1-u)}\exp\!\Big(-\frac{(\log\frac{u}{1-u}-m)^2}{2s^2}\Big).
```

线性路径上 $`\ell=2\log\tfrac{\alpha_u}{\sigma_u}=-2\log\tfrac{u}{1-u}=-2g`$。高斯变量乘 $`-2`$ 还是高斯：

```math
\ell\sim\mathcal N\big(-2m,\ (2s)^2\big).
```

**时间上的 logit-normal 就是 $`\log S`$ 上的正态分布。** 这正是 §7.2 里的 $`\rho/\lvert\dot\ell\rvert`$，再乘目标因子 $`w_y/S=1/\alpha^2`$；由 $`1/\alpha=(\alpha+\sigma)/\alpha=1+\sigma/\alpha=1+e^{-\ell/2}`$：

```math
w_\epsilon(\ell)=\mathcal N\big(\ell;\,-2m,\,(2s)^2\big)\,\big(1+e^{-\ell/2}\big)^2 .
```

$`m`$ 平移钟形的中心（$`m>0`$ 偏向噪声端），$`s`$ 控制宽度。SD3 综合排名最好的设置是 $`m=0,s=1`$，即 $`\ell\sim\mathcal N(0,2^2)`$。与均匀采样相比，它把 $`e^{-\ell/2}`$ 的指数尾巴换成高斯尾巴，两端都被压低，训练集中在中等噪声水平（下图）。

把线性路径的四个因子在几个时刻上乘出来（$`\lambda=1`$，$`1/\lvert\dot\ell\rvert=u(1-u)/2`$，$`w_y/S=1/(1-u)^2`$）：

| $`u`$ | $`\ell`$ | $`1/\lvert\dot\ell\rvert`$ | $`w_y/S`$ | 均匀：$`w_\epsilon`$ | $`\pi_{\mathrm{ln}}(u;0,1)`$ | SD3：$`w_\epsilon`$ |
| --- | --- | --- | --- | --- | --- | --- |
| $`0.2`$ | $`2.77`$ | $`0.08`$ | $`1.5625`$ | $`0.125`$ | $`0.954`$ | $`0.119`$ |
| $`0.5`$ | $`0`$ | $`0.125`$ | $`4`$ | $`0.5`$ | $`1.596`$ | $`0.798`$ |
| $`0.8`$ | $`-2.77`$ | $`0.08`$ | $`25`$ | $`2`$ | $`0.954`$ | $`1.908`$ |
| $`0.98`$ | $`-7.78`$ | $`0.0098`$ | $`2500`$ | $`24.5`$ | $`0.0105`$ | $`0.256`$ |

均匀采样的一列就是 $`e^{-\ell/2}/2`$，越靠近纯噪声越大；SD3 的一列在 $`u=0.98`$ 处被采样密度压了下去。

**EDM。** 噪声级按 $`\ln\bar\sigma\sim\mathcal N(P_{\mathrm{mean}},P_{\mathrm{std}}^2)`$ 采样，$`(P_{\mathrm{mean}},P_{\mathrm{std}})=(-1.2,1.2)`$。VE 下 $`\ell=-2\ln\bar\sigma`$，所以 $`\ell\sim\mathcal N(2.4,2.4^2)`$，与 SD3 是同一族采样分布。网络目标是 $`F^\star`$，乘在 $`F`$ 误差上的权重 $`\lambda c_{\mathrm{out}}^2`$ 为 1（§5.2）；由 §5.3，$`\Vert\delta F\Vert^2=(S+1/\sigma_{\mathrm{data}}^2)\Vert\delta x_0\Vert^2`$，除以 $`S`$ 得目标因子 $`1+e^{-\ell}/\sigma_{\mathrm{data}}^2`$：

```math
w_\epsilon(\ell)=\mathcal N(\ell;\,2.4,\,2.4^2)\,\big(1+4e^{-\ell}\big)\qquad(\sigma_{\mathrm{data}}=0.5).
```

这里的 $`\ell`$ 是名义值 $`-2\ln\bar\sigma`$；数据标准差为 0.5，真实信噪比 $`S\sigma_{\mathrm{data}}^2`$ 的对数再减 $`\log4\approx1.39`$。

**Min-SNR-$`\gamma`$。** 在 $`x_0`$ 误差上用权重 $`\min(S,\gamma)`$，即把 ε 预测的隐式权重 $`S`$ 在 $`S>\gamma`$ 处截平（§3.2 图左虚线）。换到 ε 误差上是 $`\min(1,\gamma/S)`$，配 cosine 日程：$`w_\epsilon(\ell)=\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)\,\min(1,\gamma e^{-\ell})`$，默认 $`\gamma=5`$。

![左图画出线性路径的扩散时间 u（等于噪声幅度）在 0 到 1 上的四条采样密度：均匀分布是水平线；logit-normal(0,1) 是以 0.5 为中心的宽钟形，峰值约 1.6；logit-normal(0.5,0.6) 更窄并偏向噪声端，峰值约 2.9；logit-normal(-0.5,1) 偏向数据端。右图以 log S 为横轴、对数纵轴画出六份配方的有效权重，各自在 log S 等于 0 处归一：ELBO 是水平线；ε 预测加 cosine 是对称钟形；v 预测加 cosine 与均匀时间的 FM 重合为一条向噪声端指数上升的直线；SD3 的 logit-normal 和 EDM 都是在 log S 约负 3 处取峰值、两端快速下降的钟形；Min-SNR-5 在数据端比 ε 预测下降更快](../assets/book08-rho-lambda.png)

汇总：

| 配方 | 路径与日程 | 网络输出 | 采样 $`\rho`$ | 显式 $`\lambda`$ | $`w_\epsilon(\ell)`$ |
| --- | --- | --- | --- | --- | --- |
| ELBO（[06 章](06-sde-probability-flow.md)） | 任意 | 任意 | 任意 | 配平 | 常数 |
| IDDPM | VP，cosine | ε | 均匀 $`u`$ | 1 | $`\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)`$ |
| $`v`$ 预测 | VP，cosine | $`V_{\mathrm{VP}}`$ | 均匀 $`u`$ | 1 | $`e^{-\ell/2}/\pi`$ |
| Rectified flow | 线性 | 速度 | 均匀 $`u`$ | 1 | $`e^{-\ell/2}/2`$ |
| SD3 | 线性 | 速度 | logit-normal$`(m,s)`$ | 1 | $`\mathcal N(\ell;-2m,4s^2)(1+e^{-\ell/2})^2`$ |
| EDM | VE | $`F`$ | $`\ln\bar\sigma`$ 正态 | $`1/c_{\mathrm{out}}^2`$ | $`\mathcal N(\ell;2.4,2.4^2)(1+4e^{-\ell})`$ |
| Min-SNR-$`\gamma`$ | VP，cosine | ε | 均匀 $`u`$ | $`\min(1,\gamma/S)`$ | $`\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)\min(1,\gamma e^{-\ell})`$ |

图中的共同点：EDM 与 SD3 的曲线都是**钟形**，峰值在 $`\ell\approx-3.3`$ 的中等偏高噪声处，两端压低。两者的采样中心分别是 $`\ell=2.4`$ 和 $`\ell=0`$，峰值更靠噪声端，是因为纵轴按 ε 误差计分：目标因子 $`w_y/S`$ 随噪声增大而升高，把峰推向左边。

压低两端的理由，两篇论文的说法相同。EDM（§5 “Loss weighting and sampling”）观察到损失只在中间的噪声水平上有明显下降的余地：噪声很低时，残余噪声小到难以分辨，对结果也无关紧要；噪声很高时，最优输出趋于数据集均值，标签离它总是很远。SD3（§3.1）从速度目标出发得到同样的判断：两端的最优预测分别是数据均值和噪声均值，中间的时间步最难，应当多抽。

P2 加权（2022）更早从感知角度把噪声水平分成粗结构、内容、清理三段，并压低清理段的权重。相对 ELBO 的常数权重，这些配方都压低了数据端，与“最大似然训练的样本质量不如加权训练”的经验一致。

### 7.4 代码：采样与加权定义同一个目标

下面用线性路径上一个固定的速度预测器，比较“按 logit-normal 抽 $`u`$、权重 1”与“均匀抽 $`u`$、权重 $`\pi_{\mathrm{ln}}(u)`$”。

```python
import math, torch
torch.manual_seed(0)
def fm_loss(u):                                   # 线性路径上逐样本的 FM 损失
    x0, eps = torch.randn(2, u.numel())
    alpha, sigma = 1 - u, u                       # α_u = 1-u, σ_u = u
    x_u = alpha * x0 + sigma * eps
    pred = (alpha - sigma) / (alpha**2 + sigma**2) * x_u   # 一个固定的速度预测器
    return ((x0 - eps) - pred) ** 2               # 标签 v = x_0 - ε
m, s, N = 0.0, 1.0, 400_000
u_ln = torch.sigmoid(m + s * torch.randn(N))      # u ~ logit-normal(m, s)
A = fm_loss(u_ln)                                 # ρ = π_ln, λ = 1
u_unif = torch.rand(N)                            # u ~ 均匀
pi_ln = torch.exp(-(torch.logit(u_unif) - m)**2 / (2 * s**2)) / (
    s * math.sqrt(2 * math.pi) * u_unif * (1 - u_unif))
B = pi_ln * fm_loss(u_unif)                       # ρ = 1, λ = π_ln
print(f"mean {A.mean():.3f} vs {B.mean():.3f};  std {A.std():.2f} vs {B.std():.2f}")
```

输出：`mean 1.736 vs 1.745;  std 2.50 vs 3.12`。两种做法的均值在蒙特卡洛误差内相同（标准误约 $`3/\sqrt{400000}\approx0.005`$），是同一个目标；逐样本标准差不同，把权重放进采样分布的一方更小。

### 7.5 设计取舍

- **$`\rho`$ 为零的地方无法用 $`\lambda`$ 补回来。** 等价只在两种配方覆盖同一段 $`\ell`$ 时成立。日程终点没到 $`S=0`$（§6）就是覆盖不足，任何权重都救不了。
- **单调的权重仍是似然型目标。** Kingma & Gao（2023）的 Theorem 1：$`w_\epsilon(\ell)`$ 随 $`\ell`$ 增大而单调不增（等价地，随 $`u`$ 单调不减）时，加权损失等于一组 ELBO 的加权平均，其中每个 ELBO 属于被不同强度高斯噪声扰动过的数据，即带噪声数据增强的 ELBO。理由是：单调不增的曲线可以拆成许多“只保留 $`\ell\le\ell_0`$ 一段”的台阶之和，而截到 $`\ell_0`$ 的常数权重损失，正是把信噪比为 $`e^{\ell_0}`$ 的带噪样本当作数据时的 ELBO 扩散项。§7.3 的表里，常数、$`e^{-\ell/2}`$（$`v`$ 预测 + cosine、rectified flow）满足单调性；$`\mathop{\mathrm{sech}}\nolimits(\ell/2)`$、EDM、SD3、Min-SNR 的钟形不满足。原文 §5 把 EDM 的权重在峰值的噪声一侧补平成常数（“EDM-monotonic”），ImageNet 上的 FID 与原配方持平或略好。
- **有效权重相同不等于训练结果相同。** $`w_\epsilon`$ 只确定期望目标。网络原始输出的尺度（§5）、梯度方差（§7.1）和采样时的误差放大（§4）仍由参数化与 $`\rho`$、$`\lambda`$ 的具体拆分决定。

**推导起点：** $`J=\int\rho\lambda L_y\,du`$，代入 $`L_y=(w_y/S)L_\epsilon`$，换元 $`du=d\ell/\lvert\dot\ell\rvert`$。

## 8. 小结：读一份训练配方时问的四个问题

1. **路径与日程：** $`(\alpha_u,\sigma_u)`$ 是什么，$`\log S`$ 的范围从哪到哪，噪声端是否到达 $`S=0`$？
2. **网络原始输出：** 是哪个目标，或者 $`c_{\mathrm{skip}},c_{\mathrm{out}},c_{\mathrm{in}}`$ 各是多少？输入和目标是否单位方差，换算到采样器使用的量时误差放大多少？
3. **有效权重：** 把 $`\rho`$、$`\lambda`$、日程、目标四个因子乘起来，$`w_\epsilon(\ell)`$ 是什么形状，峰值在哪？
4. **拆分方式：** 想要的权重有多少放在采样分布里，多少放在显式权重里？

主线图上，本章改动的是“怎么学”一格内部的细节：路径不变，换回归坐标和各噪声水平的权重。学到的对象始终是同一个 $`\mathbb E[x_0\mid x_u]`$；[09 章](09-samplers.md)讨论拿到它之后怎么沿路径走。

## 9. 论文谱系与阅读指引

### 9.1 谱系

按时间顺序。05、06、07 章的论文只写与本章相关的一句，细节见各章。

| 年份 | 论文 | 面对的问题 | 关键想法 | 关键公式（本章记号） | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2020 | DDPM（[05 章](05-ddpm.md)） | ELBO 的逐步权重下样本质量一般 | 预测 ε 并丢掉 ELBO 权重 | $`\Vert\hat\epsilon-\epsilon\Vert^2`$，隐式权重 $`S`$ | 为什么丢掉权重反而更好；少步采样时噪声端误差大 |
| 2021 | Improved DDPM | 线性日程后段浪费 | cosine 日程 | $`w_\epsilon=\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)`$ | 日程与权重是不是同一件事 |
| 2021 | VDM（[06 章](06-sde-probability-flow.md)） | ELBO 与日程的关系 | ELBO 只依赖 SNR 端点 | $`w_\epsilon=`$ 常数 | 非常数权重意味着什么 |
| 2022 | **Progressive Distillation**（应读） | 蒸馏到少步时 ε 预测在噪声端不稳定 | $`v`$ 预测；截断 SNR 与 SNR+1 加权 | $`V_{\mathrm{VP}}=\alpha\epsilon-\sigma\,x_0`$；权重 $`1+S`$ | 数据方差不为 1 时怎么办 |
| 2022 | **EDM**（必读） | 各家扩散模型的设计纠缠在一起，无法单独改进 | 把采样、参数化、权重、噪声分布拆成独立模块；从单位方差原则推出预条件化 | $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x;c_{\mathrm{noise}})`$；$`\lambda=1/c_{\mathrm{out}}^2`$；$`\ln\bar\sigma\sim\mathcal N(-1.2,1.2^2)`$ | 噪声分布的两个参数靠搜索；与 ELBO 的关系不清楚 |
| 2023 | **Min-SNR**（应读） | 不同时间步的梯度互相冲突，收敛慢 | 把训练看作多任务学习，截断高 SNR 处的权重 | $`x_0`$ 误差上的权重 $`\min(S,\gamma)`$，$`\gamma=5`$ | 截断阈值是经验值 |
| 2023 | **Kingma & Gao**（必读） | 各种目标之间、它们与 ELBO 之间是什么关系 | 所有目标都是 $`\int w(\ell)L_\epsilon d\ell`$；日程只影响方差；单调权重等于数据增强下的 ELBO | $`w_\epsilon(\ell)`$；本章 §7 | 最优的 $`w`$ 是什么仍靠实验 |
| 2023 | **Lin et al.**（应读） | SD 生成不出很暗或很亮的图 | 终端 SNR 不为零造成训练与采样不一致 | $`\sqrt{\bar\alpha_t'}=(\sqrt{\bar\alpha_t}-\sqrt{\bar\alpha_T})\sqrt{\bar\alpha_1}/(\sqrt{\bar\alpha_1}-\sqrt{\bar\alpha_T})`$ | 修正需要重新微调模型；促使后续模型改用天然零终端 SNR 的路径 |
| 2024 | **SD3**（应读） | rectified flow 用均匀时间采样时不如调好的扩散 | 把采样集中到中段噪声水平 | logit-normal：$`\ell\sim\mathcal N(-2m,4s^2)`$ | 最优 $`(m,s)`$ 随分辨率和步数变化，由分辨率平移补偿 |

**了解：**

- Hoogeboom, Heek & Salimans, *simple diffusion: End-to-end diffusion for high resolution images*（2023，[arXiv:2301.11093](https://arxiv.org/abs/2301.11093)）：分辨率为 $`d\times d`$ 的像素扩散把 $`64\times64`$ 的日程按 $`\mathrm{SNR}\cdot(64/d)^2`$ 平移，即 $`\ell`$ 加上 $`2\log(64/d)`$（原文 §3.1 式 (5)）；§6.5 的论证来自这里。
- Karras et al., *Analyzing and Improving the Training Dynamics of Diffusion Models*（EDM2，2023，[arXiv:2312.02696](https://arxiv.org/abs/2312.02696)）：EDM 的权重只在初始化时让各噪声水平的损失相等。EDM2 另学一个随噪声水平变化的对数方差 $`u(\bar\sigma)`$（这里的 $`u`$ 是原文记号，与时间无关），把损失除以 $`e^{u}`$ 再加 $`u`$，训练全程自动均衡各噪声水平（原文附录 B.2）。
- Choi et al., *Perception Prioritized Training of Diffusion Models*（P2，2022，[arXiv:2204.00227](https://arxiv.org/abs/2204.00227)）：在 DDPM 的权重上再除以 $`(k+S)^\gamma`$（原文式 (8)），压低高 SNR 的“清理”阶段，把训练重心移到决定内容的中等噪声水平；这是压低数据端权重的早期做法。

### 9.2 必读论文的阅读指引

**EDM：Karras, Aittala, Aila, Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)。**

- **先读：** §2（共同框架）与 Table 1。Table 1 把 VP、VE、iDDPM、EDM 四种模型逐行拆成采样、网络与预条件化、训练三组，是全文的索引；本章 §5 对应其中“Network and preconditioning”和“Training”两组的最后一列。
- **再读：** §5（Preconditioning and training）。式 (7) 是 $`D_\theta`$ 的预条件化形式，对应本章 §5.1；带 $`\lambda(\sigma)`$ 的去噪损失在正文里没有编号，代入式 (7) 后得到式 (8)，式中用花括号标出 effective weight $`\lambda c_{\mathrm{out}}^2`$ 与 effective training target，对应本章 §5.2 的前三个式子。然后读附录 B.6，那里是 $`c_{\mathrm{in}},c_{\mathrm{out}},c_{\mathrm{skip}},\lambda`$ 的完整推导，顺序与本章 §5.2 相同。§5 的 “Loss weighting and sampling” 一段和 Figure 5a 给出 $`\ln\sigma`$ 正态采样的理由（本章 §7.3 末尾）。
- **先跳过：** §3（确定性采样）、§4（随机采样），留到 [09 章](09-samplers.md)；§5 中的数据增强部分。
- **符号对照：**

| EDM | 本章 |
| --- | --- |
| $`y`$，$`n`$，$`x=y+n`$ | $`x_0`$，$`\bar\sigma\epsilon`$，$`x_u/\alpha_u`$ |
| $`\sigma`$ | $`\bar\sigma=\sigma_u/\alpha_u=S^{-1/2}`$ |
| $`D_\theta(x;\sigma)`$（去噪器） | $`\hat x_0`$ |
| $`F_\theta`$（原始网络） | §5 的 $`F_\theta`$；$`\sigma_{\mathrm{data}}=1`$ 时为 $`-\widehat v_{\mathrm{VP}}`$ |
| $`\lambda(\sigma)`$（乘在 $`D`$ 误差上） | 乘在 $`x_0`$ 误差上的显式权重 |
| $`p_{\mathrm{train}}(\sigma)`$ | $`\rho`$ |
| $`s(t)`$（§2 的信号缩放） | $`\alpha_u`$ |

**Kingma & Gao, *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*，[arXiv:2303.00848](https://arxiv.org/abs/2303.00848)。**

- **先读：** §2.1（正向过程与日程，式 (1)；原文时间 $`t\in[0,1]`$ 以 $`t=0`$ 为数据端，方向与本章的 $`u`$ 相同）和 §3。§3.1 的式 (4) 是加权损失的定义；§3.2 的式 (5) 把它换成对 $`\log S`$ 的积分，说明损失只通过端点依赖日程；式 (6) 是重要性采样形式，日程成为采样分布。这三个式子对应本章 §7.1–7.2。
- **再读：** Table 1，列出各家目标的 $`w(\lambda)`$ 及是否单调；配合附录 D.1（EDM）、D.2（$`v`$ 预测）、D.3（flow matching）、D.6（Min-SNR）的推导，与本章 §7.3 逐项核对。附录 E.2 列出各参数化之间的换算和损失比例，对应本章 §2–3。
- **然后：** §4 的 Theorem 1 与式 (11)：单调权重下加权损失是带数据增强的 ELBO。读懂陈述即可。
- **先跳过：** 附录 A 的证明、附录 F 的自适应日程、§5 的实验细节。
- **符号对照：**

| Kingma & Gao | 本章 |
| --- | --- |
| $`\lambda`$（log-SNR） | $`\ell`$ |
| $`t`$，$`\mathbf z_t`$，$`\mathbf x`$ | $`u`$，$`x_u`$，$`x_0`$ |
| $`w(\lambda)`$ | $`2\,w_\epsilon(\ell)`$（原文损失带 $`\tfrac12`$；Table 1 省略常数因子） |
| $`p(\lambda)`$ | 训练时 $`\ell`$ 的密度 $`\rho/\lvert\dot\ell\rvert`$ |
| $`\mathbf o=\mathbf x-\boldsymbol\epsilon`$ | 线性路径的 FM 速度 $`v`$ |
| $`\mathbf F`$ | EDM 的 $`F_\theta`$ |

本章用 $`\lambda`$ 表示显式损失权重（沿用符号表），与原文的 $`\lambda`$（log-SNR）不同，对照阅读时以上表为准。

### 9.3 应读论文的定位

- **Progressive Distillation**（Salimans & Ho，[arXiv:2202.00512](https://arxiv.org/abs/2202.00512)）：读 §4（参数化与训练损失），其中式 (9) 是 ε 损失等于 SNR 加权的 $`x_0`$ 损失，随后给出截断 SNR 与 SNR+1 两种加权；附录 D 用角度 $`\varphi=\arctan(\sigma/\alpha)`$ 定义 $`v`$（式 (26)），对应本章 §2.3。蒸馏本身见 [15 章](15-trajectory-distillation.md)。原文 $`\mathbf z_t,\mathbf x`$ 对应本章 $`x_u,x_0`$。
- **Min-SNR**（Hang et al.，[arXiv:2303.09556](https://arxiv.org/abs/2303.09556)）：读 §3.2–3.4；§3.4 给出 $`x_0`$ 预测下的 $`\min\{\mathrm{SNR},\gamma\}`$，§4.2 给出换到 ε 与 $`v`$ 预测的形式（分别除以 $`S`$ 与 $`S+1`$，即本章 §3.2 的换权重规则）。
- **Common Diffusion Noise Schedules and Sample Steps are Flawed**（Lin et al.，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)）：§3.1 的 Table 1、式 (10) 与 Algorithm 1 对应本章 §6.2 与 §6.4；§3.2 的式 (11)、(12) 是 $`v`$ 预测与损失；§3.3（trailing 时间步）与 §3.4（引导重缩放，式 (13)–(16)）分别属于 09、10 章。
- **SD3**（Esser et al.，*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)）：读 §2 末尾的统一损失 $`\mathcal L_w`$ 和 §3、§3.1；式 (18) 是采样密度并入权重，式 (19) 是 logit-normal 密度，式 (20)–(22) 是另外两种采样分布；§5.1 的 Table 1 是各配方的排名；§5.3.2 的式 (23) 是分辨率平移。原文写 $`z_t=(1-t)x_0+t\epsilon`$（式 (13)），它的 $`t`$ 就是本章的扩散时间 $`u`$，与 07 章的流时间方向相反；原文 $`\lambda_t`$ 是 log-SNR，即本章 $`\ell`$；比较的 61 种配方见 §5.1.1。架构部分见 [12 章](12-architectures.md)。

## 10. 练习

**练习 1（推导：一个新目标）。** 有人在 VP 路径上让网络预测 $`y=x_0-\epsilon`$（把线性路径的速度标签照搬过来）。求它的隐式权重 $`w_y`$，以及从 $`\hat y`$ 换回 $`\hat x_0`$ 的公式。它在哪个噪声水平退化？

<details><summary>提示</summary>

$`c_x=1,c_\epsilon=-1`$，先算 $`\Delta=\alpha c_\epsilon-\sigma c_x`$。

</details>

<details><summary>答案</summary>

$`\Delta=-\alpha-\sigma`$，所以 $`w_y=(\alpha+\sigma)^2/\sigma^2=(1+\sqrt S)^2`$。

换算：$`\hat x_0=(c_\epsilon\,x_u-\sigma\hat y)/\Delta=(x_u+\sigma\hat y)/(\alpha+\sigma)`$。

$`\Delta`$ 在 $`\alpha,\sigma\ge0`$ 时恒不为零（VP 路径上 $`\alpha+\sigma\ge1`$），所以两端都不退化。隐式权重的函数形式与线性路径上相同。§2.4 代码第一组的最后一行验证了 $`(0.6+0.8)^2/0.64=3.0625`$。

</details>

**练习 2（推导：均匀 log-SNR 采样）。** 训练时直接在 $`\ell\in[-10,10]`$ 上均匀采样，网络做 $`v`$ 预测，显式权重为 1。写出 $`w_\epsilon(\ell)`$。若想得到 ELBO 的常数权重，显式权重应取多少？

<details><summary>答案</summary>

$`\ell`$ 的采样密度是常数 $`1/20`$，目标因子 $`w_y/S=1+e^{-\ell}`$，所以 $`w_\epsilon(\ell)=(1+e^{-\ell})/20`$。

要得到常数，乘显式权重 $`\lambda=1/(1+e^{-\ell})=S/(1+S)=\alpha^2`$。

这等价于回到无权重的 ε 损失：$`\alpha^2\Vert\delta v\Vert^2=\Vert\delta\epsilon\Vert^2`$。

</details>

**练习 3（反事实）。** 把 Stable Diffusion 的日程平移到零终端 SNR，但保留 ε 预测继续微调。训练损失会出现什么现象？采样第一步会发生什么？

<details><summary>答案</summary>

最后一个时间步 $`\bar\alpha_T=0`$，输入 $`x_T=\epsilon`$，标签也是 $`\epsilon`$，网络抄输入即可使这一步损失为零，这一步不提供关于数据的梯度。

采样第一步需要 $`\hat x_0=(x_T-\sqrt{1-\bar\alpha_T}\,\hat\epsilon)/\sqrt{\bar\alpha_T}`$，分母为零；即使用不显式除以 $`\sqrt{\bar\alpha_T}`$ 的更新式，$`\hat\epsilon=x_T`$ 也意味着这一步不引入任何数据信息，等于白走。

所以零终端 SNR 必须配 $`v`$ 预测或 $`x_0`$ 预测。

</details>

**练习 4（诊断）。** 一个潜空间扩散模型在 $`32\times32\times4`$ 潜变量上训练正常；把同一日程用到 $`128\times128\times4`$ 后，生成的图像构图松散、全局结构差，但局部纹理很好。用 §6.3 的论证解释，并给出修改方向。

<details><summary>答案</summary>

维数 $`D`$ 增大 16 倍，低频分量的有效信噪比 $`S\cdot D\cdot\mathrm{Var}`$ 在每个时间步都增大 16 倍。

对低频结构而言，整条日程向数据端平移了 $`\log16\approx2.8`$：真正决定全局结构的噪声水平被挤到日程末端很短的一段，训练样本很少落在那里。

修改方向：把日程或采样分布向噪声端平移 $`\log(m/n)`$（§6.5），并检查终端 SNR 乘以新的 $`D`$ 后是否仍可忽略。

</details>

**练习 5（推导：EDM 的权重换算）。** EDM 的显式权重 $`\lambda(\bar\sigma)=1/c_{\mathrm{out}}^2`$ 乘在 $`\Vert D_\theta-x_0\Vert^2`$ 上。把它写成乘在 ε 误差上的权重，并说明它在两端各像哪种参数化的无权重损失。

<details><summary>答案</summary>

VE 下 $`S=1/\bar\sigma^2`$，$`\Vert\delta x_0\Vert^2=\bar\sigma^2\Vert\delta\epsilon\Vert^2`$。

所以权重为 $`\bar\sigma^2/c_{\mathrm{out}}^2=(\bar\sigma^2+\sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2=1+\bar\sigma^2/\sigma_{\mathrm{data}}^2`$。

$`\bar\sigma\ll\sigma_{\mathrm{data}}`$ 时趋于 1，像无权重 ε 损失；$`\bar\sigma\gg\sigma_{\mathrm{data}}`$ 时趋于 $`\bar\sigma^2/\sigma_{\mathrm{data}}^2`$，换回 $`x_0`$ 误差是常数 $`1/\sigma_{\mathrm{data}}^2`$，像无权重 $`x_0`$ 损失。与 $`v`$ 预测的 $`1+S`$ 是同一个结构。

</details>

**练习 6（反事实）。** 把 EDM 的 $`c_{\mathrm{skip}}`$ 固定为 0，仍要求输入与目标单位方差。$`c_{\mathrm{out}}`$ 是多少？相比原设计损失了什么？

<details><summary>答案</summary>

由要求二，$`c_{\mathrm{out}}^2=(1-0)^2\sigma_{\mathrm{data}}^2+0=\sigma_{\mathrm{data}}^2`$，即 $`c_{\mathrm{out}}=\sigma_{\mathrm{data}}`$，$`F^\star=x_0/\sigma_{\mathrm{data}}`$。这就是标准化的 $`x_0`$ 预测。

原设计的 $`c_{\mathrm{out}}=\bar\sigma\,\sigma_{\mathrm{data}}/\sqrt{\bar\sigma^2+\sigma_{\mathrm{data}}^2}`$ 在低噪声端约为 $`\bar\sigma`$，远小于 $`\sigma_{\mathrm{data}}`$。

固定 $`c_{\mathrm{skip}}=0`$ 后，低噪声端网络误差进入去噪结果时的放大倍数从 $`\bar\sigma`$ 变成 $`\sigma_{\mathrm{data}}`$，并且网络要自己学会“把输入抄到输出”这一恒等映射。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`x_u=\alpha\,x_0+\sigma\epsilon`$，两边除以 $`\alpha`$ | 路径之间只差 $`S=\alpha^2/\sigma^2`$ 的时间安排与输入缩放 |
| $`\alpha\hat x_0+\sigma\hat\epsilon=x_u`$，$`c_x\hat x_0+c_\epsilon\hat\epsilon=\hat y`$ | $`\hat x_0=(c_\epsilon\,x_u-\sigma\hat y)/\Delta`$，$`\Delta=\alpha c_\epsilon-\sigma c_x`$；五行换算表 |
| 上式减去真值满足的同一关系 | $`\delta\epsilon=-(\alpha/\sigma)\delta x_0`$；$`w_y=\Delta^2/\sigma^2`$；权重 $`1,\ S,\ 1+S,\ (1+\sqrt S)^2`$ |
| $`\alpha=\cos\varphi,\ \sigma=\sin\varphi`$ | $`(x_u,V_{\mathrm{VP}})`$ 是旋转；$`V_{\mathrm{VP}}=dx_u/d\varphi`$；换算系数 $`\le1`$；两端标签为 $`-x_0`$ 与 $`\epsilon`$ |
| $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x)`$ 代入 $`\Vert D_\theta-x_0\Vert^2`$ | 输入单位方差 → $`c_{\mathrm{in}}`$；目标单位方差 → $`c_{\mathrm{out}}(c_{\mathrm{skip}})`$；最小化 $`c_{\mathrm{out}}`$ → $`c_{\mathrm{skip}}`$；$`\lambda=1/c_{\mathrm{out}}^2`$ |
| 对 $`x_T=\sqrt{\bar\alpha_T}\,x_0+\sqrt{1-\bar\alpha_T}\,\epsilon`$ 的 $`D`$ 维取平均 | 均值方向信噪比 $`S_TD\,\mathrm{Var}(\bar x_0)`$；SD 为 $`76.7\,\mathrm{Var}`$；修正：对 $`\sqrt{\bar\alpha_t}`$ 平移缩放到终点为零，加 $`v`$ 预测 |
| $`J=\int\rho\lambda L_y\,du`$，$`L_y=(w_y/S)L_\epsilon`$，$`du=d\ell/\lvert\dot\ell\rvert`$ | $`w_\epsilon(\ell)=\rho\lambda w_y/(S\lvert\dot\ell\rvert)`$；$`v`$+cosine 与 FM+均匀同为 $`e^{-\ell/2}`$；logit-normal 即 $`\ell\sim\mathcal N(-2m,4s^2)`$ |

## 一段话总结

在同一条高斯路径 $`x_u=\alpha\,x_0+\sigma\epsilon`$ 上，$`x_0`$ 与 ε 之间只剩一个自由度，所以 ε、$`x_0`$、$`v`$、score、FM 速度五种回归目标是同一个量的五种坐标，两两线性换算；任一目标的 MSE 逐样本地等于 $`x_0`$ 误差乘以 $`\Delta^2/\sigma^2`$，分别是 $`1`$、$`S`$、$`1+S`$、$`(1+\sqrt S)^2`$ 等只依赖 SNR 的函数。参数化之间的真正差别有两处。一处是网络原始输出的尺度与误差放大：ε 预测在噪声端、$`x_0`$ 预测在数据端退化，$`v`$ 预测的目标始终与输入垂直，两端都不退化；EDM 把这个想法推广为预条件化，由输入单位方差、目标单位方差、误差放大最小三个要求解出 $`c_{\mathrm{in}},c_{\mathrm{out}},c_{\mathrm{skip}}`$。另一处是权重：回归目标、显式权重 $`\lambda`$、时间步采样密度 $`\rho`$ 和噪声日程只通过乘积进入训练目标，在 $`\log S`$ 坐标下合并成一条有效权重曲线 $`w_\epsilon(\ell)`$；采样与加权定义同一目标，只是梯度方差不同，SD3 的 logit-normal 时间采样就是 $`\log S`$ 上的正态分布。日程自身的硬约束在端点：终端 SNR 不为零时，低频信息以 $`S_T\cdot D`$ 的信噪比泄漏进“纯噪声”，训练与采样不一致，修正方法是把日程平移到零终端 SNR 并改用 $`v`$ 预测。

## 来源

五张图由 `scripts/figures/book08_figures.py` 生成（在仓库根目录运行 `.venv/bin/python scripts/figures/book08_figures.py --outdir docs/assets`）：曲线为闭式公式或日程公式；预条件化图的实测点与终端 SNR 图的直方图使用固定种子 0 的蒙特卡洛。§6.2 表中的终端数值由同一脚本按各日程公式计算并打印。正文四段代码在 CPU 上运行，输出已随代码给出。

- Karras, Aittala, Aila, Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)：§5 与附录 B.6 的预条件化；Table 1 的系数与训练分布参数。
- Kingma & Gao, *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*, NeurIPS 2023，[arXiv:2303.00848](https://arxiv.org/abs/2303.00848)：式 (4)–(6)、Table 1、附录 D 与 E.2。
- Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022，[arXiv:2202.00512](https://arxiv.org/abs/2202.00512)：§4 与附录 D 的 $`v`$ 参数化。
- Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*, ICCV 2023，[arXiv:2303.09556](https://arxiv.org/abs/2303.09556)：§3.4、§4.2。
- Lin, Liu, Li, Yang, *Common Diffusion Noise Schedules and Sample Steps are Flawed*, WACV 2024，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)：§3.1–3.2，Algorithm 1，Table 1。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)：§2、§3.1 式 (18)–(19)、§5.3.2 式 (23)。
- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)；Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021，[arXiv:2102.09672](https://arxiv.org/abs/2102.09672)：线性与 cosine 日程的定义。
- 延伸阅读卡：[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)（VP 旋转、有限容量例与重要性权重的可运行检查）；[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)（$`v`$ 参数化与 flow 速度、概率流 ODE 的换算）。动手入口：[二维 DDPM 实验](../chapters/_archive/02-diffusion.md)、[二维 flow 实验](../chapters/_archive/03-flow-matching.md)。

上一章：[07 Flow matching 与 rectified flow](07-flow-matching.md)。下一章：[09 采样器](09-samplers.md)。
