# 08 · 参数化、噪声日程与损失加权

**先修：** [05 DDPM](05-ddpm.md) 的一步加噪闭式与 ε 预测简化损失；[04 Score 与 Langevin](04-score-langevin.md) 的去噪 score matching 与 Tweedie 公式；[06 SDE 统一视角](06-sde-probability-flow.md) 的 SNR 视角（ELBO 只依赖 SNR 端点与加权）；[07 Flow matching](07-flow-matching.md) 的线性路径与条件速度。用到的概率工具只有独立变量的方差相加与条件期望，见 [01 概率工具](01-probability-tools.md)。符号见[符号表](../notation.md)。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 同一条高斯路径上，ε、$`x_0`$、$`v`$、score、FM 速度五种回归目标两两线性换算；任一目标的 MSE 等于 $`x_0`$ 误差乘以一个只依赖噪声水平的系数 | 读任何一篇论文的训练目标；[09 采样器](09-samplers.md)把网络输出换成 ODE 的右端 |
| 各目标的隐式权重：$`x_0`$ 为 $`1`$，ε 为 $`S`$，$`v`$ 为 $`1+S`$，线性路径的 FM 速度为 $`(1+\sqrt S)^2`$ | [15 轨迹蒸馏](15-trajectory-distillation.md)、[16 分布匹配蒸馏](16-distribution-matching.md)里选择蒸馏损失的坐标 |
| $`v`$ 预测在两端都不退化；EDM 的 $`c_{\mathrm{skip}},c_{\mathrm{out}},c_{\mathrm{in}}`$ 由“输入与目标单位方差、误差放大最小”三个要求解出 | [12 网络架构](12-architectures.md)的输入输出约定；[15 章](15-trajectory-distillation.md)一致性模型沿用 EDM 的预条件化 |
| 终端 SNR 不为零时训练与采样起点不一致，泄漏量按 $`S_T\cdot D`$ 放大；修正方法是把日程平移到零终端 SNR 并改用 $`v`$ 预测 | [09 章](09-samplers.md)的起始时间步；[10 章](10-conditioning-guidance.md)的引导缩放；[13 章](13-high-resolution-efficiency.md)的分辨率平移 |
| 时间步采样密度 $`\rho`$ 与显式权重 $`\lambda`$ 只通过乘积 $`\rho\lambda`$ 进入目标；换到 $`\log S`$ 坐标后，一份训练配方化成一条曲线 $`w_\epsilon(\ell)`$ | 比较 DDPM、EDM、SD3 等配方；[17](17-video-diffusion.md)、[18](18-video-dit.md) 章视频模型的时间步采样 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总在一起。

## 动机：路径定了，还剩三个旋钮

全书主线图里，“怎么学”一格写的是“去噪回归 / 速度回归”。05 章用网络预测噪声 ε，07 章用网络预测速度，04 章预测 score。这三章各自推导时，路径、回归目标和损失权重是捆在一起出现的。本章把它们拆开：**固定一条高斯路径**，只问三个问题。

1. **网络输出什么？** ε、$`x_0`$、$`v`$、score、速度，哪个作为回归目标。
2. **不同噪声水平的损失各乘多少？** 显式权重 $`\lambda`$。
3. **训练时噪声水平怎么抽？** 时间步采样密度 $`\rho`$，以及把时间映射到噪声水平的噪声日程（noise schedule）。

这三个旋钮不改变“正确答案”：只要网络容量无限、训练到最优，任何一种选择学到的都是同一个后验均值 $`\mathbb E[x_0\mid x_t]`$。它们改变的是有限容量、有限训练步数下，网络把力气花在哪些噪声水平上，以及网络输出的误差在换算和采样时被放大多少倍。实际差别很大：Stable Diffusion 1.x 难以生成很暗或很亮的图，原因在噪声日程的终点（§6）；SD3 比较了几十种配方，综合排名第一的是把时间步从均匀采样换成 logit-normal 的 rectified flow（§7）；EDM 靠重新设计输入输出缩放和权重，在不换网络结构的情况下把 CIFAR-10 的 FID 降到当时最好（§5）。

本章的结论是：这三个旋钮可以合并成**两件事**。第一件是一条曲线 $`w_\epsilon(\ell)`$，描述每单位 $`\log\mathrm{SNR}`$ 上训练目标的有效权重，回归目标、$`\lambda`$、$`\rho`$ 和日程都只通过它影响“优化的是什么”。第二件是网络原始输出的尺度与误差放大倍数，它决定“优化得顺不顺”，由参数化和预条件化负责。

## 1. 统一写法：一条高斯路径，一个 SNR

### 1.1 路径

本章所有模型共用一种带噪样本的写法：

```math
x_t=\alpha_t\,x_0+\sigma_t\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\quad \epsilon\ \text{与}\ x_0\ \text{独立}.
```

$`\alpha_t>0`$ 是数据幅度，$`\sigma_t>0`$ 是噪声幅度。下标 $`t`$ 在本章只是噪声水平的标签：除 FM 速度外，所有公式只通过 $`(\alpha_t,\sigma_t)`$ 依赖时间，所以不受各章时间方向不同的影响。下文在不引起歧义时省略下标，写 $`\alpha,\sigma`$。

| 模型 | $`\alpha_t`$ | $`\sigma_t`$ | 约束 | 时间约定 |
| --- | --- | --- | --- | --- |
| DDPM（[05 章](05-ddpm.md)） | $`\sqrt{\bar\alpha_t}`$ | $`\sqrt{1-\bar\alpha_t}`$ | $`\alpha^2+\sigma^2=1`$，方差保持（VP） | $`t=0`$ 数据，$`t=T`$ 噪声 |
| 线性路径 FM / rectified flow（[07 章](07-flow-matching.md)） | $`t`$ | $`1-t`$ | $`\alpha+\sigma=1`$ | $`t=0`$ 噪声，$`t=1`$ 数据 |
| EDM / NCSN（方差爆炸，VE） | $`1`$ | $`\sigma`$ | 直接用 $`\sigma`$ 作时间 | $`\sigma=0`$ 数据 |

DDPM 一行里，本章的 $`\alpha_t`$ 是**幅度** $`\sqrt{\bar\alpha_t}`$，不是 05 章的单步系数 $`1-\beta_t`$；本章需要单步系数时直接写 $`1-\beta_t`$。

### 1.2 SNR 是唯一有内容的坐标

定义名义信噪比（signal-to-noise ratio）及其对数：

```math
S_t=\frac{\alpha_t^2}{\sigma_t^2},\qquad \ell_t=\log S_t .
```

$`S`$ 大是数据端，$`S`$ 小是噪声端。“名义”指它只看日程系数；某一维数据的方差是 $`s^2`$ 时，这一维真实的信号方差比噪声方差是 $`S s^2`$。

把 $`x_t`$ 除以 $`\alpha_t`$：

```math
\frac{x_t}{\alpha_t}=x_0+\frac{\sigma_t}{\alpha_t}\,\epsilon=x_0+S_t^{-1/2}\epsilon .
```

右边只含 $`S_t`$。两条路径在各自某个时刻的 $`S`$ 相等时，它们的带噪样本只差一个已知的整体缩放 $`\alpha`$，包含的关于 $`x_0`$ 的信息完全相同。**所以不同路径的差别只有两处：同一个 $`S`$ 被安排在哪个时间（日程），以及输入被缩放了多少（$`\alpha`$）。** 这就是后面所有权重都画在 $`\log S`$ 轴上的原因。EDM 的 $`\sigma`$ 对应这里的 $`\sigma_t/\alpha_t=S^{-1/2}`$。

**推导起点：** $`x_t=\alpha x_0+\sigma\epsilon`$，两边除以 $`\alpha`$。

## 2. 五种回归目标及其换算

### 2.1 五个目标都是 $`x_0`$ 与 $`\epsilon`$ 的线性组合

固定一个训练样本 $`(x_0,\epsilon,t)`$。常见的五个回归目标是：

| 目标 | 定义 | 写成 $`a\,x_0+b\,\epsilon`$ | 出处 |
| --- | --- | --- | --- |
| 干净数据 | $`x_0`$ | $`a=1,\ b=0`$ | 去噪器，EDM 的 $`D_\theta`$ |
| 噪声 | $`\epsilon`$ | $`a=0,\ b=1`$ | [05 章](05-ddpm.md) |
| 条件 score | $`\nabla_{x_t}\log q(x_t\mid x_0)=-\epsilon/\sigma`$ | $`a=0,\ b=-1/\sigma`$ | [04 章](04-score-langevin.md) |
| $`v`$（VP 标签） | $`V_{\mathrm{VP}}=\alpha\,\epsilon-\sigma\,x_0`$ | $`a=-\sigma,\ b=\alpha`$ | Progressive Distillation |
| FM 速度 | $`u_t=\dot\alpha_t\,x_0+\dot\sigma_t\,\epsilon`$ | $`a=\dot\alpha,\ b=\dot\sigma`$ | [07 章](07-flow-matching.md) |

条件 score 一行来自 $`q(x_t\mid x_0)=\mathcal N(\alpha x_0,\sigma^2I)`$：对高斯取对数再对 $`x_t`$ 求梯度得 $`-(x_t-\alpha x_0)/\sigma^2`$，代入 $`x_t-\alpha x_0=\sigma\epsilon`$ 即 $`-\epsilon/\sigma`$。FM 速度是条件路径对时间的导数 $`\tfrac{d}{dt}x_t`$，点表示对该路径自己的时间求导；线性路径 $`\alpha=t,\sigma=1-t`$ 给出 $`u_t=x_0-\epsilon`$，与 07 章一致。

符号约定：$`v`$ 预测的标签按符号表写作 $`V_{\mathrm{VP}}`$、预测写作 $`\widehat v_{\mathrm{VP}}`$；$`v_\theta`$ 留给 flow 的速度场。

### 2.2 推导：从任一预测换回 $`\hat x_0`$ 与 $`\hat\epsilon`$

网络看到 $`x_t`$ 和 $`t`$，输出某个目标 $`y=a\,x_0+b\,\epsilon`$ 的预测 $`\hat y`$。“这个预测隐含的 $`\hat x_0`$ 和 $`\hat\epsilon`$ 是多少”由两个要求确定：隐含的两个量必须重新合成网络看到的输入，并且合成它输出的目标。

```math
\alpha\,\hat x_0+\sigma\,\hat\epsilon=x_t,\qquad a\,\hat x_0+b\,\hat\epsilon=\hat y .
```

这是关于 $`(\hat x_0,\hat\epsilon)`$ 的二元线性方程组。记行列式 $`\Delta=\alpha b-\sigma a`$，用消元法（第一式乘 $`b`$ 减第二式乘 $`\sigma`$；第二式乘 $`\alpha`$ 减第一式乘 $`a`$）得

```math
\hat x_0=\frac{b\,x_t-\sigma\,\hat y}{\Delta},\qquad \hat\epsilon=\frac{\alpha\,\hat y-a\,x_t}{\Delta},\qquad \Delta=\alpha b-\sigma a .
```

把五组 $`(a,b)`$ 代进去，就是换算表：

| 网络输出 | $`\Delta`$ | 隐含的 $`\hat x_0`$ | 隐含的 $`\hat\epsilon`$ |
| --- | --- | --- | --- |
| $`\hat x_0`$ | $`-\sigma`$ | $`\hat x_0`$ | $`(x_t-\alpha\hat x_0)/\sigma`$ |
| $`\hat\epsilon`$ | $`\alpha`$ | $`(x_t-\sigma\hat\epsilon)/\alpha`$ | $`\hat\epsilon`$ |
| score $`\hat s`$ | $`-\alpha/\sigma`$ | $`(x_t+\sigma^2\hat s)/\alpha`$ | $`-\sigma\hat s`$ |
| $`\widehat v_{\mathrm{VP}}`$ | $`\alpha^2+\sigma^2`$ | $`(\alpha x_t-\sigma\widehat v_{\mathrm{VP}})/(\alpha^2+\sigma^2)`$ | $`(\sigma x_t+\alpha\widehat v_{\mathrm{VP}})/(\alpha^2+\sigma^2)`$ |
| FM 速度 $`\hat u`$ | $`\alpha\dot\sigma-\sigma\dot\alpha`$ | $`(\dot\sigma x_t-\sigma\hat u)/\Delta`$ | $`(\alpha\hat u-\dot\alpha x_t)/\Delta`$ |

三行值得单独读一遍。

- **score 行**就是 04 章的 Tweedie 公式：$`\hat x_0=(x_t+\sigma^2\hat s)/\alpha`$。
- **$`v`$ 行**在 VP 路径上 $`\alpha^2+\sigma^2=1`$，化为 $`\hat x_0=\alpha x_t-\sigma\widehat v_{\mathrm{VP}}`$、$`\hat\epsilon=\sigma x_t+\alpha\widehat v_{\mathrm{VP}}`$。
- **FM 行**在线性路径上 $`\dot\alpha=1,\dot\sigma=-1`$，$`\Delta=-\alpha-\sigma=-1`$，化为 $`\hat x_0=x_t+(1-t)\hat u`$、$`\hat\epsilon=x_t-t\,\hat u`$：从当前点沿预测速度走完剩下的时间到数据端，或倒着走回噪声端。

五种目标之间的任意两两换算，都可以经过 $`(\hat x_0,\hat\epsilon)`$ 中转。换算存在的条件是 $`\Delta\neq0`$，即目标 $`(a,b)`$ 与输入 $`(\alpha,\sigma)`$ 不平行：一个与 $`x_t`$ 成比例的“目标”不携带任何新信息。

**直觉：** $`x_0`$ 与 $`\epsilon`$ 是两个未知量，$`x_t`$ 是它们的一个已知线性组合，所以只剩一个自由度。网络输出任何一个与 $`x_t`$ 不平行的线性组合，都恰好补上这一个自由度。五种参数化是同一个自由度的五种坐标。

### 2.3 VP 路径上的几何：$`v`$ 是转过 90° 的方向

VP 路径满足 $`\alpha^2+\sigma^2=1`$，可以写 $`\alpha=\cos\varphi,\ \sigma=\sin\varphi`$，$`\varphi\in[0,\pi/2]`$。于是

```math
\begin{pmatrix}x_t\\ V_{\mathrm{VP}}\end{pmatrix}=\begin{pmatrix}\cos\varphi&\sin\varphi\\ -\sin\varphi&\cos\varphi\end{pmatrix}\begin{pmatrix}x_0\\ \epsilon\end{pmatrix}.
```

这是一个旋转矩阵。$`(x_t,V_{\mathrm{VP}})`$ 是把 $`(x_0,\epsilon)`$ 这组基转过角度 $`\varphi`$ 得到的新基，旋转的逆就是 §2.2 表中 $`v`$ 行的两个式子。同时

```math
\frac{d x_t}{d\varphi}=-\sin\varphi\,x_0+\cos\varphi\,\epsilon=V_{\mathrm{VP}} ,
```

所以 **$`v`$ 预测就是 VP 路径以角度 $`\varphi`$ 为时间时的 FM 速度**。“$`v`$”这个名字（velocity）来源于此，它与 07 章的速度预测是同一类目标，只是路径是圆弧而非直线。

![左图在以 x0 系数和 ε 系数为坐标的平面上画出四个箭头：x0 沿横轴，ε 沿纵轴，x_t 位于单位圆弧上与横轴夹角 φ，V_VP 与 x_t 垂直；右图显示换算误差放大倍数随 log SNR 的变化：ε 预测换 x0 的放大倍数 σ/α 在噪声端升到几百，x0 预测换 ε 的放大倍数 α/σ 在数据端升到几百，v 预测的两条曲线始终不超过 1](../assets/book08-rotation.png)

左图：$`x_0`$ 预测只看横轴方向，ε 预测只看纵轴方向，$`v`$ 预测看的是与当前输入 $`x_t`$ 垂直的方向。$`\varphi\to0`$（数据端）时 $`V_{\mathrm{VP}}\to\epsilon`$；$`\varphi\to\pi/2`$（噪声端）时 $`V_{\mathrm{VP}}\to-x_0`$。右图留到 §4 用。

### 2.4 代码：换算与误差比例

下面的代码对两条路径各取一个噪声水平，从一个带误差的 $`\hat x_0`$ 出发，按换算表得到其余预测，并打印各目标 MSE 与 $`x_0`$ MSE 之比。比值的理论值在 §3 推导。

```python
import torch
torch.manual_seed(0)
mse = lambda a, b: (a - b).square().mean().item()
x0, eps = torch.randn(2, 4096)                    # 一个样本的 x_0 和 ε
for alpha, sigma in [(0.6, 0.8), (0.3, 0.7)]:     # VP 路径；线性路径
    x_t = alpha * x0 + sigma * eps
    x0_hat = x0 + 0.1 * torch.randn(4096)         # 任意一个带误差的 x_0 预测
    eps_hat = (x_t - alpha * x0_hat) / sigma      # 由 α x̂_0 + σ ε̂ = x_t 解出
    S, base = alpha**2 / sigma**2, mse(x0_hat, x0)
    print(f"S={S:.4f}  eps: {mse(eps_hat, eps) / base:.4f} vs {S:.4f}")
    print(f"  score: {mse(-eps_hat / sigma, -eps / sigma) / base:.4f} vs {S / sigma**2:.4f}")
    v_hat, v = alpha * eps_hat - sigma * x0_hat, alpha * eps - sigma * x0
    print(f"  V_VP : {mse(v_hat, v) / base:.4f} vs {(alpha**2 + sigma**2)**2 / sigma**2:.4f}")
    print(f"  x0-eps: {mse(x0_hat - eps_hat, x0 - eps) / base:.4f} vs {(alpha + sigma)**2 / sigma**2:.4f}")
```

输出（CPU，float32）：第一组 $`S=0.5625`$，四个比值依次为 0.5625、0.8789、1.5625、3.0625；第二组 $`S=0.1837`$，依次为 0.1837、0.3748、0.6865、2.0408。每一行的实测值与右边的公式值一致到所打印的四位小数。

**推导起点：** $`\alpha\hat x_0+\sigma\hat\epsilon=x_t`$ 与 $`a\hat x_0+b\hat\epsilon=\hat y`$ 联立。

## 3. 每种 MSE 都是 $`x_0`$ 误差乘以一个 SNR 的函数

### 3.1 推导

记 $`\delta x_0=\hat x_0-x_0`$、$`\delta\epsilon=\hat\epsilon-\epsilon`$。隐含预测与真值都满足同一个合成关系：

```math
\alpha\,\hat x_0+\sigma\,\hat\epsilon=x_t=\alpha\,x_0+\sigma\,\epsilon .
```

两式相减，$`x_t`$ 消掉：

```math
\alpha\,\delta x_0+\sigma\,\delta\epsilon=0\quad\Longrightarrow\quad \delta\epsilon=-\frac{\alpha}{\sigma}\,\delta x_0 .
```

这就是“只有一个自由度”的误差版本：$`\hat x_0`$ 偏了多少，$`\hat\epsilon`$ 就必须反向偏 $`\alpha/\sigma`$ 倍。对任一目标 $`y=a x_0+b\epsilon`$，由线性性

```math
\hat y-y=a\,\delta x_0+b\,\delta\epsilon=\Big(a-\frac{b\,\alpha}{\sigma}\Big)\delta x_0=-\frac{\Delta}{\sigma}\,\delta x_0 .
```

两边取平方范数：

```math
\Vert\hat y-y\Vert^2=w_y\,\Vert\hat x_0-x_0\Vert^2,\qquad w_y=\frac{\Delta^2}{\sigma^2}=\frac{(\alpha b-\sigma a)^2}{\sigma^2}.
```

这是一个**逐样本的恒等式**，不需要取期望，也不依赖网络好坏。$`w_y`$ 只依赖噪声水平，称为该目标的**隐式权重**：对目标 $`y`$ 做无权重 MSE，等价于对 $`x_0`$ 误差乘上 $`w_y`$ 的加权 MSE。

逐个代入：

- **$`x_0`$：** $`\Delta=-\sigma`$，$`w=1`$。
- **ε：** $`\Delta=\alpha`$，$`w=\alpha^2/\sigma^2=S`$。
- **score：** $`\Delta=-\alpha/\sigma`$，$`w=\alpha^2/\sigma^4=S/\sigma^2`$。VP 路径上 $`1/\sigma^2=(\alpha^2+\sigma^2)/\sigma^2=1+S`$，所以 $`w=S(1+S)`$。
- **$`v`$：** $`\Delta=\alpha^2+\sigma^2`$，$`w=(\alpha^2+\sigma^2)^2/\sigma^2`$。VP 路径上 $`w=1/\sigma^2=1+S`$。
- **FM 速度：** $`\Delta=\alpha\dot\sigma-\sigma\dot\alpha`$。线性路径上 $`\Delta=-1`$，$`w=1/\sigma^2`$；又因为 $`\alpha+\sigma=1`$ 给出 $`1/\sigma=(\alpha+\sigma)/\sigma=1+\sqrt S`$，所以 $`w=(1+\sqrt S)^2`$。

FM 速度在一般路径上还有一个紧凑写法。把 $`\Delta`$ 提出 $`\alpha\sigma`$：$`\Delta=\alpha\sigma\,(\dot\sigma/\sigma-\dot\alpha/\alpha)`$，而 $`\dot\ell=\tfrac{d}{dt}\log(\alpha^2/\sigma^2)=2(\dot\alpha/\alpha-\dot\sigma/\sigma)`$，所以 $`\Delta=-\alpha\sigma\dot\ell/2`$，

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

反过来用：想让训练目标等于 $`\lambda_{x}(t)\,\Vert\hat x_0-x_0\Vert^2`$，而网络输出的是目标 $`y`$，就在 $`y`$ 的 MSE 上乘 $`\lambda_x/w_y`$。例如 ε 预测乘 $`\lambda_x/S`$，VP 的 $`v`$ 预测乘 $`\lambda_x/(1+S)=\lambda_x\sigma^2`$。

![左图以 log S 为横轴、对数纵轴画出各目标乘在 x0 误差上的隐式权重：x0 预测是水平线 1；ε 预测是斜率为 1 的直线 S；v 预测 1+S 在噪声端贴着 1、在数据端贴着 S；线性路径 FM 速度 (1+√S)^2 形状与 v 相近、中段略高；VP score S(1+S) 在数据端以两倍斜率上升；Min-SNR-5 在 S 大于 5 后截平。右图为单位方差高斯数据下各目标最优预测器的每维损失：x0 预测从 1 降到 0，ε 预测从 0 升到 1，v 预测恒为 1，FM 速度在 1 与 2 之间、在 log S 等于 0 处取最大值 2](../assets/book08-implicit-weights.png)

左图的读法：

- **ε 预测**在噪声端（$`S\to0`$）权重趋于 0。ε 的无权重损失几乎不约束高噪声下的 $`\hat x_0`$，而采样的前几步恰恰在这里决定全局构图。
- **$`x_0`$ 预测**在所有噪声水平权重相同。与 ε 相比，它把相对权重从数据端挪到了噪声端。
- **$`v`$ 预测** $`1+S`$ 是两者之和：噪声端像 $`x_0`$ 预测（权重 1），数据端像 ε 预测（权重 $`S`$）。Progressive Distillation 把它叫作“SNR+1 加权”。
- **线性路径 FM 速度** $`(1+\sqrt S)^2=1+2\sqrt S+S`$，两端与 $`v`$ 预测相同，中段多出 $`2\sqrt S`$。
- **score** 在数据端按 $`S^2`$ 增长，数值范围最大，这是实践中不直接用无权重 score MSE 的原因；04 章 NCSN 给 score 损失乘 $`\sigma^2`$，正是把它变回 ε 损失。

右图在 §4.3 推导。

### 3.3 权重为什么有影响：有限容量

如果网络能对每个 $`(x_t,t)`$ 独立输出任意值，那么任何处处为正的权重都给出同一个最优解：加权 MSE 在每个 $`t`$ 上分别被条件期望最小化，权重只是在各 $`t`$ 的损失前乘了一个正数，不移动最小值点。权重起作用是因为所有噪声水平**共享同一组参数**，训练步数有限，梯度大的噪声水平会占用更多容量。

一个能手算的例子：两个时刻等概率出现，$`(\alpha,\sigma)`$ 分别为 $`(0.6,0.8)`$ 与 $`(0.8,0.6)`$，样本固定为 $`x_0=2,\epsilon=1`$，$`v`$ 标签分别为 $`0.6-1.6=-1`$ 与 $`0.8-1.2=-0.4`$。限制预测器只能对两个时刻输出同一个常数 $`\theta`$。目标 $`\sum_i\lambda_i(\theta-V_i)^2`$ 对 $`\theta`$ 求导置零，得加权平均 $`\theta^\star=\sum_i\lambda_iV_i/\sum_i\lambda_i`$。按 §3.1，无权重 $`v`$ 损失的 $`\lambda=(1,1)`$，$`\theta^\star=-0.7`$；无权重 ε 损失换到 $`v`$ 误差上是 $`\lambda_i=\alpha_i^2=(0.36,0.64)`$，$`\theta^\star=-0.616`$；无权重 $`x_0`$ 损失是 $`\lambda_i=\sigma_i^2=(0.64,0.36)`$，$`\theta^\star=-0.784`$。同一个受限模型，三种“无权重”损失给出三个不同的最优解。这个例子的可运行版本见阅读卡[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)。

### 3.4 两件事要分开：权重，与网络输出什么

§3.1 的恒等式说明：**让同一个网络输出 $`\hat y`$，再配上匹配的权重 $`\lambda_x/w_y`$，得到的损失作为参数 $`\theta`$ 的函数完全相同**，梯度也相同。所以“ε 预测加权重 $`1/S`$”与“$`x_0`$ 预测无权重”在把换算层算作网络一部分时是同一个优化问题。

实际比较不同参数化时，变的是“网络的原始输出层直接表示什么”。这带来两个与权重无关的差别：

1. **目标的尺度。** 原始输出要拟合的量在不同噪声水平下方差是否稳定。
2. **误差放大。** 原始输出的误差换算到采样器真正使用的量时乘了多少。

§4 与 §5 处理这两点；§7 回到权重。

**推导起点：** $`\alpha\hat x_0+\sigma\hat\epsilon=x_t=\alpha x_0+\sigma\epsilon`$，两式相减。

## 4. $`v`$ 预测为何在两端都不退化

### 4.1 问题：ε 预测与 $`x_0`$ 预测各有一个坏端点

把噪声端 $`\alpha\to0`$ 和数据端 $`\sigma\to0`$ 代进目标与换算表。

**ε 预测在噪声端退化。** $`\alpha=0`$ 时 $`x_t=\sigma\epsilon`$，标签 $`\epsilon=x_t/\sigma`$ 是输入的已知倍数。网络只需把输入抄到输出，损失就是零，没有学到任何关于数据的东西。而从 $`\hat\epsilon`$ 换回 $`\hat x_0`$ 要除以 $`\alpha`$：

```math
\hat x_0=\frac{x_t-\sigma\hat\epsilon}{\alpha}\quad\Longrightarrow\quad \delta x_0=-\frac{\sigma}{\alpha}\,\delta\epsilon ,
```

网络输出的误差被放大 $`\sigma/\alpha=S^{-1/2}`$ 倍，在 $`\alpha\to0`$ 时发散。采样的第一步正是从这里出发的。

**$`x_0`$ 预测在数据端退化。** $`\sigma=0`$ 时 $`x_t=\alpha x_0`$，标签是输入的已知倍数。换回 $`\hat\epsilon=(x_t-\alpha\hat x_0)/\sigma`$ 时误差放大 $`\alpha/\sigma=S^{1/2}`$ 倍。采样器用的 score 或 ODE 右端在低噪声处对这个量敏感。

### 4.2 推导：$`v`$ 的换算系数有界，两端标签都有内容

VP 路径上，$`v`$ 行的换算是

```math
\hat x_0=\alpha\,x_t-\sigma\,\widehat v_{\mathrm{VP}},\qquad \hat\epsilon=\sigma\,x_t+\alpha\,\widehat v_{\mathrm{VP}} .
```

没有除法。输出误差 $`\delta v`$ 传到 $`\hat x_0`$ 乘 $`\sigma\le1`$，传到 $`\hat\epsilon`$ 乘 $`\alpha\le1`$，在整个路径上都不放大（§2.3 图右的两条绿线）。

标签本身在两端分别是

```math
\alpha=0:\ V_{\mathrm{VP}}=-x_0;\qquad \sigma=0:\ V_{\mathrm{VP}}=\epsilon .
```

噪声端输入是纯噪声 $`x_t=\epsilon`$，与 $`x_0`$ 独立，标签 $`-x_0`$ 无法从输入抄出来；最优预测是 $`-\mathbb E[x_0]`$（有条件 $`c`$ 时是 $`-\mathbb E[x_0\mid c]`$），这正是“从纯噪声出发的第一步应该朝数据均值走”。数据端输入是 $`x_0`$，标签 $`\epsilon`$ 与输入独立，最优预测是 0。两端的标签都与输入正交（§2.3 的几何：$`V_{\mathrm{VP}}`$ 垂直于 $`x_t`$），网络在任何噪声水平都不能靠抄输入来降低损失。

**直觉：** ε 和 $`x_0`$ 是固定的两个方向，输入 $`x_t`$ 从其中一个转向另一个，总有一端与目标重合。$`v`$ 跟着输入一起转，始终与它垂直，所以没有重合的时刻。

### 4.3 另一个角度：最优损失是否随噪声水平变化

设数据每维是 $`\mathcal N(0,1)`$，路径是 VP。$`(x_0,x_t)`$ 联合高斯，$`\mathrm{Var}(x_t)=\alpha^2+\sigma^2=1`$，$`\mathrm{Cov}(x_0,x_t)=\alpha`$。高斯条件方差公式给出

```math
\mathrm{Var}(x_0\mid x_t)=\mathrm{Var}(x_0)-\frac{\mathrm{Cov}(x_0,x_t)^2}{\mathrm{Var}(x_t)}=1-\alpha^2=\sigma^2 .
```

这是 $`x_0`$ 预测能达到的最小每维 MSE。乘上 §3.2 的隐式权重，得到其余目标的最小损失：

```math
\epsilon:\ S\,\sigma^2=\alpha^2;\qquad v:\ (1+S)\,\sigma^2=\alpha^2+\sigma^2=1 .
```

§3.2 图右画的就是这三条曲线：$`x_0`$ 预测的最优损失从 1 降到 0，ε 预测从 0 升到 1，**$`v`$ 预测在所有噪声水平都等于 1**。对单位方差数据，$`v`$ 预测把每个噪声水平变成难度相同的回归任务，没有哪一段因为损失天然接近零而被忽略。线性路径 FM 速度的最优损失是 $`(1+\sqrt S)^2/(1+S)`$，在 1 与 2 之间，同样两端不退化。这里的数值只对高斯数据成立；真实数据在低噪声端可以把损失降得更低，但“两端都不趋于零权重、不发散”的结论来自换算系数，与数据分布无关。

### 4.4 设计取舍

- **为什么 DDPM 用 ε 预测也能工作？** 线性 $`\beta`$ 日程的终点 $`S_T\approx4\times10^{-5}`$ 不为零，$`\sigma/\alpha`$ 最大约 157，有限；并且祖先采样每步只走一小段，第一步的误差后面还能修正。步数减到个位数时这个放大倍数就成为主要误差来源，Progressive Distillation 因此引入 $`v`$ 预测。
- **为什么不干脆用 $`x_0`$ 预测？** 数据端的误差放大影响低噪声处的 score 精度；并且无权重 $`x_0`$ 损失在数据端最优损失趋于零，高频细节得不到梯度。$`x_0`$ 预测需要配合在数据端升高的权重，例如 Min-SNR 的 $`\min(S,\gamma)`$。
- **数据方差不是 1 怎么办？** $`v`$ 预测的“单位方差”依赖数据已归一化。把这个想法推广到任意数据方差，就是 EDM 的预条件化（§5）。

**推导起点：** 把 $`\alpha=0`$ 与 $`\sigma=0`$ 代进标签和换算表。

## 5. EDM 预条件化：让网络输入与训练目标都是单位方差

### 5.1 问题

EDM（Karras et al., 2022）用 VE 写法：$`x=y+n`$，$`y`$ 是干净数据，$`n\sim\mathcal N(0,\sigma^2I)`$，噪声标准差 $`\sigma`$ 的范围是 0.002 到 80。对应本章记号 $`y=x_0`$、$`n=\sigma\epsilon`$、$`\alpha=1`$、$`S=1/\sigma^2`$。记数据每维的标准差为 $`\sigma_{\mathrm{data}}`$（EDM 对缩放到 $`[-1,1]`$ 的图像取 0.5）。

直接把 $`x`$ 喂给网络并回归某个固定目标，会遇到两个尺度问题：

- 输入的每维方差是 $`\sigma_{\mathrm{data}}^2+\sigma^2`$，标准差从 0.5 变到 80，相差 160 倍；
- 回归噪声 $`n`$ 时目标标准差是 $`\sigma`$，相差四万倍；回归 $`y`$ 时目标尺度固定，但在 $`\sigma\to0`$ 时退化成抄输入（§4.1）。

神经网络的初始化、归一化层和优化器都默认输入输出是单位量级。EDM 的做法是不让网络 $`F_\theta`$ 直接当去噪器，而是把它包在四个只依赖 $`\sigma`$ 的系数里：

```math
D_\theta(x;\sigma)=c_{\mathrm{skip}}(\sigma)\,x+c_{\mathrm{out}}(\sigma)\,F_\theta\big(c_{\mathrm{in}}(\sigma)\,x;\ c_{\mathrm{noise}}(\sigma)\big).
```

$`D_\theta`$ 是去噪器，即本章的 $`\hat x_0`$；$`F_\theta`$ 是原始网络。$`c_{\mathrm{in}}`$ 缩放输入，$`c_{\mathrm{skip}}`$ 是一条从输入直通输出的跳连，$`c_{\mathrm{out}}`$ 缩放网络输出，$`c_{\mathrm{noise}}`$ 把 $`\sigma`$ 变成网络的条件输入。§2 的五种参数化都是这个形式的特例：ε 预测是 $`c_{\mathrm{skip}}=1,c_{\mathrm{out}}=-\sigma`$；$`x_0`$ 预测是 $`c_{\mathrm{skip}}=0,c_{\mathrm{out}}=1`$。问题变成：这四个函数应该取什么？

### 5.2 推导

训练损失是加权去噪损失

```math
\mathbb E_{\sigma,y,n}\Big[\lambda(\sigma)\,\Vert D_\theta(y+n;\sigma)-y\Vert^2\Big].
```

把 $`D_\theta`$ 的定义代入，提出 $`c_{\mathrm{out}}`$：

```math
D_\theta-y=c_{\mathrm{out}}\Big[F_\theta-\underbrace{\frac{y-c_{\mathrm{skip}}\,(y+n)}{c_{\mathrm{out}}}}_{F^\star}\Big],
```

所以损失等于

```math
\mathbb E_{\sigma,y,n}\Big[\underbrace{\lambda(\sigma)\,c_{\mathrm{out}}(\sigma)^2}_{\text{有效权重}}\ \Vert F_\theta(c_{\mathrm{in}}(y+n);c_{\mathrm{noise}})-F^\star\Vert^2\Big].
```

$`F^\star`$ 是原始网络真正要拟合的目标。现在提三个要求。

**要求一：网络输入单位方差。** $`y`$ 与 $`n`$ 独立，方差相加：

```math
\mathrm{Var}\big[c_{\mathrm{in}}(y+n)\big]=c_{\mathrm{in}}^2\,(\sigma_{\mathrm{data}}^2+\sigma^2)=1\quad\Longrightarrow\quad c_{\mathrm{in}}(\sigma)=\frac{1}{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}} .
```

**要求二：训练目标单位方差。** 把 $`F^\star`$ 的分子整理成 $`y`$ 与 $`n`$ 的组合：$`y-c_{\mathrm{skip}}(y+n)=(1-c_{\mathrm{skip}})\,y-c_{\mathrm{skip}}\,n`$。再用一次独立性：

```math
\mathrm{Var}[F^\star]=\frac{(1-c_{\mathrm{skip}})^2\sigma_{\mathrm{data}}^2+c_{\mathrm{skip}}^2\sigma^2}{c_{\mathrm{out}}^2}=1\quad\Longrightarrow\quad c_{\mathrm{out}}^2=(1-c_{\mathrm{skip}})^2\sigma_{\mathrm{data}}^2+c_{\mathrm{skip}}^2\sigma^2 .
```

这给出 $`c_{\mathrm{out}}`$ 作为 $`c_{\mathrm{skip}}`$ 的函数，$`c_{\mathrm{skip}}`$ 还没定。

**要求三：网络误差被放大得最少。** $`F_\theta`$ 的误差进入 $`D_\theta`$ 时乘 $`c_{\mathrm{out}}`$，所以选 $`c_{\mathrm{skip}}`$ 使 $`c_{\mathrm{out}}^2`$ 最小。对 $`c_{\mathrm{skip}}`$ 求导并置零：

```math
\frac{\partial c_{\mathrm{out}}^2}{\partial c_{\mathrm{skip}}}=-2(1-c_{\mathrm{skip}})\sigma_{\mathrm{data}}^2+2c_{\mathrm{skip}}\sigma^2=0\quad\Longrightarrow\quad c_{\mathrm{skip}}(\sigma)=\frac{\sigma_{\mathrm{data}}^2}{\sigma^2+\sigma_{\mathrm{data}}^2}.
```

$`c_{\mathrm{out}}^2`$ 是 $`c_{\mathrm{skip}}`$ 的开口向上的二次函数，驻点是最小值。代回去，用 $`1-c_{\mathrm{skip}}=\sigma^2/(\sigma^2+\sigma_{\mathrm{data}}^2)`$：

```math
c_{\mathrm{out}}^2=\frac{\sigma^4\sigma_{\mathrm{data}}^2+\sigma_{\mathrm{data}}^4\sigma^2}{(\sigma^2+\sigma_{\mathrm{data}}^2)^2}=\frac{\sigma^2\sigma_{\mathrm{data}}^2}{\sigma^2+\sigma_{\mathrm{data}}^2}\quad\Longrightarrow\quad c_{\mathrm{out}}(\sigma)=\frac{\sigma\,\sigma_{\mathrm{data}}}{\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}} .
```

**权重。** 有效权重是 $`\lambda\,c_{\mathrm{out}}^2`$。目标已经单位方差，再让各噪声水平的有效权重相等：

```math
\lambda(\sigma)=\frac{1}{c_{\mathrm{out}}(\sigma)^2}=\frac{\sigma^2+\sigma_{\mathrm{data}}^2}{\sigma^2\,\sigma_{\mathrm{data}}^2}.
```

这样初始化时（$`F_\theta`$ 输出接近零）每个噪声水平的损失都约等于 $`\mathrm{Var}[F^\star]=1`$。

**$`c_{\mathrm{noise}}`$。** EDM 取 $`c_{\mathrm{noise}}=\tfrac14\ln\sigma`$，这是经验选择：让条件输入随 $`\log\sigma`$ 线性变化，数值范围适中。它没有上面那样的推导。

三个要求用到的只有数据的方差 $`\sigma_{\mathrm{data}}^2`$ 和独立性，与数据分布的形状无关。

### 5.3 直觉：网络只学线性去噪器剩下的残差

$`c_{\mathrm{skip}}=\sigma_{\mathrm{data}}^2/(\sigma^2+\sigma_{\mathrm{data}}^2)`$ 有一个更直接的读法。如果数据是高斯 $`\mathcal N(0,\sigma_{\mathrm{data}}^2I)`$，最优去噪器恰好是 $`\mathbb E[y\mid x]=c_{\mathrm{skip}}\,x`$（与 §4.3 相同的高斯条件期望），对应的后验方差恰好是 $`c_{\mathrm{out}}^2=\sigma^2\sigma_{\mathrm{data}}^2/(\sigma^2+\sigma_{\mathrm{data}}^2)`$。所以

```math
F^\star=\frac{y-c_{\mathrm{skip}}\,x}{c_{\mathrm{out}}}=\frac{\text{真值}-\text{最优线性去噪}}{\text{线性去噪的残差标准差}} .
```

**EDM 让跳连承担“只知道数据方差时能做到的最好去噪”，网络只负责线性去噪做不到的部分，并且这部分被标准化到单位方差。** 两端的行为也因此合理（下图左）：$`\sigma\ll\sigma_{\mathrm{data}}`$ 时 $`c_{\mathrm{skip}}\to1,\ c_{\mathrm{out}}\to\sigma`$，输出等于输入加一个量级为 $`\sigma`$ 的修正，网络实际在预测噪声；$`\sigma\gg\sigma_{\mathrm{data}}`$ 时 $`c_{\mathrm{skip}}\to0,\ c_{\mathrm{out}}\to\sigma_{\mathrm{data}}`$，输入基本是噪声，被丢掉，网络直接预测 $`x_0`$。这与 $`v`$ 预测在两端的行为相同。

事实上取 $`\sigma_{\mathrm{data}}=1`$ 时两者完全一致。此时 $`c_{\mathrm{in}}x=(y+\sigma\epsilon)/\sqrt{1+\sigma^2}`$；令 $`\alpha'=1/\sqrt{1+\sigma^2},\ \sigma'=\sigma/\sqrt{1+\sigma^2}`$（满足 $`\alpha'^2+\sigma'^2=1`$），网络输入就是 VP 的 $`x_t=\alpha'y+\sigma'\epsilon`$，而

```math
F^\star=\frac{\sigma^2y-\sigma\epsilon}{(1+\sigma^2)}\cdot\frac{\sqrt{1+\sigma^2}}{\sigma}=\sigma'y-\alpha'\epsilon=-V_{\mathrm{VP}} .
```

**EDM 预条件化是 $`v`$ 预测在数据方差不为 1 时的推广**；隐式权重也对得上：$`\Vert F_\theta-F^\star\Vert^2=\Vert\hat x_0-x_0\Vert^2/c_{\mathrm{out}}^2=(S+1/\sigma_{\mathrm{data}}^2)\Vert\hat x_0-x_0\Vert^2`$，$`\sigma_{\mathrm{data}}=1`$ 时就是 $`1+S`$。

![左图以对数横轴画出 σ_data 等于 0.5 时的三个系数：c_skip 从 1 降到 0，c_out 从 0 升到 0.5，c_in 从 2 降到接近 0，三者都在 σ 等于 σ_data 附近转折。右图以双对数坐标比较尺度：原始输入的标准差从 0.5 升到 80，直接回归噪声时目标标准差从 0.002 升到 80；预条件化后的输入和目标在 12 个噪声水平上的实测标准差全部落在 1 上](../assets/book08-edm-precond.png)

### 5.4 代码

```python
import torch
torch.manual_seed(0)
sigma_data, N = 0.5, 200_000
y = sigma_data * torch.sign(torch.randn(N))       # 双峰数据，标准差 σ_data
for sigma in [0.01, 0.5, 20.0]:
    n = sigma * torch.randn(N)                    # n ~ N(0, σ²)
    x = y + n                                     # 带噪输入
    total = sigma**2 + sigma_data**2
    c_in = total**-0.5
    c_skip = sigma_data**2 / total
    c_out = sigma * sigma_data * total**-0.5
    F_target = (y - c_skip * x) / c_out           # 网络 F_θ 的回归目标 F*
    print(f"sigma={sigma:5.2f}  std(c_in x)={(c_in * x).std():.3f}  std(F*)={F_target.std():.3f}"
          f"  std(x)={x.std():.3f}  std(n)={n.std():.3f}")
```

输出：三个噪声水平上 `std(c_in x)` 为 1.000、1.000、0.998，`std(F*)` 为 1.001、1.000、1.000；未缩放的 `std(x)` 为 0.500、0.707、19.970，`std(n)` 为 0.010、0.500、19.965。数据取的是两点分布而非高斯，单位方差照样成立。

### 5.5 设计取舍

- **换成其他路径怎么用？** 任意高斯路径先除以 $`\alpha_t`$ 化成 VE（§1.2），再套上面的系数，$`\sigma`$ 换成 $`\sigma_t/\alpha_t`$。
- **$`\sigma_{\mathrm{data}}`$ 取错会怎样？** 输入与目标的方差偏离 1，偏离的倍数在各噪声水平不同，回到未预条件化的状态的一部分。潜空间模型的缩放因子（[11 章](11-latent-tokenizers.md)）做的是同一件事的另一半：把潜变量缩放到单位方差附近。
- **为什么还要 $`\lambda=1/c_{\mathrm{out}}^2`$ 以外的东西？** 有效权重相等只保证初始损失均衡，不保证每个噪声水平同样值得学。EDM 另外用噪声水平的采样分布 $`\ln\sigma\sim\mathcal N(-1.2,1.2^2)`$ 把训练集中到中等噪声，这属于 §7 的 $`\rho`$。

**推导起点：** 把 $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta`$ 代入 $`\Vert D_\theta-y\Vert^2`$，提出 $`c_{\mathrm{out}}`$。

## 6. 噪声日程与终端 SNR

### 6.1 日程是什么，它影响哪里

噪声日程是时间到噪声水平的映射 $`t\mapsto(\alpha_t,\sigma_t)`$。由 §1.2，有内容的部分是 $`t\mapsto\ell_t=\log S_t`$ 这一条单调曲线（下图左）。它在三处起作用：

1. **训练时噪声水平的分布。** 均匀抽 $`t`$ 时，$`\ell`$ 的密度是 $`1/\lvert\dot\ell_t\rvert`$：曲线越平的地方，落在那里的训练样本越多。这是 §7 的内容，结论是日程在训练中的作用可以完全并入 $`\rho`$。
2. **端点。** 曲线两端的 $`\ell`$ 决定训练覆盖的噪声范围。噪声端是否到达 $`S=0`$ 是本节的主题。
3. **采样时的步长分配。** 采样器在 $`t`$ 上取等距网格时，日程决定了每一步跨过多少 $`\log S`$。这属于 [09 章](09-samplers.md)；训练日程与采样网格可以不同。

05 章讲过 cosine 日程的动机（线性 $`\beta`$ 日程后段过快地毁掉信息）。在本章的坐标里，这句话的意思是 cosine 日程的 $`\log S`$ 曲线在中段更平，均匀抽 $`t`$ 时中等噪声水平得到更多样本。

![左图画出五条 log S 随归一化时间下降的曲线：DDPM 线性 β 日程终点约为负 10，Stable Diffusion 的 scaled-linear 日程终点只到负 5.36（对应终端数据幅度 0.0683），cosine 日程与线性路径在终点急降到负 15 以下，平移缩放后的 SD 日程在终点趋于负无穷。右图是 SD 日程终点全图均值的分布：暗图与亮图各自集中在负 0.034 与正 0.034 附近，标准差约 0.008，两者完全分开；纯噪声起点的均值分布以 0 为中心，落在两者之间](../assets/book08-terminal-snr.png)

### 6.2 问题：终端 SNR 不为零

训练时最后一个时间步的输入是 $`x_T=\alpha_Tx_0+\sigma_T\epsilon`$；采样时起点是纯噪声 $`\mathcal N(0,I)`$。两者一致要求 $`\alpha_T=0`$，即终端 SNR 为零。离散日程的实际终点（由本章绘图脚本按各日程公式计算，$`T=1000`$）：

| 日程 | $`\alpha_T=\sqrt{\bar\alpha_T}`$ | $`S_T`$ |
| --- | --- | --- |
| DDPM 线性 $`\beta`$（$`10^{-4}`$ 到 $`0.02`$） | 0.00635 | $`4.0\times10^{-5}`$ |
| Stable Diffusion scaled-linear（$`\sqrt\beta`$ 从 $`\sqrt{0.00085}`$ 线性到 $`\sqrt{0.012}`$） | 0.06827 | $`4.7\times10^{-3}`$ |
| cosine（IDDPM，$`\beta`$ 截断在 0.999） | $`4.9\times10^{-5}`$ | $`2.4\times10^{-9}`$ |

Stable Diffusion 的终点是 $`x_T=0.068\,x_0+0.998\,\epsilon`$。0.5% 的 SNR 看起来可以忽略，下面推导它为什么不能忽略。

### 6.3 推导：泄漏量按维数放大

看 $`x_T`$ 的全图均值 $`\bar x_T=\tfrac1D\sum_{i=1}^Dx_{T,i}`$，$`D`$ 是总维数。由线性性

```math
\bar x_T=\alpha_T\,\bar x_0+\sigma_T\,\bar\epsilon,\qquad \bar\epsilon=\frac1D\sum_{i=1}^D\epsilon_i\sim\mathcal N\!\Big(0,\frac1D\Big).
```

第二式用了 $`D`$ 个独立标准高斯的平均方差为 $`1/D`$。噪声在求平均时被压低了 $`\sqrt D`$ 倍，而信号 $`\bar x_0`$ 是所有维共有的，不被压低。若数据集中全图均值的方差为 $`\mathrm{Var}(\bar x_0)`$，则**均值这一个方向**上的信噪比是

```math
\mathrm{SNR}_{\text{均值}}=\frac{\alpha_T^2\,\mathrm{Var}(\bar x_0)}{\sigma_T^2/D}=S_T\cdot D\cdot\mathrm{Var}(\bar x_0).
```

Stable Diffusion 的潜变量 $`D=4\times64\times64=16384`$，$`S_T\cdot D=76.7`$。即使 $`\mathrm{Var}(\bar x_0)=0.25`$，均值方向的信噪比也有 19：上图右，暗图与亮图的 $`\bar x_T`$ 分布中心相距 $`2\times0.068\times0.5=0.068`$，各自的标准差只有 $`0.998/\sqrt{16384}=0.0078`$，隔开近 9 个标准差。**在“最后一步”，网络能从输入里几乎确定地读出全图均值。**

训练因此教会网络一条捷径：$`x_T`$ 的均值是多少，输出图像的均值就大致是多少。采样时起点是纯噪声，均值总在 0 附近（图中虚线），网络便总是生成均值居中的图像。这就是 Stable Diffusion 1.x/2.x 难以生成纯黑、纯白或强明暗对比图像的原因。同样的论证适用于任何低频分量：对 $`k\times k`$ 的块做平均，噪声方差降 $`k^2`$ 倍，信号基本不变，所以低频信息在高噪声水平下存活得比名义 SNR 显示的久得多。

DDPM 在 $`32\times32\times3`$ 像素上 $`S_T\cdot D=4.0\times10^{-5}\times3072=0.12`$，泄漏可以忽略。问题在日程原样搬到高维空间时才出现。

### 6.4 修正

Lin et al.（2023）给出一组配套修正，前两项属于本章。

**把日程平移缩放到零终端 SNR。** 保持第一步的 $`\alpha_1`$ 不变，让最后一步为零。对 $`\alpha_t=\sqrt{\bar\alpha_t}`$ 做一次线性变换即可：先减去 $`\alpha_T`$ 使终点为零，再乘一个常数把起点恢复原值，

```math
\alpha_t'=(\alpha_t-\alpha_T)\,\frac{\alpha_1}{\alpha_1-\alpha_T},\qquad \sigma_t'=\sqrt{1-\alpha_t'^2}.
```

代入 $`t=T`$ 得 $`\alpha_T'=0`$，代入 $`t=1`$ 得 $`\alpha_1'=\alpha_1`$。需要单步 $`\beta_t`$ 时由 $`1-\beta_t'=\alpha_t'^2/\alpha_{t-1}'^2`$ 还原。上图左的虚线是变换后的日程，前段与原日程几乎重合，只在末段弯向 $`-\infty`$。

```python
import torch
T = 1000
beta = torch.linspace(0.00085**0.5, 0.012**0.5, T, dtype=torch.float64) ** 2   # SD 的 β_t
alpha = torch.cumprod(1 - beta, 0).sqrt()         # 本章的 α_t = sqrt(ᾱ_t)
print(alpha[-1].item(), (alpha[-1]**2 / (1 - alpha[-1]**2)).item())   # α_T 与 S_T
alpha_new = (alpha - alpha[-1]) * alpha[0] / (alpha[0] - alpha[-1])   # 平移再缩放
print(alpha_new[0].item() == alpha[0].item(), alpha_new[-1].item())
```

输出：`0.0682649…`、`0.0046819…`；`True`、`0.0`。

**改用 $`v`$ 预测。** 零终端 SNR 下 $`\alpha_T=0`$，ε 预测在最后一步的标签等于输入，换回 $`\hat x_0`$ 要除以零（§4.1）。$`v`$ 预测在这一步的标签是 $`-x_0`$，有定义也有内容（§4.2）。所以这两项修正必须一起用。

**另外两项**属于相邻章节：采样必须真的从最后一个时间步开始（“trailing”时间步选取，见 [09 章](09-samplers.md)）；零终端 SNR 下引导强度过大容易过曝，需要对引导结果做方差重缩放（见 [10 章](10-conditioning-guidance.md)）。

线性路径的 flow matching 没有这个问题：$`t=0`$ 处 $`\alpha=0`$ 是路径定义的一部分，速度标签 $`x_0-\epsilon`$ 在该点非退化，零终端 SNR 与非退化目标同时成立。

### 6.5 延伸：分辨率越高，日程越要向噪声端平移

§6.3 的论证还有一个推论。同一张图从 $`n`$ 个像素放大到 $`m`$ 个像素，低频内容不变，而每个低频分量由更多像素平均得到，噪声方差按 $`n/m`$ 缩小。要在高分辨率下保持低频分量与低分辨率相同的信噪比，需要把名义 SNR 乘以 $`n/m`$：

```math
\ell_t^{(m)}=\ell_t^{(n)}-\log\frac{m}{n}.
```

在线性路径上 $`\sigma/(1-\sigma)=S^{-1/2}`$，上式等价于把 $`\sigma/(1-\sigma)`$ 乘以 $`\sqrt{m/n}`$，解出 $`\sigma^{(m)}=\sqrt{m/n}\,\sigma^{(n)}/\big(1+(\sqrt{m/n}-1)\sigma^{(n)}\big)`$，这就是 SD3 的时间步平移公式。展开见 [13 章](13-high-resolution-efficiency.md)。

**推导起点：** 对 $`x_T=\alpha_Tx_0+\sigma_T\epsilon`$ 的 $`D`$ 个分量取平均。

## 7. 采样密度 $`\rho`$ 与权重 $`\lambda`$ 的等价：有效权重

### 7.1 推导：只有乘积 $`\rho\lambda`$ 进入目标

训练循环的每一步做三件事：从密度 $`\rho(t)`$ 抽一个时间，计算目标 $`y`$ 的逐样本 MSE，乘显式权重 $`\lambda(t)`$。记 $`L_y(t)=\mathbb E_{x_0,\epsilon}\Vert\hat y-y\Vert^2`$ 为时刻 $`t`$ 的期望损失。训练目标是

```math
J(\theta)=\mathbb E_{t\sim\rho}\big[\lambda(t)\,L_y(t)\big]=\int\rho(t)\,\lambda(t)\,L_y(t)\,dt .
```

第二个等号只是期望的定义。$`\rho`$ 与 $`\lambda`$ 以乘积出现：**多抽某个时间两倍，与把它的损失权重翻倍，定义的是同一个目标函数。** 把均匀采样加权重 $`\lambda=\pi(t)`$ 换成按 $`\pi(t)`$ 采样加权重 1，期望梯度不变。

两者的差别在随机梯度的**方差**。按 $`\rho`$ 抽样、乘 $`\lambda`$ 是对积分 $`\int\rho\lambda L_y\,dt`$ 的重要性采样估计。把权重大的区域直接多抽，每个 batch 里的样本贡献更均匀；反之，少数落在大权重区域的样本主导梯度，噪声更大。所以实践中倾向于把想要的权重尽量放进 $`\rho`$，这是 SD3 改采样分布而不是改损失权重的原因。

### 7.2 推导：换到 $`\log S`$ 坐标，一份配方化成一条曲线

配方之间还差着不同的回归目标和不同的日程。用 §3 把它们也统一掉。

第一步，把目标 $`y`$ 的损失换成 ε 误差。由 §3.1，$`\Vert\hat y-y\Vert^2=w_y\Vert\delta x_0\Vert^2`$ 且 $`\Vert\delta\epsilon\Vert^2=S\Vert\delta x_0\Vert^2`$，所以 $`L_y=(w_y/S)\,L_\epsilon`$。

第二步，把积分变量从 $`t`$ 换成 $`\ell=\log S_t`$。$`\ell_t`$ 单调，$`dt=d\ell/\lvert\dot\ell_t\rvert`$：

```math
J(\theta)=\int\rho\,\lambda\,\frac{w_y}{S}\,L_\epsilon\,dt=\int w_\epsilon(\ell)\,L_\epsilon(\ell)\,d\ell,\qquad w_\epsilon(\ell)=\frac{\rho(t)\,\lambda(t)}{\lvert\dot\ell_t\rvert}\cdot\frac{w_y}{S}\ \Big|_{t=t(\ell)} .
```

$`w_\epsilon(\ell)`$ 称为**有效权重**：每单位 $`\log S`$ 上乘在 ε 误差上的权重。右边四个因子各对应一个旋钮：$`\rho`$ 是时间步采样，$`\lambda`$ 是显式权重，$`1/\lvert\dot\ell\rvert`$ 是日程，$`w_y/S`$ 是回归目标。**四个旋钮只通过它们的乘积影响训练目标。** 两份配方的 $`w_\epsilon(\ell)`$ 相同（且覆盖相同的 $`\ell`$ 范围），它们在期望意义下优化的就是同一个函数。其中 $`\rho/\lvert\dot\ell\rvert`$ 恰好是训练时 $`\ell`$ 的采样密度，所以“日程”与“时间步采样”在训练中是同一个旋钮。

用 ε 误差作基准单位的原因来自 [06 章](06-sde-probability-flow.md) §8.2：连续时间 ELBO 的扩散损失是 $`\tfrac12\int\mathbb E\Vert\delta x_0\Vert^2\,dS`$，代入 $`dS=S\,d\ell`$ 与 $`S\Vert\delta x_0\Vert^2=\Vert\delta\epsilon\Vert^2`$ 得 $`\tfrac12\int L_\epsilon\,d\ell`$，即 $`w_\epsilon(\ell)`$ 是常数 $`\tfrac12`$。于是 $`w_\epsilon`$ 的形状直接显示一份配方相对最大似然训练在哪些噪声水平加了权、哪些减了权。换成 $`x_0`$ 误差作单位只需再乘 $`S=e^{\ell}`$。

### 7.3 例：几份常见配方

**ε 预测 + cosine 日程 + 均匀 $`t`$（IDDPM）。** $`\alpha=\cos(\pi t/2),\ \sigma=\sin(\pi t/2)`$，$`\ell=-2\log\tan(\pi t/2)`$。求导：$`\dot\ell=-2\cdot\tfrac{\pi}{2}\cdot\tfrac{1}{\sin(\pi t/2)\cos(\pi t/2)}=-\tfrac{2\pi}{\sin\pi t}`$。再把 $`\sin\pi t`$ 用 $`\ell`$ 表示：$`\tan(\pi t/2)=e^{-\ell/2}`$，由 $`\sin2\theta=2\tan\theta/(1+\tan^2\theta)`$ 得 $`\sin\pi t=2/(e^{\ell/2}+e^{-\ell/2})=\mathop{\mathrm{sech}}\nolimits(\ell/2)`$。$`\rho=\lambda=1`$，$`w_y/S=1`$：

```math
w_\epsilon(\ell)=\frac{1}{\lvert\dot\ell\rvert}=\frac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits\frac{\ell}{2}.
```

以 $`\ell=0`$ 为中心的钟形，两端按 $`e^{-\lvert\ell\rvert/2}`$ 衰减。

**$`v`$ 预测 + cosine + 均匀 $`t`$。** 只多一个因子 $`w_y/S=(1+S)/S=1+e^{-\ell}`$：

```math
w_\epsilon(\ell)=\frac{1+e^{-\ell}}{\pi\,(e^{\ell/2}+e^{-\ell/2})}=\frac{e^{-\ell/2}\,(e^{\ell/2}+e^{-\ell/2})}{\pi\,(e^{\ell/2}+e^{-\ell/2})}=\frac{e^{-\ell/2}}{\pi}.
```

**FM 速度 + 线性路径 + 均匀 $`t`$（rectified flow）。** $`\alpha=t,\sigma=1-t`$，$`\ell=2\log\tfrac{t}{1-t}`$，$`\dot\ell=\tfrac{2}{t(1-t)}`$。目标因子 $`w_y/S=(1/\sigma^2)(\sigma^2/\alpha^2)=1/t^2`$。所以 $`w_\epsilon=\tfrac{t(1-t)}{2}\cdot\tfrac{1}{t^2}=\tfrac{1-t}{2t}=\tfrac12S^{-1/2}`$：

```math
w_\epsilon(\ell)=\frac{e^{-\ell/2}}{2}.
```

**与 $`v`$ 预测加 cosine 日程只差一个常数。** 路径一条是圆弧、一条是直线，目标一个叫 $`v`$、一个叫速度，训练目标却相同。这是 Kingma & Gao（2023）的一个标志性结论，也说明“rectified flow 比扩散好”这类说法必须先对齐 $`w_\epsilon`$ 才有意义。

**FM 速度 + 线性路径 + logit-normal 采样（SD3）。** SD3 不均匀抽时间，而是让噪声幅度 $`\sigma_t`$ 服从 logit-normal 分布：先抽 $`g\sim\mathcal N(m,s^2)`$，再取 $`\sigma_t=1/(1+e^{-g})`$，即 $`\log\tfrac{\sigma_t}{1-\sigma_t}=g`$。它在 $`\sigma_t\in(0,1)`$ 上的密度由变量替换得到（$`dg/d\sigma=1/(\sigma(1-\sigma))`$）：

```math
\pi_{\mathrm{ln}}(\sigma;m,s)=\frac{1}{s\sqrt{2\pi}}\,\frac{1}{\sigma(1-\sigma)}\exp\!\Big(-\frac{(\log\frac{\sigma}{1-\sigma}-m)^2}{2s^2}\Big).
```

线性路径上 $`\ell=2\log\tfrac{\alpha}{\sigma}=-2\log\tfrac{\sigma}{1-\sigma}=-2g`$。高斯变量乘 $`-2`$ 还是高斯：

```math
\ell\sim\mathcal N\big(-2m,\ (2s)^2\big).
```

**时间上的 logit-normal 就是 $`\log S`$ 上的正态分布。** 这正是 §7.2 里的 $`\rho/\lvert\dot\ell\rvert`$，再乘目标因子 $`w_y/S=1/\alpha^2=(1+e^{-\ell/2})^2`$：

```math
w_\epsilon(\ell)=\mathcal N\big(\ell;\,-2m,\,(2s)^2\big)\,\big(1+e^{-\ell/2}\big)^2 .
```

$`m`$ 平移钟形的中心（$`m>0`$ 偏向噪声端），$`s`$ 控制宽度。SD3 综合排名最好的设置是 $`m=0,s=1`$，即 $`\ell\sim\mathcal N(0,2^2)`$。与均匀采样相比，它把 $`e^{-\ell/2}`$ 的指数尾巴换成高斯尾巴，两端都被压低，训练集中在中等噪声水平（下图）。

**EDM。** $`\ln\sigma\sim\mathcal N(P_{\mathrm{mean}},P_{\mathrm{std}}^2)`$ 取 $`(-1.2,1.2)`$，$`\ell=-2\ln\sigma\sim\mathcal N(2.4,2.4^2)`$，与 SD3 是同一族采样分布。目标是 $`F`$、有效权重为 1（§5.2），$`\Vert\delta F\Vert^2=(S+1/\sigma_{\mathrm{data}}^2)\Vert\delta x_0\Vert^2`$，除以 $`S`$ 得 $`1+e^{-\ell}/\sigma_{\mathrm{data}}^2`$：

```math
w_\epsilon(\ell)=\mathcal N(\ell;\,2.4,\,2.4^2)\,\big(1+4e^{-\ell}\big)\qquad(\sigma_{\mathrm{data}}=0.5).
```

这里的 $`\ell`$ 是名义值 $`-2\ln\sigma`$；数据标准差为 0.5，真实信噪比的对数再减 $`\log4\approx1.39`$。

**Min-SNR-$`\gamma`$。** 在 $`x_0`$ 误差上用权重 $`\min(S,\gamma)`$，即把 ε 预测的隐式权重 $`S`$ 在 $`S>\gamma`$ 处截平（§3.2 图左虚线）。换到 ε 误差上是 $`\min(1,\gamma/S)`$，配 cosine 日程：$`w_\epsilon(\ell)=\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)\,\min(1,\gamma e^{-\ell})`$，默认 $`\gamma=5`$。

![左图画出噪声幅度 σ 在 0 到 1 上的四条采样密度：均匀分布是水平线；logit-normal(0,1) 是以 0.5 为中心的宽钟形，峰值约 1.6；logit-normal(0.5,0.6) 更窄并偏向噪声端，峰值约 2.9；logit-normal(-0.5,1) 偏向数据端。右图以 log S 为横轴、对数纵轴画出六份配方的有效权重，各自在 log S 等于 0 处归一：ELBO 是水平线；ε 预测加 cosine 是对称钟形；v 预测加 cosine 与均匀时间的 FM 重合为一条向噪声端指数上升的直线；SD3 的 logit-normal 和 EDM 都是在 log S 约负 3 处取峰值、两端快速下降的钟形；Min-SNR-5 在数据端比 ε 预测下降更快](../assets/book08-rho-lambda.png)

汇总：

| 配方 | 路径与日程 | 网络输出 | 采样 $`\rho`$ | 显式 $`\lambda`$ | $`w_\epsilon(\ell)`$ |
| --- | --- | --- | --- | --- | --- |
| ELBO（[06 章](06-sde-probability-flow.md)） | 任意 | 任意 | 任意 | 配平 | 常数 |
| IDDPM | VP，cosine | ε | 均匀 $`t`$ | 1 | $`\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)`$ |
| $`v`$ 预测 | VP，cosine | $`V_{\mathrm{VP}}`$ | 均匀 $`t`$ | 1 | $`e^{-\ell/2}/\pi`$ |
| Rectified flow | 线性 | 速度 | 均匀 $`t`$ | 1 | $`e^{-\ell/2}/2`$ |
| SD3 | 线性 | 速度 | logit-normal$`(m,s)`$ | 1 | $`\mathcal N(\ell;-2m,4s^2)(1+e^{-\ell/2})^2`$ |
| EDM | VE | $`F`$ | $`\ln\sigma`$ 正态 | $`1/c_{\mathrm{out}}^2`$ | $`\mathcal N(\ell;2.4,2.4^2)(1+4e^{-\ell})`$ |
| Min-SNR-$`\gamma`$ | VP，cosine | ε | 均匀 $`t`$ | $`\min(1,\gamma/S)`$ | $`\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)\min(1,\gamma e^{-\ell})`$ |

图中的共同点：效果好的配方（EDM、SD3）都是**钟形**，峰值在 $`\ell`$ 约 $`-3`$ 到 $`0`$ 的中等偏高噪声处，两端压低。数据端压低，是因为那里只剩人眼难以分辨的高频细节，损失已经很小，继续投入收益低；噪声端压低，是因为输入几乎不含信息，最优预测接近数据均值，可学的内容有限。相对 ELBO 的常数权重，它们都压低了数据端，这与“最大似然训练的样本质量不如加权训练”的经验一致。

### 7.4 代码：采样与加权定义同一个目标

下面用线性路径上一个固定的速度预测器，比较“按 logit-normal 抽 $`\sigma`$、权重 1”与“均匀抽 $`\sigma`$、权重 $`\pi_{\mathrm{ln}}(\sigma)`$”。

```python
import math, torch
torch.manual_seed(0)
def fm_loss(sigma):                               # 线性路径上逐样本的 FM 损失
    x0, eps = torch.randn(2, sigma.numel())
    alpha = 1 - sigma
    x_t = alpha * x0 + sigma * eps
    pred = (alpha - sigma) / (alpha**2 + sigma**2) * x_t   # 一个固定的速度预测器
    return ((x0 - eps) - pred) ** 2
m, s, N = 0.0, 1.0, 400_000
sigma_ln = torch.sigmoid(m + s * torch.randn(N))  # σ ~ logit-normal(m, s)
A = fm_loss(sigma_ln)                             # ρ = π_ln, λ = 1
sigma_u = torch.rand(N)                           # σ ~ 均匀
pi_ln = torch.exp(-(torch.logit(sigma_u) - m)**2 / (2 * s**2)) / (
    s * math.sqrt(2 * math.pi) * sigma_u * (1 - sigma_u))
B = pi_ln * fm_loss(sigma_u)                      # ρ = 1, λ = π_ln
print(f"mean {A.mean():.3f} vs {B.mean():.3f};  std {A.std():.2f} vs {B.std():.2f}")
```

输出：`mean 1.736 vs 1.745;  std 2.50 vs 3.12`。两种做法的均值在蒙特卡洛误差内相同（标准误约 $`3/\sqrt{400000}\approx0.005`$），是同一个目标；逐样本标准差不同，把权重放进采样分布的一方更小。

### 7.5 设计取舍

- **$`\rho`$ 为零的地方无法用 $`\lambda`$ 补回来。** 等价只在两种配方覆盖同一段 $`\ell`$ 时成立。日程终点没到 $`S=0`$（§6）就是覆盖不足，任何权重都救不了。
- **权重越偏离常数，离似然越远。** Kingma & Gao 证明：$`w_\epsilon(\ell)`$ 对 $`\ell`$ 单调不增时，加权损失等于“对数据做不同强度高斯扰动后的 ELBO”的加权平均，仍是一个似然型目标；钟形权重不满足单调性；原文实验中，把钟形在噪声端补平成单调的版本，样本质量与原配方相当。
- **有效权重相同不等于训练结果相同。** $`w_\epsilon`$ 只确定期望目标。网络原始输出的尺度（§5）、梯度方差（§7.1）和采样时的误差放大（§4）仍由参数化与 $`\rho`$、$`\lambda`$ 的具体拆分决定。

**推导起点：** $`J=\int\rho\lambda L_y\,dt`$，代入 $`L_y=(w_y/S)L_\epsilon`$，换元 $`dt=d\ell/\lvert\dot\ell\rvert`$。

## 8. 小结：读一份训练配方时问的四个问题

1. **路径与日程：** $`(\alpha_t,\sigma_t)`$ 是什么，$`\log S`$ 的范围从哪到哪，噪声端是否到达 $`S=0`$？
2. **网络原始输出：** 是哪个目标，或者 $`c_{\mathrm{skip}},c_{\mathrm{out}},c_{\mathrm{in}}`$ 各是多少？输入和目标是否单位方差，换算到采样器使用的量时误差放大多少？
3. **有效权重：** 把 $`\rho`$、$`\lambda`$、日程、目标四个因子乘起来，$`w_\epsilon(\ell)`$ 是什么形状，峰值在哪？
4. **拆分方式：** 想要的权重有多少放在采样分布里，多少放在显式权重里？

主线图上，本章改动的是“怎么学”一格内部的细节：路径不变，换回归坐标和各噪声水平的权重。学到的对象始终是同一个 $`\mathbb E[x_0\mid x_t]`$；[09 章](09-samplers.md)讨论拿到它之后怎么沿路径走。

## 9. 论文谱系与阅读指引

### 9.1 谱系

按时间顺序。05、06、07 章的论文只写与本章相关的一句，细节见各章。

| 年份 | 论文 | 面对的问题 | 关键想法 | 关键公式（本章记号） | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2020 | DDPM（[05 章](05-ddpm.md)） | ELBO 的逐步权重下样本质量一般 | 预测 ε 并丢掉 ELBO 权重 | $`\Vert\hat\epsilon-\epsilon\Vert^2`$，隐式权重 $`S`$ | 为什么丢掉权重反而更好；少步采样时噪声端误差大 |
| 2021 | Improved DDPM | 线性日程后段浪费 | cosine 日程 | $`w_\epsilon=\tfrac{1}{2\pi}\mathop{\mathrm{sech}}\nolimits(\ell/2)`$ | 日程与权重是不是同一件事 |
| 2021 | VDM（[06 章](06-sde-probability-flow.md)） | ELBO 与日程的关系 | ELBO 只依赖 SNR 端点 | $`w_\epsilon=`$ 常数 | 非常数权重意味着什么 |
| 2022 | **Progressive Distillation**（应读） | 蒸馏到少步时 ε 预测在噪声端不稳定 | $`v`$ 预测；截断 SNR 与 SNR+1 加权 | $`V_{\mathrm{VP}}=\alpha\epsilon-\sigma x_0`$；权重 $`1+S`$ | 数据方差不为 1 时怎么办 |
| 2022 | **EDM**（必读） | 各家扩散模型的设计纠缠在一起，无法单独改进 | 把采样、参数化、权重、噪声分布拆成独立模块；从单位方差原则推出预条件化 | $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x;c_{\mathrm{noise}})`$；$`\lambda=1/c_{\mathrm{out}}^2`$；$`\ln\sigma\sim\mathcal N(-1.2,1.2^2)`$ | 噪声分布的两个参数靠搜索；与 ELBO 的关系不清楚 |
| 2023 | **Min-SNR**（应读） | 不同时间步的梯度互相冲突，收敛慢 | 把训练看作多任务学习，截断高 SNR 处的权重 | $`x_0`$ 误差上的权重 $`\min(S,\gamma)`$，$`\gamma=5`$ | 截断阈值是经验值 |
| 2023 | **Kingma & Gao**（必读） | 各种目标之间、它们与 ELBO 之间是什么关系 | 所有目标都是 $`\int w(\ell)L_\epsilon d\ell`$；日程只影响方差；单调权重等于数据增强下的 ELBO | $`w_\epsilon(\ell)`$；本章 §7 | 最优的 $`w`$ 是什么仍靠实验 |
| 2023 | **Lin et al.**（应读） | SD 生成不出很暗或很亮的图 | 终端 SNR 不为零造成训练与采样不一致 | $`\alpha_t'=(\alpha_t-\alpha_T)\alpha_1/(\alpha_1-\alpha_T)`$ | 修正需要重新微调模型；促使后续模型改用天然零终端 SNR 的路径 |
| 2024 | **SD3**（应读） | rectified flow 用均匀时间采样时不如调好的扩散 | 把采样集中到中段噪声水平 | logit-normal：$`\ell\sim\mathcal N(-2m,4s^2)`$ | 最优 $`(m,s)`$ 随分辨率和步数变化，由分辨率平移补偿 |

**了解：**

- Hoogeboom et al., *simple diffusion*（2023，arXiv:2301.11093）：高分辨率像素扩散需要把日程按分辨率平移 $`\log S`$，§6.5 的论证来源之一。
- Karras et al., *EDM2*（2023，arXiv:2312.02696）：在 EDM 的权重之上再学一个随噪声水平变化的不确定度，自动均衡各噪声水平的损失。
- Choi et al., *P2 weighting*（2022，arXiv:2204.00227）：按感知内容把权重集中到中等噪声水平，是钟形权重的早期版本。

### 9.2 必读论文的阅读指引

**EDM：Karras, Aittala, Aila, Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)。**

- **先读：** §2（共同框架）与 Table 1。Table 1 把 VP、VE、iDDPM、EDM 四种模型逐行拆成采样、网络与预条件化、训练三组，是全文的索引；本章 §5 对应其中“Network and preconditioning”和“Training”两组的最后一列。
- **再读：** §5（Preconditioning and training）。开头两个编号公式分别是 $`D_\theta`$ 的预条件化形式和代入后的损失（PDF 中为式 (7)、(8)），对应本章 §5.1–5.2 的前两个式子。然后读附录 B.6，那里是 $`c_{\mathrm{in}},c_{\mathrm{out}},c_{\mathrm{skip}},\lambda`$ 的完整推导，顺序与本章 §5.2 相同。Figure 5a 显示各噪声水平的损失在训练前后的变化，是 $`\ln\sigma`$ 采样分布的依据。
- **先跳过：** §3（确定性采样）、§4（随机采样），留到 [09 章](09-samplers.md)；§5 中的数据增强部分。
- **符号对照：**

| EDM | 本章 |
| --- | --- |
| $`y`$，$`n`$，$`x=y+n`$ | $`x_0`$，$`\sigma\epsilon`$，$`x_t/\alpha_t`$ |
| $`\sigma`$ | $`\sigma_t/\alpha_t=S^{-1/2}`$ |
| $`D_\theta(x;\sigma)`$（去噪器） | $`\hat x_0`$ |
| $`F_\theta`$（原始网络） | §5 的 $`F_\theta`$；$`\sigma_{\mathrm{data}}=1`$ 时为 $`-\widehat v_{\mathrm{VP}}`$ |
| $`\lambda(\sigma)`$（乘在 $`D`$ 误差上） | 乘在 $`x_0`$ 误差上的显式权重 |
| $`p_{\mathrm{train}}(\sigma)`$ | $`\rho`$ |
| $`s(t)`$（§2 的信号缩放） | $`\alpha_t`$ |

**Kingma & Gao, *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*，[arXiv:2303.00848](https://arxiv.org/abs/2303.00848)。**

- **先读：** §2.1（正向过程与日程，式 (1)）和 §3。§3.1 的式 (4) 是加权损失的定义；§3.2 的式 (5) 把它换成对 $`\log S`$ 的积分，说明损失只通过端点依赖日程；式 (6) 是重要性采样形式，日程成为采样分布。这三个式子对应本章 §7.1–7.2。
- **再读：** Table 1，列出各家目标的 $`w(\lambda)`$ 及是否单调；配合附录 D.1（EDM）、D.2（$`v`$ 预测）、D.3（flow matching）、D.6（Min-SNR）的推导，与本章 §7.3 逐项核对。附录 E.2 列出各参数化之间的换算和损失比例，对应本章 §2–3。
- **然后：** §4 的 Theorem 1 与式 (11)：单调权重下加权损失是带数据增强的 ELBO。读懂陈述即可。
- **先跳过：** 附录 A 的证明、附录 F 的自适应日程、§5 的实验细节。
- **符号对照：**

| Kingma & Gao | 本章 |
| --- | --- |
| $`\lambda`$（log-SNR） | $`\ell`$ |
| $`\mathbf z_t`$，$`\mathbf x`$ | $`x_t`$，$`x_0`$ |
| $`w(\lambda)`$ | $`2\,w_\epsilon(\ell)`$（原文损失带 $`\tfrac12`$；Table 1 省略常数因子） |
| $`p(\lambda)`$ | 训练时 $`\ell`$ 的密度 $`\rho/\lvert\dot\ell\rvert`$ |
| $`\mathbf o=\mathbf x-\boldsymbol\epsilon`$ | 线性路径的 FM 速度 $`u_t`$ |
| $`\mathbf F`$ | EDM 的 $`F_\theta`$ |

本章用 $`\lambda`$ 表示显式损失权重（沿用符号表），与原文的 $`\lambda`$（log-SNR）不同，对照阅读时以上表为准。

### 9.3 应读论文的定位

- **Progressive Distillation**（Salimans & Ho，[arXiv:2202.00512](https://arxiv.org/abs/2202.00512)）：读 §4（参数化与训练损失），其中式 (9) 是 ε 损失等于 SNR 加权的 $`x_0`$ 损失，随后给出截断 SNR 与 SNR+1 两种加权；附录 D 用角度 $`\varphi=\arctan(\sigma/\alpha)`$ 定义 $`v`$（式 (26)），对应本章 §2.3。蒸馏本身见 [15 章](15-trajectory-distillation.md)。原文 $`\mathbf z_t,\mathbf x`$ 对应本章 $`x_t,x_0`$。
- **Min-SNR**（Hang et al.，[arXiv:2303.09556](https://arxiv.org/abs/2303.09556)）：读 §3.2–3.4；§3.4 给出 $`x_0`$ 预测下的 $`\min\{\mathrm{SNR},\gamma\}`$，§4.2 给出换到 ε 与 $`v`$ 预测的形式（分别除以 $`S`$ 与 $`S+1`$，即本章 §3.2 的换权重规则）。
- **Common Diffusion Noise Schedules and Sample Steps are Flawed**（Lin et al.，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)）：§3.1 的 Table 1、式 (10) 与 Algorithm 1 对应本章 §6.2 与 §6.4；§3.2 的式 (11)、(12) 是 $`v`$ 预测与损失；§3.3（trailing 时间步）与 §3.4（引导重缩放，式 (13)–(16)）分别属于 09、10 章。
- **SD3**（Esser et al.，*Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)）：读 §2 末尾的统一损失 $`\mathcal L_w`$ 和 §3、§3.1；式 (18) 是采样密度并入权重，式 (19) 是 logit-normal 密度，式 (20)–(22) 是另外两种采样分布；§5.1 的 Table 1 是各配方的排名；§5.3.2 的式 (23) 是分辨率平移。原文写 $`z_t=(1-t)x_0+t\epsilon`$，时间 $`t`$ 等于本章线性路径的 $`\sigma_t`$，与本书 flow 时间方向相反；原文 $`\lambda_t`$ 是 log-SNR，即本章 $`\ell`$。架构部分见 [12 章](12-architectures.md)。

## 10. 练习

**练习 1（推导：一个新目标）。** 有人在 VP 路径上让网络预测 $`y=x_0-\epsilon`$（把线性路径的速度标签照搬过来）。求它的隐式权重 $`w_y`$，以及从 $`\hat y`$ 换回 $`\hat x_0`$ 的公式。它在哪个噪声水平退化？

<details><summary>提示</summary>

$`a=1,b=-1`$，先算 $`\Delta=\alpha b-\sigma a`$。

</details>

<details><summary>答案</summary>

$`\Delta=-\alpha-\sigma`$，所以 $`w_y=(\alpha+\sigma)^2/\sigma^2=(1+\sqrt S)^2`$。

换算：$`\hat x_0=(b\,x_t-\sigma\hat y)/\Delta=(x_t+\sigma\hat y)/(\alpha+\sigma)`$。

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

最后一个时间步 $`\alpha_T=0`$，输入 $`x_T=\epsilon`$，标签也是 $`\epsilon`$，网络抄输入即可使这一步损失为零，这一步不提供关于数据的梯度。

采样第一步需要 $`\hat x_0=(x_T-\sigma_T\hat\epsilon)/\alpha_T`$，分母为零；即使用不显式除以 $`\alpha_T`$ 的更新式，$`\hat\epsilon=x_T`$ 也意味着这一步不引入任何数据信息，等于白走。

所以零终端 SNR 必须配 $`v`$ 预测或 $`x_0`$ 预测。

</details>

**练习 4（诊断）。** 一个潜空间扩散模型在 $`32\times32\times4`$ 潜变量上训练正常；把同一日程用到 $`128\times128\times4`$ 后，生成的图像构图松散、全局结构差，但局部纹理很好。用 §6.3 的论证解释，并给出修改方向。

<details><summary>答案</summary>

维数 $`D`$ 增大 16 倍，低频分量的有效信噪比 $`S\cdot D\cdot\mathrm{Var}`$ 在每个时间步都增大 16 倍。

对低频结构而言，整条日程向数据端平移了 $`\log16\approx2.8`$：真正决定全局结构的噪声水平被挤到日程末端很短的一段，训练样本很少落在那里。

修改方向：把日程或采样分布向噪声端平移 $`\log(m/n)`$（§6.5），并检查终端 SNR 乘以新的 $`D`$ 后是否仍可忽略。

</details>

**练习 5（推导：EDM 的权重换算）。** EDM 的显式权重 $`\lambda(\sigma)=1/c_{\mathrm{out}}^2`$ 乘在 $`\Vert D_\theta-y\Vert^2`$ 上。把它写成乘在 ε 误差上的权重，并说明它在两端各像哪种参数化的无权重损失。

<details><summary>答案</summary>

VE 下 $`S=1/\sigma^2`$，$`\Vert\delta x_0\Vert^2=\sigma^2\Vert\delta\epsilon\Vert^2`$。

所以权重为 $`\sigma^2/c_{\mathrm{out}}^2=(\sigma^2+\sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2=1+\sigma^2/\sigma_{\mathrm{data}}^2`$。

$`\sigma\ll\sigma_{\mathrm{data}}`$ 时趋于 1，像无权重 ε 损失；$`\sigma\gg\sigma_{\mathrm{data}}`$ 时趋于 $`\sigma^2/\sigma_{\mathrm{data}}^2`$，换回 $`x_0`$ 误差是常数 $`1/\sigma_{\mathrm{data}}^2`$，像无权重 $`x_0`$ 损失。与 $`v`$ 预测的 $`1+S`$ 是同一个结构。

</details>

**练习 6（反事实）。** 把 EDM 的 $`c_{\mathrm{skip}}`$ 固定为 0，仍要求输入与目标单位方差。$`c_{\mathrm{out}}`$ 是多少？相比原设计损失了什么？

<details><summary>答案</summary>

由要求二，$`c_{\mathrm{out}}^2=(1-0)^2\sigma_{\mathrm{data}}^2+0=\sigma_{\mathrm{data}}^2`$，即 $`c_{\mathrm{out}}=\sigma_{\mathrm{data}}`$，$`F^\star=y/\sigma_{\mathrm{data}}`$。这就是标准化的 $`x_0`$ 预测。

原设计的 $`c_{\mathrm{out}}=\sigma\sigma_{\mathrm{data}}/\sqrt{\sigma^2+\sigma_{\mathrm{data}}^2}`$ 在低噪声端约为 $`\sigma`$，远小于 $`\sigma_{\mathrm{data}}`$。

固定 $`c_{\mathrm{skip}}=0`$ 后，低噪声端网络误差进入去噪结果时的放大倍数从 $`\sigma`$ 变成 $`\sigma_{\mathrm{data}}`$，并且网络要自己学会“把输入抄到输出”这一恒等映射。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`x_t=\alpha x_0+\sigma\epsilon`$，两边除以 $`\alpha`$ | 路径之间只差 $`S=\alpha^2/\sigma^2`$ 的时间安排与输入缩放 |
| $`\alpha\hat x_0+\sigma\hat\epsilon=x_t`$，$`a\hat x_0+b\hat\epsilon=\hat y`$ | $`\hat x_0=(bx_t-\sigma\hat y)/\Delta`$，$`\Delta=\alpha b-\sigma a`$；五行换算表 |
| 上式减去真值满足的同一关系 | $`\delta\epsilon=-(\alpha/\sigma)\delta x_0`$；$`w_y=\Delta^2/\sigma^2`$；权重 $`1,\ S,\ 1+S,\ (1+\sqrt S)^2`$ |
| $`\alpha=\cos\varphi,\ \sigma=\sin\varphi`$ | $`(x_t,V_{\mathrm{VP}})`$ 是旋转；$`V_{\mathrm{VP}}=dx_t/d\varphi`$；换算系数 $`\le1`$；两端标签为 $`-x_0`$ 与 $`\epsilon`$ |
| $`D_\theta=c_{\mathrm{skip}}x+c_{\mathrm{out}}F_\theta(c_{\mathrm{in}}x)`$ 代入 $`\Vert D_\theta-y\Vert^2`$ | 输入单位方差 → $`c_{\mathrm{in}}`$；目标单位方差 → $`c_{\mathrm{out}}(c_{\mathrm{skip}})`$；最小化 $`c_{\mathrm{out}}`$ → $`c_{\mathrm{skip}}`$；$`\lambda=1/c_{\mathrm{out}}^2`$ |
| 对 $`x_T=\alpha_Tx_0+\sigma_T\epsilon`$ 的 $`D`$ 维取平均 | 均值方向信噪比 $`S_TD\,\mathrm{Var}(\bar x_0)`$；SD 为 $`76.7\,\mathrm{Var}`$；修正 $`\alpha_t'=(\alpha_t-\alpha_T)\alpha_1/(\alpha_1-\alpha_T)`$ 加 $`v`$ 预测 |
| $`J=\int\rho\lambda L_y\,dt`$，$`L_y=(w_y/S)L_\epsilon`$，$`dt=d\ell/\lvert\dot\ell\rvert`$ | $`w_\epsilon(\ell)=\rho\lambda w_y/(S\lvert\dot\ell\rvert)`$；$`v`$+cosine 与 FM+均匀同为 $`e^{-\ell/2}`$；logit-normal 即 $`\ell\sim\mathcal N(-2m,4s^2)`$ |

## 一段话总结

在同一条高斯路径 $`x_t=\alpha x_0+\sigma\epsilon`$ 上，$`x_0`$ 与 ε 之间只剩一个自由度，所以 ε、$`x_0`$、$`v`$、score、FM 速度五种回归目标是同一个量的五种坐标，两两线性换算；任一目标的 MSE 逐样本地等于 $`x_0`$ 误差乘以 $`\Delta^2/\sigma^2`$，分别是 $`1`$、$`S`$、$`1+S`$、$`(1+\sqrt S)^2`$ 等只依赖 SNR 的函数。参数化之间的真正差别有两处。一处是网络原始输出的尺度与误差放大：ε 预测在噪声端、$`x_0`$ 预测在数据端退化，$`v`$ 预测的目标始终与输入垂直，两端都不退化；EDM 把这个想法推广为预条件化，由输入单位方差、目标单位方差、误差放大最小三个要求解出 $`c_{\mathrm{in}},c_{\mathrm{out}},c_{\mathrm{skip}}`$。另一处是权重：回归目标、显式权重 $`\lambda`$、时间步采样密度 $`\rho`$ 和噪声日程只通过乘积进入训练目标，在 $`\log S`$ 坐标下合并成一条有效权重曲线 $`w_\epsilon(\ell)`$；采样与加权定义同一目标，只是梯度方差不同，SD3 的 logit-normal 时间采样就是 $`\log S`$ 上的正态分布。日程自身的硬约束在端点：终端 SNR 不为零时，低频信息以 $`S_T\cdot D`$ 的信噪比泄漏进“纯噪声”，训练与采样不一致，修正方法是把日程平移到零终端 SNR 并改用 $`v`$ 预测。

## 来源

五张图由 `scripts/figures/book08_figures.py` 生成（在仓库根目录运行 `.venv/bin/python scripts/figures/book08_figures.py --outdir docs/assets`）：曲线为闭式公式或日程公式；预条件化图的实测点与终端 SNR 图的直方图使用固定种子 0 的蒙特卡洛。§6.2 表中的终端数值由同一脚本按各日程公式计算并打印。正文四段代码在 CPU 上运行，输出已随代码给出。

- Karras, Aittala, Aila, Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022，[arXiv:2206.00364](https://arxiv.org/abs/2206.00364)：§5 与附录 B.6 的预条件化；Table 1 的系数与训练分布参数。
- Kingma & Gao, *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation*, NeurIPS 2023，[arXiv:2303.00848](https://arxiv.org/abs/2303.00848)：式 (4)–(6)、Table 1、附录 D 与 E.2。
- Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022，[arXiv:2202.00512](https://arxiv.org/abs/2202.00512)：§4 与附录 D 的 $`v`$ 参数化。
- Hang et al., *Efficient Diffusion Training via Min-SNR Weighting Strategy*, ICCV 2023，[arXiv:2303.09556](https://arxiv.org/abs/2303.09556)：§3.4、§4.2。
- Lin, Liu, Li, Yang, *Common Diffusion Noise Schedules and Sample Steps are Flawed*, WACV 2024，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)：§3.1–3.2，Algorithm 1，Table 1。
- Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*, ICML 2024，[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)：§2、§3.1 式 (18)–(19)、§5.3.2 式 (23)。
- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)；Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021，[arXiv:2102.09672](https://arxiv.org/abs/2102.09672)：线性与 cosine 日程的定义。
- 延伸阅读卡：[预测目标与损失权重](../readings/prediction-and-loss-weighting.md)（VP 旋转、有限容量例与重要性权重的可运行检查）；[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)（$`v`$ 参数化与 flow 速度、概率流 ODE 的换算）。动手入口：[二维 DDPM 实验](../chapters/02-diffusion.md)、[二维 flow 实验](../chapters/03-flow-matching.md)。

上一章：[07 Flow matching 与 rectified flow](07-flow-matching.md)。下一章：[09 采样器](09-samplers.md)。
