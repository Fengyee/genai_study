# 15 · 轨迹蒸馏与一致性模型

> **未完成草稿**：本章尚在编写中，以下内容未经审稿。

**先修：** 概率流 ODE 与它的轨迹（[06 SDE 统一视角](06-sde-probability-flow.md) §5）；边缘速度、reflow 与直度 $`\mathrm{Str}`$（[07 Flow matching](07-flow-matching.md) §3、§6）；$`v`$ 预测与 EDM 预条件化的 $`c_{\mathrm{skip}},c_{\mathrm{out}}`$（[08 参数化](08-parameterization-weighting.md) §4、§5）；DDIM 一步、它与 Euler 的关系、Euler 的误差阶（[09 采样器](09-samplers.md) §2.5、§3、§4）。用到时会就地复述结论。符号见[符号表](../notation.md)。

**在主线图中的位置：** 主线是“把简单分布沿概率路径运输到数据分布”。09 章不动网络，只把每一步积得更准，步数的下限停在十步上下。本章是“快速采样”的第一章：**重新训练一个网络，让它直接输出 ODE 轨迹上隔得很远的另一个点**，把步数压到一两步，同时保持“噪声 → 样本”的对应关系与原来的 ODE 相同。[16 章](16-distribution-matching.md)走另一条路：不追随轨迹，只要求学生的输出分布对齐教师。

**本章的时间约定。** 各篇论文写在不同的坐标里，本章按节切换，每节开头声明一次：

| 小节 | 坐标 | 生成方向 |
| --- | --- | --- |
| §2 渐进蒸馏 | 扩散时间 $`u`$，一般高斯路径 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$ | $`u`$ 从 1 减到 0 |
| §3–§5 一致性模型 | VE 噪声级 $`\bar\sigma`$，$`x=x_0+\bar\sigma\epsilon`$ | $`\bar\sigma`$ 从 $`\bar\sigma_{\max}`$ 减到 $`\bar\sigma_{\min}`$ |
| §6 reflow 后蒸馏、§8 shortcut | 流时间 $`t`$（07 章），$`x_t=tx+(1-t)\epsilon`$ | $`t`$ 从 0 增到 1 |
| §7 MeanFlow | 扩散时间 $`u`$，直线路径 $`x_u=(1-u)x_0+u\epsilon`$，两个时刻 $`r\le u`$ | 从 $`u`$ 跳到 $`r`$ |

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 渐进蒸馏的目标：让学生一步 DDIM 落在教师两步 DDIM 的终点上，解出 $`\tilde x=\dfrac{x_{u''}-(\sigma_{u''}/\sigma_u)\,x_u}{\alpha_{u''}-(\sigma_{u''}/\sigma_u)\,\alpha_u}`$ | 引导蒸馏、少步视频模型（17、18 章）里的“教师走几步、学生走一步” |
| 一致性函数 $`f(x_{\bar\sigma},\bar\sigma)=x_{\bar\sigma_{\min}}`$：边界条件加自一致性条件就确定了它；它与去噪器 $`\mathbb E[x_0\mid x]`$ 是两个不同的函数 | 16 章把一步生成器当作被蒸馏的对象；21 章区分“一步去噪”与“一步生成” |
| CD 与 CT 的目标；CT 用条件方向 $`(x-x_0)/\bar\sigma=\epsilon`$ 代替 score，代价是先取函数值再求平均，带来 $`O(\Delta)`$ 的偏差 | 读 iCT、LCM、ECT 等离散时间一致性论文 |
| 令间隔 $`\Delta\to0`$，一致性损失的梯度变成 $`\nabla_\theta\mathbb E[f_\theta^\top\,\mathrm d f_{\theta^-}/\mathrm d\bar\sigma]`$，切向量由 JVP 算出；它对速度是线性的，所以条件速度代入后无偏 | sCM、MeanFlow 一类连续时间目标 |
| 平均速度与 MeanFlow 恒等式 $`\bar w=w-(u-r)\,\tfrac{\mathrm d}{\mathrm du}\bar w`$；shortcut 的 $`d`$ 与 $`2d`$ 自洽；它们与一致性模型是同一个流映射的不同切法 | 2025 年之后的一步生成模型；18 章的少步视频蒸馏 |

每节末尾标出**推导起点**。

## 1. 动机：让网络学会“跨一大步”

### 1.1 求解器的下限

09 章的结论是：概率流 ODE 的切线永远指向当前的数据预测 $`\hat x_0=\mathbb E[x_0\mid x]`$（09 章 §3.1），一步 Euler 或 DDIM 就是沿这条切线走到底。从纯噪声出发只走一步，落点是 $`\mathbb E[x_0\mid x_{\text{噪声}}]\approx\mathbb E[x_0]`$：所有样本挤在数据均值附近（07 章 §3.6 算过同一件事）。高阶求解器靠多看几个点来修正切线，但信息只能来自局部导数，轨迹在低噪声端拐向各个模式的那一段必须有足够的点去“看见”。这是数值方法本身的下限，与网络好坏无关。

要越过这个下限，得换掉被学习的对象。记 ODE 从时刻 $`a`$ 到时刻 $`b`$ 的解映射为**流映射**（flow map）

```math
\Phi_{b\leftarrow a}(x)=\text{从 }(x,a)\text{ 出发沿 ODE 走到时刻 }b\text{ 的状态}.
```

扩散模型学的是 $`\Phi`$ 在 $`b\to a`$ 时的无穷小生成元（score 或速度），采样时再用求解器把它积回 $`\Phi`$。本章的所有方法都让网络**直接输出 $`\Phi`$ 的某一部分**，差别只在两处：

- **学 $`\Phi`$ 的哪一部分。** 固定网格上相邻两点之间的跳跃（渐进蒸馏）；从任意时刻到数据端的跳跃（一致性模型）；任意两个时刻之间的跳跃（MeanFlow、shortcut）。
- **监督信号从哪来。** $`\Phi`$ 没有闭式，训练目标只能由“小步”拼出来：冻结的教师走的小步（渐进蒸馏、CD），或者由数据与噪声构造的条件方向（CT、MeanFlow、shortcut 的基例）。

![同一条概率流轨迹上的四种学习对象。第一幅：教师沿切线走两小步，学生用一步直线到达同一点，而教师自己直接走一大步会偏离。第二幅：轨迹上四个不同时刻的点都被映射到同一个数据端端点。第三幅：两个任意时刻之间的弦是平均速度，起点处的切线是瞬时速度，二者方向不同。第四幅：两个步长为 d 的小步与一个步长为 2d 的大步到达同一点](../assets/book15-overview.png)

图中黑线是 §1.2 的例子里一条真实的概率流轨迹（直线路径，横轴向右是生成方向），灰线是相邻的轨迹。四幅图里网络的输出分别是：让一步 DDIM 等于两步的那个 $`\hat x_0`$；轨迹的端点；两个时刻之间的平均速度；给定步长的位移方向。

还有一条不改学习对象的路：把 ODE 本身拉直，让“沿切线走到底”变成精确解。这是 07 章的 reflow，§6 把它和蒸馏接起来。

### 1.2 一个算得出精确流映射的例子

全章用一维三成分高斯混合

```math
p_{\mathrm{data}}(x_0)=\sum_{k=1}^{3}w_k\,\mathcal N(x_0;\mu_k,c_k^2),\qquad w=(0.45,0.30,0.25),\ \ \mu=(-1.0,\,0.2,\,1.1),\ \ c=(0.15,\,0.10,\,0.20),
```

均值 $`m=-0.115`$，标准差 $`\sigma_{\mathrm{data}}=0.88`$。VE 坐标下 $`x=x_0+\bar\sigma\epsilon`$ 的边缘仍是混合，$`p_{\bar\sigma}=\sum_kw_k\mathcal N(\mu_k,c_k^2+\bar\sigma^2)`$，去噪器 $`D(x,\bar\sigma)=\mathbb E[x_0\mid x]`$ 与噪声预测 $`\epsilon^*=(x-D)/\bar\sigma`$ 有闭式（09 章 §1.2 的同一套公式）。噪声范围取 $`\bar\sigma\in[0.02,10]`$。

一维还有一个额外的好处：**流映射不用解 ODE**。概率流 ODE 的轨迹在时空中不交叉（07 章 §3.5），一维上不交叉就是保序：出发时在左边的粒子永远在左边。于是一个粒子左侧的概率质量沿轨迹不变。再加上每个时刻的粒子分布恰好是 $`p_{\bar\sigma}`$，就得到

```math
F_{\bar\sigma}\big(x_{\bar\sigma}\big)=\text{常数}\quad\Longrightarrow\quad \Phi_{\bar\sigma'\leftarrow\bar\sigma}(x)=F_{\bar\sigma'}^{-1}\big(F_{\bar\sigma}(x)\big),
```

其中 $`F_{\bar\sigma}`$ 是 $`p_{\bar\sigma}`$ 的累积分布函数。精确流映射就是两个边缘之间的分位数映射。

```python
def cdf(x, sbar):                                   # F_sbar(x)
    return (W * Phi((x[..., None] - MU) / np.sqrt(C**2 + sbar**2))).sum(-1)

def flow_map(x, sbar_from, sbar_to, iters=70):      # Phi_{to <- from}(x) = F_to^{-1}(F_from(x))
    q, lo, hi = cdf(x, sbar_from), np.full(x.shape, -150.0), np.full(x.shape, 150.0)
    for _ in range(iters):                          # 二分法求 F_to 的反函数
        mid = 0.5 * (lo + hi)
        below = cdf(mid, sbar_to) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)
```

用 4000 步四阶 Runge–Kutta 解 $`\mathrm dx/\mathrm d\bar\sigma=\epsilon^*`$ 得到的终点与它相差 $`3\times10^{-14}`$（`scripts/figures/book15_toy.py`）。有了精确的 $`\Phi`$，本章每个学生都能与“它本应学到的函数”逐点比较。

## 2. 渐进蒸馏：两步教一步

**本节坐标：** 扩散时间 $`u`$，$`x_u=\alpha_ux_0+\sigma_u\epsilon`$，采样从 $`u=1`$ 走到 $`u=0`$。Progressive Distillation 论文把 $`x_u`$ 写作 $`z_t`$、数据写作 $`x`$，时间方向与 $`u`$ 相同。

### 2.1 问题与做法

教师是一个训练好的扩散模型，用 $`N`$ 步 DDIM 采样。想要一个学生，用 $`N/2`$ 步得到同样的结果。直接让教师自己走大步不行：DDIM 的一步是沿当前切线走，步子大一倍，局部误差大约四倍（09 章 §4.2）。

渐进蒸馏（progressive distillation, PD）的做法：学生与教师结构相同，也用 DDIM 采样，但学生的数据预测 $`x_\theta`$ 不再回归 $`x_0`$，而是回归一个新目标 $`\tilde x`$，使得**学生的一步 DDIM 恰好落在教师连续两步 DDIM 的终点上**。训练收敛后，学生成为新的教师，步数再减半：$`N\to N/2\to N/4\to\cdots`$。

### 2.2 推导：目标 $`\tilde x`$

取三个时刻 $`u\gt u'\gt u''`$，$`u'`$ 是中点。09 章 §3.1 的 DDIM 一步是“保持当前对数据和噪声的估计，把系数换到新时刻”：

```math
x_s=\alpha_s\,\hat x_0+\sigma_s\,\hat\epsilon,\qquad \hat\epsilon=\frac{x_u-\alpha_u\hat x_0}{\sigma_u}.
```

**教师走两步。** 记教师的数据预测为 $`x_\phi`$：

```math
x_{u'}=\alpha_{u'}\,x_\phi(x_u,u)+\frac{\sigma_{u'}}{\sigma_u}\big(x_u-\alpha_u\,x_\phi(x_u,u)\big),\qquad
x_{u''}=\alpha_{u''}\,x_\phi(x_{u'},u')+\frac{\sigma_{u''}}{\sigma_{u'}}\big(x_{u'}-\alpha_{u'}\,x_\phi(x_{u'},u')\big).
```

**学生走一步。** 如果学生在 $`(x_u,u)`$ 处输出的数据预测是 $`\tilde x`$，它从 $`u`$ 直接到 $`u''`$ 的 DDIM 一步是

```math
\tilde x_{u''}=\alpha_{u''}\,\tilde x+\frac{\sigma_{u''}}{\sigma_u}\big(x_u-\alpha_u\,\tilde x\big)
=\Big(\alpha_{u''}-\frac{\sigma_{u''}}{\sigma_u}\alpha_u\Big)\tilde x+\frac{\sigma_{u''}}{\sigma_u}\,x_u .
```

第二个等号只是把含 $`\tilde x`$ 的项合并。令 $`\tilde x_{u''}=x_{u''}`$，这是关于 $`\tilde x`$ 的一元一次方程，解出

```math
\boxed{\ \tilde x=\frac{x_{u''}-(\sigma_{u''}/\sigma_u)\,x_u}{\alpha_{u''}-(\sigma_{u''}/\sigma_u)\,\alpha_u}\ }
```

训练损失与普通扩散训练只差目标：$`\mathbb E\big[\lambda(u)\,\Vert x_\theta(x_u,u)-\tilde x\Vert^2\big]`$，$`x_u`$ 仍由数据加噪得到，$`u`$ 只在学生的 $`N`$ 个离散时刻上取。

**几何读法。** 换到 09 章的 DDIM 坐标 $`\bar x=x/\alpha`$、$`\bar\sigma=\sigma/\alpha`$。分子分母同除以 $`\alpha_{u''}`$，并记 $`\rho=\bar\sigma_{u''}/\bar\sigma_u`$：

```math
\tilde x=\frac{\bar x_{u''}-\rho\,\bar x_u}{1-\rho}.
```

在 $`(\bar\sigma,\bar x)`$ 平面上，DDIM 的一步是从当前点指向 $`(0,\hat x_0)`$ 的直线段。上式正是**过起点 $`(\bar\sigma_u,\bar x_u)`$ 与教师两步终点 $`(\bar\sigma_{u''},\bar x_{u''})`$ 的直线在 $`\bar\sigma=0`$ 处的截距**。

![左图在 DDIM 坐标下画出一条精确轨迹、教师的两步折线、每步所指向的数据预测，以及学生的一步直线：它经过起点与教师两步的终点，在噪声为零处的截距就是学生的目标。右图画出在最高噪声级上不同步数学生的第一步目标随输入的变化：64 步时接近一条平缓的直线，步数减到 2 和 1 时变成与精确端点映射重合的阶梯形曲线](../assets/book15-progressive.png)

两个极限说明这个目标在做什么：

- **步子很小。** 教师两步几乎共线，$`\tilde x\approx x_\phi(x_u,u)`$，学生的目标就是教师的去噪器。所以学生从教师的参数初始化。
- **最后一步跨到 $`u''=0`$。** 此时 $`\sigma_{u''}=0`$、$`\alpha_{u''}=1`$，$`\tilde x=x_{u''}`$：目标就是教师两步走到的样本本身。

右图：同一个网络输出 $`x_\theta(\cdot,u=1)`$，目标随着步数减半从后验均值逐渐变成精确流映射。**渐进蒸馏没有换网络的接口，换的是“数据预测”这个输出的含义。**

### 2.3 代码

```python
def ddim(x, a_u, s_u, a_s, s_s, x0):          # 从 (alpha_u, sigma_u) 到 (alpha_s, sigma_s)
    return a_s * x0 + s_s / s_u * (x - a_u * x0)

x1 = ddim(x,  a,  s,  a1, s1, teacher(x, u))                 # 教师第一步  u  -> u'
x2 = ddim(x1, a1, s1, a2, s2, teacher(x1, u1))               # 教师第二步  u' -> u''
target = (x2 - s2 / s * x) / (a2 - s2 / s * a)               # \tilde x
loss = (weight * (student(x, u) - target.detach()) ** 2).mean()
```

在余弦日程上用精确教师核对：学生一步与教师两步的终点相差 $`2\times10^{-16}`$（`scripts/figures/book15_snippets.py`）。

### 2.4 设计取舍

**为什么目标写在 $`x_0`$ 空间。** 蒸馏到最后，学生主要在高噪声端被调用，包括 $`\alpha_u=0`$ 的纯噪声。ε 预测在那里失效：$`\hat x_0=(x_u-\sigma_u\hat\epsilon)/\alpha_u`$ 除以零（08 章 §4.1）；ε 损失的隐式权重 $`S=\alpha^2/\sigma^2`$ 在那里为零。PD 论文因此提出 **$`v`$ 预测**，并把损失权重换成 $`\max(S,1)`$（truncated SNR）或 $`1+S`$（08 章 §3.2）。

**为什么必须是确定性采样器。** 两步 DDIM 的复合仍是 $`x_u`$ 的确定函数。两步祖先采样的复合是非高斯的条件分布，一步高斯转移表示不了它。

**成本与误差。** 每次参数更新多两次教师前向；共 $`\log_2N`$ 轮。例子里用小 MLP 从 64 步精确教师开始蒸馏（每轮 1500 次更新）：

| 采样步数 | 64 | 32 | 16 | 8 | 4 | 2 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 精确教师直接用这么多步 DDIM | 0.012 | 0.025 | 0.049 | 0.099 | 0.192 | 0.343 | 0.716 |
| 渐进蒸馏的学生 | — | 0.017 | 0.017 | 0.018 | 0.018 | 0.019 | 0.019 |

表中是终点与精确流映射之差的平均绝对值（2 万个起点；`scripts/figures/book15_students.py`，单线程 CPU）。学生的误差以 64 步教师的离散误差 0.012 为下限：学生学的是教师的采样器，不是精确 ODE。

**推导起点：** 学生的一步 $`\alpha_{u''}\tilde x+\tfrac{\sigma_{u''}}{\sigma_u}(x_u-\alpha_u\tilde x)`$ 等于教师两步的终点 $`x_{u''}`$，解 $`\tilde x`$。

## 3. 一致性函数

**本节到 §5 的坐标：** VE 噪声级，$`x=x_0+\bar\sigma\epsilon`$（09 章的 $`(\bar\sigma,\bar x)`$ 坐标，状态省去横线）。Consistency Models 论文把噪声级记作 $`t`$，把 $`\bar\sigma_{\min},\bar\sigma_{\max}`$ 记作 $`\epsilon,T`$（取 0.002 与 80）。

### 3.1 定义：两个条件

VE 坐标下的概率流 ODE 是（09 章 §3.1）

```math
\frac{\mathrm dx}{\mathrm d\bar\sigma}=\epsilon^*(x,\bar\sigma)=\frac{x-D(x,\bar\sigma)}{\bar\sigma},\qquad D(x,\bar\sigma)=\mathbb E[x_0\mid x].
```

**一致性函数**把轨迹上任意一点送到这条轨迹在 $`\bar\sigma_{\min}`$ 处的端点，$`f^*(x,\bar\sigma)=\Phi_{\bar\sigma_{\min}\leftarrow\bar\sigma}(x)`$。它由两个条件刻画：

```math
\underbrace{f^*(x,\bar\sigma_{\min})=x}_{\text{边界条件}},\qquad
\underbrace{f^*(x_{\bar\sigma},\bar\sigma)=f^*(x_{\bar\sigma'},\bar\sigma')\ \ \text{对同一条轨迹上的任意两点}}_{\text{自一致性}}.
```

沿轨迹对 $`\bar\sigma`$ 求全导数，自一致性的微分形式是

```math
\frac{\mathrm d}{\mathrm d\bar\sigma}f^*(x_{\bar\sigma},\bar\sigma)=\partial_{\bar\sigma}f^*+J_xf^*\cdot\epsilon^*=0 .
```

这个量称为 $`f`$ 沿 ODE 的**切向量**（tangent）。**一步生成：** 抽 $`x\sim\mathcal N(0,\bar\sigma_{\max}^2I)`$，输出 $`f(x,\bar\sigma_{\max})`$。

### 3.2 端点映射不是去噪器

- $`D(x,\bar\sigma)=\mathbb E[x_0\mid x]`$ 是所有可能产生 $`x`$ 的数据的**平均**，高噪声时接近数据均值。
- $`f^*(x,\bar\sigma)`$ 是经过 $`x`$ 的**这一条**轨迹的端点，输出覆盖整个数据分布。

![左图在对数噪声轴上画出 25 条概率流轨迹，从大噪声处的宽分布汇聚到三个模式；其中一条标红，其上的点与端点属于同一条轨迹。中图画出四个噪声级下的精确一致性函数：噪声小时接近恒等映射，噪声增大后变成在三个模式处有平台的阶梯。右图在最大噪声级上比较两个函数：端点映射是跨越整个数据范围的阶梯，去噪器是一条贴近数据均值的平缓直线](../assets/book15-consistency-function.png)

在 $`\bar\sigma_{\max}=10`$ 处，$`D`$ 的输出标准差只有 0.077，数据的标准差是 0.88。$`D`$ 是条件期望，平方损失回归 $`x_0`$ 就能学到；$`f^*`$ 没有直接的回归标签，§4 为它构造标签。

### 3.3 边界条件的参数化

沿用 08 章 §5 的 EDM 结构，把零点平移到 $`\bar\sigma_{\min}`$：

```math
f_\theta(x,\bar\sigma)=c_{\mathrm{skip}}(\bar\sigma)\,x+c_{\mathrm{out}}(\bar\sigma)\,F_\theta(x,\bar\sigma),\qquad
c_{\mathrm{skip}}=\frac{\sigma_{\mathrm{data}}^2}{(\bar\sigma-\bar\sigma_{\min})^2+\sigma_{\mathrm{data}}^2},\quad
c_{\mathrm{out}}=\frac{\sigma_{\mathrm{data}}\,(\bar\sigma-\bar\sigma_{\min})}{\sqrt{\sigma_{\mathrm{data}}^2+\bar\sigma^2}} .
```

于是 $`f_\theta(x,\bar\sigma_{\min})=x`$ 对任意参数成立。去掉边界条件，常数函数 $`f\equiv c`$ 让任何一致性损失为零；边界条件是目标里唯一带有数据信息的锚点。

### 3.4 多步采样

论文 Algorithm 1：先 $`x\leftarrow f_\theta(x_{\bar\sigma_{\max}},\bar\sigma_{\max})`$，再对递减的 $`\tau`$ 重复

```math
\hat x_{\tau}=x+\sqrt{\tau^2-\bar\sigma_{\min}^2}\;z,\qquad x\leftarrow f_\theta(\hat x_\tau,\tau).
```

若 $`x\sim p_{\bar\sigma_{\min}}`$，则 $`\hat x_\tau\sim p_\tau`$，$`f^*`$ 再把它送回 $`p_{\bar\sigma_{\min}}`$。每次加入的是新噪声，多步结果不再是初始噪声的确定函数。

**推导起点：** $`f`$ 沿轨迹为常数、在 $`\bar\sigma_{\min}`$ 处为恒等；对 $`\bar\sigma`$ 求全导数。

## 4. 训练一致性模型：CD 与 CT

### 4.1 一致性蒸馏（CD）

节点 $`\bar\sigma_1=\bar\sigma_{\min}\lt\cdots\lt\bar\sigma_{N+1}=\bar\sigma_{\max}`$。取 $`x_{n+1}=x_0+\bar\sigma_{n+1}\epsilon`$，用冻结教师走一步 Euler 得到同一条轨迹上的低一级点

```math
\hat x_n=x_{n+1}+(\bar\sigma_n-\bar\sigma_{n+1})\,\epsilon_\phi(x_{n+1},\bar\sigma_{n+1}),\qquad
\mathcal L_{\mathrm{CD}}=\mathbb E\Big[\lambda(\bar\sigma_n)\;d\big(f_\theta(x_{n+1},\bar\sigma_{n+1}),\ f_{\theta^-}(\hat x_n,\bar\sigma_n)\big)\Big].
```

$`\theta^-`$ 是不回传梯度的目标网络（$`\theta`$ 的滑动平均或停止梯度副本）。从边界往上归纳：损失为零时第 2 级等于“教师走一步”，第 3 级等于第 2 级复合上教师的一步……**CD 的最优解就是教师用这套网格走完全程的映射**，与 $`f^*`$ 的差是求解器的全局离散误差 $`O(\Delta^p)`$（论文定理 1）。

### 4.2 一致性训练（CT）：不要教师

Tweedie 公式（04 章）给出 $`\epsilon^*(x,\bar\sigma)=\mathbb E[(x-x_0)/\bar\sigma\mid x]=\mathbb E[\epsilon\mid x]`$。用单个样本 $`\epsilon`$ 代替 Euler 步里的 $`\epsilon_\phi`$：

```math
\tilde x_n=x_{n+1}+(\bar\sigma_n-\bar\sigma_{n+1})\,\epsilon=x_0+\bar\sigma_n\,\epsilon ,\qquad
\mathcal L_{\mathrm{CT}}=\mathbb E\Big[\lambda(\bar\sigma_n)\;d\big(f_\theta(x_0+\bar\sigma_{n+1}\epsilon,\bar\sigma_{n+1}),\ f_{\theta^-}(x_0+\bar\sigma_n\epsilon,\bar\sigma_n)\big)\Big].
```

```python
lo, hi = grid[i], grid[i + 1]                                  # 相邻两级 sbar_n < sbar_{n+1}
x_hi = x0 + hi * eps
with torch.no_grad():                                          # 目标一侧不回传梯度
    if mode == "cd":                                           # 教师的一步 Euler
        x_lo = x_hi + (lo - hi) * eps_teacher(x_hi, hi)
    else:                                                      # CT：同一对 (x0, eps)
        x_lo = x0 + lo * eps
    target = f(x_lo, lo)
loss = (weight * (f(x_hi, hi) - target) ** 2).mean()
```

### 4.3 推导：CT 的偏差从哪来

给定 $`x_{n+1}`$，CT 的配对点是随机的，只有条件均值落在 Euler 点上：

```math
\tilde x_n-\hat x_n=\frac{\Delta_n}{\bar\sigma_{n+1}}\big(x_0-\mathbb E[x_0\mid x_{n+1}]\big),\qquad \Delta_n=\bar\sigma_{n+1}-\bar\sigma_n .
```

平方损失的最优预测是目标的条件均值，所以

```math
\text{CD：}\ f(x_{n+1})=f^-\big(\mathbb E[\tilde x_n\mid x_{n+1}]\big),\qquad
\text{CT：}\ f(x_{n+1})=\mathbb E\big[f^-(\tilde x_n)\mid x_{n+1}\big].
```

差别是期望与函数的次序。二阶 Taylor 展开（一阶项期望为零）：

```math
\mathbb E\big[f^-(\tilde x_n)\mid x_{n+1}\big]-f^-(\hat x_n)\approx\frac12\,\partial_x^2f^-(\hat x_n)\cdot\Big(\frac{\Delta_n}{\bar\sigma_{n+1}}\Big)^2\mathrm{Var}[x_0\mid x_{n+1}] .
```

每级 $`O(\Delta^2)`$，共 $`O(1/\Delta)`$ 级，累积成 **$`O(\Delta)`$ 的偏差**（论文定理 2：$`\mathcal L_{\mathrm{CD}}=\mathcal L_{\mathrm{CT}}+o(\Delta)`$）。直觉：CT 的最优解是被抹平的 $`f^*`$，总模糊方差正比于 $`1/N`$；在模式分界处 $`f^*`$ 近似阶跃，误差正比于模糊宽度 $`O(N^{-1/2})`$。

![左图从同一个起点出发：教师的一步 Euler 落在精确轨迹附近；CT 的 400 个配对点在同一噪声级上散成两团，它们的均值与 Euler 点重合。中图画出 CT 损失在 16、128、1024 级网格上的最优解：16 级时阶梯被明显抹平，1024 级时接近精确端点映射。右图在双对数坐标下画出最优解的误差随网格级数的变化：CD 沿斜率负一下降，CT 沿斜率约负二分之一下降](../assets/book15-ct-bias.png)

图中没有神经网络，是在网格上直接算出的损失最优解（`scripts/figures/book15_figures.py`）：

| 网格级数 $`N`$ | 16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- |
| CD（Euler 教师）最优解的误差 | 0.051 | 0.013 | 0.0031 | 0.0008 |
| CT 最优解的误差 | 0.149 | 0.079 | 0.036 | 0.016 |

### 4.4 设计取舍

（待写：$`N`$ 的偏差–方差取舍、iCT 的五处改动、LCM。）

## 5. 连续时间一致性模型

### 5.1 推导：$`\Delta\to0`$ 的极限

取平方距离、目标网络为停止梯度的 $`\theta`$，相邻两级为 $`\bar\sigma`$ 与 $`\bar\sigma-\Delta`$：

```math
\nabla_\theta\,\mathbb E\big\Vert f_\theta(x_{\bar\sigma},\bar\sigma)-f_{\theta^-}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)\big\Vert^2
=2\,\mathbb E\Big[\big(\partial_\theta f_\theta\big)^{\!\top}\big(f_{\theta}(x_{\bar\sigma},\bar\sigma)-f_{\theta}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)\big)\Big].
```

配对点满足 $`x_{\bar\sigma-\Delta}=x_{\bar\sigma}-\Delta\cdot\dot x+O(\Delta^2)`$（CD 的 $`\dot x`$ 是教师的 $`\epsilon_\phi`$，CT 恰好是 $`\epsilon`$）。一阶 Taylor 展开：

```math
f_\theta(x_{\bar\sigma},\bar\sigma)-f_\theta(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)=\Delta\,\big(\partial_{\bar\sigma}f_\theta+J_xf_\theta\cdot\dot x\big)+O(\Delta^2)=\Delta\,\frac{\mathrm df_\theta}{\mathrm d\bar\sigma}+O(\Delta^2).
```

两边除以 $`2\Delta`$ 取极限：

```math
\boxed{\ \lim_{\Delta\to0}\frac{1}{2\Delta}\nabla_\theta\mathcal L_\Delta=\nabla_\theta\,\mathbb E\Big[f_\theta(x_{\bar\sigma},\bar\sigma)^{\!\top}\,\frac{\mathrm df_{\theta^-}}{\mathrm d\bar\sigma}(x_{\bar\sigma},\bar\sigma)\Big]\ }
```

切向量是 $`f`$ 的 Jacobian 乘以方向 $`(\dot x,1)`$，用一次 JVP 算出：

```python
f = lambda x, s: c_skip(s) * x + c_out(s) * F(x, s)
xdot = eps_teacher(x, s)            # CD：教师给出的 dx/dsbar；CT 改成 xdot = eps
out, tangent = torch.func.jvp(f, (x, s), (xdot, torch.ones_like(s)))     # df/dsbar
loss = (weight * out * tangent.detach()).mean()
```

### 5.2 连续时间的 CT 没有偏差

切向量对 $`\dot x`$ 是线性的，条件期望可以穿进去：

```math
\mathbb E\big[\partial_{\bar\sigma}f+J_xf\cdot\epsilon\ \big|\ x\big]=\partial_{\bar\sigma}f+J_xf\cdot\epsilon^* .
```

所以条件方向算出的梯度在期望上等于精确 ODE 方向的梯度，只剩方差。高斯数据核对：边缘方向的切向量最大绝对值 $`7\times10^{-16}`$；条件方向单样本平均绝对值 0.46，与 $`x`$ 的相关系数 $`5\times10^{-4}`$（`scripts/figures/book15_snippets.py`）。

### 5.3 让它训得动：sCM

（待写：TrigFlow 参数化 $`f_\theta=\cos t\,x_t-\sin t\,\sigma_{\mathrm{data}}F_\theta`$ 与 $`v`$ 预测的关系、时间导数与切向量的稳定化。）

## 6. Reflow 拉直之后的少步生成

（待写）

## 7. 平均速度与 MeanFlow

（待写。已生成的图：`docs/assets/book15-meanflow.png`；恒等式的 JVP 核对在 `scripts/figures/book15_snippets.py`。）

## 8. Shortcut 模型

（待写）

## 9. 核心实验：各类学生的比较

（待写。已生成的图：`docs/assets/book15-students.png`，数字由 `scripts/figures/book15_students.py` 给出。）

## 论文谱系与阅读指引

（待写）

## 练习

（待写）

## 回想骨架

（待写）

## 一段话总结

（待写）

## 来源

（待写）

上一章：[14 评价](14-evaluation.md)。下一章：[16 分布匹配与对抗蒸馏](16-distribution-matching.md)。
