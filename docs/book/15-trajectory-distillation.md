# 15 · 轨迹蒸馏与一致性模型

**先修：** 概率流 ODE 与它的轨迹（[06 SDE 统一视角](06-sde-probability-flow.md) §5）；边缘速度、reflow 与直度 $`\mathrm{Str}`$（[07 Flow matching](07-flow-matching.md) §3、§6）；$`v`$ 预测与 EDM 预条件化的 $`c_{\mathrm{skip}},c_{\mathrm{out}}`$（[08 参数化](08-parameterization-weighting.md) §4、§5）；DDIM 一步、它与 Euler 的关系、Euler 的误差阶（[09 采样器](09-samplers.md) §2.5、§3、§4）。用到时会就地复述结论。符号见[符号表](../notation.md)。

**在主线图中的位置：** 主线是“把简单分布沿概率路径运输到数据分布”。09 章不动网络，只把每一步积得更准，步数的下限停在十步上下。本章是“快速采样”的第一章：**重新训练一个网络，让它直接输出 ODE 轨迹上隔得很远的另一个点**，把步数压到一两步，同时保持“噪声 → 样本”的对应关系与原来的 ODE 相同。[16 章](16-distribution-matching.md)走另一条路：不追随轨迹，只要求学生的输出分布对齐教师。

**本章的时间约定。** 各篇论文写在不同的坐标里，本章按节切换，每节开头声明一次：

| 小节 | 坐标 | 生成方向 |
| --- | --- | --- |
| §2 渐进蒸馏 | 扩散时间 $`u`$，一般高斯路径 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$ | $`u`$ 从 1 减到 0 |
| §3–§5 一致性模型 | VE 噪声级 $`\bar\sigma`$，$`x=x_0+\bar\sigma\epsilon`$ | $`\bar\sigma`$ 从 $`\bar\sigma_{\max}`$ 减到 $`\bar\sigma_{\min}`$ |
| §6 reflow 后蒸馏、§8 shortcut | 流时间 $`t`$（07 章），$`x_t=tx+(1-t)\epsilon`$ | $`t`$ 从 0 增到 1 |
| §7 MeanFlow | 扩散时间 $`u`$，直线路径 $`x_u=(1-u)x_0+u\epsilon`$，两个时刻 $`r\le u`$ | 从 $`u`$ 跳到 $`r`$ |

**本章的局部符号。** $`f(x,\bar\sigma)`$ 专指一致性函数（02 章的 $`f=g^{-1}`$ 在本章不出现）；$`\theta^-`$ 是不回传梯度的参数副本；$`w=\mathrm dx/\mathrm du`$ 是沿扩散时间的速度，方向从数据到噪声，与 07 章的速度只差符号 $`w=-v`$；$`\bar w`$ 是它的平均。引导强度在本章写 $`\omega`$。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 渐进蒸馏的目标：让学生一步 DDIM 落在教师两步 DDIM 的终点上，解出 $`\tilde x=\dfrac{x_{u''}-(\sigma_{u''}/\sigma_u)\,x_u}{\alpha_{u''}-(\sigma_{u''}/\sigma_u)\,\alpha_u}`$ | 引导蒸馏、少步视频模型（17、18 章）里的“教师走几步、学生走一步” |
| 一致性函数 $`f(x_{\bar\sigma},\bar\sigma)=x_{\bar\sigma_{\min}}`$：边界条件加自一致性条件就确定了它；它与去噪器 $`\mathbb E[x_0\mid x]`$ 是两个不同的函数 | 16 章把一步生成器当作被蒸馏的对象；21 章区分“一步去噪”与“一步生成” |
| CD 与 CT 的目标；CT 用条件方向 $`(x-x_0)/\bar\sigma=\epsilon`$ 代替 score，代价是先取函数值再求平均，带来 $`O(\Delta)`$ 的偏差 | 读 iCT、LCM、ECT 等离散时间一致性论文 |
| 令间隔 $`\Delta\to0`$，一致性损失的梯度变成 $`\nabla_\theta\mathbb E[f_\theta^\top\,\mathrm d f_{\theta^-}/\mathrm d\bar\sigma]`$，切向量由 JVP 算出；它对速度是线性的，所以条件速度代入后无偏 | sCM、MeanFlow 一类连续时间目标 |
| 平均速度与 MeanFlow 恒等式 $`\bar w=w-(u-r)\,\tfrac{\mathrm d}{\mathrm du}\bar w`$；shortcut 的 $`d`$ 与 $`2d`$ 自洽；它们与一致性模型是同一个流映射的不同切法 | 2025 年之后的一步生成模型；18 章的少步视频蒸馏 |

每节末尾标出**推导起点**。

## 先用大白话说一遍

扩散模型生成一张图，像蒙着眼走一条弯弯的山路：每走一步问一次路（调用一次网络），网络只告诉你“此刻脚下朝哪个方向走”。路是弯的，步子迈大了就走出路外，所以要问几十次。

这条路其实是确定的：起点一旦选好，终点就定了。那么可以再训练一个网络，让它不报方向，直接报“从这里出发，走到远处会停在哪”。问一次就到。

难处在于没有人知道终点的标准答案，要靠“小步”拼出来。本章的方法就是几种不同的拼法：

- 老师走两小步，学生学着一步走到同一个地方，然后学生当老师，再来一轮（渐进蒸馏）。
- 要求同一条路上相邻两个点报出同一个终点，从终点附近一点点往回推（一致性模型）。
- 不报终点，报“这一段路的平均方向”（MeanFlow、shortcut）。
- 先把路修直，直路上迈大步本来就不会错（reflow）。

共同的麻烦也只有一个：起点挪一点点，终点可能从一只猫跳成一只狗。这个跳变很陡，网络容易把它抹平，生成“介于猫狗之间”的模糊图。§9 会看到它，[16 章](16-distribution-matching.md)专门对付它。

## 1. 动机：让网络学会“跨一大步”

### 1.1 求解器的下限

09 章的结论是：概率流 ODE 的切线永远指向当前的数据预测 $`\hat x_0=\mathbb E[x_0\mid x]`$（09 章 §3.1），一步 Euler 或 DDIM 就是沿这条切线走到底。从纯噪声出发只走一步，落点是 $`\mathbb E[x_0\mid x_{\text{噪声}}]\approx\mathbb E[x_0]`$：所有样本挤在数据均值附近（07 章 §3.6 算过同一件事）。高阶求解器靠多看几个点来修正切线，但信息只能来自局部导数，轨迹在低噪声端拐向各个模式的那一段必须有足够的点去“看见”。这是数值方法本身的下限，与网络好坏无关。

要越过这个下限，得换掉被学习的对象。记 ODE 从时刻 $`a`$ 到时刻 $`b`$ 的解映射为**流映射**（flow map）

```math
\Phi_{b\leftarrow a}(x)=\text{从 }(x,a)\text{ 出发沿 ODE 走到时刻 }b\text{ 的状态}.
```

读作“$`\Phi`$ 把 $`a`$ 时刻的点送到 $`b`$ 时刻”。扩散模型只学 $`b`$ 紧挨着 $`a`$ 时的 $`\Phi`$，也就是局部方向（score 或速度），采样时再用求解器一小步一小步拼回整个 $`\Phi`$。本章的所有方法都让网络**直接输出 $`\Phi`$ 的某一部分**，差别只在两处：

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

**想要什么：** 学生只会做一件事，就是报一个数据预测，然后按 DDIM 公式走一步。所以要反过来问：它报什么数，这一步才会正好落在教师两步的终点？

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

**手算一遍。** 数据取 $`\mathcal N(0,1)`$，坐标取 $`\alpha=1`$、$`\sigma=\bar\sigma`$，此时去噪器是 $`D(x,\bar\sigma)=x/(1+\bar\sigma^2)`$，精确轨迹是 $`x\propto\sqrt{1+\bar\sigma^2}`$。从 $`\bar\sigma=2`$、$`x=5`$ 出发，目的地是 $`\bar\sigma=0.5`$，中点取 1：

| 谁在走 | 过程 | 落点 |
| --- | --- | --- |
| 教师第一步（2 → 1） | $`\hat x_0=5/5=1`$，$`\hat\epsilon=(5-1)/2=2`$，$`1+1\times2`$ | 3 |
| 教师第二步（1 → 0.5） | $`\hat x_0=3/2=1.5`$，$`\hat\epsilon=(3-1.5)/1=1.5`$，$`1.5+0.5\times1.5`$ | **2.25** |
| 教师一大步（2 → 0.5） | $`1+0.5\times2`$ | 2.00 |
| 精确 ODE | $`5\sqrt{1.25/5}`$ | 2.50 |

学生的目标是 $`\tilde x=(2.25-0.25\times5)/(1-0.25)=4/3`$。核对：学生的噪声估计是 $`(5-4/3)/2=11/6`$，一步落在 $`4/3+0.5\times11/6=2.25`$，与教师的两步相同。教师在起点的预测是 1，学生要报的是 1.33：多出来的部分就是教师第二步“看到的新信息”。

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

**为什么用确定性采样器当教师。** 两步 DDIM 的复合仍是 $`x_u`$ 的确定函数。两步祖先采样的复合是非高斯的条件分布，一步高斯转移表示不了它。

**成本与误差。** 每次参数更新多两次教师前向；共 $`\log_2N`$ 轮。例子里用小 MLP 从 64 步精确教师开始蒸馏（每轮 1500 次更新）：

| 采样步数 | 64 | 32 | 16 | 8 | 4 | 2 | 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 精确教师直接用这么多步 DDIM | 0.012 | 0.025 | 0.049 | 0.099 | 0.192 | 0.343 | 0.716 |
| 渐进蒸馏的学生 | — | 0.017 | 0.017 | 0.018 | 0.018 | 0.019 | 0.019 |

表中是终点与精确流映射之差的平均绝对值（2 万个起点；`scripts/figures/book15_students.py`，单线程 CPU）。学生的误差大致以 64 步教师的离散误差 0.012 为下限：学生学的是教师的采样器，不是精确 ODE。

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

第二个条件说的是“同一条路上的点报同一个终点”，第一个条件说的是“已经站在终点时，报自己”。两个条件合起来就确定了 $`f^*`$：在自一致性里取 $`\bar\sigma'=\bar\sigma_{\min}`$，再用边界条件，右边就是轨迹的端点。

既然 $`f^*`$ 沿轨迹不变，它沿轨迹的导数就是零。$`\bar\sigma`$ 变化时，函数的两个输入都在变：$`\bar\sigma`$ 自己变，$`x_{\bar\sigma}`$ 也以速度 $`\epsilon^*`$ 移动。链式法则给出

```math
\frac{\mathrm d}{\mathrm d\bar\sigma}f^*(x_{\bar\sigma},\bar\sigma)=\partial_{\bar\sigma}f^*+J_xf^*\cdot\epsilon^*=0 .
```

其中 $`J_xf`$ 是 $`f`$ 对 $`x`$ 的 Jacobian 矩阵。这个全导数称为 $`f`$ 沿 ODE 的**切向量**（tangent）。对任意一个网络 $`f_\theta`$，切向量衡量“沿着路走一点点，它报的终点漂了多少”，§5 把它当训练信号。**一步生成：** 抽 $`x\sim\mathcal N(0,\bar\sigma_{\max}^2I)`$，输出 $`f(x,\bar\sigma_{\max})`$。

### 3.2 端点映射不是去噪器

- $`D(x,\bar\sigma)=\mathbb E[x_0\mid x]`$ 是所有可能产生 $`x`$ 的数据的**平均**，高噪声时接近数据均值。
- $`f^*(x,\bar\sigma)`$ 是经过 $`x`$ 的**这一条**轨迹的端点，输出覆盖整个数据分布。

![左图在对数噪声轴上画出 25 条概率流轨迹，从大噪声处的宽分布汇聚到三个模式；其中一条标红，其上的点与端点属于同一条轨迹。中图画出四个噪声级下的精确一致性函数：噪声小时接近恒等映射，噪声增大后变成在三个模式处有平台的阶梯。右图在最大噪声级上比较两个函数：端点映射是跨越整个数据范围的阶梯，去噪器是一条贴近数据均值的平缓直线](../assets/book15-consistency-function.png)

**手算一遍。** 仍取数据 $`\mathcal N(0,1)`$，并让 $`\bar\sigma_{\min}\to0`$。轨迹是 $`x\propto\sqrt{1+\bar\sigma^2}`$，所以 $`f^*(x,\bar\sigma)=x/\sqrt{1+\bar\sigma^2}`$，而 $`D(x,\bar\sigma)=x/(1+\bar\sigma^2)`$。沿 §2.2 那条过 $`(\bar\sigma,x)=(2,5)`$ 的轨迹：

| $`\bar\sigma`$ | 2 | 1 | 0.5 | 0 |
| --- | --- | --- | --- | --- |
| 轨迹上的点 $`x`$ | 5 | 3.162 | 2.5 | 2.236 |
| $`f^*(x,\bar\sigma)`$ | 2.236 | 2.236 | 2.236 | 2.236 |
| $`D(x,\bar\sigma)`$ | 1 | 1.581 | 2 | 2.236 |

$`f^*`$ 一路不变，$`D`$ 随着噪声变小才慢慢靠近端点。切向量也能核对：在 $`(2,5)`$ 处 $`\partial_{\bar\sigma}f^*=-x\bar\sigma/(1+\bar\sigma^2)^{3/2}=-0.894`$，$`J_xf^*\cdot\epsilon^*=0.447\times2=0.894`$，两项相消。

回到三成分混合。在 $`\bar\sigma_{\max}=10`$ 处，$`D`$ 的输出标准差只有 0.077，数据的标准差是 0.88。$`D`$ 是条件期望，平方损失回归 $`x_0`$ 就能学到；$`f^*`$ 没有直接的回归标签，§4 为它构造标签。

### 3.3 边界条件的参数化

沿用 08 章 §5 的 EDM 结构，把零点平移到 $`\bar\sigma_{\min}`$：

```math
f_\theta(x,\bar\sigma)=c_{\mathrm{skip}}(\bar\sigma)\,x+c_{\mathrm{out}}(\bar\sigma)\,F_\theta(x,\bar\sigma),\qquad
c_{\mathrm{skip}}=\frac{\sigma_{\mathrm{data}}^2}{(\bar\sigma-\bar\sigma_{\min})^2+\sigma_{\mathrm{data}}^2},\quad
c_{\mathrm{out}}=\frac{\sigma_{\mathrm{data}}\,(\bar\sigma-\bar\sigma_{\min})}{\sqrt{\sigma_{\mathrm{data}}^2+\bar\sigma^2}} .
```

于是 $`f_\theta(x,\bar\sigma_{\min})=x`$ 对任意参数成立。去掉边界条件，常数函数 $`f\equiv c`$ 让任何一致性损失为零：大家报同一个终点，但报的是错的。边界条件把答案钉在数据端，其余噪声级的答案都从这里传过去。

### 3.4 多步采样

论文 Algorithm 1：先 $`x\leftarrow f_\theta(x_{\bar\sigma_{\max}},\bar\sigma_{\max})`$，再对递减的 $`\tau`$ 重复

```math
\hat x_{\tau}=x+\sqrt{\tau^2-\bar\sigma_{\min}^2}\;z,\qquad x\leftarrow f_\theta(\hat x_\tau,\tau).
```

这里 $`z`$ 是新抽的标准高斯，$`\tau`$ 是中间噪声级。为什么这样加噪是对的：若 $`x\sim p_{\bar\sigma_{\min}}`$，它已经带有方差 $`\bar\sigma_{\min}^2`$ 的噪声，再补上 $`\tau^2-\bar\sigma_{\min}^2`$，总方差正好是 $`\tau^2`$，所以 $`\hat x_\tau\sim p_\tau`$，$`f^*`$ 再把它送回 $`p_{\bar\sigma_{\min}}`$。

多走几步有用，是因为从中等噪声出发的映射没有从纯噪声出发的那么陡，网络学得更准；第二步相当于用一个更可靠的映射重做最后一段。代价是每次加入新噪声，多步结果不再是初始噪声的确定函数，步数很多时误差也会反复累积。

**推导起点：** $`f`$ 沿轨迹为常数、在 $`\bar\sigma_{\min}`$ 处为恒等；对 $`\bar\sigma`$ 求全导数。

## 4. 训练一致性模型：CD 与 CT

**思路。** 端点没有标签，但有一处答案是已知的：在 $`\bar\sigma_{\min}`$ 处 $`f(x)=x`$。于是从那里往高噪声推：第 2 级抄第 1 级的答案，第 3 级抄第 2 级的……要抄答案，得先知道“我在同一条路上的下一个点是谁”。CD 问教师，CT 用数据和噪声自己造一个。

### 4.1 一致性蒸馏（CD）

节点 $`\bar\sigma_1=\bar\sigma_{\min}\lt\cdots\lt\bar\sigma_{N+1}=\bar\sigma_{\max}`$。取 $`x_{n+1}=x_0+\bar\sigma_{n+1}\epsilon`$，用冻结教师走一步 Euler 得到同一条轨迹上的低一级点

```math
\hat x_n=x_{n+1}+(\bar\sigma_n-\bar\sigma_{n+1})\,\epsilon_\phi(x_{n+1},\bar\sigma_{n+1}),\qquad
\mathcal L_{\mathrm{CD}}=\mathbb E\Big[\lambda(\bar\sigma_n)\;d\big(f_\theta(x_{n+1},\bar\sigma_{n+1}),\ f_{\theta^-}(\hat x_n,\bar\sigma_n)\big)\Big].
```

$`\theta^-`$ 是不回传梯度的目标网络（$`\theta`$ 的滑动平均或停止梯度副本）。$`d`$ 是距离函数（平方距离、LPIPS 等），$`\lambda`$ 是损失权重。从边界往上归纳：损失为零时第 2 级等于“教师走一步”，第 3 级等于“教师走一步，再查第 2 级的答案”，也就是教师走两步……**CD 的最优解就是教师用这套网格走完全程的映射**，与 $`f^*`$ 的差是求解器的全局离散误差 $`O(\Delta^p)`$（论文定理 1）。

### 4.2 一致性训练（CT）：不要教师

教师只用来提供一个方向。能不能从训练数据里直接拿到这个方向？

Tweedie 公式（04 章）给出 $`\epsilon^*(x,\bar\sigma)=\mathbb E[(x-x_0)/\bar\sigma\mid x]=\mathbb E[\epsilon\mid x]`$。也就是说，精确的 ODE 方向是“加进去的噪声”的条件平均。单个样本的 $`\epsilon`$ 平均起来是对的，只是有噪声。用它代替 Euler 步里的 $`\epsilon_\phi`$：

```math
\tilde x_n=x_{n+1}+(\bar\sigma_n-\bar\sigma_{n+1})\,\epsilon=x_0+\bar\sigma_n\,\epsilon ,\qquad
\mathcal L_{\mathrm{CT}}=\mathbb E\Big[\lambda(\bar\sigma_n)\;d\big(f_\theta(x_0+\bar\sigma_{n+1}\epsilon,\bar\sigma_{n+1}),\ f_{\theta^-}(x_0+\bar\sigma_n\epsilon,\bar\sigma_n)\big)\Big].
```

结果很简洁：**拿同一对 $`(x_0,\epsilon)`$，加两种相邻强度的噪声，要求网络报出相同的端点。**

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

**想知道什么：** 同一对 $`(x_0,\epsilon)`$ 造出的两个点一般不在同一条 ODE 轨迹上（条件直线会交叉，07 章 §3.5）。用它们配对，学到的函数差多少？

给定 $`x_{n+1}`$，CT 的配对点 $`\tilde x_n`$ 是随机的，CD 的配对点 $`\hat x_n`$（用精确教师）是确定的。两式相减，再把 $`\epsilon=(x_{n+1}-x_0)/\bar\sigma_{n+1}`$ 与 $`\epsilon^*=(x_{n+1}-\mathbb E[x_0\mid x_{n+1}])/\bar\sigma_{n+1}`$ 代入：

```math
\tilde x_n-\hat x_n=\frac{\Delta_n}{\bar\sigma_{n+1}}\big(x_0-\mathbb E[x_0\mid x_{n+1}]\big),\qquad \Delta_n=\bar\sigma_{n+1}-\bar\sigma_n .
```

右边的条件期望是零，所以 CT 的配对点平均起来落在 Euler 点上。平方损失的最优预测是目标的条件均值，所以

```math
\text{CD：}\ f(x_{n+1})=f^-\big(\mathbb E[\tilde x_n\mid x_{n+1}]\big),\qquad
\text{CT：}\ f(x_{n+1})=\mathbb E\big[f^-(\tilde x_n)\mid x_{n+1}\big].
```

（$`f^-`$ 是下一级的函数。）CD 先平均再过函数，CT 先过函数再平均。函数是直线时两者相同，函数弯时不同。一个数字例子：$`f^-(y)=y^2`$，$`\bar\sigma`$ 从 1 降到 0.5，当前点 $`x_{n+1}=0`$，$`x_0=\pm1`$ 各占一半。CT 的配对点是 $`\pm0.5`$，目标平均为 $`0.25`$；CD 的配对点是 0，目标是 0。偏差是 0.25。

一般情形做二阶 Taylor 展开（一阶项期望为零）：

```math
\mathbb E\big[f^-(\tilde x_n)\mid x_{n+1}\big]-f^-(\hat x_n)\approx\frac12\,\partial_x^2f^-(\hat x_n)\cdot\Big(\frac{\Delta_n}{\bar\sigma_{n+1}}\Big)^2\mathrm{Var}[x_0\mid x_{n+1}] .
```

代入上面的例子：$`\tfrac12\cdot2\cdot(0.5/1)^2\cdot1=0.25`$，吻合。

每级偏差 $`O(\Delta^2)`$，共 $`O(1/\Delta)`$ 级，累积成 **$`O(\Delta)`$ 的偏差**，网格加密时消失。论文的定理 2 从损失的角度说同一件事：$`\mathcal L_{\mathrm{CD}}=\mathcal L_{\mathrm{CT}}+o(\Delta)`$。

**直觉：** 每一级都对下一级的函数做一次小范围的加权平均，相当于模糊一次。$`N`$ 级下来，每级模糊方差 $`\propto1/N^2`$，总方差 $`\propto1/N`$，模糊宽度 $`\propto N^{-1/2}`$。$`f^*`$ 光滑的地方，误差正比于方差，即 $`O(1/N)`$；在模式分界处 $`f^*`$ 近似阶跃，误差集中在宽度 $`O(N^{-1/2})`$ 的一条带里，平均误差由它主导，所以下图里 CT 的斜率约为 $`-1/2`$。

![左图从同一个起点出发：教师的一步 Euler 落在精确轨迹附近；CT 的 400 个配对点在同一噪声级上散成两团，它们的均值与 Euler 点重合。中图画出 CT 损失在 16、128、1024 级网格上的最优解：16 级时阶梯被明显抹平，1024 级时接近精确端点映射。右图在双对数坐标下画出最优解的误差随网格级数的变化：CD 沿斜率负一下降，CT 沿斜率约负二分之一下降](../assets/book15-ct-bias.png)

图中没有神经网络，是在网格上直接算出的损失最优解（`scripts/figures/book15_figures.py`）：

| 网格级数 $`N`$ | 16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- |
| CD（Euler 教师）最优解的误差 | 0.051 | 0.013 | 0.0031 | 0.0008 |
| CT 最优解的误差 | 0.149 | 0.079 | 0.036 | 0.016 |

### 4.4 设计取舍

**级数 $`N`$ 是一对矛盾。** §4.3 说 $`N`$ 大偏差小。那为什么不一开始就取很大的 $`N`$？两个原因。

*信号传得慢。* 只有第 1 级的答案来自数据，其余每级都在抄下一级当前的（还没学好的）输出。真实信息要逐级传上去，级数越多传得越慢。强化学习里有同样的现象：单步时序差分把远处的回报一步一步往回传，走得慢；多步回报一次跨很远，传得快。

*信噪比低。* 两级之间的残差是 $`f_\theta(x_{n+1})-f_{\theta^-}(\tilde x_n)`$，学习信号和噪声都随间隔 $`\Delta`$ 缩小，可以比较的是“噪声 / 间隔”。在 §1.2 的混合上，代入精确的 $`f^*`$（此时几乎没有要学的信号，残差基本是噪声），取 $`\bar\sigma_{n+1}=1`$：

| 间隔 $`\Delta`$ | 0.9 | 0.6 | 0.3 | 0.1 | 0.03 |
| --- | --- | --- | --- | --- | --- |
| 残差的均方根 / $`\Delta`$ | 0.73 | 0.79 | 0.87 | 1.14 | 1.61 |

（20 万对样本，`scripts/figures/book15_snippets.py`。）间隔大时，$`\tilde x_n`$ 已经接近干净数据，目标的噪声被数据本身的范围封顶；间隔小时，$`f^*`$ 在模式分界处的陡坡把 $`\epsilon`$ 的噪声原样放大。所以实践都是**先粗后细**：训练初期 $`N`$ 小，学得快；后期 $`N`$ 大，消除偏差。

**iCT 的五处改动（2023-10）。** 原始 CT 的质量明显不如 CD。iCT 逐项检查后给出一套能直接从数据训练的配方：

| 改动 | 为什么 |
| --- | --- |
| 目标网络不用滑动平均，取 $`\theta^-=\mathrm{sg}(\theta)`$（停止梯度的当前参数） | 见下面的推导 |
| 距离从 LPIPS 换成 Pseudo-Huber：$`d(a,b)=\sqrt{\Vert a-b\Vert^2+c^2}-c`$ | LPIPS 的特征网络在 ImageNet 上预训练，会让 FID 偏乐观；Pseudo-Huber 的梯度是 $`(a-b)/\sqrt{\Vert a-b\Vert^2+c^2}`$，残差大时长度封顶为 1，离群样本不会主导更新 |
| 权重 $`\lambda(\bar\sigma_n)=1/(\bar\sigma_{n+1}-\bar\sigma_n)`$ | 残差本身正比于间隔，除掉它各级才可比；这也正是 §5.1 取极限时要除的那个 $`\Delta`$ |
| 噪声级按离散化的对数正态分布抽样 | 与 EDM 同理（08 章 §7）：把训练集中在中等噪声 |
| $`N`$ 每隔固定迭代数翻倍 | 上面的“先粗后细” |

*为什么滑动平均是错的。* 在相邻两级上把残差拆成两部分：

```math
f_\theta(x_{\bar\sigma},\bar\sigma)-f_{\theta^-}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)
=\underbrace{f_\theta(x_{\bar\sigma},\bar\sigma)-f_{\theta^-}(x_{\bar\sigma},\bar\sigma)}_{\text{新旧参数之差，不随 }\Delta\text{ 变小}}
+\underbrace{f_{\theta^-}(x_{\bar\sigma},\bar\sigma)-f_{\theta^-}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)}_{\approx\,\Delta\cdot\text{切向量，真正的学习信号}} .
```

这里只是加减同一项 $`f_{\theta^-}(x_{\bar\sigma},\bar\sigma)`$。$`\Delta\to0`$ 时第二项消失，第一项还在：网络只是被拉回过去的自己。取 $`\theta^-=\theta`$，第一项恒为零，剩下的才是一致性条件。

iCT 报告 CIFAR-10 与 ImageNet 64×64 的一步 FID 为 2.51 与 3.25；原始论文的 CD 是 3.55 与 6.20。

**LCM（2023-10）：搬到文生图。** 潜空间一致性模型（latent consistency model）对 Stable Diffusion 做 CD，解决两个实际问题。

- *引导。* 文生图离不开 classifier-free guidance（10 章）：每步用 $`\epsilon_\varnothing+\omega(\epsilon_c-\epsilon_\varnothing)`$ 代替条件预测 $`\epsilon_c`$，$`\omega`$ 是引导强度。引导后的方向仍然定义了一个 ODE（论文称 augmented PF-ODE），它有自己的轨迹和端点。LCM 让教师沿这个 ODE 走，学生把 $`\omega`$ 当作额外输入 $`f_\theta(x,\bar\sigma,c,\omega)`$。引导与步数在一个阶段里一起蒸馏，采样时不再需要两个分支。此前 Meng et al.（2022，[2210.03142](https://arxiv.org/abs/2210.03142)）分两阶段做：先把两个分支蒸成一个，再渐进蒸馏。
- *跳步。* Stable Diffusion 的教师有 1000 个离散时刻，相邻两级几乎一样，信号太弱。LCM 让教师一次跨 $`k`$ 个时刻（论文取 $`k=20`$），这就是上面“$`N`$ 不能太大”的同一个道理。

论文报告用约 32 个 A100 小时蒸馏出 768×768、2–4 步可用的模型。

**推导起点：** CD 是“先平均再过函数”，CT 是“先过函数再平均”；对 $`f^-`$ 做二阶 Taylor 展开。

## 5. 连续时间一致性模型

离散网格带来偏差，也带来一套要调的 $`N`$ 日程。直接让间隔趋于零会怎样？

### 5.1 推导：$`\Delta\to0`$ 的极限

**想要什么：** 一个不含网格、可以直接写进代码的训练目标。做法是看离散损失的**梯度**除以 $`\Delta`$ 后收敛到什么。

取平方距离、目标网络为停止梯度的 $`\theta`$，相邻两级为 $`\bar\sigma`$ 与 $`\bar\sigma-\Delta`$：

```math
\nabla_\theta\,\mathbb E\big\Vert f_\theta(x_{\bar\sigma},\bar\sigma)-f_{\theta^-}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)\big\Vert^2
=2\,\mathbb E\Big[\big(\partial_\theta f_\theta\big)^{\!\top}\big(f_{\theta}(x_{\bar\sigma},\bar\sigma)-f_{\theta}(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)\big)\Big].
```

这一步只用到平方的求导法则：$`f_{\theta^-}`$ 不参与求导，数值上等于 $`f_\theta`$。配对点满足 $`x_{\bar\sigma-\Delta}=x_{\bar\sigma}-\Delta\cdot\dot x+O(\Delta^2)`$（CD 的 $`\dot x`$ 是教师的 $`\epsilon_\phi`$，CT 恰好是 $`\epsilon`$）。一阶 Taylor 展开：

```math
f_\theta(x_{\bar\sigma},\bar\sigma)-f_\theta(x_{\bar\sigma-\Delta},\bar\sigma-\Delta)=\Delta\,\big(\partial_{\bar\sigma}f_\theta+J_xf_\theta\cdot\dot x\big)+O(\Delta^2)=\Delta\,\frac{\mathrm df_\theta}{\mathrm d\bar\sigma}+O(\Delta^2).
```

两边除以 $`2\Delta`$ 取极限：

```math
\boxed{\ \lim_{\Delta\to0}\frac{1}{2\Delta}\nabla_\theta\mathcal L_\Delta=\nabla_\theta\,\mathbb E\Big[f_\theta(x_{\bar\sigma},\bar\sigma)^{\!\top}\,\frac{\mathrm df_{\theta^-}}{\mathrm d\bar\sigma}(x_{\bar\sigma},\bar\sigma)\Big]\ }
```

**直觉：** 对 $`f_\theta`$ 的输出来说，这个梯度就是切向量本身。梯度下降让 $`f_\theta`$ 朝切向量的反方向移动：沿着路往高噪声走一点，如果报出的终点增大了，就把高噪声处的输出压小一点，直到不再漂移。最优处切向量为零，正是 §3.1 的微分条件。损失的数值本身没有意义（可以为负），只有梯度有意义。

切向量是 $`f`$ 对两个输入 $`(x,\bar\sigma)`$ 的 Jacobian 乘以方向 $`(\dot x,1)`$。这种“Jacobian 乘一个向量”叫 JVP（Jacobian-vector product），前向模式自动微分一次就能算出，不需要写出整个 Jacobian：

```python
f = lambda x, s: c_skip(s) * x + c_out(s) * F(x, s)
xdot = eps_teacher(x, s)            # CD：教师给出的 dx/dsbar；CT 改成 xdot = eps
out, tangent = torch.func.jvp(f, (x, s), (xdot, torch.ones_like(s)))     # df/dsbar
loss = (weight * out * tangent.detach()).mean()
```

### 5.2 连续时间的 CT 没有偏差

§4.3 的偏差来自“函数是弯的，期望穿不进去”。取极限后，方向 $`\dot x`$ 只在 $`J_xf\cdot\dot x`$ 里出现一次，而且是线性的。给定 $`x`$ 时 $`J_xf`$ 是常量，条件期望可以穿进去：

```math
\mathbb E\big[\partial_{\bar\sigma}f+J_xf\cdot\epsilon\ \big|\ x\big]=\partial_{\bar\sigma}f+J_xf\cdot\epsilon^* .
```

所以条件方向算出的梯度在期望上等于精确 ODE 方向的梯度，只剩方差。高斯数据核对：边缘方向的切向量最大绝对值 $`7\times10^{-16}`$；条件方向单样本平均绝对值 0.46，与 $`x`$ 的相关系数 $`5\times10^{-4}`$（`scripts/figures/book15_snippets.py`）。

### 5.3 让它训得动：sCM

连续时间目标在原始论文的附录里就有，但直接训练很不稳定。sCM（Lu & Song，2024）做了两件事：换一套让公式变短的坐标，再逐项找出切向量里会爆炸的部分。

**第一步：TrigFlow 坐标。** 用一个角度 $`\psi\in[0,\pi/2]`$ 代替时间（论文写作 $`t`$），噪声的标准差取成与数据相同：

```math
x_\psi=\cos\psi\;x_0+\sin\psi\;n,\qquad n=\sigma_{\mathrm{data}}\,\epsilon .
```

$`\psi=0`$ 是数据，$`\psi=\pi/2`$ 是噪声。因为 $`\cos^2\psi+\sin^2\psi=1`$，$`x_\psi`$ 在每个时刻的标准差都是 $`\sigma_{\mathrm{data}}`$，网络输入不用再缩放。对 $`\psi`$ 求导得到条件速度

```math
\dot x_\psi=-\sin\psi\;x_0+\cos\psi\;n .
```

$`(x_\psi,\dot x_\psi)`$ 是 $`(x_0,n)`$ 旋转 $`\psi`$ 角的结果，转回去就能解出数据：$`\cos\psi\,x_\psi-\sin\psi\,\dot x_\psi=(\cos^2\psi+\sin^2\psi)\,x_0+(\cos\psi\sin\psi-\sin\psi\cos\psi)\,n=x_0`$。

让网络预测速度，$`\sigma_{\mathrm{data}}F_\theta(x_\psi/\sigma_{\mathrm{data}},\psi)\approx\dot x_\psi`$（这就是 08 章的 $`v`$ 预测，相差一个符号），上式变成

```math
\boxed{\ f_\theta(x_\psi,\psi)=\cos\psi\;x_\psi-\sin\psi\;\sigma_{\mathrm{data}}F_\theta\!\left(\frac{x_\psi}{\sigma_{\mathrm{data}}},\psi\right)\ }
```

同一个公式有两种读法：$`F_\theta`$ 用平方损失回归 $`\dot x_\psi`$，它就是去噪器 $`D`$；$`F_\theta`$ 用一致性目标训练，它就是端点映射。$`\psi=0`$ 时 $`f_\theta=x`$，边界条件自动满足。所以可以拿预训练扩散模型的参数直接当初始值。

**它与 EDM 是同一套系数。** $`x_\psi/\cos\psi=x_0+\sigma_{\mathrm{data}}\tan\psi\;\epsilon`$，所以 $`\bar\sigma=\sigma_{\mathrm{data}}\tan\psi`$。代入 EDM 的 $`c_{\mathrm{skip}}=\sigma_{\mathrm{data}}^2/(\bar\sigma^2+\sigma_{\mathrm{data}}^2)=\cos^2\psi`$ 与 $`c_{\mathrm{out}}=\sigma_{\mathrm{data}}\bar\sigma/\sqrt{\bar\sigma^2+\sigma_{\mathrm{data}}^2}=\sigma_{\mathrm{data}}\sin\psi`$，再把输入换回 $`x_\psi`$（$`\cos^2\psi\cdot x_\psi/\cos\psi=\cos\psi\,x_\psi`$），就是方框里的式子，$`F`$ 的符号约定相反。三个分式变成了两个三角函数。

**第二步：展开切向量。** 我们要看清哪一项会出问题。对方框逐项求全导数，乘积法则给出四项：

```math
\frac{\mathrm df_\theta}{\mathrm d\psi}
=-\sin\psi\,x_\psi+\cos\psi\,\dot x_\psi-\cos\psi\,\sigma_{\mathrm{data}}F_\theta-\sin\psi\,\sigma_{\mathrm{data}}\frac{\mathrm dF_\theta}{\mathrm d\psi}
=\underbrace{-\cos\psi\,\big(\sigma_{\mathrm{data}}F_\theta-\dot x_\psi\big)}_{\text{(a) 速度回归的残差}}
\;\underbrace{-\,\sin\psi\,\Big(x_\psi+\sigma_{\mathrm{data}}\frac{\mathrm dF_\theta}{\mathrm d\psi}\Big)}_{\text{(b) 一致性修正}} .
```

(a) 就是普通扩散训练的误差，很温和。(b) 含有网络自己的导数 $`\mathrm dF_\theta/\mathrm d\psi=J_xF_\theta\cdot\dot x_\psi+\partial_\psi F_\theta`$，不稳定都来自这里。

**第三步：对症处理。**

| 问题 | 处理 |
| --- | --- |
| 时间输入若用 EDM 的 $`c_{\mathrm{noise}}=\tfrac14\ln\bar\sigma=\tfrac14\ln(\sigma_{\mathrm{data}}\tan\psi)`$，链式法则带出因子 $`\tfrac{\mathrm d}{\mathrm d\psi}\ln\tan\psi=\tfrac1{\sin\psi\cos\psi}`$，乘上 (b) 前面的 $`\sin\psi`$ 还剩 $`1/\cos\psi`$，在纯噪声端发散 | 直接用 $`c_{\mathrm{noise}}=\psi`$ |
| 时间嵌入的频率太高时，$`\partial_\psi F_\theta`$ 被频率放大 | 换成低频的位置嵌入；自适应归一化层也加上归一化 |
| (b) 在训练初期很大 | 给 (b) 乘系数 $`r`$，在前 1 万次迭代从 0 升到 1（tangent warmup） |
| 不同样本的切向量长度相差悬殊 | 归一化 $`g\leftarrow g/(\Vert g\Vert+c)`$，$`c=0.1`$（tangent normalization） |

$`r`$ 的作用值得看一眼：$`r=0`$ 时只剩 (a)，就是继续做扩散训练；$`r=1`$ 时是完整的一致性目标。所以 warmup 是从“预测方向”平滑过渡到“预测终点”。

**写成普通回归。** §5.1 的梯度可以改写成平方损失。$`\partial_\theta f_\theta=-\sin\psi\,\sigma_{\mathrm{data}}\,\partial_\theta F_\theta`$，配上权重 $`1/(\sigma_{\mathrm{data}}\tan\psi)`$，梯度变成 $`\mathbb E[(\partial_\theta F_\theta)^{\top}(-g)]`$，其中 $`g=\cos\psi\,\mathrm df_{\theta^-}/\mathrm d\psi`$。它恰好是下面这个损失的梯度的一半：

```math
\mathcal L_{\mathrm{sCM}}=\mathbb E\big\Vert F_\theta-\big(F_{\theta^-}+g\big)\big\Vert^2 .
```

目标是“当前输出加上一个修正”。对它再套自适应权重和归一化就与普通训练没有区别。教师版本（sCD）的 $`\dot x_\psi`$ 用冻结的扩散模型给出，无教师版本（sCT）用条件速度。论文把它放大到 15 亿参数，两步采样在 CIFAR-10、ImageNet 64×64、ImageNet 512×512 上的 FID 为 2.06、1.48、1.88。

**推导起点：** 离散损失的梯度除以 $`2\Delta`$ 取极限；在 TrigFlow 坐标里展开 $`\tfrac{\mathrm d}{\mathrm d\psi}(\cos\psi\,x_\psi-\sin\psi\,\sigma_{\mathrm{data}}F)`$。

## 6. Reflow 拉直之后的少步生成

**本节坐标：** 流时间 $`t`$（07 章），$`t=0`$ 是噪声，$`x_t=tx+(1-t)\epsilon`$，速度 $`v=\mathrm dx/\mathrm dt`$。

### 6.1 一步生成就是在 $`t=0`$ 处做一次回归

最直接的想法：让网络从噪声一步预测位移，$`x\approx\epsilon+v_\theta(\epsilon,0)`$，用平方损失回归 $`x-\epsilon`$。能不能成，完全取决于噪声和数据怎么配对。

- **随机配对。** $`\epsilon`$ 与 $`x`$ 独立。平方损失的最优解是条件均值 $`\mathbb E[x-\epsilon\mid\epsilon]=\mathbb E[x]-\epsilon`$，一步输出 $`\mathbb E[x]`$：所有噪声都落到数据均值上。
- **ODE 配对。** 先用训练好的模型从 $`z_0`$ 解 ODE 得到 $`z_1`$，用 $`(z_0,z_1)`$ 配对。此时 $`z_1`$ 是 $`z_0`$ 的确定函数，条件均值就是它自己，$`\mathbb E[z_1-z_0\mid z_0]=z_1-z_0`$，最优解一步精确到达。

所以**蒸馏的本质是换掉配对**：教师的作用是把“一个噪声对应很多数据”变成“一个噪声对应一个数据”。损失为

```math
\mathcal L_{\mathrm{distill}}=\mathbb E_{z_0}\big\Vert z_0+v_\theta(z_0,0)-z_1\big\Vert^2 .
```

### 6.2 为什么先 reflow 再蒸馏

直接对第一轮模型做上面的蒸馏，理论上可行，实际上难：网络在 $`t=0`$ 处原来输出的是 $`\mathbb E[x]-z_0`$，要改成一个很陡的函数，等于从头学起。

07 章 §6 的 reflow 正好补上这一步。复述一下：把 ODE 配对 $`(z_0,z_1)`$ 连成直线，**在所有时刻 $`t`$ 上**重新训练速度场。直度

```math
\mathrm{Str}=\int_0^1\mathbb E\big\Vert(z_1-z_0)-v_t(z_t)\big\Vert^2\,\mathrm dt
```

衡量瞬时速度偏离整段位移多少。直线互不交叉时，新速度场满足 $`v_t(z_t)=z_1-z_0`$，$`\mathrm{Str}=0`$，$`t=0`$ 处的瞬时速度已经等于整段位移，一步 Euler 就是精确解。

**手算一遍。** 数据 $`\mathcal N(2,0.5^2)`$，噪声取 $`z_0=1`$。07 章 §3.6 推出精确的 ODE 终点是 $`z_1=2+0.5z_0=2.5`$。

| 模型 | $`t=0`$ 处的速度 | 一步 Euler |
| --- | --- | --- |
| 第一轮（独立配对） | $`v_0(z_0)=2-z_0=1`$ | $`2.0`$，数据均值 |
| reflow 之后 | 直线 $`x_t=(1-t)z_0+t(2+0.5z_0)`$ 的速度 $`2-0.5z_0=1.5`$ | $`2.5`$，精确 |

第二行为什么成立：$`x_t=(1-0.5t)z_0+2t`$，系数 $`1-0.5t`$ 在 $`[0,1]`$ 上为正，所以同一时刻不同的 $`z_0`$ 不会撞到一起，每个位置只有一条直线经过，条件均值就是这条直线自己的速度。

对比损失会发现，reflow 的损失在 $`t=0`$ 处与 $`\mathcal L_{\mathrm{distill}}`$ 完全相同。区别在于 reflow 训练全部时刻，得到的仍是一个可以走任意步数的速度场；蒸馏把全部力气集中在 $`t=0`$ 这一个时刻，从此只能走一步。两者是接力关系：**reflow 把模型带到一步附近，蒸馏补上最后的误差。**

### 6.3 在一维混合上看接力

在 §1.2 的混合上实测。1-RF 是普通 flow matching，2-RF 是用 1-RF 的 100 步 ODE 生成 10 万对样本、再训练一次的结果；三次训练同为 3000 次更新：

| 与精确端点映射的平均误差 | 1 步 | 2 步 | 4 步 | 100 步 | 直度 $`\mathrm{Str}`$ |
| --- | --- | --- | --- | --- | --- |
| 1-RF | 0.818 | 0.408 | 0.170 | 0.018 | 0.413 |
| 2-RF（reflow 一次） | 0.025 | 0.021 | 0.019 | 0.019 | 0.0001 |

再从两者出发做一步蒸馏，看误差随更新次数怎样下降：

| 蒸馏的更新次数 | 0 | 100 | 1000 | 3000 |
| --- | --- | --- | --- | --- |
| 从 1-RF 出发 | 0.818 | 0.099 | 0.027 | 0.019 |
| 从 2-RF 出发 | 0.025 | 0.026 | 0.021 | 0.019 |

（2 万个起点；`scripts/figures/book15_students.py`，单线程 CPU。）三点观察：

- reflow 一次，$`\mathrm{Str}`$ 从 0.413 降到接近 0，一步误差从 0.818 降到 0.025。一维上 reflow 一次就到不动点（07 章 §6.3），所以效果特别干净。
- 从 2-RF 出发，蒸馏几乎一开始就在终点附近；从 1-RF 出发要重新学出整个阶梯。
- 蒸馏的极限是 0.019，正好是 1-RF 用 100 步 ODE 的误差 0.018 左右：学生学的是教师的配对，教师的误差是地板。

这个玩具问题里，直接蒸馏多训练一会儿也能追上，因为一维映射只有两处陡坡。图像上的映射复杂得多，有限的训练预算补不上起点的差距；下面 InstaFlow 的结论就是 reflow 之后再蒸馏明显更好。

### 6.4 InstaFlow（2023-09）

InstaFlow 把这条路用在 Stable Diffusion 上，三步：

1. 用 Stable Diffusion 带引导的多步采样生成（噪声，文本，图像）三元组。
2. 在这些配对上做文本条件 reflow，$`\mathbb E\Vert(z_1-z_0)-v_\theta(z_t,t\mid c)\Vert^2`$，得到 2-Rectified Flow。
3. 从 2-Rectified Flow 出发做一步蒸馏，距离用感知损失 LPIPS，容许像素级的小偏移。

论文报告 0.9B 的一步模型在 COCO 2017-5k 上 FID 23.3，在 A100 上生成一张 512×512 图约 0.09 秒，训练共约 199 个 A100 天；同一评测里渐进蒸馏的一步结果是 37.2。论文把提升归因于 reflow 改善了噪声与图像的配对。

**代价：** 要离线生成大量配对，教师的缺陷（包括引导带来的过饱和）原样写进训练数据，之后的学生无法超过它。

**推导起点：** 平方损失回归条件均值；配对确定时条件均值就是标签本身。

## 7. 平均速度与 MeanFlow

**本节坐标：** 扩散时间 $`u`$，直线路径 $`x_u=(1-u)x_0+u\epsilon`$，$`u=0`$ 是数据、$`u=1`$ 是噪声。速度沿 $`u`$ 增大的方向：

```math
w_u(x)=\frac{\mathrm dx_u}{\mathrm du}=\mathbb E[\epsilon-x_0\mid x_u=x].
```

它是 07 章速度的相反数。生成时从 $`u=1`$ 往回走。MeanFlow 论文把 $`u`$ 写作 $`t`$，$`w`$ 写作 $`v`$，$`\bar w`$ 写作 $`u`$。

### 7.1 想法：直接学平均速度

Euler 走大步会错，因为它用起点的**瞬时速度**代替整段路的**平均速度**。开车一小时走了多远，要看平均时速，不看出发那一刻的表盘。那就让网络直接学平均速度。

取两个时刻 $`r\lt u`$，在经过 $`(x_u,u)`$ 的 ODE 轨迹上定义

```math
\bar w(x_u,r,u)=\frac{1}{u-r}\int_r^uw_s(x_s)\,\mathrm ds=\frac{x_u-x_r}{u-r}.
```

第二个等号是因为位移等于速度的积分。于是从 $`u`$ 跳到 $`r`$ 只需一次网络调用，没有离散误差：

```math
x_r=x_u-(u-r)\,\bar w(x_u,r,u).
```

取 $`u=1,r=0`$ 就是一步生成：$`x_0=\epsilon-\bar w(\epsilon,0,1)`$。

### 7.2 推导：MeanFlow 恒等式

**想要什么：** $`\bar w`$ 的定义里有沿轨迹的积分，训练时算不起。我们要把积分换成导数，得到一个只涉及当前点的关系式。

第一步，把定义两边乘以 $`u-r`$，去掉分母：

```math
(u-r)\,\bar w(x_u,r,u)=\int_r^uw_s(x_s)\,\mathrm ds .
```

第二步，固定 $`r`$，让 $`u`$ 沿轨迹移动，两边对 $`u`$ 求全导数。左边用乘积法则，右边用微积分基本定理（对积分上限求导，得到被积函数在上限处的值）：

```math
\bar w(x_u,r,u)+(u-r)\,\frac{\mathrm d}{\mathrm du}\bar w(x_u,r,u)=w_u(x_u).
```

第三步，移项：

```math
\boxed{\ \bar w(x_u,r,u)=w_u(x_u)-(u-r)\,\frac{\mathrm d}{\mathrm du}\bar w(x_u,r,u)\ }
```

第四步，展开全导数。$`u`$ 增加时，$`\bar w`$ 的三个输入里 $`x_u`$ 以速度 $`w_u`$ 移动，$`r`$ 不动，$`u`$ 以速度 1 变化：

```math
\frac{\mathrm d}{\mathrm du}\bar w=J_x\bar w\cdot w_u+\partial_r\bar w\cdot0+\partial_u\bar w\cdot1 .
```

这是 $`\bar w`$ 的 Jacobian 乘以切方向 $`(w_u,0,1)`$，即一次 JVP。

**直觉：** 平均速度 = 瞬时速度 − 修正。若平均速度沿路不变（路是直的），修正为零，平均就等于瞬时；路越弯、区间越长，修正越大。

**反过来也成立。** 如果一个函数 $`h(x,r,u)`$ 满足恒等式，那么沿轨迹 $`\tfrac{\mathrm d}{\mathrm du}[(u-r)h]=w_u`$，积分得 $`(u-r)h=\int_r^uw_s\,\mathrm ds+C`$。令 $`u\to r`$，只要 $`h`$ 有界，左边趋于零，所以 $`C=0`$，$`h`$ 就是平均速度。连续的网络自动有界，因此 MeanFlow **不需要另设边界条件**：因子 $`u-r`$ 已经把“走零长度就停在原地”写进了公式。

![左图：从噪声一步到数据，用平均速度得到三段阶梯状的精确映射，用瞬时速度走一步 Euler 则对所有噪声输出同一个均值。中图：固定 u 等于 1，r 越接近 1，平均速度越接近瞬时速度的直线；r 越小，曲线在模式分界处出现越陡的跳变。右图：沿一条轨迹，瞬时速度大幅起伏，平均速度平缓得多，用恒等式右边数值微分算出的曲线与平均速度完全重合](../assets/book15-meanflow.png)

图中全部是 §1.2 混合的精确解，没有训练网络。中图说明了两时间输入的意义：$`r`$ 从 $`u`$ 滑到 0，网络要学的函数从容易的瞬时速度连续变成困难的端点映射。

### 7.3 手算一遍

数据 $`\mathcal N(2,0.5^2)`$（与 §6.2 相同），取 $`u=1`$、$`r=0`$、起点 $`x=\epsilon=1`$。记 $`x_u`$ 的均值 $`a_u=2(1-u)`$、方差 $`q_u=0.25(1-u)^2+u^2`$。精确轨迹保持标准化坐标不变（07 章 §3.6），$`x_r=a_r+\sqrt{q_r/q_u}\,(x_u-a_u)`$，取 $`r=0`$ 得

```math
\bar w(x,0,u)=\frac1u\Big[x-2-\frac{0.5\,(x-a_u)}{\sqrt{q_u}}\Big].
```

逐个代入 $`u=1`$、$`x=1`$（此时 $`a_1=0`$，$`q_1=1`$，$`a_1'=-2`$，$`q_1'=2`$）：

- 瞬时速度：$`w_1(x)=\mathbb E[\epsilon-x_0\mid\epsilon=1]=1-2=-1`$。
- 平均速度：$`\bar w=1-2-0.5=-1.5`$。
- $`\partial_x\bar w=1-0.5=0.5`$。
- $`\partial_u\bar w`$：方括号对 $`u`$ 的导数是 $`\tfrac{0.5\,a_u'}{\sqrt{q_u}}+\tfrac{0.5(x-a_u)q_u'}{2q_u^{3/2}}=-1+0.5=-0.5`$；$`1/u`$ 的导数带来 $`-(-1.5)=1.5`$；合计 $`1.0`$。
- 全导数：$`0.5\times(-1)+1.0=0.5`$。

恒等式右边是 $`-1-(1-0)\times0.5=-1.5`$，与平均速度一致。用它走一步，$`x_0=1-(-1.5)=2.5`$，等于精确终点 $`2+0.5\times1`$；瞬时速度走一步得 $`1-(-1)=2`$，数据均值。

### 7.4 训练目标

恒等式右边还缺两样东西：真实的 $`\bar w`$ 和真实的 $`w_u`$。

- **$`\bar w`$ 用网络自己代替。** 目标里出现的 $`\bar w`$ 换成网络 $`\bar w_\theta`$，并停止梯度。这与一致性训练的自举相同，还省去了对 JVP 再做一次反向传播。
- **$`w_u`$ 用条件速度 $`\epsilon-x_0`$ 代替。** 目标对它是线性的，道理与 §5.2 一样。

于是

```math
\mathcal L_{\mathrm{MF}}=\mathbb E\Big\Vert\bar w_\theta(x_u,r,u)-\mathrm{sg}\big[\underbrace{(\epsilon-x_0)-(u-r)\big(J_x\bar w_\theta\cdot(\epsilon-x_0)+\partial_u\bar w_\theta\big)}_{\text{目标}}\big]\Big\Vert^2 .
```

验证无偏：给定 $`(x_u,r,u)`$ 时，$`J_x\bar w_\theta`$ 与 $`\partial_u\bar w_\theta`$ 是常量，把条件期望穿进去，$`\epsilon-x_0`$ 处处换成 $`w_u(x_u)`$，目标的条件均值就是恒等式的右边。平方损失回归条件均值，所以网络追的是正确的恒等式。

```python
wbar = lambda x, r, u: net(x, u, u - r)                      # 网络看到当前时刻与区间长度
x, w = (1 - u) * x0 + u * eps, eps - x0                      # 路径上的点；条件速度 dx/du
out, dwdu = torch.func.jvp(wbar, (x, r, u),
                           (w, torch.zeros_like(r), torch.ones_like(u)))   # 切方向 (w, 0, 1)
target = (w - (u - r) * dwdu).detach()                       # MeanFlow 恒等式右边
loss = ((out - target) ** 2).mean()

x_data = eps - wbar(eps, torch.zeros_like(u), torch.ones_like(u))          # 一步生成：u=1 -> r=0
```

**切方向容易写错。** 求导时固定的是 $`r`$，区间长度 $`h=u-r`$ 随 $`u`$ 一起增长。如果直接对 `net(x, u, h)` 做 JVP，切方向是 $`(w,1,1)`$，写成 $`(w,1,0)`$ 就在算另一个导数。在高斯例子上，正确的切方向让恒等式残差为 $`5\times10^{-16}`$，错误的切方向算出的导数最多偏离 3.6（`scripts/figures/book15_snippets.py`）。像上面那样先包一层 `wbar(x, r, u)`，自动微分会处理好链式法则。

**对角线样本。** 取 $`r=u`$ 时修正项消失，损失就是普通的 flow matching。训练时让一部分样本取 $`r=u`$：这部分目标不含自举，为网络提供可靠的瞬时速度，其余区间在它上面往外推。

### 7.5 目标的噪声有多大

无偏不等于好训。假设网络已经接近精确解，把目标里含条件速度的部分合并：

```math
\text{目标}=\big(I-(u-r)J_x\bar w\big)(\epsilon-x_0)-(u-r)\,\partial_u\bar w .
```

由 $`x_r=x_u-(u-r)\bar w(x_u,r,u)`$ 对 $`x_u`$ 求导，前面的矩阵恰好是**流映射自己的 Jacobian** $`\partial x_r/\partial x_u`$。所以

```math
\mathrm{Cov}[\text{目标}\mid x_u]=\frac{\partial x_r}{\partial x_u}\;\mathrm{Cov}[\epsilon-x_0\mid x_u]\;\frac{\partial x_r}{\partial x_u}^{\!\top}.
```

流映射越陡，目标越吵。高斯例子里它的斜率是 0.5，噪声反而缩小；三成分混合里，$`r=0`$ 的映射在模式分界处近乎垂直（上图左），那里的目标方差非常大。真实图像的数据分布有无数个这样的分界。这解释了几件事：为什么论文要用按误差大小降权的自适应权重，为什么需要对角线样本，以及为什么一步模型的训练比普通扩散更不稳定。

**引导。** 引导后的速度 $`\omega\,w_u(x\mid c)+(1-\omega)\,w_u(x)`$ 仍是一个速度场，也有自己的平均速度。MeanFlow 把它当作训练目标里的 $`w_u`$，采样时仍是一次网络调用。

**结果与后续。** 论文从头训练，在 ImageNet 256×256 上一步生成的 FID 为 3.43。后续的 improved MeanFlow（2025-12，[2512.02012](https://arxiv.org/abs/2512.02012)）把目标改写成对瞬时速度的回归，并把引导强度变成条件输入，一步 FID 降到 1.72。

### 7.6 一致性模型是 $`r=0`$ 的特例

取 $`r=0`$，定义端点映射 $`f(x,u)=x-u\,\bar w(x,0,u)`$。它沿轨迹的全导数为

```math
\frac{\mathrm d}{\mathrm du}f(x_u,u)=w_u-\bar w-u\,\frac{\mathrm d}{\mathrm du}\bar w .
```

令它为零，得到的正是 $`r=0`$ 的 MeanFlow 恒等式。所以“端点沿轨迹不变”与“平均速度恒等式”是同一句话；MeanFlow 多出来的是可以停在任意中间时刻 $`r`$。

这也带来采样上的差别：MeanFlow 走多步时每一步都沿 ODE 前进，不需要像 §3.4 那样重新加噪。

**推导起点：** $`(u-r)\bar w=\int_r^uw_s\,\mathrm ds`$，两边沿轨迹对 $`u`$ 求全导数。

## 8. Shortcut 模型

**本节坐标：** 流时间 $`t`$，从噪声 $`t=0`$ 走到数据 $`t=1`$，步长 $`d\gt0`$。

### 8.1 推导：$`d`$ 与 $`2d`$ 自洽

Shortcut 模型（Frans et al.，2024-10）学的也是平均速度，只是换了坐标和拼法。定义 $`s(x_t,t,d)`$ 为从 $`t`$ 出发走 $`d`$ 这么久的平均速度：

```math
x_{t+d}=x_t+d\;s(x_t,t,d).
```

与上一节的对应是 $`s(x,t,d)=-\bar w(x,\,r=1-t-d,\,u=1-t)`$。

**想要什么：** 一个不用 JVP、不用教师的训练目标。想法是走两段路，总位移等于两段位移之和。从 $`t`$ 走两个 $`d`$：

```math
x_{t+d}=x_t+d\,s(x_t,t,d),\qquad x_{t+2d}=x_{t+d}+d\,s(x_{t+d},t+d,d).
```

把第一式代入第二式，再与“一步走 $`2d`$”的定义 $`x_{t+2d}=x_t+2d\,s(x_t,t,2d)`$ 比较，消去 $`x_t`$、除以 $`2d`$：

```math
\boxed{\ s(x_t,t,2d)=\tfrac12\big[s(x_t,t,d)+s(x_{t+d},t+d,d)\big]\ }
```

**直觉：** 全程平均时速 = 两个半程（时间等长）平均时速的平均。

**手算一遍。** 仍是数据 $`\mathcal N(2,0.5^2)`$、噪声 1、$`d=0.5`$。中点 $`t=0.5`$ 处均值 1、标准差 $`\sqrt{0.0625+0.25}=0.559`$，轨迹经过 $`1.559`$，终点 $`2.5`$。两个半程的平均速度是 $`0.559/0.5=1.118`$ 与 $`(2.5-1.559)/0.5=1.882`$，平均为 $`1.5`$，等于整段的 $`(2.5-1)/1`$。

### 8.2 训练

恒等式只说大步等于小步的平均，还得有一个最小的步作根基。$`d\to0`$ 时平均速度就是瞬时速度，可以用 flow matching 学。于是一个 batch 分成两份：

```python
# 一份：d = 0，普通 flow matching，目标 x - eps
loss_fm = ((net(xt, t, 0 * t) - (x - eps)) ** 2).mean()
# 另一份：d 取 1/2, 1/4, ...，两小步教一大步
with torch.no_grad():
    s1 = ema(xt, t, d)
    s2 = ema(xt + d * s1, t + d, d)                 # 第二步从网络自己走到的点出发
    target = 0.5 * (s1 + s2)
loss_sc = ((net(xt, t, 2 * d) - target) ** 2).mean()
```

步长只取 $`1,\tfrac12,\tfrac14,\ldots`$ 这几档，所以从最小步到整步只要拼 $`\log_2`$ 那么多次。若最小步长是 $`1/128`$，就是 7 层。对比一致性训练，信息要传上百级，这里只传 7 级；代价是每一级的小步本身有误差（最小一档用瞬时速度代替平均速度），误差逐级累加。

**它就是在线的渐进蒸馏。** 把 §2 的“教师两步、学生一步”放进一个网络，用输入 $`d`$ 区分教师和学生，所有轮次同时训练，就得到 shortcut 模型。省去的是多轮训练的管理，付出的是一个网络要同时扮演所有步长。论文报告训练计算量只比基础扩散模型多约 16%，因为只有一部分样本需要自举目标。

采样时把想要的步长告诉网络：1 步用 $`d=1`$，4 步用 $`d=\tfrac14`$。

**推导起点：** 两段位移之和等于总位移，除以 $`2d`$。

## 9. 把它们放在一起

### 9.1 一张图统一：把一段路切成两段

所有方法都来自流映射的一条性质：先从 $`a`$ 走到 $`b`$ 再从 $`b`$ 走到 $`c`$，等于直接从 $`a`$ 走到 $`c`$，

```math
\Phi_{c\leftarrow b}\circ\Phi_{b\leftarrow a}=\Phi_{c\leftarrow a}.
```

右边是难学的大步，左边是两个较容易的步。**各方法的差别只在于切在哪里。**

- **切在正中间：** 渐进蒸馏与 shortcut。两个半步都比整步容易，逐级翻倍，层数少；半步来自冻结教师或网络自己。
- **切掉起点处的一小片：** CD、CT、sCM、MeanFlow。小片用教师或条件速度走，剩下的一大段用网络自己的副本。片越薄越准。

第二种切法取极限就是 MeanFlow 恒等式，可以两行验证。把区间 $`[r,u]`$ 切成 $`[r,u-\delta]`$ 与 $`[u-\delta,u]`$（$`\delta`$ 是一小段时间），总位移等于两段位移之和：

```math
(u-r)\,\bar w(x_u,r,u)=(u-\delta-r)\,\bar w(x_{u-\delta},r,u-\delta)+\delta\,w_u(x_u)+O(\delta^2).
```

把 $`\bar w(x_{u-\delta},r,u-\delta)=\bar w(x_u,r,u)-\delta\tfrac{\mathrm d}{\mathrm du}\bar w+O(\delta^2)`$ 代入，消去 $`(u-r)\bar w`$，除以 $`\delta`$ 并令 $`\delta\to0`$，得到 $`0=-\bar w-(u-r)\tfrac{\mathrm d}{\mathrm du}\bar w+w_u`$，即 §7.2 的结果。

| 方法 | 网络输出 | 怎么切 | 小步由谁走 | 要教师 | 主要误差来源 |
| --- | --- | --- | --- | --- | --- |
| 渐进蒸馏 | 固定网格上一步的 $`\hat x_0`$ | 对半 | 冻结的上一代学生 | 是 | 教师网格的离散误差；逐轮累积 |
| CD | 到数据端的端点 | 切一小片 | 教师的一步求解器 | 是 | 小片的离散误差 |
| CT | 同上 | 切一小片 | 条件方向 $`\epsilon`$ | 否 | $`O(\Delta)`$ 偏差加方差 |
| sCM | 同上 | 切无穷小片（JVP） | 教师或条件方向 | 可选 | 切向量的方差 |
| MeanFlow | 任意两时刻的平均速度 | 切无穷小片（JVP） | 条件速度 | 否 | 目标的方差 |
| Shortcut | 给定步长的平均速度 | 对半 | 网络自己 | 否 | 最小步的离散误差；逐级自举 |
| reflow + 蒸馏 | $`t=0`$ 的位移 | 不切，离线走完全程 | 教师的多步求解器 | 是 | 离线配对的误差 |

### 9.2 核心实验

同一个小网络（3 个隐藏层、宽 128），同一份混合数据，比较五个学生。$`W_1`$ 是生成样本与精确分布的 Wasserstein-1 距离：两组样本排好序后逐个相减，取平均绝对值。“映射误差”是一步输出与精确端点映射之差的平均绝对值。

![左图：VE 坐标下一步学生的噪声到数据映射，渐进蒸馏与 CD 几乎贴着精确的阶梯曲线，CT 在两处陡坡上明显更平缓，DDIM 一步是一条缓坡直线。中图：直线路径下 MeanFlow 与 shortcut 都抓住了三段阶梯，但陡坡附近有起伏，Euler 一步是水平线。右图：W1 误差随步数的变化，DDIM 远高于所有学生，CD 最低](../assets/book15-students.png)

| 方法 | 用教师 | $`W_1`$，1 步 | $`W_1`$，2 步 | $`W_1`$，4 步 | 一步映射误差 |
| --- | --- | --- | --- | --- | --- |
| DDIM（精确教师，不训练） | — | 0.720 | 0.345 | 0.199 | 0.716 |
| 渐进蒸馏 | 是 | 0.027 | 0.026 | 0.026 | 0.019 |
| CD | 是 | 0.025 | 0.017 | 0.014 | 0.021 |
| CT | 否 | 0.067 | 0.043 | 0.026 | 0.067 |
| MeanFlow | 否 | 0.048 | 0.055 | 0.037 | 0.062 |
| Shortcut | 否 | 0.060 | 0.049 | 0.043 | 0.060 |

（2 万个起点；`scripts/figures/book15_students.py`，单线程 CPU，每个方法一个随机种子。教师是精确解；PD 每轮 1500 次更新共六轮，其余 6000 次更新；MeanFlow 用不加权的平方损失。）

怎样读这张图：

- **学会跳远，比把每一步积得更准有效得多。** 即使给 DDIM 一个完美的去噪器，一步误差也有 0.72；所有学生都在 0.07 以下。
- **误差主要集中在两处陡坡。** 平台上各条曲线离精确解都很近。陡坡被抹平意味着一部分噪声落在两个模式之间，这就是高维里“模糊”或“四不像”样本的一维版本。
- **有教师的更准。** PD 与 CD 的目标是确定的，噪声只来自抽样位置；CT 与 MeanFlow 用条件方向，目标在陡坡处噪声最大（§7.5）。CT 另有 §4.3 的离散偏差：这里最细的网格是 128 级，它的最优解本身就被抹平过。
- **多走一步对一致性模型帮助最大。** CT 从 0.067 降到 4 步的 0.026，因为后几步从中等噪声出发，映射平缓。PD 几乎不随步数变，因为每一档学生都贴着同一个 64 步教师，$`W_1`$ 停在教师自己的 0.021 附近。
- **MeanFlow 的训练损失停在 1.9。** 条件速度的方差去不掉（07 章 §4.3），损失大小不反映学得好不好。

MeanFlow 的 2 步比 1 步略差（0.055 对 0.048），两步各自的拟合误差没有抵消，单个随机种子下这个差别不必多解读。

### 9.3 怎么选

- **已有一个好教师，想压到 4 步左右：** CD 或 LCM 一类。教师给出低方差的方向，训练便宜。
- **从头训练，想要一个能走任意步数的模型：** MeanFlow 或 shortcut。前者没有离散偏差，但需要 JVP（一些高效注意力实现不支持前向模式微分）；后者只用普通前向，但靠自举逐级累积。
- **只要一步，且对细节清晰度要求高：** 单靠本章的方法往往不够。原因就是 9.2 里的那段陡坡：平方类损失训练的有限网络会把它抹平。通常再加一个分布层面的损失，见 [16 章](16-distribution-matching.md)。

**前沿（2025 年）。** Boffi 等人的 flow map matching（[2406.07507](https://arxiv.org/abs/2406.07507)）与后续工作（[2505.18825](https://arxiv.org/abs/2505.18825)）用 9.1 的两时间流映射统一讨论这些目标。规模上，rCM（[2510.08431](https://arxiv.org/abs/2510.08431)）把 sCM 用到 14B 参数的文生图与文生视频模型，为此专门实现了支持 JVP 的 FlashAttention，并发现单用一致性目标细节不足，加入 score 蒸馏作正则后 1–4 步可用。这正好是本章与 16 章的结合点，视频上的使用见 [18 章](18-video-dit.md)。

## 10. 论文谱系与阅读指引

### 10.1 谱系

**起点。** DDIM 与 Score SDE（09、06 章）说明扩散模型里有一条确定的 ODE 轨迹。轨迹确定，“起点到终点”就是一个函数，可以蒸馏。问题变成：怎样便宜地得到这个函数的监督信号。

| 时间 | 论文 | 分级 | 面对的问题 | 关键想法 | 留下的问题 |
| --- | --- | --- | --- | --- | --- |
| 2022-02 | Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*（[2202.00512](https://arxiv.org/abs/2202.00512)） | 必读 | 离线跑完整条轨迹再蒸馏太贵 | 两步教一步，逐轮减半；提出 $`v`$ 预测 | 要跑多轮；误差以教师采样器为下限 |
| 2022-10 | Meng et al., *On Distillation of Guided Diffusion Models*（[2210.03142](https://arxiv.org/abs/2210.03142)） | 了解 | 引导采样每步要两次网络调用 | 先把两个分支蒸成一个，再渐进蒸馏 | 两阶段 |
| 2023-03 | Song, Dhariwal, Chen & Sutskever, *Consistency Models*（[2303.01469](https://arxiv.org/abs/2303.01469)） | 必读 | 想一次训练得到一步模型，最好不要教师 | 端点沿轨迹不变；CD 与 CT | CT 质量明显低于 CD；多步收益有限 |
| 2023-09 | Liu et al., *InstaFlow*（[2309.06380](https://arxiv.org/abs/2309.06380)） | 应读 | 文生图的一步蒸馏质量差 | 先 reflow 改善配对，再蒸馏 | 离线数据与训练成本高 |
| 2023-10 | Kim et al., *Consistency Trajectory Models*（[2310.02279](https://arxiv.org/abs/2310.02279)） | 了解 | CM 只能跳到端点 | 学任意两时刻之间的跳跃，另加对抗损失 | 目标较复杂 |
| 2023-10 | Luo et al., *Latent Consistency Models*（[2310.04378](https://arxiv.org/abs/2310.04378)） | 应读 | 高分辨率文生图与引导 | 在潜空间对引导后的 ODE 做 CD；跳步 | 1–2 步时细节仍模糊 |
| 2023-10 | Song & Dhariwal, *Improved Techniques for Training Consistency Models*（[2310.14189](https://arxiv.org/abs/2310.14189)） | 应读 | CT 为什么差 | 去掉目标网络的滑动平均；Pseudo-Huber；$`N`$ 翻倍日程 | 仍是离散网格，日程要调 |
| 2024-06 | Geng et al., *Consistency Models Made Easy*（[2406.14548](https://arxiv.org/abs/2406.14548)） | 了解 | 一致性训练太贵 | 从预训练扩散模型出发，逐步缩小间隔 | 同上 |
| 2024-10 | Lu & Song, *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models*（[2410.11081](https://arxiv.org/abs/2410.11081)） | 应读 | 连续时间目标不稳定 | TrigFlow；逐项稳定切向量 | 大模型上的 JVP；细节 |
| 2024-10 | Frans et al., *One Step Diffusion via Shortcut Models*（[2410.12557](https://arxiv.org/abs/2410.12557)） | 应读 | 一次训练、任意步数 | 步长作输入，$`d`$ 与 $`2d`$ 自洽 | 自举误差累积 |
| 2025-05 | Geng et al., *Mean Flows for One-step Generative Modeling*（[2505.13447](https://arxiv.org/abs/2505.13447)） | 必读 | 从头训练的一步模型缺少清楚的目标 | 平均速度恒等式 | 目标方差大；引导强度训练时固定 |
| 2025-12 | Geng et al., *Improved Mean Flows*（[2512.02012](https://arxiv.org/abs/2512.02012)） | 了解 | 上一行的两个问题 | 改写为瞬时速度回归；引导作条件 | — |

### 10.2 必读：Progressive Distillation（2202.00512）

- **记号：** 论文的 $`z_t`$ 是本章的 $`x_u`$，数据 $`x`$ 是 $`x_0`$，$`\alpha_t,\sigma_t`$ 相同；时间方向与 $`u`$ 一致。
- **阅读顺序：** 先读第 3 节（渐进蒸馏）和 Algorithm 1、2 的并排对照。Algorithm 2 里 $`\tilde x`$ 的赋值行就是 §2.2 的方框；自己先推一遍再看。然后读第 4 节的参数化与权重：为什么 $`\epsilon`$ 预测在蒸馏末期失效，三种替代参数化，truncated SNR 与 SNR+1 权重。
- **读完要能回答：** 学生的目标为什么要写在 $`x_0`$ 空间？为什么采样器选 DDIM？
- **可以先跳过：** 附录里 DDIM 与概率流 ODE 关系的推导（09 章已讲）。

### 10.3 必读：Consistency Models（2303.01469）

- **记号：** 论文的 $`t`$ 是噪声标准差，即本章的 $`\bar\sigma`$；论文的 $`\epsilon`$ 是最小噪声级 $`\bar\sigma_{\min}`$，不是噪声；$`z`$ 才是噪声。$`\hat x^{\phi}_{t_n}`$ 是教师的一步 $`\hat x_n`$。
- **阅读顺序：**
  1. 第 3 节：定义、边界条件的参数化（式 (5)）、Algorithm 1 的多步采样。对应本章 §3。
  2. 第 4 节：CD 的损失、Algorithm 2 与定理 1（对应 §4.1）。
  3. 第 5 节：CT 的损失、Algorithm 3 与定理 2（对应 §4.2、§4.3）。定理 2 的证明就是一次 Taylor 展开加 Tweedie 公式。
- **读的时候问自己：** 目标网络的滑动平均起什么作用？带着这个问题接着读 iCT，它的回答是“不该有”。
- **可以先跳过：** 零样本编辑的应用；附录的连续时间推导可以等读 sCM 时一起看。

### 10.4 必读：MeanFlow（2505.13447）

- **记号：** 论文的 $`u(z_t,r,t)`$ 是本章的 $`\bar w(x_u,r,u)`$，论文的 $`v`$ 是本章的 $`w`$，论文的 $`t`$ 是本章的 $`u`$。时间方向相同：1 是噪声。
- **阅读顺序：** 先读平均速度的定义与恒等式（式 (6) 是求导后的形式，式 (8) 用 JVP 展开全导数），对应本章 §7.2；再读训练目标（式 (9)–(11)）与 Algorithm 1，核对代码里 JVP 的切方向 $`(v,0,1)`$；然后读采样式与 Algorithm 2；最后读引导一节，看清“引导后的速度场也有平均速度”。
- **接着做：** 附录 B 讨论了与一致性模型的关系，可以与本章 §7.6 对照。
- **可以先跳过：** 实验里网络规模与训练时长的细节。

### 10.5 应读论文怎么读

- **iCT（2310.14189）：** 找到讨论目标网络滑动平均的一节，它用一个能算到底的例子说明 $`\theta^-\ne\theta`$ 时连续极限出错；再看各项改动的消融。
- **sCM（2410.11081）：** 先读 TrigFlow 的定义，把系数与 §5.3 对照；再读稳定化一节，对着切向量的展开式逐项看每个技巧治的是哪一项。
- **LCM（2310.04378）：** 读引导后的 ODE（augmented PF-ODE）与跳步两小节即可。
- **InstaFlow（2309.06380）：** 读方法部分的两阶段流程，以及“直接蒸馏”与“reflow 后蒸馏”的对比。
- **Shortcut Models（2410.12557）：** 正文很短，读自洽式与训练算法，看 batch 怎样在两种目标之间分配。

## 11. 练习

**练习 1（推导）。** 把渐进蒸馏的目标写成对教师两个预测的加权平均：在 VE 坐标下，设教师两步的数据预测为 $`\hat x_0^{(1)}`$（在 $`\bar\sigma_u`$ 处）与 $`\hat x_0^{(2)}`$（在 $`\bar\sigma_{u'}`$ 处），求 $`\tilde x`$。

<details><summary>提示与答案</summary>

提示：DDIM 一步是 $`\bar x'=\rho\bar x+(1-\rho)\hat x_0`$，其中 $`\rho`$ 是两个噪声级之比。

答案：记 $`\rho_1=\bar\sigma_{u'}/\bar\sigma_u`$，$`\rho_2=\bar\sigma_{u''}/\bar\sigma_{u'}`$，$`\rho=\rho_1\rho_2`$。两步复合为

$`\bar x''=\rho_2\rho_1\bar x+\rho_2(1-\rho_1)\hat x_0^{(1)}+(1-\rho_2)\hat x_0^{(2)}`$。

代入 $`\tilde x=(\bar x''-\rho\bar x)/(1-\rho)`$，$`\bar x`$ 消去：

$`\tilde x=\dfrac{\rho_2(1-\rho_1)\,\hat x_0^{(1)}+(1-\rho_2)\,\hat x_0^{(2)}}{1-\rho}`$。

权重之和是 1，因为 $`\rho_2-\rho_1\rho_2+1-\rho_2=1-\rho`$。核对 §2.2 的数字：$`\rho_1=\rho_2=0.5`$，$`(0.25\times1+0.5\times1.5)/0.75=4/3`$。第二步的权重更大，学生的目标更偏向教师在低噪声处看到的内容。

</details>

**练习 2（反事实）。** 训练一致性模型时忘了边界条件，直接令 $`f_\theta=F_\theta`$。损失会怎样？样本会怎样？MeanFlow 的网络也没有显式的边界条件，为什么没有这个问题？

<details><summary>提示与答案</summary>

提示：找一个让损失为零的平凡解。

答案：任何常数函数都让相邻两级的输出相同，损失为零，网络会塌缩成常数（或只依赖很少的信息），所有样本一样。MeanFlow 的输出是平均速度，端点由

$`x_r=x_u-(u-r)\bar w`$

给出，$`u=r`$ 时自动等于输入。常数 $`\bar w\equiv k`$ 代入恒等式得 $`k=w_u`$，只有真实速度处处为常数时才成立，所以不是平凡解：恒等式右边含有真实速度 $`w_u`$，它把数据信息带进了每一个 $`(r,u)`$。

</details>

**练习 3（推导）。** 数据为 $`\mathcal N(0,\sigma_{\mathrm{data}}^2)`$，用 TrigFlow 坐标。求概率流 ODE、精确的端点映射和对应的 $`F`$，并用 §5.3 的展开式验证切向量为零。

<details><summary>提示与答案</summary>

提示：$`x_\psi`$ 的方差对所有 $`\psi`$ 都是 $`\sigma_{\mathrm{data}}^2`$。

答案：$`\dot x_\psi`$ 与 $`x_\psi`$ 的协方差是 $`-\sin\psi\cos\psi\,\sigma_{\mathrm{data}}^2+\cos\psi\sin\psi\,\sigma_{\mathrm{data}}^2=0`$，联合高斯不相关即独立，所以 $`\mathbb E[\dot x_\psi\mid x_\psi]=0`$：ODE 的速度为零，粒子不动，端点映射是 $`f(x,\psi)=x`$。由 $`\cos\psi\,x-\sin\psi\,\sigma_{\mathrm{data}}F=x`$ 解出

$`\sigma_{\mathrm{data}}F=-\dfrac{1-\cos\psi}{\sin\psi}\,x=-\tan\tfrac\psi2\;x`$。

代入切向量（$`\dot x_\psi=0`$，$`\sigma_{\mathrm{data}}\,\mathrm dF/\mathrm d\psi=-\tfrac12\sec^2\tfrac\psi2\,x`$）：

$`\cos\psi\tan\tfrac\psi2\,x-\sin\psi\,x+\tfrac12\sin\psi\sec^2\tfrac\psi2\,x`$。

用 $`\sin\psi=2\sin\tfrac\psi2\cos\tfrac\psi2`$，第三项等于 $`\tan\tfrac\psi2\,x`$，第一、三项合并为 $`(1+\cos\psi)\tan\tfrac\psi2\,x=\sin\psi\,x`$，与第二项相消。注意扩散模型的最优 $`F`$ 是 0（速度的条件均值），与一致性模型的 $`F`$ 不同：同一个网络接口，两个不同的函数。

</details>

**练习 4（推导）。** 证明 MeanFlow 的目标在 $`r=u`$ 时退化为 flow matching，并求 $`r\to u`$ 时平均速度的一阶展开。

<details><summary>提示与答案</summary>

提示：对积分的下限做 Taylor 展开。

答案：$`r=u`$ 时修正项系数为零，目标是 $`\epsilon-x_0`$。记 $`h=u-r`$，沿轨迹 $`w_s=w_u-(u-s)\dot w_u+O(h^2)`$，其中 $`\dot w_u=\tfrac{\mathrm d}{\mathrm du}w_u(x_u)`$ 是加速度。对 $`s`$ 从 $`r`$ 到 $`u`$ 取平均，$`u-s`$ 的平均是 $`h/2`$：

$`\bar w=w_u-\tfrac h2\dot w_u+O(h^2)`$。

一步 Euler 的误差是 $`h(\bar w-w_u)=-\tfrac{h^2}2\dot w_u`$，与 09 章 §4.2 的局部误差一致。平均速度网络学到的，就是所有高阶求解器想要逼近的那个修正。

</details>

**练习 5（诊断）。** 同事实现 MeanFlow，网络接口是 `net(x, u, h)`，$`h=u-r`$。他对 `net` 直接调用 JVP，切方向写成 `(w, 1, 0)`。训练损失正常下降，一步样本却明显偏离数据。错在哪里？为什么损失发现不了？

<details><summary>提示与答案</summary>

提示：他固定的是哪个量？

答案：切方向 $`(w,1,0)`$ 固定了 $`h`$，等于让 $`r`$ 跟着 $`u`$ 一起移动，算出的是

$`J_x\bar w\cdot w+\partial_u\bar w+\partial_r\bar w`$，

比恒等式需要的多了 $`\partial_r\bar w`$。损失是“输出与自己构造的目标之差”，目标错了，网络照样能去拟合它，收敛到另一个不动点。检查办法：在高斯数据上有 $`\bar w`$ 的闭式，直接代入验证恒等式残差是否为机器精度；或者比较 `net` 的 JVP 与沿轨迹的有限差分。

</details>

**练习 6（反事实）。** 在 CT 中把 $`N`$ 从一开始就设成最大值，会看到什么？把 $`N`$ 一直保持在 16 呢？

<details><summary>提示与答案</summary>

提示：§4.4 的表与 §4.3 的表。

答案：一直用最大的 $`N`$：每次更新的有效信号很小，单位间隔的噪声更大，边界处的信息要逐级传上百级，训练极慢，早期样本接近初始化。一直用 16：很快得到像样的样本，然后停住，因为损失的最优解本身就偏了（§4.3 的混合上误差约 0.149，而 1024 级为 0.016），表现为模式之间被抹平。先小后大是把两者的好处接起来。

</details>

**练习 7（诊断）。** 一个蒸馏好的一致性模型，1 步样本偏糊，2 步样本清晰很多，8 步样本又略差于 4 步。怎样解释？换成 MeanFlow 会有同样的现象吗？

<details><summary>提示与答案</summary>

提示：§3.4 的多步采样每一步做了什么？

答案：1 步要拟合从纯噪声出发的陡峭映射，网络把陡坡抹平，样本偏糊。第 2 步从中等噪声重新出发，那里的映射平缓、误差小，主要误差只剩这一段。继续加步数时，每一步都重新加噪再去噪，每次都引入一次 $`f_\theta`$ 的误差，而新增步的收益越来越小，误差累积占了上风。MeanFlow 走多步时沿 ODE 前进、不重新加噪，每段区间变短、更接近瞬时速度，误差机制不同；但它也会受各段拟合误差的影响，步数增加时指标不保证单调改善。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次十分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| 学生一步 DDIM 的落点 = 教师两步的落点 | $`\tilde x=\dfrac{x_{u''}-(\sigma_{u''}/\sigma_u)x_u}{\alpha_{u''}-(\sigma_{u''}/\sigma_u)\alpha_u}`$；几何上是直线在零噪声处的截距 |
| 轨迹确定，所以端点是起点的函数 | 边界条件 + 自一致性；微分形式 $`\partial_{\bar\sigma}f+J_xf\cdot\epsilon^*=0`$；$`f^*\ne D`$ |
| $`\epsilon^*=\mathbb E[\epsilon\mid x]`$ | CT 用同一对 $`(x_0,\epsilon)`$ 加两级噪声；CD 先平均再过函数，CT 先过函数再平均，偏差 $`O(\Delta)`$ |
| 离散损失的梯度除以 $`2\Delta`$，$`\Delta\to0`$ | $`\nabla_\theta\mathbb E[f_\theta^\top\mathrm df_{\theta^-}/\mathrm d\bar\sigma]`$；切向量对方向线性，所以无偏 |
| $`x_\psi=\cos\psi\,x_0+\sin\psi\,n`$ 是旋转 | $`f=\cos\psi\,x-\sin\psi\,\sigma_{\mathrm{data}}F`$；切向量 = 速度残差 + 一致性修正 |
| 平方损失回归条件均值 | 随机配对一步得到均值；ODE 配对一步精确；reflow 让 $`t=0`$ 的速度等于整段位移 |
| $`(u-r)\bar w=\int_r^uw_s\,\mathrm ds`$ | $`\bar w=w-(u-r)\tfrac{\mathrm d}{\mathrm du}\bar w`$，JVP 切方向 $`(w,0,1)`$；$`r=0`$ 即一致性条件 |
| 两段位移相加 | $`s(x,t,2d)=\tfrac12[s(x,t,d)+s(x',t+d,d)]`$ |
| $`\Phi_{c\leftarrow b}\circ\Phi_{b\leftarrow a}=\Phi_{c\leftarrow a}`$ | 对半切 = 渐进蒸馏、shortcut；切一小片 = CD、CT、sCM、MeanFlow |

## 一段话总结

概率流 ODE 的轨迹是确定的，所以从噪声到数据是一个函数；普通扩散模型只学它的局部方向，少步采样时沿切线走大步就会偏。本章让网络直接学轨迹上的大跨步，监督信号都由小步拼成。渐进蒸馏让学生一步落在教师两步的终点上，逐轮减半。一致性模型学“任意点到端点”的映射，靠边界条件和相邻两点输出相同来确定它；有教师时用教师走一小步，没有教师时用同一对数据与噪声造出相邻点，代价是随网格加密而消失的偏差。间隔趋于零时，目标变成沿轨迹的导数为零，由 JVP 计算，偏差消失而方差留下；sCM 用三角函数坐标逐项稳定它。MeanFlow 学任意两时刻的平均速度，由“位移等于速度的积分”求导得到恒等式，一致性条件是它的特例；shortcut 模型用两段位移之和得到不需要 JVP 的版本。Reflow 则先改配对、把路拉直，再蒸馏。它们都是同一个流映射的不同切法，也有同一个难点：映射在模式分界处很陡，平方类损失下的网络会把它抹平，这正是下一章引入分布层面损失的理由。

## 来源

- Salimans & Ho, *Progressive Distillation for Fast Sampling of Diffusion Models*, ICLR 2022，[arXiv:2202.00512](https://arxiv.org/abs/2202.00512)：渐进蒸馏算法（Algorithm 2）、参数化与损失权重。
- Song, Dhariwal, Chen & Sutskever, *Consistency Models*, ICML 2023，[arXiv:2303.01469](https://arxiv.org/abs/2303.01469)：定义与参数化（式 (5)）、Algorithm 1–3、定理 1–2。
- Song & Dhariwal, *Improved Techniques for Training Consistency Models*, ICLR 2024，[arXiv:2310.14189](https://arxiv.org/abs/2310.14189)。
- Luo et al., *Latent Consistency Models*, 2023，[arXiv:2310.04378](https://arxiv.org/abs/2310.04378)。
- Lu & Song, *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models*, ICLR 2025，[arXiv:2410.11081](https://arxiv.org/abs/2410.11081)。
- Liu et al., *InstaFlow: One Step is Enough for High-Quality Diffusion-Based Text-to-Image Generation*, ICLR 2024，[arXiv:2309.06380](https://arxiv.org/abs/2309.06380)。
- Geng, Deng, Bai, Kolter & He, *Mean Flows for One-step Generative Modeling*, NeurIPS 2025，[arXiv:2505.13447](https://arxiv.org/abs/2505.13447)：式 (6)–(11)、Algorithm 1–2、附录 B。
- Frans, Hafner, Levine & Abbeel, *One Step Diffusion via Shortcut Models*, ICLR 2025，[arXiv:2410.12557](https://arxiv.org/abs/2410.12557)。
- 谱系中的其他论文：[2210.03142](https://arxiv.org/abs/2210.03142)、[2310.02279](https://arxiv.org/abs/2310.02279)、[2406.14548](https://arxiv.org/abs/2406.14548)、[2406.07507](https://arxiv.org/abs/2406.07507)、[2505.18825](https://arxiv.org/abs/2505.18825)、[2510.08431](https://arxiv.org/abs/2510.08431)、[2512.02012](https://arxiv.org/abs/2512.02012)。
- 本仓库的阅读卡：[少步生成与端点映射](../readings/consistency-endpoint-map.md)、[reflow 与耦合](../readings/reflow-coupling.md)、[MeanFlow 与平均速度](../readings/meanflow-average-velocity.md)。
- 图与数字：`scripts/figures/book15_figures.py`（解析图）、`book15_students.py`（训练的学生）、`book15_snippets.py`（代码块与手算例子的核对）、`book15_toy.py`（精确解）。单线程 CPU，固定种子。

上一章：[14 评价](14-evaluation.md)。下一章：[16 分布匹配与对抗蒸馏](16-distribution-matching.md)。
