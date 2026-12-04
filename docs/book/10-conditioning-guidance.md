# 10 · 条件生成与引导

**先修：** [04 Score 与 Langevin](04-score-langevin.md)（score 与归一化常数无关、去噪 score matching、Tweedie 公式）；[06 SDE 统一视角](06-sde-probability-flow.md)（反向 SDE 与概率流 ODE 需要的是**带噪边缘**的 score）；[08 参数化](08-parameterization-weighting.md) §2 的 $`\epsilon`$、$`x_0`$、$`v`$ 线性换算；[09 采样器](09-samplers.md) §3 的 $`(\bar\sigma,\bar x)`$ 坐标。用到的结论在第一次出现时重述。符号见[符号表](../notation.md)：本章用扩散时间 $`u\in[0,1]`$，$`u=0`$ 是数据，$`x_u=\alpha_u x_0+\sigma_u\epsilon`$。

**在主线图中的位置：** 主线是“把简单分布沿概率路径运输到数据分布”。04–09 章把路径、预测目标、求解器都定下来了，但运输的终点一直是整个数据分布 $`p(x_0)`$。本章把终点换成 $`p(x_0\mid c)`$，并回答两件事：**采样时怎样改方向**（引导，改的是 score / 速度场本身，网络不动），以及**条件怎样进入网络**（注入方式与 ControlNet，改的是网络的输入接口）。架构本身留给 [12 章](12-architectures.md)。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 条件 score 的贝叶斯分解 $`\nabla\log p_u(x\mid c)=\nabla\log p_u(x)+\nabla\log p_u(c\mid x)`$，以及由它得到的 classifier guidance | [21 Score distillation](21-score-distillation.md) 的 SDS 梯度；逆问题与编辑里的各种“加一项梯度” |
| CFG：$`\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)`$，同一个式子在 $`\epsilon`$、$`x_0`$、$`v`$、速度参数化下形式不变 | 之后每一章的文生图、视频、3D 模型的默认采样方式；[15 蒸馏](15-trajectory-distillation.md)的引导蒸馏 |
| 每个噪声水平上引导 score 是 $`p_u(x\mid c)^w p_u(x)^{1-w}`$ 的 score，但沿它采样得到的不是 $`p(x_0\mid c)^wp(x_0)^{1-w}`$；高斯例子里条件分布、锐化分布、引导 ODE 终点的标准差分别是 $`c`$、$`(w/c^2+1-w)^{-1/2}`$、$`c^w`$ | 读任何“引导等价于从某分布采样”的论断；[14 评价](14-evaluation.md)里 precision / recall 随 $`w`$ 的变化 |
| 大 $`w`$ 过饱和的来源：高噪声处 $`\hat x_0^{\,w}=\mathbb E[x_0]+w(\mathbb E[x_0\mid c]-\mathbb E[x_0])`$，均值差被放大 $`w`$ 倍并超出数据范围 | [13 高分辨率](13-high-resolution-efficiency.md)的日程平移与零终端 SNR；阈值、rescale、guidance interval 等修正 |
| 条件注入的三种接口（拼接、交叉注意力、归一化调制）各自能表达什么；零初始化连接为什么“第 0 步不改输出、梯度仍然非零” | [12 架构](12-architectures.md)的 adaLN-Zero、MMDiT；[17](17-video-diffusion.md)、[18](18-video-dit.md) 的图生视频条件；LoRA 一类微调 |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 1. 动机：条件模型已经有了，为什么还要引导

### 1.1 条件生成本身不需要新理论

把前几章的 $`p(x_0)`$ 逐字换成 $`p(x_0\mid c)`$，一切照旧：训练时把条件 $`c`$（类别、文本、图像）和 $`x_u`$、$`u`$ 一起喂给网络，去噪回归的最优解是

```math
\epsilon^*(x,u,c)=\mathbb E[\epsilon\mid x_u=x,\,c]=-\sigma_u\nabla_x\log p_u(x\mid c),
```

其中 $`p_u(x\mid c)=\int p(x_0\mid c)\,\mathcal N(x;\alpha_ux_0,\sigma_u^2I)\,dx_0`$ 是条件分布加噪后的边缘。这只是 [04 章](04-score-langevin.md)去噪 score matching 的结论对每个 $`c`$ 各用一次。把这个网络放进 09 章任何一个采样器，得到的就是 $`p(x_0\mid c)`$ 的样本。

所以“怎样生成满足条件的样本”有一个不需要引导的答案：训练条件模型，照常采样。本章 [§8](#8-条件怎样进入网络)、[§9](#9-controlnet给预训练模型加一个条件) 讨论的注入方式，解决的是这个答案里“喂给网络”这一步。

### 1.2 缺口：学到的条件分布太宽

实际的条件模型按 $`w=1`$（下文的记号，即不引导）采样，样本常常是“大致对，但不够好”：ImageNet 上类别特征不鲜明，文生图里与提示词若即若离。原因在模型一侧。去噪回归是一种覆盖质量的目标：真实分布有质量的地方模型都要给出质量，容量和训练不足时，多出来的误差表现为把质量摊到模式之间和模式外围的低密度区。真实图像分布在那些地方几乎为零，所以落在那里的样本看起来就是坏样本。

其他模型族各有一个“牺牲多样性换质量”的旋钮：GAN 的截断技巧缩小潜变量的范围，自回归模型降低采样温度。扩散模型没有现成的对应物：把每步噪声调小或把 score 整体放大，得到的是一条与训练不自洽的反向过程（[04 章](04-score-langevin.md)练习 D：噪声系数偏小等价于从 $`p^2`$ 采样），ADM 附录 G（Reduced Temperature Sampling）试过两种“降温”，把每步噪声乘一个小于 1 的系数，或把 $`\epsilon_\theta`$ 除以它：两者在评价指标上都没有实质提升，低温样本模糊、平滑。

**引导（guidance）就是扩散模型的这个旋钮**：采样时把方向从 $`\nabla\log p_u(x\mid c)`$ 改成更偏向“像 $`c`$”的方向。它有两个作用，后面会分开看：让条件更强地体现出来，以及把样本拉回高密度区。

### 1.3 本章的两个 toy

**二维两类混合。** 数据是四个高斯团，分属两类：

| 成分 | 类别 | 中心 | 标准差 | 权重 |
| --- | --- | --- | --- | --- |
| 大模式 | $`c`$（要生成的类） | $`(-1.2,\ 0)`$ | 0.30 | 0.30 |
| 小模式 | $`c`$ | $`(0.55,\ 0.75)`$ | 0.30 | 0.20 |
| 另一类 1 | 其他 | $`(1.3,\ 0.55)`$ | 0.45 | 0.35 |
| 另一类 2 | 其他 | $`(0.1,\ -1.1)`$ | 0.30 | 0.15 |

类 $`c`$ 内部大模式占 0.6、小模式占 0.4；小模式紧挨着另一类的一个宽团，这是后面“多样性损失”发生的地方。路径取线性路径 $`\alpha_u=1-u`$、$`\sigma_u=u`$。高斯混合加噪后仍是高斯混合，所以条件与无条件的 score、$`\hat x_0`$ 都有闭式（[09 章 §1.2](09-samplers.md) 的 oracle 推广到二维）。本章所有采样用的都是**精确的** score，看到的现象全部来自引导本身，与网络误差无关。采样器是 400 步 DDIM。

**一维高斯对。** 无条件分布 $`\mathcal N(0,1)`$，条件分布 $`p(x_0\mid c)=\mathcal N(\mu,c^2)`$，$`c\lt 1`$：这个例子里条件就是一个数，直接用它的字母 $`c`$ 记条件分布的标准差，$`c^w`$ 一类的式子里 $`c`$ 都是这个标准差。这是线性高斯模型里“观测到 $`c`$ 之后的后验”的一般形状。它简单到引导采样的终点分布可以写出闭式，用在 [§4](#4-锐化分布的解释对在哪里错在哪里)。

代码在 `scripts/figures/book10_toy.py`，正文数字由 `scripts/figures/book10_figures.py` 打印。

## 2. 条件 score 的贝叶斯分解与 classifier guidance

### 2.1 推导：一行贝叶斯

在噪声水平 $`u`$ 上，把 $`x_u`$ 与 $`c`$ 的联合分布用两种方式写出来：

```math
p_u(x\mid c)\,p(c)=p_u(x)\,p_u(c\mid x)\quad\Longrightarrow\quad
\log p_u(x\mid c)=\log p_u(x)+\log p_u(c\mid x)-\log p(c).
```

对 $`x`$ 求梯度。$`p(c)`$ 不含 $`x`$，梯度为零（score 与归一化常数无关，04 章）：

```math
\boxed{\ \nabla_x\log p_u(x\mid c)=\nabla_x\log p_u(x)+\nabla_x\log p_u(c\mid x)\ }
```

三项的含义：

- 左边是条件 score，采样 $`p(x_0\mid c)`$ 要用的量。
- 右边第一项是无条件 score，一个不带条件的扩散模型给出它。
- 右边第二项是**带噪输入上的分类器**的对数概率对输入的梯度。$`p_u(c\mid x)=\int p(c\mid x_0)\,p(x_0\mid x_u=x)\,dx_0`$：看到一张噪声水平为 $`u`$ 的图，判断它的干净版本属于 $`c`$ 的概率。它在每个 $`u`$ 上是不同的函数，所以分类器必须以 $`u`$ 为输入，并在带噪数据上训练。

**直觉：** 无条件 score 指向“更像一张图”的方向，分类器梯度指向“更像 $`c`$”的方向，两者相加就是“更像一张 $`c`$ 的图”。

### 2.2 Classifier guidance

把分解式右边两项分别用网络代替，并给分类器项乘一个强度 $`w`$：

```math
\tilde s(x,u)=s_\theta(x,u)+w\,\nabla_x\log p_\phi(c\mid x,u).
```

$`w=1`$ 是精确的条件 score。换成噪声预测，用 $`\epsilon=-\sigma_u s`$：

```math
\tilde\epsilon(x,u)=\epsilon_\theta(x,u)-w\,\sigma_u\,\nabla_x\log p_\phi(c\mid x,u).
```

这是 ADM 论文式 (14)（原文的 $`\sqrt{1-\bar\alpha_t}`$ 就是 $`\sigma_u`$），可以直接放进 DDIM 或任何 ODE 求解器。

$`w\gt 1`$ 在分布上的含义：$`\tilde s`$ 是 $`\log\big(p_u(x)\,p_u(c\mid x)^w\big)`$ 的梯度。$`p(c\mid x)^w`$ 归一化后比 $`p(c\mid x)`$ 更尖：分类器有把握的区域被进一步抬高，模棱两可的区域被压低。ADM 的经验是 $`w=1`$ 时样本的类别特征很弱，要把分类器梯度放大若干倍才得到类别一致的样本（原文图 3：无条件模型加分类器，强度从 1 提到 10，FID 从 33.0 降到 12.0）。

**随机采样器里的写法。** 祖先采样每步从高斯 $`\mathcal N(\mu,\Sigma)`$ 采样（[05 章](05-ddpm.md)）。条件化的一步正比于“无条件一步 × 分类器”（ADM 式 (2)）。$`\Sigma`$ 很小，分类器的对数概率在这个高斯的范围内近似线性，在 $`\mu`$ 处做一阶 Taylor 展开 $`\log p_\phi(c\mid x)\approx\log p_\phi(c\mid\mu)+(x-\mu)^\top\kappa`$，其中 $`\kappa=\nabla_x\log p_\phi(c\mid x)\vert_{x=\mu}`$（ADM 原文记作 $`g`$；本书的 $`g`$ 留给生成映射）：

```math
\log\big[\mathcal N(x;\mu,\Sigma)\,p_\phi(c\mid x)\big]\approx-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu)+(x-\mu)^\top\kappa+C
=-\tfrac12(x-\mu-\Sigma\kappa)^\top\Sigma^{-1}(x-\mu-\Sigma\kappa)+C' .
```

第二个等号是配方：展开右边的二次型，交叉项 $`2\cdot\tfrac12(x-\mu)^\top\Sigma^{-1}\Sigma\kappa=(x-\mu)^\top\kappa`$ 正是左边的线性项，多出来的 $`-\tfrac12\kappa^\top\Sigma\kappa`$ 不含 $`x`$，并入常数。所以条件化的一步仍是高斯，方差不变，均值平移 $`\Sigma\kappa`$（ADM 式 (10)）；带强度的版本是 $`\mathcal N(\mu+w\Sigma\kappa,\Sigma)`$（ADM Algorithm 1）。

### 2.3 代码：在 toy 上核对分解式

二维混合里三个量都有闭式，用自动微分直接验证“条件 = 无条件 + 分类器”。

```python
import torch
MU = torch.tensor([[-1.2, 0.0], [0.55, 0.75], [1.3, 0.55], [0.1, -1.1]])
STD = torch.tensor([0.30, 0.30, 0.45, 0.30]); PI = torch.tensor([0.30, 0.20, 0.35, 0.15])
COND = torch.tensor([True, True, False, False]); ALL = torch.ones(4, dtype=torch.bool)

def log_p(x, u, mask):                             # log p_u(x, c) 或 log p_u(x)，差一个常数
    al, si = 1 - u, u                              # alpha_u, sigma_u
    var = al**2 * STD[mask]**2 + si**2             # 每个成分加噪后的方差
    d2 = ((x[:, None] - al * MU[mask])**2).sum(-1)
    return torch.logsumexp(PI[mask].log() - var.log() - d2 / (2 * var), 1)

x = torch.randn(5, 2, requires_grad=True); u = 0.6
grad = lambda f: torch.autograd.grad(f.sum(), x)[0]
s_c, s_u = grad(log_p(x, u, COND)), grad(log_p(x, u, ALL))      # 条件 score、无条件 score
s_cls = grad(log_p(x, u, COND) - log_p(x, u, ALL))              # 分类器 log p_u(c|x) 的梯度
print((s_u + s_cls - s_c).abs().max())                          # tensor(0.)
```

### 2.4 设计取舍：分类器引导的代价

- **要多训练一个模型。** 分类器必须在所有噪声水平的带噪图像上训练，现成的 ImageNet 分类器不能用。
- **条件只能是分类器能判别的东西。** 类别标签可以；自由文本需要换成 CLIP 一类的图文相似度（GLIDE 试过 CLIP 引导，人评不如下一节的 CFG）。
- **梯度质量。** 分类器只需要抓住足以分类的特征，它对输入的梯度在其余方向上没有约束。对图像做分类器梯度上升正是对抗样本的做法。

这三条都指向同一个问题：能不能不要分类器。

**推导起点：** $`p_u(x\mid c)\,p(c)=p_u(x)\,p_u(c\mid x)`$，取对数、求梯度。

## 3. Classifier-free guidance

### 3.1 关键观察：分类器梯度是两个 score 之差

把 §2.1 的分解式移项：

```math
\nabla_x\log p_u(c\mid x)=\nabla_x\log p_u(x\mid c)-\nabla_x\log p_u(x).
```

右边两项都是扩散模型自己能给出的量。于是不需要单独的分类器：有一个条件模型和一个无条件模型，二者之差就是一个**隐式分类器**的梯度。代回 classifier guidance：

```math
\tilde s=s_\varnothing+w\,(s_c-s_\varnothing)=(1-w)\,s_\varnothing+w\,s_c,
\qquad s_c=\nabla\log p_u(x\mid c),\quad s_\varnothing=\nabla\log p_u(x).
```

乘以 $`-\sigma_u`$ 得到噪声预测形式，这就是 classifier-free guidance（CFG）：

```math
\boxed{\ \tilde\epsilon(x,u,c)=\epsilon_\theta(x,u,\varnothing)+w\,\big[\epsilon_\theta(x,u,c)-\epsilon_\theta(x,u,\varnothing)\big]\ }
```

| $`w`$ | 结果 | 含义 |
| --- | --- | --- |
| 0 | $`\epsilon_\varnothing`$ | 无条件采样 |
| 1 | $`\epsilon_c`$ | 条件模型，不引导 |
| $`\gt 1`$ | $`\epsilon_c+(w-1)(\epsilon_c-\epsilon_\varnothing)`$ | 从无条件预测出发，越过条件预测继续外推 |

**符号对照。** 本书的 $`w`$ 以 $`w=1`$ 为“不引导”，与 Imagen、Stable Diffusion 的 `guidance_scale`、EDM 系论文一致。CFG 原论文式 (6) 写的是 $`(1+w')\epsilon_c-w'\epsilon_\varnothing`$，换算是 $`w=1+w'`$。读论文时先确认是哪一种。

### 3.2 一个网络同时学两个模型：条件丢弃

CFG 不训练两个网络。训练时以概率 $`p_\varnothing`$（常用 0.1 到 0.2）把条件换成一个专门的空条件 $`\varnothing`$，其余完全不变。设丢弃指示 $`D\sim\mathrm{Bernoulli}(p_\varnothing)`$ 独立于数据、噪声与时间，网络实际收到的条件是 $`\tilde c=\varnothing`$（若 $`D=1`$）或 $`c`$（若 $`D=0`$）。按 $`D`$ 的取值拆开期望（全期望公式）：

```math
\mathbb E\,\Vert\epsilon_\theta(x_u,u,\tilde c)-\epsilon\Vert^2
=(1-p_\varnothing)\,\mathbb E\,\Vert\epsilon_\theta(x_u,u,c)-\epsilon\Vert^2
+p_\varnothing\,\mathbb E\,\Vert\epsilon_\theta(x_u,u,\varnothing)-\epsilon\Vert^2 .
```

两项里网络收到的输入不同（一个带真实条件，一个带 $`\varnothing`$），在函数空间里可以分别最小化。平方误差回归的最优解是给定输入后的条件期望（04 章）：

```math
\epsilon^*(x,u,c)=\mathbb E[\epsilon\mid x_u=x,c]=-\sigma_u\nabla\log p_u(x\mid c),\qquad
\epsilon^*(x,u,\varnothing)=\mathbb E[\epsilon\mid x_u=x]=-\sigma_u\nabla\log p_u(x).
```

第二式用到 $`D`$ 的独立性：被丢弃条件的那些样本，$`(x_0,\epsilon)`$ 的分布仍是原来的边缘分布，所以 $`\varnothing`$ 分支学到的正是无条件模型。

```python
def cfg_training_step(net, x0, c, null_token, p_drop=0.1):
    u = torch.rand(x0.shape[0], 1)
    eps = torch.randn_like(x0)
    x_u = (1 - u) * x0 + u * eps                             # x_u = alpha_u x_0 + sigma_u eps
    drop = torch.rand(x0.shape[0], 1) < p_drop               # D ~ Bernoulli(p_∅)，逐样本独立
    c_tilde = torch.where(drop, null_token, c)               # \tilde c
    return ((net(x_u, u, c_tilde) - eps) ** 2).mean()        # 与无条件训练是同一个损失
```

**设计取舍。** 共享网络省掉一半参数和一次训练。$`p_\varnothing`$ 太小则 $`\varnothing`$ 分支学不好，差分里全是它的误差；太大则条件分支的训练样本被分走。CFG 原论文 §4.2 比较了 0.1、0.2、0.5，前两者相当，0.5 明显更差。空条件的具体编码随注入方式而定：类别模型用一个额外的可学类别嵌入，文生图用空字符串的文本编码，图像条件常用全零。

### 3.3 推导：换参数化，式子不变

网络可以输出 $`\epsilon`$、$`x_0`$、$`v`$ 或 flow 速度。08 章 §2.2 的换算表说明：**给定同一个输入 $`x_u`$**，任意一种预测 $`\hat y`$ 都是 $`\hat\epsilon`$ 的仿射函数，$`\hat y=A_u\,x_u+B_u\,\hat\epsilon`$，系数只依赖 $`u`$。例如 $`\hat x_0=(x_u-\sigma_u\hat\epsilon)/\alpha_u`$ 对应 $`A=1/\alpha`$、$`B=-\sigma/\alpha`$。两个分支在同一个 $`x_u`$ 上求值，于是

```math
(1-w)\,\hat y_\varnothing+w\,\hat y_c
=\big[(1-w)+w\big]A_u\,x_u+B_u\big[(1-w)\,\hat\epsilon_\varnothing+w\,\hat\epsilon_c\big]
=A_u\,x_u+B_u\,\tilde\epsilon .
```

关键是两个系数之和为 1，$`A_ux_u`$ 这一项原样通过。所以：

```math
\hat x_0^{\,w}=\hat x_0^{\varnothing}+w\,(\hat x_0^{c}-\hat x_0^{\varnothing}),\qquad
\tilde v=v_\varnothing+w\,(v_c-v_\varnothing),\qquad
\tilde s=s_\varnothing+w\,(s_c-s_\varnothing),
```

对 VP 的 $`v`$ 预测和 flow matching 的速度（流时间，[07 章](07-flow-matching.md)）同样成立。实现里不必先换算成 $`\epsilon`$，直接对网络的原始输出做这个组合即可。$`x_0`$ 形式在 [§6](#6-大引导强度为什么过饱和在数据预测空间看) 解释过饱和时要用。

同一个仿射论证也说明两种常见变体为什么合法：**负向提示词**把 $`\varnothing`$ 换成另一个条件 $`c_-`$，$`\tilde\epsilon=\epsilon_{c_-}+w(\epsilon_c-\epsilon_{c_-})`$，方向从“远离无条件”变成“远离 $`c_-`$”；多个条件的组合见练习 2。只要所有系数之和为 1，组合出来的仍是一个合法的 $`\hat\epsilon`$。

### 3.4 代码：引导采样

§1.3 的二维混合上，两个分支的 $`\hat x_0`$ 都有闭式（`x0_hat`），其余就是 CFG 公式加一个 DDIM 步。

```python
import numpy as np
MU = np.array([[-1.2, 0.0], [0.55, 0.75], [1.3, 0.55], [0.1, -1.1]])       # 四个团的中心
STD, PI = np.array([0.30, 0.30, 0.45, 0.30]), np.array([0.30, 0.20, 0.35, 0.15])
COND, ALL = np.array([True, True, False, False]), np.ones(4, bool)         # 类 c 的成分；全部成分

def x0_hat(x, al, si, mask):                          # 混合分布的精确 E[x_0 | x_u = x]
    mu, c2 = MU[mask], STD[mask] ** 2
    var = al**2 * c2 + si**2                          # 每个成分加噪后的方差
    diff = x[:, None] - al * mu
    r = PI[mask] / var * np.exp(-(diff**2).sum(-1) / (2 * var))            # 各成分的后验权重
    post = mu + (al * c2 / var)[:, None] * diff       # 给定成分后的 E[x_0 | x_u]
    return (r[..., None] * post).sum(1) / r.sum(1, keepdims=True)

def cfg_sample(n, w, steps=400, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, 2))   # u=1：纯噪声
    us = np.linspace(1, 0, steps + 1)
    for u, u_next in zip(us[:-1], us[1:]):
        al, si = 1 - u, u                                     # alpha_u, sigma_u
        x0_c = x0_hat(x, al, si, COND)                        # 条件分支 \hat x_0^c
        x0_u = x0_hat(x, al, si, ALL)                         # 空条件分支 \hat x_0^∅
        x0 = x0_u + w * (x0_c - x0_u)                         # CFG（x_0 形式）
        eps = (x - al * x0) / si                              # 对应的 \tilde\epsilon
        x = (1 - u_next) * x0 + u_next * eps                  # DDIM 步，eta = 0
    return x

for w in (1, 4):                                              # 离小模式中心更近的样本比例
    x = cfg_sample(20000, w)
    print(w, (((x[:, None] - MU[:2]) ** 2).sum(-1).argmin(1) == 1).mean())   # 0.40, 0.03
```

每步两次网络调用（实现中把两个分支拼成一个 batch），所以 CFG 把采样成本翻倍。把两次调用蒸馏成一次、让网络直接以 $`w`$ 为输入，是引导蒸馏（Meng et al. 2022；FLUX.1 的 guidance-distilled 版本属于这一类），见 [15 章](15-trajectory-distillation.md)。

**推导起点：** 分解式移项得到隐式分类器；全期望公式拆开条件丢弃的损失；08 章换算的仿射性。

## 4. “锐化分布”的解释：对在哪里，错在哪里

### 4.1 对的部分：每个噪声水平上，它是一个密度的 score

把 $`\tilde s=(1-w)\nabla\log p_u(x)+w\nabla\log p_u(x\mid c)`$ 的两项合进一个对数：

```math
\tilde s(x,u)=\nabla_x\log\tilde p_u(x),\qquad
\tilde p_u(x)\ \propto\ p_u(x\mid c)^{\,w}\,p_u(x)^{\,1-w}\ \propto\ p_u(x\mid c)\,p_u(c\mid x)^{\,w-1}.
```

第二个正比号用了贝叶斯公式 $`p_u(x\mid c)/p_u(x)=p_u(c\mid x)/p(c)`$。读法：在条件分布的基础上，按“隐式分类器的把握”的 $`w-1`$ 次方重新加权。$`w\gt1`$ 时，容易被认作 $`c`$ 的区域被抬高，与其他条件混淆的区域被压低。这是“锐化”一词的来源，也是对 CFG 在**单个噪声水平上**做了什么的准确描述。

### 4.2 错的部分：这族密度不是任何分布的加噪过程

06 章的结论是有前提的：沿 $`\nabla\log q_u`$ 走反向 SDE 或概率流 ODE，终点分布是 $`q_0`$，要求 $`\{q_u\}`$ 是**同一个** $`q_0`$ 加噪得到的一族边缘，

```math
q_u(x)=\int q_0(x_0)\,\mathcal N\big(x;\alpha_ux_0,\sigma_u^2I\big)\,dx_0 .
```

锐化分布族 $`\{\tilde p_u\}`$ 不满足这个前提。$`\tilde p_u`$ 是“先各自加噪，再取幂相乘”；$`\tilde p_0`$ 的加噪版本是“先取幂相乘，再加噪”。加噪是与高斯核做卷积，取幂是逐点的非线性运算，两者不交换。因此 $`\tilde s`$ 在 $`u\gt0`$ 处不是 $`\tilde p_0`$ 的带噪 score，沿它采样的终点分布也就不是 $`\tilde p_0`$。

“锐化分布”因此只是一个解释：它说对了每一步的方向，说不出终点。下面用高斯例子把“终点到底是什么”算出来。

### 4.3 推导：高斯例子里的三个不同答案

取一维高斯对：无条件 $`p(x_0)=\mathcal N(0,1)`$，条件 $`p(x_0\mid c)=\mathcal N(\mu,c^2)`$。用 09 章 §3 的坐标 $`\bar x=x/\alpha`$、$`\bar\sigma=\sigma/\alpha`$，此时 $`\bar x=x_0+\bar\sigma\epsilon`$，结论与路径的具体选择无关。独立高斯相加方差相加：

```math
p_{\bar\sigma}(\bar x)=\mathcal N(0,\,1+\bar\sigma^2),\qquad p_{\bar\sigma}(\bar x\mid c)=\mathcal N(\mu,\,c^2+\bar\sigma^2).
```

高斯 $`\mathcal N(m,V)`$ 的 score 是 $`-(\bar x-m)/V`$。引导 score 是两个线性函数的组合，仍然线性：

```math
\tilde s(\bar x,\bar\sigma)=-\frac{w\,(\bar x-\mu)}{c^2+\bar\sigma^2}-\frac{(1-w)\,\bar x}{1+\bar\sigma^2}
=-P(\bar\sigma)\,\big(\bar x-m(\bar\sigma)\big),\qquad
P(\bar\sigma)=\frac{w}{c^2+\bar\sigma^2}+\frac{1-w}{1+\bar\sigma^2},\quad
P\,m=\frac{w\,\mu}{c^2+\bar\sigma^2}.
```

$`P`$ 是 $`\tilde p_{\bar\sigma}`$ 的精度（方差的倒数），$`m`$ 是它的均值。

**答案一：真实条件分布。** 标准差 $`c`$，均值 $`\mu`$。

**答案二：锐化分布 $`\tilde p_0`$。** 令 $`\bar\sigma=0`$：

```math
\text{精度 } P(0)=\frac{w}{c^2}+1-w,\qquad \text{标准差 }\Big(\frac{w}{c^2}+1-w\Big)^{-1/2},\qquad \text{均值 }\frac{w\mu/c^2}{w/c^2+1-w}.
```

**先确认 §4.2 的论断。** $`\tilde p_0`$ 加噪后的方差应是 $`1/P(0)+\bar\sigma^2`$。取 $`c=0.5`$、$`w=3`$：$`P(0)=10`$，在 $`\bar\sigma=1`$ 处加噪版本的精度是 $`1/(0.1+1)=0.91`$，而 $`P(1)=3/1.25-2/2=1.4`$。两者不等，$`\tilde s`$ 不是 $`\tilde p_0`$ 的带噪 score。更进一步，若 $`\{\tilde p_{\bar\sigma}\}`$ 是某个分布的加噪族，$`1/P(\bar\sigma)-\bar\sigma^2`$ 应当是那个分布的方差，与 $`\bar\sigma`$ 无关；实际上它在 $`\bar\sigma=0`$ 处是 $`0.1`$，在 $`\bar\sigma=1`$ 处是 $`-0.29`$。所以 $`\{\tilde p_{\bar\sigma}\}`$ 不是**任何**分布的加噪过程。

**答案三：引导 ODE 的终点。** 09 章 §3.1 给出 $`(\bar\sigma,\bar x)`$ 坐标下的概率流 ODE $`d\bar x/d\bar\sigma=\epsilon=-\bar\sigma\,s`$。代入引导 score：

```math
\frac{d\bar x}{d\bar\sigma}=\bar\sigma\,P(\bar\sigma)\,\big(\bar x-m(\bar\sigma)\big).
```

这是线性 ODE。取两条轨迹相减，记差为 $`\delta`$，$`m`$ 项消去：

```math
\frac{d\delta}{d\bar\sigma}=\bar\sigma\,P(\bar\sigma)\,\delta\quad\Longrightarrow\quad
\ln\frac{\delta(\Sigma)}{\delta(0)}=\int_0^{\Sigma}\bar\sigma\,P(\bar\sigma)\,d\bar\sigma .
```

所有轨迹之间的距离按同一个因子缩放，所以分布的标准差也按这个因子缩放。用 $`\int\frac{\bar\sigma}{a+\bar\sigma^2}d\bar\sigma=\tfrac12\ln(a+\bar\sigma^2)`$ 算积分：

```math
\int_0^{\Sigma}\bar\sigma P\,d\bar\sigma=\frac w2\ln\frac{c^2+\Sigma^2}{c^2}+\frac{1-w}{2}\ln(1+\Sigma^2).
```

采样从 $`\bar\sigma=\Sigma`$ 处的无条件边缘出发，标准差 $`\sqrt{1+\Sigma^2}`$。终点标准差是它除以缩放因子：

```math
\mathrm{std}_{\mathrm{ODE}}=\sqrt{1+\Sigma^2}\cdot\Big(\frac{c^2}{c^2+\Sigma^2}\Big)^{w/2}(1+\Sigma^2)^{(w-1)/2}
=c^{\,w}\Big(\frac{1+\Sigma^2}{c^2+\Sigma^2}\Big)^{w/2}\ \xrightarrow{\ \Sigma\to\infty\ }\ \boxed{\,c^{\,w}\,}
```

上面把无条件标准差取成了 1。一般情形记无条件、条件标准差为 $`\varsigma_\varnothing`$、$`\varsigma_c`$，把 $`\bar x`$ 与 $`\bar\sigma`$ 同除以 $`\varsigma_\varnothing`$ 就回到上面的设定（$`c=\varsigma_c/\varsigma_\varnothing`$），终点标准差是 $`\varsigma_\varnothing\,c^{w}=\varsigma_c^{\,w}\varsigma_\varnothing^{\,1-w}`$，即

```math
\log\mathrm{std}_{\mathrm{ODE}}=\log\varsigma_\varnothing+w\,(\log\varsigma_c-\log\varsigma_\varnothing).
```

**引导 ODE 对标准差的对数做了与 CFG 公式同形的线性外推。** $`w=0`$ 给出无条件的宽度，$`w=1`$ 给出条件的宽度，$`w\gt1`$ 按几何级数继续收窄。

**终点的均值。** 对同一个线性 ODE 取期望，均值 $`M(\bar\sigma)=\mathbb E[\bar x]`$ 满足 $`dM/d\bar\sigma=\bar\sigma P\,(M-m)`$。记缩放因子 $`\varphi(\bar\sigma)=\exp\int_0^{\bar\sigma}rP(r)\,dr=\big(\tfrac{c^2+\bar\sigma^2}{c^2}\big)^{w/2}(1+\bar\sigma^2)^{-(w-1)/2}`$，它满足 $`\varphi'=\bar\sigma P\varphi`$，所以 $`\tfrac{d}{d\bar\sigma}(M/\varphi)=-\bar\sigma P\,m/\varphi`$（积分因子法）。从 $`\Sigma`$ 积到 0，起点项 $`M(\Sigma)/\varphi(\Sigma)=0`$（起点均值为零），代入 $`P\,m=w\mu/(c^2+\bar\sigma^2)`$ 并令 $`r=\bar\sigma^2`$：

```math
M_{\mathrm{ODE}}=\int_0^\infty\frac{\bar\sigma\,P\,m}{\varphi}\,d\bar\sigma=\frac{w\mu\,c^{w}}{2}\int_0^\infty(c^2+r)^{-w/2-1}(1+r)^{(w-1)/2}\,dr .
```

$`w=1`$ 时积分是 $`2/c`$，$`M=\mu`$；$`w=3`$ 时被积函数是 $`(1+r)(c^2+r)^{-5/2}`$，积出来 $`M=\mu\,(1+2c^2)`$，$`c=0.5`$ 时为 $`1.5\mu`$。引导 SDE 的漂移是 ODE 的两倍并且每步注入噪声，均值与方差的算法相同，留作练习 1。

三个答案放在一起（$`c=0.5`$，$`\mu=1`$）：

| $`w`$ | 真实条件（均值, 标准差） | 锐化分布 $`\tilde p_0`$ | 引导 SDE 终点 | 引导 ODE 终点 |
| ---: | --- | --- | --- | --- |
| 1 | 1.00, 0.500 | 1.00, 0.500 | 1.00, 0.500 | 1.00, 0.500 |
| 2 | 1.00, 0.500 | 1.14, 0.378 | 1.25, 0.331 | 1.38, 0.250 |
| 3 | 1.00, 0.500 | 1.20, 0.316 | 1.31, 0.258 | 1.50, 0.125 |
| 5 | 1.00, 0.500 | 1.25, 0.250 | 1.33, 0.192 | 1.50, 0.031 |

![一维高斯例子。左：w=3 时五条密度曲线，无条件分布最宽，条件分布以 1 为中心，锐化分布、引导 SDE 输出、引导 ODE 输出依次更窄并向右偏，ODE 输出是位于 1.5 的尖峰。中：终点标准差随 w 的变化（对数纵轴），条件分布恒为 0.5，锐化分布与 SDE 输出缓慢下降，ODE 输出沿直线 c 的 w 次方下降到 0.004。右：终点均值随 w 的变化，条件分布恒为 1，锐化分布升到 1.28，SDE 输出升到 1.33，ODE 输出在 w 约为 4 处升到约 1.52 的峰值，w=8 时回落到 1.43](../assets/book10-gaussian-closed-form.png)

三件事从这张表读出来：

1. $`w\gt1`$ 时四列互不相同。“CFG 从 $`p(x\mid c)^wp(x)^{1-w}`$ 采样”对 ODE 和 SDE 都不成立。
2. 同一个引导 score，ODE 与 SDE 的终点分布不同。不引导时两者终点相同（06 章），靠的正是“score 来自同一个加噪过程”这个前提；前提不成立，等价性也就没有了。
3. 采样得到的分布比锐化分布**更窄、偏得更远**。每个噪声水平都把分布朝 $`\tilde p_{\bar\sigma}`$ 收一次，收缩因子沿轨迹相乘；而高噪声处 $`\tilde p_{\bar\sigma}`$ 的均值 $`m(\bar\sigma)`$ 在 $`w\mu`$ 附近（$`\bar\sigma\to\infty`$ 时 $`P\to1/\bar\sigma^2`$，$`m\to w\mu`$），轨迹先被拉向那里。这个均值外推是 §6 的主题。

闭式可以用数值积分核对：直接沿 $`\bar\sigma`$ 从大到小积分均值与方差的方程（ODE 的方差方程是 $`dV/d\bar\sigma=2\bar\sigma PV`$，SDE 的见练习 1）。

```python
import numpy as np
c, mu, w = 0.5, 1.0, 3.0
P  = lambda s: w / (c**2 + s**2) + (1 - w) / (1 + s**2)       # 引导 score 的精度 P(σ̄)
Pm = lambda s: w * mu / (c**2 + s**2)                         # P·m
print((w / c**2 + 1 - w) ** -0.5, c**w)                       # 0.316  0.125：锐化分布与引导 ODE 的标准差

def endpoint(k):                      # k=1：引导 ODE；k=2：引导 SDE。从 σ̄=1e4 积到 0
    s = np.geomspace(1e4, 1e-6, 400001)
    m, V = 0.0, 1 + s[0] ** 2                                 # 起点：无条件边缘 N(0, 1+Σ²)
    for a, b in zip(s[:-1], s[1:]):
        h, sm = b - a, (a + b) / 2                            # 中点法
        m_half = m + h / 2 * k * a * (P(a) * m - Pm(a))
        V_half = V + h / 2 * (2 * k * a * P(a) * V - (k - 1) * 2 * a)
        m += h * k * sm * (P(sm) * m_half - Pm(sm))           # dm/dσ̄ = kσ̄(P m − P·m)
        V += h * (2 * k * sm * P(sm) * V_half - (k - 1) * 2 * sm)   # dV/dσ̄ = 2kσ̄PV − (k−1)·2σ̄
    return round(float(m), 3), round(float(V**0.5), 3)

print(endpoint(1), endpoint(2))       # (1.5, 0.125) (1.312, 0.258)
```

### 4.4 二维混合上的同一件事

![四幅图，w=3。第一幅真实条件密度，大小两个模式，小模式占比 0.40。第二幅锐化分布，小模式变淡，占比 0.28。第三幅引导 ODE 样本的直方图，大模式向左偏离等高线中心并收窄，小模式几乎消失，占比 0.09。第四幅引导 SDE 样本的直方图，小模式占比 0.11，大模式偏移较小](../assets/book10-sharpened-vs-sampled.png)

混合分布上没有闭式终点，但 $`\tilde p_0`$ 可以在网格上直接算，引导采样可以用精确 score 跑。$`w=3`$ 时类 $`c`$ 的小模式占比：真实 0.40，锐化分布 0.28，引导 SDE 0.11，引导 ODE 0.09。大模式的中心：锐化分布仍在 $`(-1.20,0.00)`$，ODE 样本移到 $`(-1.38,0.12)`$，标准差从 0.30 降到 0.26。方向与高斯例子一致：实际采样比锐化分布丢掉更多的小模式，并把留下的模式推离其他类。

Bradley 与 Nakkiran（2024）对此给出了一般性的刻画：CFG 配 DDPM 与配 DDIM 得到不同的分布，两者都不是锐化分布；在连续极限下，CFG 等价于“对条件分布做 DDIM 预测，再朝某个锐化分布做 Langevin 校正”的交替，即一个预测–校正采样器。

**推导起点：** 引导 score 写成一个对数的梯度；06 章结论的前提是“同一个 $`q_0`$ 的加噪族”；线性 ODE 两条轨迹之差。

## 5. 引导强度：多样性换保真度

![五幅散点图，w 分别为 0、1、2、4、8。w=0 时样本覆盖全部四个团。w=1 时样本落在类 c 的两个团上，小模式占比 0.40。w=2 时小模式变稀且偏离另一类，占比 0.21。w=4 时小模式只剩零星样本，占比 0.03，大模式整体左移。w=8 时小模式消失，大模式移到等高线左缘之外并明显收窄](../assets/book10-guidance-sweep.png)

| $`w`$ | 小模式占比（真实 0.40） | 大模式中心（真实 $`(-1.20,\,0)`$） | 大模式标准差（真实 0.30） |
| ---: | ---: | --- | ---: |
| 1 | 0.40 | $`(-1.20,\ 0.00)`$ | 0.30 |
| 2 | 0.21 | $`(-1.29,\ 0.08)`$ | 0.27 |
| 4 | 0.03 | $`(-1.47,\ 0.14)`$ | 0.25 |
| 8 | 0.00 | $`(-1.77,\ 0.17)`$ | 0.21 |

三个现象，对应 §4.1 的权重 $`p_u(c\mid x)^{w-1}`$：

- **模式之间：丢掉与其他条件混淆的模式。** 小模式紧挨另一类的宽团，在中高噪声水平上两者混成一片，那里 $`p_u(c\mid x)`$ 明显小于 1；大模式周围没有别的类，$`p_u(c\mid x)`$ 接近 1。重新加权把质量从小模式搬到大模式。走哪个模式是在高噪声阶段决定的，所以这一步的效果最大。图像上对应的现象：同一提示词下构图、姿态、背景的种类变少，样本趋向该条件“最典型”的样子。
- **模式内部：收窄。** §4.3 的 $`c^w`$。图像上对应细节更确定、纹理更“干净”。
- **整体：朝远离其他条件的方向平移。** 大模式中心从 $`-1.20`$ 移到 $`-1.77`$，已经在真实条件分布的外围。这一点在 §6 展开。

这是一条真正的权衡曲线。CFG 原论文在 ImageNet 64×64 上扫描引导强度：FID（同时惩罚质量差与覆盖不足）在很小的强度处最优（原文表 1 的 $`p_{\mathrm{uncond}}=0.1`$ 一列：$`w'=0.1`$，本书记号 $`w=1.1`$，FID 1.55），之后变差；IS（只看单张样本的类别可辨性）一路上升到 $`w'=4`$ 时的 260.2。文生图系统常用 $`w`$ 在 5 到 10 之间，远在 FID 最优点右侧，因为用户要的是单张图好看、贴合提示词，不是覆盖整个分布。precision / recall 把这两个轴分开度量，见 [14 章](14-evaluation.md)。

**这里的模型是精确的，所以 $`w=1`$ 就是正确答案，任何 $`w\gt1`$ 都在偏离它。** 引导在实践中有益，是因为真实模型在 $`w=1`$ 时过宽（§1.2）；“模型不完美时引导修了什么”在 [§7](#7-只在需要的地方引导guidance-interval-与-autoguidance) 用一个不完美的模型来看。

## 6. 大引导强度为什么过饱和：在数据预测空间看

大引导强度下图像颜色过饱和、对比度过高、细节被抹平。在 $`\epsilon`$ 空间里这个现象不直观，换到数据预测 $`\hat x_0`$ 就能直接读出来。

### 6.1 推导：高噪声处，引导把均值之差放大 $`w`$ 倍

§3.3 给出 $`\hat x_0^{\,w}=\hat x_0^{\varnothing}+w(\hat x_0^{c}-\hat x_0^{\varnothing})`$。精确模型的数据预测是后验均值（Tweedie，04 章）：$`\hat x_0^{c}=\mathbb E[x_0\mid x_u,c]`$，$`\hat x_0^{\varnothing}=\mathbb E[x_0\mid x_u]`$。

在噪声端 $`u\to1`$，$`x_u`$ 几乎不含 $`x_0`$ 的信息，后验退回先验：$`\hat x_0^{c}\to\mathbb E[x_0\mid c]`$，$`\hat x_0^{\varnothing}\to\mathbb E[x_0]`$。于是

```math
\hat x_0^{\,w}\ \xrightarrow{\ u\to1\ }\ \mathbb E[x_0]+w\,\big(\mathbb E[x_0\mid c]-\mathbb E[x_0]\big).
```

**条件均值与全局均值之差被放大了 $`w`$ 倍。** 数据本身是有界的（图像像素在 $`[-1,1]`$），这个外推值没有理由还在界内。举例：某个提示词对应的图像平均亮度比全体图像高 0.3，$`w=7.5`$ 时第一步的数据预测要求平均亮度高出 2.25，超出像素范围一倍多。

![三幅图。左：二维数据散点与数据范围虚线框，从全局均值出发沿指向类 c 均值的方向，w=1、2 的预测点在数据内部，w=4 的点落在框的边缘之外，w=8 的点远在框外约 5.5 处。中：采样过程中引导后的数据预测的最大坐标绝对值的 95% 分位数，w=4 在 u 大于 0.7 时略高于数据范围，w=8 在 u 大于 0.6 时达到 5 以上，随后各条曲线在 u 约 0.5 处回落并汇合。右：条件与空条件数据预测之差的均值随 u 下降，从 u=1 处的 0.73 降到 0，w 越大下降越早](../assets/book10-x0-overshoot.png)

左图是 toy 在 $`u=1`$ 处的情形：$`w=4`$ 的预测点已经在数据范围（虚线框，覆盖 99.9% 的数据）之外，$`w=8`$ 的在 5.5 处，数据范围只到 2.5。

### 6.2 为什么后面的步骤修不回来

DDIM 的一步是 $`x_{u'}=\alpha_{u'}\hat x_0^{\,w}+\sigma_{u'}\tilde\epsilon`$：下一个状态的信号部分直接由 $`\hat x_0^{\,w}`$ 决定。三件事叠在一起：

1. **早期步骤决定低频内容。** 高噪声下只有低频分量（整体亮度、主色调、大块明暗）的信噪比够高，它们在采样的前一段就被定下来（[13 章](13-high-resolution-efficiency.md)）。上面的均值外推恰好作用在这些分量上。
2. **引导的力量随噪声降低而消失。** 右图：$`\Vert\hat x_0^{c}-\hat x_0^{\varnothing}\Vert`$ 从 $`u=1`$ 的 0.73 降到 $`u=0.1`$ 的 0.01 以下。低噪声下 $`x_u`$ 自己已经确定了 $`x_0`$，条件不再提供新信息，两个分支给出相同的预测。早期推出去的偏移，后期没有反方向的力拉回来。$`w`$ 越大，样本越早被推到“条件无歧义”的区域，差分消失得越早。
3. **网络离开了训练分布。** 训练时 $`x_u`$ 来自真实数据加噪，$`\hat x_0`$ 的目标始终在数据范围内。被外推过的状态是网络没见过的输入，它的输出不再可靠，误差在迭代中累积（Imagen §2.3 称之为训练–测试不匹配）。真实网络在这里比 toy 更糟，toy 的 score 在数据范围外仍然精确。

中图是 toy 的结果：$`w=8`$ 时 $`\hat x_0^{\,w}`$ 在前 40% 的采样过程里都在数据范围之外；最终样本没有飞出去，但大模式中心停在了 $`-1.77`$（§5 的表），这就是像素空间里“颜色被推向极端”的二维版本。§4.3 的高斯例子给出同样的数字感：$`w=3`$ 时终点均值从 1 被推到 1.5，标准差从 0.5 缩到 0.125，偏移是原标准差的一倍、新标准差的四倍。

零终端 SNR 的模型（08 章 §6）第一步恰好在 $`\alpha=0`$ 处，$`\hat x_0^{\,w}`$ 精确等于上面的外推式，过曝最明显。08 章留到这里的“引导结果做方差重缩放”就是针对它。

### 6.3 修正方法

| 方法 | 做法 | 针对的环节 |
| --- | --- | --- |
| 静态阈值 | 每步把 $`\hat x_0^{\,w}`$ 裁剪到 $`[-1,1]`$ | 越界；大量像素贴在边界上，仍然过饱和 |
| 动态阈值（Imagen §2.3） | 取 $`\lvert\hat x_0^{\,w}\rvert`$ 的某个高分位数 $`s`$；若 $`s\gt1`$，裁剪到 $`[-s,s]`$ 再除以 $`s`$ | 越界，同时把贴边的像素拉回内部 |
| CFG rescale（Lin et al. §3.4） | 把引导结果的标准差缩回条件分支的标准差，再与原结果按 $`\phi`$ 混合（原文建议 $`\phi=0.7`$） | 幅度被放大 |
| Guidance interval（§7） | 高噪声段不引导 | 均值外推发生的时段 |
| APG（Sadat et al. 2024） | 把引导增量分解为平行与垂直于条件预测的分量，压低平行分量 | 平行分量主要造成过饱和，垂直分量主要提升质量 |

```python
def guide_x0(x0_c, x0_u, w, phi=0.7, q=0.995):            # 输入为两个分支的 \hat x_0，形状 (B, C, H, W)
    x0 = x0_u + w * (x0_c - x0_u)                         # CFG
    std = lambda t: t.flatten(1).std(1)[:, None, None, None]
    x0 = phi * x0 * std(x0_c) / std(x0) + (1 - phi) * x0  # rescale：标准差缩回条件分支的水平
    s = torch.quantile(x0.flatten(1).abs(), q, dim=1).clamp(min=1.0)[:, None, None, None]
    return x0.clamp(-s, s) / s                            # 动态阈值
```

rescale 原文是对模型输出做的，这里写成 $`x_0`$ 形式以便与阈值放在一起；实际系统通常二选一。DPM-Solver++ 改用数据预测形式的原因也在这里（[09 章 §5.5](09-samplers.md)）：$`\hat x_0`$ 有界、可以截断，高阶外推才稳定。

**推导起点：** $`x_0`$ 形式的 CFG；$`u\to1`$ 时后验均值退回先验均值。

## 7. 只在需要的地方引导：guidance interval 与 autoguidance

前面的 toy 用的是精确模型，引导只有坏处。现在换成一个**不完美的模型**来看引导修了什么：把每个高斯团加宽（方差加 $`0.25^2`$），用这个加宽分布的精确 score 当作“模型”。它模拟 §1.2 的缺陷，即学到的分布比真实分布宽，样本落在真实分布的低密度区。度量两个量：小模式占比（多样性，真实 0.40），以及落在真实条件分布 99% 最高密度区之外的样本比例（离群，理想 1%）。

![四幅散点图，均为不完美模型。第一幅不引导，两个团比等高线宽，小模式占比 0.40，离群 6.5%。第二幅全程 CFG w=4，小模式几乎消失占比 0.03，大模式左移，离群 9.0%。第三幅只在 u 不超过 0.5 时引导，两个模式都在，占比 0.29，离群 3.6%。第四幅 autoguidance w=4，两个团都收紧到等高线中心，占比 0.37，离群 0.0%](../assets/book10-interval-autoguidance.png)

| 方法 | 小模式占比 | 离群比例 |
| --- | ---: | ---: |
| 不引导（$`w=1`$） | 0.40 | 6.5% |
| CFG，全程 $`w=4`$ | 0.03 | 9.0% |
| CFG，只在 $`u\le0.5`$ 引导 | 0.29 | 3.6% |
| Autoguidance，$`w=4`$ | 0.37 | 0.0% |

全程 CFG 丢掉了小模式，离群比例反而上升：它把大模式整体推离了真实分布（§6）。另外两种方法分别针对 CFG 的两个问题。

### 7.1 Guidance interval

Kynkäänniemi et al.（2024）把引导强度写成噪声水平的函数，只在一个区间内引导（原文式 (6)）：

```math
w(\bar\sigma)=\begin{cases}w,&\bar\sigma\in(\bar\sigma_{\mathrm{lo}},\bar\sigma_{\mathrm{hi}}]\\ 1,&\text{其他}\end{cases}
```

三段的作用正是前两节的内容：**高噪声段**的引导决定走哪个模式并做均值外推，是多样性损失和过饱和的主要来源，应当关掉；**中间段**的引导让样本更果断地落到某一组特征上，是质量提升的来源；**低噪声段**两个分支的预测几乎相同（§6.2 的右图），引导没有作用，关掉还能省一半的网络调用。toy 里只关掉高噪声段，小模式占比从 0.03 回到 0.29，离群比例降到 3.6%。原文（§4.1）在 ImageNet-512 的 EDM2-XXL 上把全程 CFG 的 FID 1.81 降到 1.40，引导只施加在 32 步中的 6 步。

### 7.2 Autoguidance

CFG 的差分 $`\epsilon_c-\epsilon_\varnothing`$ 把两件事绑在一起：条件更强（远离其他条件），以及样本更靠近高密度区。Karras et al.（2024）把第二件事单独拿出来。引导公式不变，只把空条件分支换成**同一个条件模型的一个更差的版本**（更小的网络、更短的训练）：

```math
D_w(x;\bar\sigma,c)=D_0(x;\bar\sigma,c)+w\,\big[D_1(x;\bar\sigma,c)-D_0(x;\bar\sigma,c)\big],
```

$`D_1`$ 是主模型的去噪器（数据预测），$`D_0`$ 是差模型（原文式 (3)，写成 $`wD_1+(1-w)D_0`$）。两个模型都带条件 $`c`$，差分里不再含“$`c`$ 对其他条件”的对比，所以不搬运模式之间的质量。两个模型犯同一类错误，把质量摊到低密度区，差模型摊得更多；差分因此指向“摊得更少”的方向，即数据流形。按 §4.1 的读法，$`D_w`$ 对应 $`p_1\,(p_1/p_0)^{w-1}`$：主模型比差模型更有把握的地方被抬高。

toy 里差模型取加宽更多的条件分布（方差加 $`0.6^2`$）。结果是两个模式都留下（占比 0.37），样本收紧到真实分布的核心区域。原文表 1：ImageNet-512 的 EDM2-XXL，不引导 1.91，CFG 1.81，guidance interval 1.40，autoguidance 1.25；ImageNet-64 的 EDM2-S，不引导 1.58，CFG 1.48，autoguidance 1.01。§4 的结论对它同样适用：$`w`$ 过大时团会收得比真实分布更窄（图中已经如此），它也不是从某个闭式分布采样。

两种方法的共同点是把 CFG 的效果拆开：时间上拆（哪些噪声水平需要引导），成分上拆（条件对比与质量修正）。

## 8. 条件怎样进入网络

引导回答“采样时用哪个方向”。它的前提是网络 $`\epsilon_\theta(x,u,c)`$ 能读到 $`c`$。条件的形状决定接口：与图像同网格的图、一组 token、一个向量，各有一种自然的注入方式。

```mermaid
flowchart LR
  accTitle: 三种条件注入接口
  accDescr: 同网格的条件图沿通道与带噪输入拼接后进入卷积；一组条件 token 作为交叉注意力的键和值，被每个空间位置查询；单个条件向量经线性层变成逐通道的缩放和平移，作用在归一化之后的特征上。
  A["条件图（同网格）"] -->|沿通道拼接| X["带噪输入"]
  X --> N["去噪网络的特征 h"]
  T["条件 token（L 个）"] -->|键与值| CA["交叉注意力"]
  N -->|查询| CA
  CA --> N
  V["条件向量（1 个）"] -->|线性层| G["逐通道缩放与平移"]
  G -->|作用在归一化后的 h 上| N
```

### 8.1 三种接口

**拼接（concatenation）。** 条件是与 $`x_u`$ 同分辨率的张量，沿通道拼在输入上。第一层卷积对拼接后的输入是线性的：

```math
W*[x_u;\,c]=W_x*x_u+W_c*c ,
```

即每个位置读到自己邻域内的条件值。条件与输出逐像素对齐这一先验是结构自带的，不用学。超分辨率的低分辨率图、修复的掩码与已知区域、深度图、图生视频里沿帧复制的首帧潜变量，都走这条路。**表达不了的**：没有空间对应关系的条件（文本；姿态不同的参考图）。输入通道数固定，条件的个数也就固定。

沿 **token 序列轴**拼接是它在 Transformer 里的推广：条件 token 与图像 token 排进同一个序列，自注意力让任意两个 token 交互。它不要求空间对齐，条件 token 自己也被逐层更新；代价是注意力成本按 $`(L_x+L_c)^2`$ 增长。SD3 的文本 token、FLUX.1 Kontext 的参考图 token 都这样进入网络（[12 章](12-architectures.md)；[Kontext 阅读卡](../readings/flux-kontext-2025.md)）。

**交叉注意力（cross-attention）。** 条件是 $`L_c`$ 个 token。图像特征出查询，条件出键和值：

```math
A=\mathop{\mathrm{softmax}}\nolimits\big(QK^\top/\sqrt d\,\big)\in\mathbb R^{L_q\times L_c},\qquad O=A\,V .
```

每个空间位置按自己的内容给各个条件 token 分配权重，再取它们的值的加权平均。它能表达**“哪个位置读哪个词”**这种随位置变化的路由，条件长度可变，成本是 $`L_q\times L_c`$（SD 1.x 在 64×64 层是 $`4096\times77`$）。**表达不了的**：条件只有一个 token 时，softmax 只有一项，$`A\equiv1`$，所有位置读到同一个向量 $`V_1`$，注意力退化成一个与位置无关的偏置，路由能力为零。空间对齐也没有结构上的保证，要靠学。完整的张量形状、mask 与 CLIP 输出的取法见[条件注意力阅读卡](../readings/conditioning-attention.md)。

**归一化调制（adaLN / AdaGN / FiLM）。** 条件是一个向量。线性层把它映成逐通道的缩放与平移，作用在归一化之后的特征上：

```math
h'=\gamma(c)\odot\mathrm{Norm}(h)+\beta(c),\qquad \gamma(c),\beta(c)\in\mathbb R^{C}.
```

这里的 $`\gamma,\beta`$ 是本节的局部记号（缩放与平移，12 章沿用）。所有空间位置共用同一组 $`(\gamma,\beta)`$。它是**乘性的**：条件可以整通道地打开或关掉特征，这是加法注入做不到的。扩散时间 $`u`$、类别、池化后的文本向量、SDXL 的分辨率与裁剪参数都适合这样进入网络。ADM §3.1 的 AdaGN 把时间与类别嵌入合起来做调制，比“相加后再 GroupNorm”的 FID 好两个点（13.06 对 15.08，原文表 3，70 万步）。**表达不了的**：任何随位置变化、或需要逐 token 细节的条件；信息瓶颈是一个 $`C`$ 维向量。DiT 的 adaLN-Zero 在 [12 章](12-architectures.md)。

| 接口 | 条件的形状 | 能表达 | 表达不了 | 额外成本 |
| --- | --- | --- | --- | --- |
| 通道拼接 | 同网格的图 | 逐像素对齐的约束 | 无空间对应的条件；可变个数 | 输入层多几个通道 |
| 序列拼接 | 任意 token | 任意两两交互，条件也被更新 | 无结构限制，受成本限制 | $`(L_x+L_c)^2`$ |
| 交叉注意力 | $`L_c`$ 个 token | 随位置变化的路由，可变长度 | 单 token 时退化为全局偏置；无对齐先验 | $`L_q L_c`$ |
| 归一化调制 | 一个向量 | 全局的、乘性的通道门控 | 空间结构，逐 token 细节 | 一个线性层 |

### 8.2 代码

```python
import torch, torch.nn.functional as Fn
B, C, H, W, L, d = 2, 8, 4, 4, 5, 8
h = torch.randn(B, C, H, W)                                   # 网络特征
c_map, c_tok, c_vec = torch.randn(B, 3, H, W), torch.randn(B, L, d), torch.randn(B, d)

out_cat = torch.nn.Conv2d(C + 3, C, 3, padding=1)(torch.cat([h, c_map], 1))    # 拼接

q = h.flatten(2).transpose(1, 2)                              # 查询 Q: (B, HW, C)
A = torch.softmax(q @ c_tok.transpose(1, 2) / d**0.5, -1)     # 权重 A: (B, HW, L)
out_attn = q + A @ c_tok                                      # 交叉注意力（省略投影矩阵）

gamma, beta = torch.nn.Linear(d, 2 * C)(c_vec).chunk(2, -1)   # 逐通道 γ(c), β(c)
out_film = (1 + gamma)[..., None, None] * Fn.group_norm(h, 4) + beta[..., None, None]

A1 = torch.softmax(q @ c_tok[:, :1].transpose(1, 2) / d**0.5, -1)
print(A1.unique())                                            # tensor([1.])：单 token 时权重恒为 1
```

### 8.3 实际系统是组合

经验规则是**让接口匹配条件的几何**：网格走拼接，集合或序列走注意力，全局量走调制。

| 系统 | 时间 $`u`$ 与其他全局量 | 文本 | 图像类条件 |
| --- | --- | --- | --- |
| Stable Diffusion 1.x | 时间嵌入加到每个残差块的特征上 | 77 个 CLIP token，交叉注意力 | 修复版本：掩码与已知区域通道拼接 |
| SDXL | 原始尺寸、裁剪坐标、目标尺寸各做傅里叶编码，与池化文本向量拼接后加到时间嵌入上 | 两个文本编码器的 token 沿通道拼接，交叉注意力 | — |
| Stable Video Diffusion | 同 SD | — | CLIP 图像向量（单 token 交叉注意力，即全局偏置）加首帧潜变量通道拼接 |
| SD3 / FLUX.1 | 时间嵌入加池化 CLIP 文本向量（FLUX.1 的蒸馏版再加引导强度的嵌入），经 adaLN 式的调制进入每个块 | 文本 token 序列拼接，联合注意力（FLUX.1：19 个双流块后接 38 个单流块） | Kontext：参考图 token 序列拼接 |

各行的出处：SD 1.x 取自 CompVis 的官方配置与代码，SDXL 取自论文 §2.1–§2.3，SVD 取自论文 §4.3，SD3 取自论文 §4 与附录 B.2，FLUX.1 取自官方仓库的 `src/flux/model.py` 与 `util.py`。SVD 的两条图像路径正好对应 §8.1 的分工：单个 CLIP 向量经交叉注意力只能给出全局语义，空间细节由通道拼接的首帧潜变量提供。

**推导起点：** 单 token 的 softmax 恒为 1；第一层卷积对拼接输入线性。

## 9. ControlNet：给预训练模型加一个条件

### 9.1 问题

文生图模型已经在数十亿图文对上训练好。现在想加一种新的空间条件（边缘图、深度图、人体骨架），而成对数据少得多。从头训练一个多一路输入的模型不现实；直接微调全部权重，小数据会把大模型学到的东西冲掉。需要一种做法：**训练开始时模型的行为与预训练模型完全相同，之后新条件的影响从零逐渐长出来**。

### 9.2 结构

设预训练网络的一个块是 $`y=F(x;\Theta)`$（原文式 (1)）。ControlNet 冻结 $`\Theta`$，复制一份可训练的 $`\Theta_c`$，用两个**零初始化的 1×1 卷积** $`Z(\cdot;\Theta_{z1})`$、$`Z(\cdot;\Theta_{z2})`$ 把条件 $`c`$ 接进副本、把副本的输出接回主干（原文式 (2)）：

```math
y_c=F(x;\Theta)+Z\big(F(x+Z(c;\Theta_{z1});\,\Theta_c);\ \Theta_{z2}\big).
```

用在 Stable Diffusion 上：复制 U-Net 编码器的 12 个块和中间块；条件图（512×512）先经一个四层卷积的小网络降到 64×64 的潜空间分辨率；副本各块的输出加到主干的 12 条跳连与中间块上。主干保持冻结，训练目标仍是原来的噪声回归（原文式 (5)）。

### 9.3 推导：零初始化为什么既不改输出，又能学

把输出侧的连接写成线性层 $`Z(h)=W_2h+b_2`$，$`h=F(x+Z(c;\Theta_{z1});\Theta_c)`$ 是副本的输出，初始 $`W_2=0`$、$`b_2=0`$；输入侧同理 $`Z(c)=W_1c+b_1`$，初始为零。记损失为 $`L`$，从输出传回来的梯度为 $`\rho=\partial L/\partial y_c`$。

**第 0 步的输出。** $`Z(c;\Theta_{z1})=0`$，副本收到的输入就是 $`x`$，又因为 $`\Theta_c`$ 是 $`\Theta`$ 的拷贝，$`h=F(x;\Theta)=y`$。然后 $`W_2h+b_2=0`$，所以 $`y_c=y`$（原文式 (3)）。无论 $`c`$ 是什么，模型的输出与预训练模型逐位相同。

**第 0 步的梯度。** 对 $`y_c=y+W_2h+b_2`$ 用链式法则：

```math
\frac{\partial L}{\partial W_2}=\rho\,h^\top,\qquad
\frac{\partial L}{\partial b_2}=\rho,\qquad
\frac{\partial L}{\partial h}=W_2^\top\rho .
```

- $`\partial L/\partial W_2=\rho\,h^\top`$：$`h=y`$ 是预训练特征，不为零；$`\rho`$ 是损失对输出的梯度，新任务上不为零。**所以 $`W_2`$ 的梯度非零**，与 $`W_2`$ 自己是不是零无关。
- $`\partial L/\partial h=W_2^\top\rho=0`$：梯度过不了 $`W_2`$。副本 $`\Theta_c`$ 与输入侧连接 $`\Theta_{z1}`$ 都在 $`h`$ 的上游，**它们在第 0 步的梯度恰为零**。

**第 1 步起。** 一步梯度下降（学习率 $`\mathrm{lr}`$）后 $`W_2=-\mathrm{lr}\cdot\rho\,h^\top\neq0`$，$`\partial L/\partial h`$ 不再为零，梯度流进副本和输入侧连接，整条支路开始训练。

**一般原则：乘积的两个因子只置零一个。** 上面的推导只用到一件事：支路的输出是两个因子的乘积。写成一般形式，输出为 $`y_0+A\cdot B`$，$`A`$ 是连接（这里的 $`W_2`$），$`B`$ 是它的输入（这里的 $`h`$），乘积法则给出

```math
\frac{\partial L}{\partial A}\ \propto\ \rho\cdot B,\qquad \frac{\partial L}{\partial B}\ \propto\ \rho\cdot A .
```

每个因子的梯度正比于另一个因子。于是三种初始化的结果一目了然：

| 初始化 | 支路输出 $`A\cdot B`$ | $`A`$ 的梯度 | $`B`$ 及其上游的梯度 |
| --- | --- | --- | --- |
| $`A=0`$，$`B\neq0`$ | 0，不改输出 | 非零，第 0 步就能学 | 第 0 步为零，$`A`$ 离开零之后非零 |
| $`A\neq0`$，$`B\neq0`$ | 非零，第 0 步就改了输出 | 非零 | 非零 |
| $`A=0`$，$`B=0`$ | 0 | 零 | 零，支路学不动（练习 5） |

ControlNet 选第一行：置零连接层、保留副本的预训练权重，另一半好处是 $`h`$ 从第 0 步起就是有意义的特征，而不是随机网络的输出。同一个模式在别处反复出现：LoRA 的低秩增量是两个矩阵的乘积，一个置零、一个随机初始化；扩散 U-Net 每个残差块的最后一个卷积置零；DiT 的 adaLN-Zero 把残差支路的门控 $`\alpha`$ 初始化为零而支路内部随机初始化，$`A`$ 是门控、$`B`$ 是支路输出，[12 章 §3.3](12-architectures.md) 在这个原则上看多层网络怎样逐层解锁；给修复模型新增输入通道时把新通道的卷积权重置零。

### 9.4 代码与实测

```python
import torch
from torch import nn
torch.manual_seed(0)
F = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 8))     # 预训练块 F(·; Θ)，冻结
Fc = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 8))    # 可训练副本 F(·; Θ_c)
Fc.load_state_dict(F.state_dict())
Z1, Z2 = nn.Linear(8, 8), nn.Linear(8, 8)                            # 连接 Z(·; Θ_z1), Z(·; Θ_z2)
for z in (Z1, Z2):
    nn.init.zeros_(z.weight); nn.init.zeros_(z.bias)                 # 零初始化
x, c, target = torch.randn(16, 8), torch.randn(16, 8), torch.randn(16, 8)
y_c = F(x) + Z2(Fc(x + Z1(c)))                                       # ControlNet 式 (2)
print((y_c - F(x)).abs().max().item())                               # 0.0：第 0 步输出不变
((y_c - target) ** 2).mean().backward()
norm = lambda m: sum(p.grad.norm() ** 2 for p in m.parameters()).sqrt().item()
print(norm(Z2), norm(Fc), norm(Z1))                                  # 0.24  0.0  0.0
```

![左：新任务上的损失随训练步的变化（对数纵轴），零初始化的曲线从预训练模型自身的损失 0.036 出发缓慢下降，随机初始化的曲线从 0.086 出发，约 30 步后降到预训练水平以下，之后略低于零初始化。右：零初始化时前 12 步三组参数的梯度范数，输出侧连接始终在 0.01 附近，可训练副本与输入侧连接在第 0 步恰为 0，第 1 步跳到约 0.0001 并继续上升](../assets/book10-zero-init.png)

toy 设定：冻结块之外接一条控制支路，新任务的目标是“预训练输出加上一个依赖 $`c`$ 的小修正”。右图是推导的直接验证：第 0 步只有 $`\Theta_{z2}`$ 有梯度，第 1 步起另外两组参数的梯度从零长出来。左图：零初始化从预训练模型自己的损失（0.036）出发；连接用默认随机初始化时，第 0 步的损失是 0.086，是预训练模型的 2.4 倍，训练的前 30 步花在修复随机支路造成的破坏上。

这个 toy 里随机初始化之后追了上来，因为模型很小、支路直接受监督，破坏修起来便宜。零初始化的保证是**起点不变**，不是收敛更快。在 Stable Diffusion 上代价不同：ControlNet 的消融（原文 §4.2、图 8）把零卷积换成高斯初始化的普通卷积，效果掉到与轻量版相当，原文归因于副本的预训练主干在微调中被破坏。

### 9.5 训练与推理的两个细节

- **训练时把一半的提示词换成空字符串**（原文 §3.3），迫使网络从条件图而不是文本里读语义。训练过程有一个“突然收敛”现象：模型不是逐渐学会跟随条件，而是在某一步（通常一万步以内）突然开始跟随。
- **与 CFG 配合**（原文 §3.4）：条件图只加到条件分支 $`\epsilon_c`$ 上，并按各连接所在的分辨率乘一个权重（CFG resolution weighting）。

### 9.6 相邻方案

- **T2I-Adapter**（2023）：不复制主干，训练一个小的适配器网络，把条件图编码成特征注入冻结的文生图模型。更轻，多个适配器可以组合。
- **IP-Adapter**（2023）：条件是一张参考图的语义。把 CLIP 图像向量投影成 4 个 token，为每个交叉注意力层新增一组只服务图像 token 的键、值投影，与原文本注意力相加：$`Z=\mathrm{Attn}(Q,K,V)+\lambda_{\mathrm{ip}}\,\mathrm{Attn}(Q,K',V')`$（原文 §3.2.2 式 (5)；带权重的形式是 §3.2.3 式 (8)，原文的权重写作 $`\lambda`$，本书的 $`\lambda`$ 留给损失权重）。主干冻结，约 2200 万可训练参数；$`\lambda_{\mathrm{ip}}=0`$ 时退回原模型。
- **FLUX.1 Kontext**（2025）：不走适配器路线。参考图的潜变量 token 接在目标 token 之后沿序列拼接（原文报告通道拼接的效果更差），两组 token 用三维 RoPE 区分：参考图的位置编码在第一个坐标上加一个常数偏移，相当于一个虚拟的时间步。模型从文生图权重出发整体微调。Transformer 架构下序列拼接成了加图像条件的常用做法，见[阅读卡](../readings/flux-kontext-2025.md)。

**推导起点：** $`y_c=y+W_2h+b_2`$ 的链式法则；乘积的两个因子互为对方的梯度系数，只置零一个。

## 10. 论文谱系与阅读指引

按时间顺序。每篇：面对的问题 → 关键想法 → 关键公式 → 留下的问题。

### 10.1 必读

**ADM** — Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021，[arXiv:2105.05233](https://arxiv.org/abs/2105.05233)（2021 年 5 月）。

- **问题：** 扩散模型的似然好，但 ImageNet 上的样本质量落后于 BigGAN；GAN 有截断技巧，扩散模型没有对应的旋钮。
- **关键想法：** 改进 U-Net 架构；用带噪图像上训练的分类器的梯度引导采样，并放大梯度强度来换保真度。
- **关键公式：** 式 (2) 条件反向步正比于无条件步乘分类器；式 (10) 均值平移 $`\Sigma g`$（$`g`$ 是分类器梯度，本章的 $`\kappa`$）；式 (14) 修改后的噪声预测；Algorithm 1（祖先采样）与 Algorithm 2（DDIM）。
- **留下的问题：** 需要额外的带噪分类器；只适用于类别条件。由 CFG 接着解决。
- **阅读顺序：** 先读 §4.1（式 (2)–(10)，对应本章 §2.2 的配方推导）和 §4.2（式 (11)–(14)，本章 §2.1–2.2 的 score 形式）；再读 §4.3 与图 3（强度 1.0 对 10.0）、表 4。§3.1 的 AdaGN 对应本章 §8.1。§3 其余的架构消融属于 [12 章](12-architectures.md)；附录 H 给出式 (2) 的严格依据，第一遍可跳过；§5 看结论即可（表 6：ImageNet 256×256 上 ADM-G 的 FID 为 4.59，再接上采样模型 ADM-U 为 3.94）；附录 G 是 §1.2 提到的降温实验。
- **符号对照：** 原文的反向步写作 $`p(x_t\mid x_{t+1})`$，时间下标比 05 章错一位；$`\sqrt{1-\bar\alpha_t}`$ 是本章的 $`\sigma_u`$；梯度强度 $`s`$ 是本章 §2.2 的 $`w`$。

**CFG** — Ho & Salimans, *Classifier-Free Diffusion Guidance*，[arXiv:2207.12598](https://arxiv.org/abs/2207.12598)（2022 年 7 月；短版见 NeurIPS 2021 workshop）。

- **问题：** 分类器引导要多训练一个分类器，而且它的梯度带有对抗样本的性质。
- **关键想法：** 条件丢弃让一个网络同时学条件与无条件模型；两者之差是隐式分类器的梯度。
- **关键公式：** 式 (6) $`\tilde\epsilon=(1+w')\epsilon_c-w'\epsilon_\varnothing`$；Algorithm 1（联合训练）与 Algorithm 2（采样）。
- **留下的问题：** 每步两次调用；大强度下多样性下降与过饱和；“从哪个分布采样”没有回答。分别由引导蒸馏、guidance interval / autoguidance / APG、Bradley & Nakkiran 接着处理。
- **阅读顺序：** §2 快速过一遍记号（式 (1)–(5)）；§3.1 的分类器引导是本章 §2.2；§3.2 是核心（式 (6) 与隐式分类器的讨论，本章 §3.1–3.2）；然后 §4 的表 1、表 2 与图 4、图 5（FID 与 IS 随强度的相反走向，本章 §5），§4.2 的 $`p_\varnothing`$ 比较。图 2（属于 §3.1）在三个高斯的混合上数值求解分类器引导 $`p(z\mid c)\,p(c\mid z)^{w'}`$，可与本章 §5 的图对照。
- **符号对照：** 原文用 $`z_\lambda`$ 表示带噪变量，$`\lambda=\log(\alpha^2/\sigma^2)`$ 是本书的 $`\ell`$；$`w'=w-1`$；$`p_{\mathrm{uncond}}`$ 是本章的 $`p_\varnothing`$。§3.2 有一段值得留意：网络输出的 score 一般不是保守场，所以引导后的方向不保证是任何分类器的梯度。这与本章 §4.2 是两个层面的问题，前者关于网络，后者对精确 score 也成立。

**ControlNet** — Zhang, Rao & Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*, ICCV 2023，[arXiv:2302.05543](https://arxiv.org/abs/2302.05543)（2023 年 2 月）。

- **问题：** 给大型预训练文生图模型加空间条件，成对数据少，直接微调会破坏原模型。
- **关键想法：** 冻结主干，训练一份编码器副本；用零初始化的卷积连接，使训练起点等于原模型。
- **关键公式：** 式 (2) 的块结构；式 (3) 第一步 $`y_c=y`$；式 (5) 训练目标。
- **留下的问题：** 每种条件一份副本，参数量与主干编码器相当；为 U-Net 设计。T2I-Adapter 做轻；Transformer 架构转向序列拼接。
- **阅读顺序：** §3.1（式 (1)–(3)，本章 §9.2–9.3）→ §3.2（接入 Stable Diffusion 的具体方式，式 (4)）→ §3.3（式 (5)、50% 丢提示词、突然收敛，图 4）→ §3.4（与 CFG 的配合）→ §4.2 的消融（图 8，零卷积换成高斯初始化）。这里的节号与式号按 arXiv v2 起的版本（即 ICCV 版）；v1 的编号不同。零卷积梯度的逐项计算在 arXiv v1 的 §3.1 式 (5)–(8)，ICCV 版移到了补充材料第 5 节，本章 §9.3 已经推完；§4.1、§4.3–4.5 的定性与定量结果浏览即可。
- **符号对照：** 原文的 $`c`$ 是条件（本章沿用），文本条件写作 $`c_t`$、条件图的特征写作 $`c_f`$；$`\Theta_{z1},\Theta_{z2}`$ 与本章相同。

### 10.2 应读

**Guidance interval** — Kynkäänniemi, Aittala, Karras, Laine, Aila & Lehtinen, *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*，[arXiv:2404.07724](https://arxiv.org/abs/2404.07724)（2024 年 4 月）。

- **问题：** 全程用同一个引导强度，高噪声段损害多样性，低噪声段白费计算。
- **关键想法：** 只在中间一段噪声水平上引导。式 (6) 定义区间；图 1、图 2 的一维 toy 展示全程引导丢模式、关掉高噪声段后恢复。
- **结果：** ImageNet-512，EDM2-XXL，FID 1.81（全程 CFG）→ 1.40。
- **留下的问题：** 区间端点要按模型搜索。

**Autoguidance** — Karras, Aittala, Kynkäänniemi, Lehtinen, Aila & Laine, *Guiding a Diffusion Model with a Bad Version of Itself*，[arXiv:2406.02507](https://arxiv.org/abs/2406.02507)（2024 年 6 月）。

- **问题：** CFG 把“条件更强”与“质量更好”绑在一起，并且只能用于条件生成。
- **关键想法：** 用同一模型的弱化版本代替空条件分支。§2 的式 (3)–(5) 是去噪器形式的引导及其密度解读，紧接着指出沿它采样并不遵循那个密度，因为这族密度不是同一个分布的加噪族（本章 §4.2）；§3 用二维 toy 解释 CFG 为什么提升质量。
- **结果：** ImageNet-512 FID 1.25（EDM2-XXL），ImageNet-64 FID 1.01（EDM2-S），见表 1。
- **留下的问题：** 需要保存或另训一个弱模型；弱化的方式与程度要搜索。

### 10.3 了解

- **GLIDE** — Nichol et al.，[arXiv:2112.10741](https://arxiv.org/abs/2112.10741)（2021 年 12 月）。把 CFG 用到文本条件的大模型；与 CLIP 引导对比，人评在真实感与文本一致性上都偏向 CFG。
- **Imagen** — Saharia et al.，[arXiv:2205.11487](https://arxiv.org/abs/2205.11487)（2022 年 5 月）。§2.3 分析大引导强度下 $`\hat x_0`$ 越界，提出动态阈值；§2.2 式 (2) 用的是本书的 $`w`$ 约定。
- **引导蒸馏** — Meng et al., *On Distillation of Guided Diffusion Models*, CVPR 2023，[arXiv:2210.03142](https://arxiv.org/abs/2210.03142)（2022 年 10 月）。先让一个网络直接回归 CFG 组合后的输出，再做步数蒸馏；见 [15 章](15-trajectory-distillation.md)。
- **T2I-Adapter** — Mou et al.，[arXiv:2302.08453](https://arxiv.org/abs/2302.08453)（2023 年 2 月）。冻结主干，训练小适配器提供结构与颜色控制；多个适配器可组合。
- **CFG rescale** — Lin et al., *Common Diffusion Noise Schedules and Sample Steps are Flawed*，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)（2023 年 5 月）。§3.4 式 (13)–(16)；与零终端 SNR 配套（08 章 §6）。
- **IP-Adapter** — Ye et al.，[arXiv:2308.06721](https://arxiv.org/abs/2308.06721)（2023 年 8 月）。解耦交叉注意力注入图像提示，§3.2.2–§3.2.3。
- **CFG 是预测–校正** — Bradley & Nakkiran, *Classifier-Free Guidance is a Predictor-Corrector*，[arXiv:2408.09000](https://arxiv.org/abs/2408.09000)（2024 年 8 月）。说明 CFG 配 DDPM 或 DDIM 都不产生锐化分布，并给出它实际对应的采样器。
- **APG** — Sadat, Hilliges & Weber, *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models*, ICLR 2025，[arXiv:2410.02416](https://arxiv.org/abs/2410.02416)（2024 年 10 月）。把引导增量分解为平行与垂直分量。
- **FLUX.1 Kontext** — Black Forest Labs，[arXiv:2506.15742](https://arxiv.org/abs/2506.15742)（2025 年 6 月）。参考图以序列拼接进入 rectified flow 模型，统一生成与编辑。[阅读卡](../readings/flux-kontext-2025.md)。

### 10.4 谱系一览

```text
Score SDE §5：条件 score = 无条件 score + 似然梯度 (2020, 06 章)
        │
ADM 分类器引导 (2021.05) ── 需要带噪分类器
        │  分类器梯度 = 两个 score 之差
CFG (2021 workshop / 2022.07) ── GLIDE (2021.12) / Imagen (2022.05) 用到文本，成为默认
        │
        ├─ 成本：引导蒸馏 (2022.10) ──► 15 章
        ├─ 过饱和：动态阈值 (2022.05)、rescale (2023.05)、APG (2024.10)
        ├─ 何时引导：guidance interval (2024.04)
        ├─ 用什么引导：autoguidance (2024.06)
        └─ 到底采样了什么：predictor-corrector (2024.08)

条件注入：AdaGN (ADM, 2021) ─ 交叉注意力 (LDM, 2021.12, 11 章) ─ 联合注意力 (SD3, 2024, 12 章)
加条件到预训练模型：ControlNet / T2I-Adapter (2023.02) ─ IP-Adapter (2023.08) ─ 序列拼接 (Kontext, 2025.06)
```

## 11. 练习

**练习 1（推导）：引导 SDE 的终点方差。** 在 §4.3 的高斯例子里，$`(\bar\sigma,\bar x)`$ 坐标下的正向过程是 $`d\bar x=\sqrt{2\bar\sigma}\,dW`$（以 $`\bar\sigma`$ 为时间）。把引导 score 代入反向 SDE，推出终点方差的积分表达式，并对 $`w=2`$ 算出闭式。

<details><summary>提示与答案</summary>

提示：06 章的反向 SDE 漂移是 $`f-g^2s`$（这一句里 $`f`$、$`g`$ 是 06 章的漂移与扩散系数）；这里 $`f=0`$、$`g^2=2\bar\sigma`$。线性 SDE 的方差满足一个线性 ODE，用积分因子解。

反向过程沿 $`\bar\sigma`$ 减小的方向走。漂移 $`-g^2\tilde s=2\bar\sigma P(\bar x-m)`$ 是 ODE 的两倍，对方差的贡献是 $`4\bar\sigma PV`$；扩散项每单位 $`\bar\sigma`$ 注入方差 $`2\bar\sigma`$，而过程沿 $`\bar\sigma`$ 减小的方向走，按对 $`\bar\sigma`$ 的导数写是 $`-2\bar\sigma`$：

$`\frac{dV}{d\bar\sigma}=4\bar\sigma P(\bar\sigma)\,V-2\bar\sigma`$。

核对：不引导时 $`P=1/(c^2+\bar\sigma^2)`$，$`V=c^2+\bar\sigma^2`$ 给出左边 $`2\bar\sigma`$、右边 $`4\bar\sigma-2\bar\sigma`$，成立。

用 §4.3 的缩放因子 $`\varphi(\bar\sigma)`$，$`\varphi'=\bar\sigma P\varphi`$，所以 $`\frac{d}{d\bar\sigma}(V/\varphi^4)=(V'-4\bar\sigma PV)/\varphi^4=-2\bar\sigma/\varphi^4`$。从 $`\bar\sigma=\Sigma`$ 积到 0，起点项 $`V(\Sigma)/\varphi^4(\Sigma)\sim\Sigma^2c^{4w}/\Sigma^4\to0`$，令 $`t=\bar\sigma^2`$：

$`V_{\mathrm{SDE}}=\int_0^\infty\frac{2\bar\sigma}{\varphi^4}\,d\bar\sigma=c^{4w}\int_0^\infty(c^2+t)^{-2w}(1+t)^{2(w-1)}\,dt`$。

$`w=1`$：$`c^4\int_0^\infty(c^2+t)^{-2}dt=c^2`$，正确。

$`w=2`$：令 $`r=c^2+t`$，$`a=1-c^2`$，$`\int_{c^2}^\infty(r+a)^2r^{-4}dr=c^{-2}+a\,c^{-4}+\tfrac{a^2}{3}c^{-6}`$，所以 $`V_{\mathrm{SDE}}=c^6+a\,c^4+\tfrac{a^2}{3}c^2`$。$`c=0.5`$ 时为 $`0.0156+0.0469+0.0469=0.1094`$，标准差 0.331，与 §4.3 的表一致。它介于锐化分布（0.378）与 ODE（0.250）之间：SDE 每一步注入的新噪声部分抵消了引导的收缩。

</details>

**练习 2（推导）：两个条件的组合。** 设两个条件 $`c_1,c_2`$ 在给定 $`x_u`$ 时条件独立。推出 $`\nabla\log p_u(x\mid c_1,c_2)`$ 用三次网络调用 $`\epsilon_\varnothing,\epsilon_{c_1},\epsilon_{c_2}`$ 表示的形式，并写出各带一个强度的引导公式。

<details><summary>提示与答案</summary>

提示：对 $`p_u(c_1,c_2\mid x)=p_u(c_1\mid x)\,p_u(c_2\mid x)`$ 用 §2.1 的分解。

$`\nabla\log p_u(x\mid c_1,c_2)=\nabla\log p_u(x)+\nabla\log p_u(c_1\mid x)+\nabla\log p_u(c_2\mid x)`$，每个分类器项再写成两个 score 之差：

$`s_{c_1,c_2}=s_\varnothing+(s_{c_1}-s_\varnothing)+(s_{c_2}-s_\varnothing)`$。

带强度：$`\tilde\epsilon=\epsilon_\varnothing+w_1(\epsilon_{c_1}-\epsilon_\varnothing)+w_2(\epsilon_{c_2}-\epsilon_\varnothing)`$。系数和为 $`(1-w_1-w_2)+w_1+w_2=1`$，按 §3.3 在任何参数化下形式不变。成本是每步三次调用。条件独立的假设通常只是近似成立（“红色”与“苹果”在给定图像后并不独立）。带图像条件的编辑模型常用“图像强度、文本强度各一个”的引导，是同一思路的嵌套版本。

</details>

**练习 3（反事实）：条件丢弃概率取极端值。** 训练时 $`p_\varnothing=0`$，采样时仍然按 CFG 公式用空条件分支，会发生什么？$`p_\varnothing=0.5`$ 呢？

<details><summary>提示与答案</summary>

$`p_\varnothing=0`$：网络从未见过 $`\varnothing`$ 输入，$`\epsilon_\theta(x,u,\varnothing)`$ 是训练分布之外的外推，没有理由接近无条件 score。差分 $`\epsilon_c-\epsilon_\varnothing`$ 不再是隐式分类器的梯度，$`w\gt1`$ 放大的是一个任意方向，样本质量随 $`w`$ 增大而变差。这是把普通条件模型直接拿来做 CFG 时的典型错误。

$`p_\varnothing=0.5`$：两个分支都学到了，但条件分支只得到一半的训练样本。CFG 原论文 §4.2 的结果是 0.5 一致地差于 0.1 和 0.2。无条件任务少一个输入、更简单，不需要那么多样本，把训练预算主要留给条件分支更划算。

</details>

**练习 4（诊断）：过曝。** 一个零终端 SNR、$`v`$ 预测的文生图模型，$`w=12`$ 时图像整体过亮、颜色溢出；$`w=3`$ 时正常但不贴合提示词。列出三种不重新训练的修正，并说明各自作用在 §6 的哪个环节。

<details><summary>提示与答案</summary>

零终端 SNR 下第一步 $`\alpha=0`$，$`\hat x_0^{\,w}=\mathbb E[x_0]+12(\mathbb E[x_0\mid c]-\mathbb E[x_0])`$，均值差被放大 12 倍，直接越界。

1. **CFG rescale**（$`\phi\approx0.7`$）：把引导输出的标准差缩回条件分支的水平，直接抑制幅度放大。作用在每一步的 §6.1。
2. **Guidance interval**：在最高的一段噪声水平上取 $`w=1`$。均值外推只发生在那一段，关掉它就去掉了过曝的来源，中间段保留强引导以贴合提示词。作用在“早期决定低频”这一环。
3. **动态阈值**（像素空间模型）或 **APG**：前者把越界的 $`\hat x_0`$ 压回范围内，后者压低引导增量中平行于条件预测的分量。

潜空间模型上 $`\hat x_0`$ 没有 $`[-1,1]`$ 这样的硬边界，阈值不能直接用，前两种是常规选择。只降低 $`w`$ 会同时丢掉中间噪声段的有益引导。

</details>

**练习 5（反事实）：换一种零初始化。** 对 ControlNet 的支路 $`Z_2(F_c(x+Z_1(c)))`$，考虑两种改法：(a) 保持 $`Z_2`$ 零初始化，同时把副本 $`F_c`$ 最后一层的权重与偏置也置零；(b) $`Z_1`$ 置零，$`Z_2`$ 用随机初始化。各自在第 0 步的输出与梯度如何？

<details><summary>提示与答案</summary>

(a) 此时 $`h=F_c(\cdot)=0`$。输出不变。梯度：$`\partial L/\partial W_2=\rho\,h^\top=0`$；$`\partial L/\partial b_2=\rho\neq0`$；$`\partial L/\partial h=W_2^\top\rho=0`$，上游全为零。只有偏置 $`b_2`$ 能动。第 1 步后 $`b_2\neq0`$ 但 $`W_2`$ 仍为零，$`\partial L/\partial h`$ 仍为零，副本与 $`Z_1`$ 一直没有梯度；$`W_2`$ 的梯度 $`\rho\,h^\top`$ 也因 $`h=0`$ 一直为零。支路退化为一个与输入无关的常数偏置，学不到条件。这就是 §9.3 表里第三行“两个因子都置零”的死锁。

(b) $`Z_1(c)=0`$，所以 $`h=F(x;\Theta)=y`$；$`Z_2`$ 随机，输出变为 $`y+W_2y+b_2`$，**第 0 步就偏离了预训练模型**，偏离量与条件无关，是纯粹的破坏。梯度：$`W_2`$、副本都有梯度；$`\partial L/\partial W_1`$ 等于损失对副本输入的梯度与 $`c^\top`$ 的外积，非零，所以 $`Z_1`$ 能学。可以训练，但失去了“起点等于原模型”的保证，即 §9.4 左图里随机初始化曲线的开头。

</details>

**练习 6（诊断）：注意力图是均匀的。** 调试一个图生视频模型，它把一个 CLIP 图像向量作为唯一的条件 token 送进交叉注意力。可视化注意力权重发现所有位置都是 1。同事认为交叉注意力没有训练好。是这样吗？这条路径还在传递信息吗？空间细节从哪里来？

<details><summary>提示与答案</summary>

这是结构决定的。只有一个键时 softmax 只有一项，权重恒为 1（§8.1），与训练无关。信息仍然通过值投影传递：$`O_i=V_1=c\,W_V`$，每个位置加上同一个由条件决定的向量，相当于一个全局偏置。查询与键的投影 $`W_Q,W_K`$ 在这条路径上没有梯度。空间细节走别的接口：这类模型通常把参考图的 VAE 潜变量沿通道拼接到带噪输入上（§8.3 的 SVD）。要让交叉注意力承担空间路由，条件必须是多个 token（例如图像编码器的 patch 特征）。

</details>

**练习 7（推导）：$`v`$ 参数化下的 CFG。** VP 路径上 $`\widehat v=\alpha\hat\epsilon-\sigma\hat x_0`$。直接验证 $`\tilde v=v_\varnothing+w(v_c-v_\varnothing)`$ 换算回 $`\epsilon`$ 后就是 $`\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)`$。

<details><summary>提示与答案</summary>

08 章 §2.2：VP 路径上 $`\hat\epsilon=\sigma x_u+\alpha\widehat v`$。它对 $`\widehat v`$ 是仿射的，$`x_u`$ 对两个分支相同：

$`\sigma x_u+\alpha\tilde v=\sigma x_u+\alpha\big[(1-w)v_\varnothing+w\,v_c\big]=(1-w)(\sigma x_u+\alpha v_\varnothing)+w(\sigma x_u+\alpha v_c)=(1-w)\epsilon_\varnothing+w\,\epsilon_c`$。

第二个等号把 $`\sigma x_u`$ 拆成 $`(1-w)\sigma x_u+w\,\sigma x_u`$，用到系数和为 1。若组合的系数和不为 1，$`x_u`$ 项会被错误缩放，$`v`$ 与 $`\epsilon`$ 两种实现给出不同结果。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`p_u(x\mid c)\,p(c)=p_u(x)\,p_u(c\mid x)`$ | 取对数求梯度：条件 score = 无条件 score + 带噪分类器梯度；乘强度 $`w`$ 得 classifier guidance，$`\tilde\epsilon=\epsilon-w\sigma_u\nabla\log p_\phi(c\mid x)`$ |
| $`\mathcal N(x;\mu,\Sigma)\,p_\phi(c\mid x)`$，$`\log p_\phi`$ 在 $`\mu`$ 处一阶展开 | 配方：仍是高斯，均值平移 $`\Sigma\kappa`$，$`\kappa`$ 是分类器对数概率在 $`\mu`$ 处的梯度 |
| 分解式移项；条件丢弃的损失按 $`D`$ 拆开 | 分类器梯度 = $`s_c-s_\varnothing`$；一个网络学到两个 score；$`\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing)`$ |
| 同一个 $`x_u`$ 上任意预测 $`\hat y=A_ux_u+B_u\hat\epsilon`$ | 系数和为 1 ⇒ CFG 在 $`\epsilon`$、$`x_0`$、$`v`$、速度下同形 |
| $`\tilde s=(1-w)\nabla\log p_u+w\nabla\log p_u(\cdot\mid c)`$ | 每个 $`u`$ 上是 $`p_u(x\mid c)^wp_u(x)^{1-w}`$ 的 score；取幂与加噪不交换 ⇒ 不是 $`\tilde p_0`$ 的加噪族 |
| 高斯对 $`\mathcal N(0,1)`$、$`\mathcal N(\mu,c^2)`$；$`d\bar x/d\bar\sigma=-\bar\sigma\tilde s`$ 线性 | 两条轨迹之差按 $`\exp\int\bar\sigma P`$ 缩放 ⇒ ODE 终点标准差 $`c^w`$；锐化分布是 $`(w/c^2+1-w)^{-1/2}`$；三者不同（$`c`$ 是条件分布的标准差） |
| $`\hat x_0^{\,w}=\hat x_0^{\varnothing}+w(\hat x_0^{c}-\hat x_0^{\varnothing})`$，$`u\to1`$ 后验退回先验 | $`\mathbb E[x_0]+w(\mathbb E[x_0\mid c]-\mathbb E[x_0])`$ 越界 ⇒ 过饱和；修正：阈值、rescale、高噪声段不引导 |
| $`y_c=y+W_2h+b_2`$，$`W_2=b_2=0`$，$`h\neq0`$ | 输出不变；$`\partial L/\partial W_2=\rho\,h^\top\neq0`$（$`\rho=\partial L/\partial y_c`$）；$`\partial L/\partial h=W_2^\top\rho=0`$，上游第 0 步无梯度，第 1 步起有 |

## 一段话总结

条件生成在理论上只是把数据分布换成条件分布，训练和采样都不变；引导是在此之上的一个采样时的旋钮，用多样性换保真度与条件一致性。它的出发点是条件 score 的贝叶斯分解：条件 score 等于无条件 score 加上带噪分类器的梯度。Classifier guidance 用一个真的分类器并放大它的梯度；classifier-free guidance 注意到这个梯度就是条件与无条件两个 score 之差，用条件丢弃让一个网络同时给出两者，再做线性外推，这个外推在任何预测参数化下形式相同。在每个噪声水平上，引导后的 score 属于被隐式分类器重新加权的“锐化分布”，但这族分布不是任何分布的加噪过程，所以采样的终点不是锐化分布：高斯例子里条件分布、锐化分布与引导 ODE 终点的标准差分别是 $`c`$、$`(w/c^2+1-w)^{-1/2}`$ 与 $`c^w`$。引导最强的作用发生在高噪声段，那里它把条件均值与全局均值之差放大 $`w`$ 倍，决定走哪个模式并把数据预测推出数据范围，这是多样性损失与过饱和的共同来源，也是 guidance interval、rescale、autoguidance 等修正下手的地方。条件进入网络的接口按条件的几何来选：同网格的图走拼接，token 集合走注意力，全局向量走归一化调制。给预训练模型加新条件时，用零初始化的连接让支路的输出从零开始而梯度不为零，训练的起点就是原模型。

## 来源

- Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021，[arXiv:2105.05233](https://arxiv.org/abs/2105.05233)。
- Ho & Salimans, *Classifier-Free Diffusion Guidance*，[arXiv:2207.12598](https://arxiv.org/abs/2207.12598)。
- Zhang, Rao & Agrawala, *Adding Conditional Control to Text-to-Image Diffusion Models*, ICCV 2023，[arXiv:2302.05543](https://arxiv.org/abs/2302.05543)。
- Kynkäänniemi et al., *Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models*，[arXiv:2404.07724](https://arxiv.org/abs/2404.07724)。
- Karras et al., *Guiding a Diffusion Model with a Bad Version of Itself*，[arXiv:2406.02507](https://arxiv.org/abs/2406.02507)。
- Bradley & Nakkiran, *Classifier-Free Guidance is a Predictor-Corrector*，[arXiv:2408.09000](https://arxiv.org/abs/2408.09000)。
- Nichol et al., *GLIDE*，[arXiv:2112.10741](https://arxiv.org/abs/2112.10741)；Saharia et al., *Imagen*，[arXiv:2205.11487](https://arxiv.org/abs/2205.11487)；Meng et al., *On Distillation of Guided Diffusion Models*，[arXiv:2210.03142](https://arxiv.org/abs/2210.03142)；Lin et al., *Common Diffusion Noise Schedules and Sample Steps are Flawed*，[arXiv:2305.08891](https://arxiv.org/abs/2305.08891)；Sadat, Hilliges & Weber, *Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models*，[arXiv:2410.02416](https://arxiv.org/abs/2410.02416)。
- §8.3 的系统事实：Podell et al., *SDXL*，[arXiv:2307.01952](https://arxiv.org/abs/2307.01952)；Blattmann et al., *Stable Video Diffusion*，[arXiv:2311.15127](https://arxiv.org/abs/2311.15127)；Esser et al., *Scaling Rectified Flow Transformers*（SD3），[arXiv:2403.03206](https://arxiv.org/abs/2403.03206)；Stable Diffusion 1.x 与 FLUX.1 的官方代码仓库（CompVis/stable-diffusion，black-forest-labs/flux）。
- Mou et al., *T2I-Adapter*，[arXiv:2302.08453](https://arxiv.org/abs/2302.08453)；Ye et al., *IP-Adapter*，[arXiv:2308.06721](https://arxiv.org/abs/2308.06721)；Black Forest Labs, *FLUX.1 Kontext*，[arXiv:2506.15742](https://arxiv.org/abs/2506.15742)。
- 图由 `scripts/figures/book10_figures.py` 生成（约 30 秒，CPU），闭式 toy 在 `scripts/figures/book10_toy.py`，均从仓库根目录运行；正文的 toy 数字来自前者的输出。§2.3、§3.4、§4.3、§8.2、§9.4 的代码块各自可以单独运行。
- 动手入口：[条件丢弃与小图像 CFG 实验](../chapters/08-image-guidance-lab.md)（16×16 图像上训练一次、扫描引导强度，CPU 可跑）与它的[实测报告](../image-guidance-report.md)。延伸阅读：[条件注意力专题](../readings/conditioning-attention.md)、[FLUX.1 Kontext 阅读卡](../readings/flux-kontext-2025.md)。

上一章：[09 采样器](09-samplers.md)。下一章：[11 潜空间与 tokenizer](11-latent-tokenizers.md)。
