# 01 · 概率工具

**先修：** 张量运算、自动微分、线性代数（行列式、正交矩阵）、期望与协方差的定义。不依赖本书其他章节。符号见[符号表](../notation.md)。

## 本章带走的五件事

| 读完能在白纸上推出 | 后面在哪里用 |
| --- | --- |
| 变量替换：$`p_Y(y)=p_X(x)/\lvert\det J_g(x)\rvert`$，一维从 CDF 推出，$`D`$ 维从体积元推出 | [02 章](02-likelihood-models.md)归一化流与连续流的对数密度；[06 章](06-sde-probability-flow.md)概率流 ODE 的精确似然 |
| 潜变量模型采样两行代码，边缘似然 $`p(x)=\int p(z)p(x\mid z)\,dz`$ 却积不出来，朴素蒙特卡洛在高维失效 | [02 章](02-likelihood-models.md) VAE 与 ELBO；[05 章](05-ddpm.md)扩散 ELBO |
| 蒙特卡洛误差 $`\sigma/\sqrt M`$；样本相关时等效样本数 $`M_{\mathrm{eff}}=M/(1+(M-1)\bar\rho)`$ | 所有用小批量估计期望的训练目标；[14 章](14-evaluation.md)评价指标的误差条 |
| $`Y=aX+bE`$：协方差 $`a^2\Sigma+b^2I`$；条件分布 $`Y\mid X=x`$ 是高斯，边缘分布是混合 | [04 章](04-score-langevin.md)去噪 score matching；[07 章](07-flow-matching.md)条件路径与边缘路径 |
| DDPM 一步加噪闭式 $`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ | [05 章](05-ddpm.md)训练目标；[08 章](08-parameterization-weighting.md)噪声日程与 SNR |

每节末尾标出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总：合上书，从起点推到结论，卡住的地方就是要回来重读的地方。

## 先用大白话说一遍

生成一张图，就是把一团随机噪声搬成一张像真图的图。要让这句话能算，得先会算四件事。

把概率想成铺在地上的一层沙子，总量固定。把地面拉宽一倍，沙子就薄一半：这是第一件事，搬运之后每处沙子有多厚。如果搬运前还要先掷一次骰子决定怎么搬，照着做很容易；反过来问“这一点上落了多少沙”，就得把骰子的每种结果都查一遍。骰子有几十个维度时查不完，这是第二件事。第三件事是抽样调查：抽多少样本，平均值才可信。

第四件事最重要。给每个数据点罩上一团雾，雾越来越浓，点越来越看不清，最后所有数据融成同一团雾。连续加一千次薄雾，等于一次加一团浓雾，所以训练时可以一步跳到任意浓度。扩散模型学的，就是把这个过程倒着走回来。

## 动机：主线图的原材料

全书讲一件事：把简单分布（高斯噪声）沿一条概率路径运输到数据分布（见[导论](00-introduction.md)的主线图）。这句话里的每个词都要落到一个可以计算的对象上，本章准备这些对象：

- **“分布”与“运输”**：一个样本被函数搬到新位置后，它的密度怎么变？这是变量替换公式（§1）。似然模型（02 章）把它用在一步到位的映射上，概率流 ODE（06 章）把它用在连续时间上。
- **“数据分布”**：我们只有样本，没有密度。生成模型常常容易采样却难算密度，原因在于边缘化的积分（§2）。
- **“怎么学”**：所有训练目标都是期望，用有限样本估计。估计有多准、什么时候不准（§3）。
- **“概率路径”**：扩散与 flow 的路径都是“数据乘一个系数，加上高斯噪声乘一个系数”。这个操作产生的分布是什么（§4），以及 DDPM 为什么能一步跳到任意时刻（§4.4）。

**要学的对象。** 训练集 $`\{x_i\}_{i=1}^N`$ 对应经验分布（empirical distribution）$`\hat p_N=\frac1N\sum_i\delta_{x_i}`$。$`\delta_{x_i}`$ 表示“全部概率集中在 $`x_i`$ 这一点”，所以每个训练样本分到 $`1/N`$ 的概率。从 $`\hat p_N`$ 采样就是随机返回一张训练图，它只会复读。生成模型要逼近的是产生训练集的未知分布 $`p_{\mathrm{data}}`$。§4.3 会看到，给 $`\hat p_N`$ 的每个点加上高斯噪声，复读机就变成一个有密度的光滑分布，这正是扩散路径的中间时刻。

## 1. 密度与变量替换

**问题：** 把随机变量 $`X`$ 经过一个可逆函数变成 $`Y=g(X)`$，$`Y`$ 的密度是什么？

### 1.1 密度是“每单位长度的概率”

连续变量的概率要对区间积分：$`P(X\in A)=\int_A p(x)\,dx`$。对一个很短的区间，

```math
P\big(X\in[x,\,x+\Delta]\big)\approx p(x)\,\Delta .
```

所以密度的单位是“概率 / 坐标单位”。它可以大于 1；单点的概率是 $`\Delta\to0`$ 的极限，等于 0。例如 $`X\sim\mathrm{Uniform}(0,0.1)`$ 的密度是 10，因为 $`10\times0.1=1`$（下图左）。

![左：Uniform(0,0.1) 的密度为 10，面积为 1。右：Y=2X 的密度曲线比 X 宽一倍、矮一半，两块阴影区间的面积相同](../assets/book01-density-scaling.png)

密度带单位，换坐标时密度的数值就要跟着变。怎么变，由“概率本身不随坐标改变”决定。

### 1.2 推导：一维缩放

设 $`Y=aX`$。分布函数（CDF）$`F_Y(y)=P(Y\le y)`$ 是概率，从它出发。先看 $`a>0`$，不等式两边除以 $`a`$ 方向不变：

```math
F_Y(y)=P(aX\le y)=P\!\left(X\le \tfrac{y}{a}\right)=F_X\!\left(\tfrac{y}{a}\right).
```

密度是 CDF 的导数。两边对 $`y`$ 求导，链式法则带出内层函数 $`y/a`$ 的导数 $`1/a`$：

```math
p_Y(y)=p_X\!\left(\tfrac{y}{a}\right)\cdot\frac1a .
```

$`a\lt 0`$ 时除以 $`a`$ 让不等号反向，$`F_Y(y)=P(X\ge y/a)=1-F_X(y/a)`$，求导得 $`-p_X(y/a)/a`$，其中 $`-1/a>0`$。两种情况合起来：

```math
p_Y(y)=\frac{p_X(y/a)}{\lvert a\rvert}.
```

**直觉：** 把坐标拉长 2 倍，同样多的概率摊在 2 倍长的区间上，密度就减半（上图右）。§1.1 的 $`\mathrm{Uniform}(0,0.1)`$ 乘 2 后落在 $`(0,0.2)`$ 上，密度从 10 变成 $`10/2=5`$，总概率 $`5\times0.2`$ 仍是 1。

### 1.3 推导：一维任意可逆变换

缩放时处处拉伸 $`a`$ 倍。一般的函数在不同位置拉伸得不一样，我们想知道这时除以什么。把 $`aX`$ 换成单调函数 $`Y=g(X)`$，仍从 CDF 出发。$`g`$ 单调递增时，$`g(X)\le y`$ 等价于 $`X\le g^{-1}(y)`$：

```math
F_Y(y)=F_X\big(g^{-1}(y)\big)
\quad\Longrightarrow\quad
p_Y(y)=p_X\big(g^{-1}(y)\big)\,\frac{d\,g^{-1}(y)}{dy}.
```

最后一步用了链式法则：外层 $`F_X`$ 的导数是 $`p_X`$，内层是 $`g^{-1}`$ 的导数。$`g`$ 递减时多一个负号，统一写成绝对值。再用反函数求导法则 $`\frac{d g^{-1}}{dy}=1/g'(x)`$（其中 $`x=g^{-1}(y)`$），得到最常用的形式：

```math
p_Y(y)=\frac{p_X(x)}{\lvert g'(x)\rvert},\qquad x=g^{-1}(y).
```

**直觉：** $`g'(x)`$ 是 $`x`$ 附近的局部拉伸倍数。一小段 $`[x,x+\Delta]`$ 被搬到长度为 $`\lvert g'(x)\rvert\Delta`$ 的一段上，里面的概率 $`p_X(x)\Delta`$ 不变，所以密度除以 $`\lvert g'(x)\rvert`$。缩放 $`g(x)=ax`$ 是 $`g'`$ 处处等于 $`a`$ 的特例。

**手算一个例子。** $`X\sim\mathrm{Uniform}(0,1)`$，$`Y=X^2`$。这里 $`g'(x)=2x`$，$`x=\sqrt y`$，所以 $`p_Y(y)=1/(2\sqrt y)`$。在 $`y=0.25`$ 处 $`x=0.5`$，拉伸倍数是 1，密度仍是 1；在 $`y=0.01`$ 处 $`x=0.1`$，坐标被压到 0.2 倍，密度升到 5。用概率核对：$`P(Y\le0.25)=\int_0^{0.25}\frac{dy}{2\sqrt y}=\sqrt{0.25}=0.5`$，与 $`P(X\le0.5)=0.5`$ 一致。

### 1.4 推导：$`D`$ 维与 Jacobian

图像是 $`D`$ 维向量，所以需要多维版本。论证与一维相同，只是“长度”换成“体积”。先算最简单的线性映射，再说明任何光滑映射在局部都是线性的。

**第一步：线性映射。** 设 $`y=Ax`$，$`A`$ 是可逆的 $`D\times D`$ 矩阵。$`x`$ 空间里一个体积为 $`\Delta V`$ 的小方块，被 $`A`$ 搬成 $`y`$ 空间里的一个平行多面体，体积是 $`\lvert\det A\rvert\,\Delta V`$。这是行列式的几何含义：$`\lvert\det A\rvert`$ 等于 $`A`$ 的各列张成的平行多面体的体积，也就是单位方块被 $`A`$ 映射后的体积。下图中间一格，$`A=\begin{pmatrix}1&0.5\\0&2\end{pmatrix}`$，$`\det A=1\times2-0.5\times0=2`$，每个小格的面积从 0.04 变成 0.08。

小方块里的概率在映射前后相等：

```math
\underbrace{p_X(x)\,\Delta V}_{x\ \text{空间的概率}}=\underbrace{p_Y(y)\,\lvert\det A\rvert\,\Delta V}_{y\ \text{空间的概率}}
\quad\Longrightarrow\quad
p_Y(y)=\frac{p_X(x)}{\lvert\det A\rvert},\qquad x=A^{-1}y .
```

**第二步：非线性映射。** 设 $`y=g(x)`$，$`g`$ 可逆且可微。在一点 $`x`$ 附近做一阶 Taylor 展开：

```math
g(x+\Delta x)\approx g(x)+J_g(x)\,\Delta x,\qquad \big[J_g(x)\big]_{ij}=\frac{\partial g_i}{\partial x_j}.
```

$`J_g(x)`$ 叫 Jacobian 矩阵，第 $`i`$ 行第 $`j`$ 列是“第 $`j`$ 个输入变一点，第 $`i`$ 个输出变多少”。展开式说的是：在足够小的邻域里，$`g`$ 就是线性映射 $`J_g(x)`$ 加一个平移，而平移不改变体积。

于是第一步的结论对 $`x`$ 处的小方块成立，只是 $`A`$ 换成 $`J_g(x)`$，放大倍数随位置而变。下图右中，蓝色是小方块的真实像，橙色虚线是 Jacobian 给出的平行四边形，两者几乎重合。

```math
p_Y(y)=\frac{p_X(x)}{\lvert\det J_g(x)\rvert},\qquad x=g^{-1}(y).
```

![左：x 坐标下的方格，高亮小方块面积 0.04。中：线性映射 y=Ax 把每个方格变成面积 0.08 的平行四边形，放大倍数处处是 2。右：非线性映射把方格变成曲边网格，高亮方块的像与 Jacobian 给出的平行四边形几乎重合，面积约 0.048](../assets/book01-jacobian-2d.png)

实际计算都用对数形式，乘除变成加减：

```math
\log p_Y(y)=\log p_X(x)-\log\lvert\det J_g(x)\rvert,\qquad x=g^{-1}(y).
```

**直觉：** $`g`$ 把某处的空间撑大，那里的密度就按撑大的倍数变稀；压小则变浓。例如二维标准高斯在原点的密度是 $`1/(2\pi)\approx0.159`$，经过上面 $`\det A=2`$ 的映射，原点还在原点，密度变成 $`0.159/2\approx0.080`$。

三个特例把这条公式和前面、后面连起来：

- $`D=1`$：Jacobian 是 $`1\times1`$ 的 $`g'(x)`$，回到 §1.3。
- 每一维都乘 $`a`$：$`J_g=aI`$，$`\det=a^D`$，所以 $`\log p_Y(y)=\log p_X(y/a)-D\log\lvert a\rvert`$。修正量与维数成正比。
- Jacobian 是三角矩阵：行列式等于对角元的乘积，$`\log\lvert\det J\rvert`$ 是 $`D`$ 个数的和。一般矩阵的行列式要 $`O(D^3)`$，三角矩阵只要 $`O(D)`$。归一化流的耦合层就是为了得到三角 Jacobian 而设计的（[02 章](02-likelihood-models.md)）。

**适用条件：** $`g`$ 可逆、可微，输入输出维数相同。把低维潜变量映到高维图像的生成器不满足。VAE 在解码结果上再加噪声，密度由 §2 的积分定义。GAN 的输出不加噪声，全部落在高维空间里一张低维曲面上，像一张没有厚度的纸：体积为零，所以 $`D`$ 维密度不存在。

### 1.5 代码与一个数字

```python
import math, torch
torch.manual_seed(0)
A = torch.tensor([[1.0, 0.5], [0.0, 2.0]])                 # y = A x，det A = 2
p_X = torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))
x = p_X.sample()
y = A @ x
x_back = torch.linalg.solve(A, y)                          # x = A^{-1} y
log_p_Y = p_X.log_prob(x_back) - torch.linalg.slogdet(A).logabsdet   # log p_X(x) - log|det A|
exact = torch.distributions.MultivariateNormal(torch.zeros(2), A @ A.T).log_prob(y)
print(log_p_Y.item(), exact.item())                        # -3.7614 -3.7614

g = lambda x: torch.stack([x[0] + 0.3 * x[1] ** 2, x[1] * torch.exp(0.5 * x[0])])
J = torch.autograd.functional.jacobian(g, torch.tensor([0.6, 0.6]))  # J[i, j] = dg_i / dx_j
print(J.det().item())                                      # 1.204：上图右高亮方块的面积放大倍数
```

第 8 行是对数形式的变量替换公式。第 9 行的 `exact` 用了 §4.2 才证明的事实（标准高斯经过 $`A`$ 后是 $`\mathcal N(0,AA^\top)`$），两个数相同说明两条路一致。最后三行用自动微分求非线性映射的 Jacobian，$`1.204\times0.04\approx0.048`$ 就是图中标出的面积。

**一个数字：换单位会让似然差 8 bits/dim。** 把像素从 $`[0,255]`$ 缩放到 $`[0,1]`$，即 $`a=1/255`$。对 $`32\times32\times3`$ 的图像，$`D=3072`$：

```math
\log p_Y(y)-\log p_X(x)=-D\log\tfrac{1}{255}=D\log 255\approx 17023\ \text{nat},
```

折合每维 $`\log_2 255\approx7.99`$ bit。同一个模型、同一批数据，只换单位，负对数似然就差约 8 bits/dim。比较两篇论文的似然数字前，先确认预处理和单位一致。8-bit 图像是离散数据，连续密度和离散概率之间还差一步去量化（dequantization），在 [02 章](02-likelihood-models.md)讲。

### 1.6 这条公式决定了什么

变量替换给出了第一种“把简单分布运输到数据分布”的做法：取 $`X`$ 为高斯，学一个可逆网络 $`g`$，用上式精确计算数据的对数似然并最大化。02 章沿用这里的方向，只是换了字母：噪声记作 $`z`$，数据记作 $`x`$，生成映射 $`g:z\mapsto x`$，它的逆记作 $`f=g^{-1}:x\mapsto z`$。先 $`g`$ 后 $`f`$ 等于什么都没做，由链式法则 $`J_f(x)J_g(z)=I`$，两边取行列式得 $`\det J_f(x)=1/\det J_g(z)`$。取对数后负号变正号，所以上式也写成

```math
\log p(x)=\log p_Z(f(x))+\log\lvert\det J_f(x)\rvert .
```

代价写在公式里：$`g`$ 必须可逆，$`\det J_g`$ 必须便宜。这两条限制了网络结构，是归一化流的核心设计约束。

连续时间版本把 $`g`$ 换成沿速度场 $`v`$ 走一段时间。走一小步 $`x\mapsto x+v(x)\,\Delta t`$ 的 Jacobian 是 $`I+\Delta t\,J_v`$，非对角元对行列式的贡献是 $`\Delta t^2`$ 量级，所以 $`\log\det\approx\Delta t\sum_i\partial v_i/\partial x_i`$。这个和叫散度（divergence）。许多小步累加，$`\log\lvert\det J\rvert`$ 就变成散度沿轨迹的积分（02、06 章），可逆性由 ODE 自动保证。概率流 ODE 与 flow matching 走的是这条路的延伸：仍然沿可逆的流运输，但训练时不计算行列式。

**推导起点：** 一维 $`P(g(X)\le y)=P(X\le g^{-1}(y))`$，对 $`y`$ 求导；$`D`$ 维“小方块里的概率映射前后相等”，体积放大 $`\lvert\det J\rvert`$ 倍。

## 2. 潜变量模型：采样容易，边缘似然难

**问题：** 为什么很多生成模型能轻松采样，却算不出一个样本的概率密度？

### 2.1 条件化与边缘化

潜变量模型（latent variable model）先采一个潜变量 $`z`$，再根据 $`z`$ 生成 $`x`$。联合密度是两步的乘积（乘法法则），$`x`$ 的密度要把所有可能的 $`z`$ 加起来（边缘化，marginalization）：

```math
p_\theta(x,z)=p(z)\,p_\theta(x\mid z),\qquad
p_\theta(x)=\int p(z)\,p_\theta(x\mid z)\,dz .
```

**例子：两成分高斯混合。** $`z\in\{0,1\}`$，$`P(z=1)=\pi`$，$`x\mid z\sim\mathcal N(\mu_z,\sigma^2)`$。

- 采样两行代码：先抛硬币得 $`z`$，再采 $`x\sim\mathcal N(\mu_z,\sigma^2)`$。
- 似然也容易：$`p(x)=(1-\pi)\,\mathcal N(x;\mu_0,\sigma^2)+\pi\,\mathcal N(x;\mu_1,\sigma^2)`$，积分只是两项求和。
- 代入数字：$`\pi=0.5`$，$`\mu_0=-1`$，$`\mu_1=1`$，$`\sigma=1`$，看 $`x=1`$ 处。两个成分的密度是 $`0.054`$ 和 $`0.399`$，$`p(1)=0.5\times0.054+0.5\times0.399\approx0.226`$，其中 $`0.5\times0.399/0.226\approx88\%`$ 来自 $`z=1`$。

把 $`z`$ 换成 64 维连续向量，把 $`p_\theta(x\mid z)`$ 换成神经网络解码器。采样仍然是两行代码。$`p_\theta(x)`$ 却要在 64 维空间上积分一个神经网络，没有闭式。

**采样和算密度是两个方向的问题。** 采样沿着生成过程正向走，每一步都是已知的条件分布。算 $`p(x)`$ 要反过来问“哪些 $`z`$ 能生成这个 $`x`$”，并把它们全部找出来加权求和。

### 2.2 朴素蒙特卡洛为什么失效

最直接的想法是把积分写成期望，再用样本均值估：

```math
p_\theta(x)=\mathbb E_{z\sim p(z)}\big[p_\theta(x\mid z)\big]\approx\frac1M\sum_{m=1}^M p_\theta(x\mid z_m),\qquad z_m\sim p(z).
```

对一个具体的 $`x`$，被积函数 $`p(z)\,p_\theta(x\mid z)`$ 只在“能生成 $`x`$ 的那些 $`z`$”附近不为零（下图左的灰色区域）。从先验采的 $`z_m`$ 落进这个区域，才算“命中”。

**一个能算出真值的模型。** 我们想知道命中的比例怎样随维数变化。取 $`z\sim\mathcal N(0,I_d)`$，$`x\mid z\sim\mathcal N(z,s^2I_d)`$，$`s=0.5`$。由 §4.2（独立高斯之和是高斯，方差相加），边缘分布是 $`p(x)=\mathcal N(0,(1+s^2)I_d)`$，可以直接对照。各维独立，先看一维。被积函数正比于 $`\exp\!\big(-\tfrac12[\,z^2+(x-z)^2/s^2\,]\big)`$，对方括号配方：

```math
z^2+\frac{(x-z)^2}{s^2}=\frac{1+s^2}{s^2}\Big(z-\frac{x}{1+s^2}\Big)^2+\frac{x^2}{1+s^2}.
```

最后一项与 $`z`$ 无关。所以灰色区域是一个高斯形状：中心在 $`x/(1+s^2)=0.8x`$，方差是 $`s^2/(1+s^2)=0.2`$，宽度（标准差）约 0.45。先验的宽度是 1。粗略地用宽度之比当作每一维的命中比例，$`d`$ 维相乘：

```math
\text{命中比例}\approx 0.45^{\,d}:\qquad d=1:\ 0.45,\qquad d=8:\ 1.6\times10^{-3},\qquad d=64:\ 4\times10^{-23}.
```

$`d=64`$ 时要 $`10^{22}`$ 量级的样本才能期望命中一次。

**直觉：** 每一维只要“运气中等”，但 64 维要同时运气中等。样本不够时，求和被离 $`x`$ 最近的那一个 $`z_m`$ 主导，它仍在灰色区域之外，所以估计值通常远小于真值（下图右）。估计量仍是无偏的，但它的期望靠极少见的命中撑着，1000 个样本几乎总是碰不到。

![左：一维时固定 x=1，先验 p(z)、似然 p(x|z) 和它们的乘积；只有 x 附近的 z 对积分有贡献。右：用 1000 个先验样本估计 log p(x)，潜变量维数从 1 升到 64，估计值从准确变为低估约 100 nat](../assets/book01-latent-marginal.png)

```python
import math, torch
torch.manual_seed(0)
s, M = 0.5, 1000                                   # 解码噪声 s，样本数 M
for d in [1, 8, 64]:                               # 潜变量维数
    x = torch.randn(d) + s * torch.randn(d)        # 从模型采一个 x：两行（z，再 x|z）
    z = torch.randn(M, d)                          # z_m ~ p(z)
    log_lik = torch.distributions.Normal(z, s).log_prob(x).sum(1)       # log p(x | z_m)
    log_p_hat = torch.logsumexp(log_lik, 0) - math.log(M)               # log (1/M) Σ_m p(x | z_m)
    log_p = torch.distributions.Normal(0.0, math.sqrt(1 + s * s)).log_prob(x).sum()  # 闭式真值
    w = torch.softmax(log_lik, 0)                  # 每个 z_m 在求和中的占比
    print(d, round((log_p_hat - log_p).item(), 2), round(w.max().item(), 3))
# 1   0.04    0.005   ← 1000 个样本都在出力
# 8   1.82    0.792   ← 一个样本占了 79%，结果看运气
# 64  -136.32 0.997   ← 一个样本占了全部，低估 136 nat
```

第 5 行是采样，第 6–8 行是估计。同一个模型，采样与维数无关地容易，估计密度的难度随维数指数增长。

### 2.3 三条出路

这个困难把生成模型分成了几族，对应本书前几章：

- **让积分消失。** 令 $`x=g(z)`$ 是可逆的确定性映射，密度由 §1 的变量替换直接给出，不需要积分。这是归一化流（[02 章](02-likelihood-models.md)）。
- **换一个采样分布。** 不从先验采 $`z`$，改从一个集中在灰色区域的分布 $`q(z\mid x)`$ 采。被积函数乘以再除以 $`q`$，积分不变：$`p(x)=\mathbb E_{q(z\mid x)}\big[p(z)\,p(x\mid z)/q(z\mid x)\big]`$。这是重要性采样（importance sampling）。取对数并用 Jensen 不等式把 $`\log`$ 移进期望，得到 $`\log p(x)`$ 的一个下界 ELBO，是 VAE 的出发点（[02 章](02-likelihood-models.md)）。
- **不算似然。** 直接用别的准则训练采样器：对抗训练（[03 章](03-gans.md)），或者学 score 与速度场（04–07 章）。

扩散模型同时属于第二和第三条：§4.3 会看到带噪数据 $`x_t`$ 就是一个潜变量模型的边缘分布，潜变量是干净数据 $`x_0`$；它的训练目标既可以从 ELBO 推出（05 章），也可以从 score 回归推出（04 章）。

**推导起点：** $`p(x)=\int p(z)p(x\mid z)\,dz=\mathbb E_{p(z)}[p(x\mid z)]`$；问“先验样本命中被积函数支撑的概率”。

## 3. 蒙特卡洛误差与等效样本数

**问题：** 用 $`M`$ 个样本的均值估计期望，误差多大？样本彼此相关时呢？

### 3.1 独立样本：$`1/\sqrt M`$

想估计某个量的期望，就采 $`M`$ 次取平均。第 $`m`$ 次的结果记作 $`Y_m`$，例如一个随机样本上的损失。每个 $`Y_m`$ 的均值为 $`\mu`$、方差为 $`\sigma^2`$，估计量是 $`\hat\mu=\frac1M\sum_mY_m`$。下面算它的均值和方差。

均值：由期望的线性性，$`\mathbb E[\hat\mu]=\frac1M\sum_m\mathbb E[Y_m]=\mu`$，估计是无偏的。

方差：先用“常数提出方差要平方”，$`\mathrm{Var}(\hat\mu)=\frac{1}{M^2}\mathrm{Var}\big(\sum_mY_m\big)`$。和的方差按定义展开，把 $`\big(\sum_m(Y_m-\mu)\big)^2`$ 写成双重求和，再用期望的线性性：

```math
\mathrm{Var}\Big(\sum_{m}Y_m\Big)=\mathbb E\Big[\sum_{i}\sum_{j}(Y_i-\mu)(Y_j-\mu)\Big]=\sum_{i}\sum_{j}\mathrm{Cov}(Y_i,Y_j).
```

这个等式对任何 $`Y_m`$ 都成立。样本独立时，$`i\ne j`$ 的协方差为零，只剩 $`M`$ 个对角项，每项是 $`\sigma^2`$：

```math
\mathrm{Var}(\hat\mu)=\frac{1}{M^2}\cdot M\sigma^2=\frac{\sigma^2}{M},
\qquad \mathrm{std}(\hat\mu)=\frac{\sigma}{\sqrt M}.
```

**直觉：** 独立的误差有正有负，相加时部分抵消，总和的标准差只按 $`\sqrt M`$ 增长，除以 $`M`$ 后剩 $`1/\sqrt M`$。样本翻 4 倍误差才减半，要多一位有效数字得多 100 倍样本（下图左）。例如 $`\sigma=1`$：100 个样本误差约 0.1，1 万个样本误差约 0.01。

### 3.2 相关样本：等效样本数

视频的相邻帧、同一提示词的多张图都不独立。去掉独立假设，双重求和里 $`M(M-1)`$ 个非对角项留下来。记它们的平均相关系数为 $`\bar\rho`$，即 $`\mathrm{Cov}(Y_i,Y_j)`$ 在所有 $`i\ne j`$ 上的平均等于 $`\bar\rho\,\sigma^2`$：

```math
\mathrm{Var}\Big(\sum_mY_m\Big)=\underbrace{M\sigma^2}_{\text{对角项}}+\underbrace{M(M-1)\,\bar\rho\,\sigma^2}_{\text{非对角项}} .
```

除以 $`M^2`$：

```math
\mathrm{Var}(\hat\mu)=\frac{\sigma^2}{M}\big(1+(M-1)\bar\rho\big)=\frac{\sigma^2}{M_{\mathrm{eff}}},
\qquad M_{\mathrm{eff}}=\frac{M}{1+(M-1)\bar\rho}.
```

$`M_{\mathrm{eff}}`$ 叫等效样本数（effective sample size）：这 $`M`$ 个相关样本提供的信息，相当于 $`M_{\mathrm{eff}}`$ 个独立样本。

用 $`M=2`$ 感受一下：$`M_{\mathrm{eff}}=2/(1+\bar\rho)`$。$`\bar\rho=0`$ 时是 2 个样本；$`\bar\rho=1`$ 时两个样本完全相同，只算 1 个；$`\bar\rho=0.5`$ 时算 1.33 个。

固定 $`\bar\rho>0`$，令 $`M\to\infty`$，$`\mathrm{Var}(\hat\mu)\to\bar\rho\,\sigma^2`$，$`M_{\mathrm{eff}}\to1/\bar\rho`$：误差停在 $`\sigma\sqrt{\bar\rho}`$，再加样本也不降（下图右）。

**直觉：** 相关样本共享一部分随机性。共享的那部分不会因为多采几个而被平均掉。

![左：独立样本估计 E[X²]，对数坐标下误差随 M 沿斜率 -1/2 的直线下降，实测点落在理论线上。右：相关样本的误差先降后平，相关系数 0.9 时几乎不降，0.1 时停在约 0.32，都远高于独立样本的虚线](../assets/book01-monte-carlo-error.png)

```python
import math, torch
torch.manual_seed(0)
M, repeats, rho = 16, 100_000, 0.9
indep = torch.randn(repeats, M)                                   # 独立样本，σ = 1
shared = torch.randn(repeats, 1)                                  # 所有样本共享的分量
corr = math.sqrt(rho) * shared + math.sqrt(1 - rho) * torch.randn(repeats, M)  # 两两相关系数 ρ
print(indep.mean(1).std().item(), 1 / math.sqrt(M))               # 0.2504  0.25      实测 vs σ/√M
M_eff = M / (1 + (M - 1) * rho)                                   # 1.103
print(corr.mean(1).std().item(), 1 / math.sqrt(M_eff))            # 0.9506  0.9520    实测 vs σ/√M_eff
```

`corr` 的构造让每个样本方差为 1、任意两个样本的协方差为 $`\rho`$（共享分量贡献 $`\rho`$，独立分量互不相关）。16 个样本只抵 1.1 个独立样本。

### 3.3 在生成模型里的三处落点

- **训练目标。** 扩散与 flow 的损失是对数据、噪声、时间三者取期望，每个小批量是一次蒙特卡洛估计。梯度噪声按 $`1/\sqrt B`$ 缩小（$`B`$ 是批大小）；不同时间 $`t`$ 上单样本损失的标准差差别很大，这是损失加权与时间采样分布要处理的问题（[08 章](08-parameterization-weighting.md)）。
- **视频数据。** 同一段视频的 16 帧若 $`\bar\rho\approx0.9`$，$`M_{\mathrm{eff}}\approx1.1`$。按帧数报告的样本量会高估统计信息一个数量级。
- **评价。** 指标的误差条按独立样本数计算。同一个提示词的多次采样、同一视频的多帧、同一个训练种子下的多次评估，都共享随机性，独立样本数要按共享的那一层来数（[14 章](14-evaluation.md)）。

**推导起点：** $`\mathrm{Var}(\sum_mY_m)=\sum_i\sum_j\mathrm{Cov}(Y_i,Y_j)`$，把对角项和非对角项分开数。

## 4. 高斯噪声：概率路径的原材料

**问题：** 扩散与 flow 的概率路径都由 $`Y=aX+bE`$ 构造（$`X`$ 是数据，$`E`$ 是标准高斯噪声）。$`Y`$ 服从什么分布？

**记号。** 后面各章把高斯路径写成 $`x_u=\alpha_u x_0+\sigma_u\epsilon`$，数据系数 $`\alpha_u`$ 与噪声系数 $`\sigma_u`$ 随时间 $`u`$ 变化。本章只看一个固定时刻，把这一时刻的两个系数记作 $`a=\alpha_u`$、$`b=\sigma_u`$，数据记作 $`X`$，噪声记作 $`E`$，带噪结果记作 $`Y`$。斜体 $`E`$ 是噪声，空心 $`\mathbb E`$ 是取期望。§4.1–§4.3 的结论对任意一对 $`(a,b)`$ 成立，§4.4 再让它们随时间变化。

### 4.1 均值与方差：先算标量，再推广

先问最容易的两个数：$`Y`$ 的中心在哪里，散布多大。

**标量。** 设 $`X`$ 的均值为 $`\mu`$、方差为 $`\sigma^2`$（什么分布都行），$`E`$ 的均值为 0、方差为 1，二者独立，$`Y=aX+bE`$。

均值由期望的线性性得到：

```math
\mathbb E[Y]=a\,\mathbb E[X]+b\,\mathbb E[E]=a\mu .
```

方差按定义是 $`\mathbb E[(Y-\mathbb E[Y])^2]`$。先去中心 $`Y-a\mu=a(X-\mu)+bE`$，再展开平方，逐项取期望（线性性）：

```math
\begin{aligned}
\mathrm{Var}(Y)&=\mathbb E\big[\big(a(X-\mu)+bE\big)^2\big]\\ &=a^2\,\underbrace{\mathbb E[(X-\mu)^2]}_{\sigma^2}+2ab\,\underbrace{\mathbb E[(X-\mu)E]}_{0}+b^2\,\underbrace{\mathbb E[E^2]}_{1}\\ &=a^2\sigma^2+b^2 .
\end{aligned}
```

交叉项为零用的是独立性：独立变量乘积的期望等于期望的乘积，$`\mathbb E[(X-\mu)E]=\mathbb E[X-\mu]\,\mathbb E[E]=0\cdot0`$。

手算一个例子：$`\sigma^2=1`$，$`a=0.8`$，$`b=0.6`$，则 $`\mathrm{Var}(Y)=0.64+0.36=1`$。只要 $`a^2+b^2=1`$，单位方差的数据混入噪声后仍是单位方差。这是 §4.4 里 DDPM 选系数的依据。

**向量。** 设 $`X\in\mathbb R^D`$ 的均值为 $`\mu`$、协方差为 $`\Sigma`$，$`E`$ 的均值为 0、协方差为 $`I`$，二者独立。推导逐行对应，平方换成外积（协方差的定义是 $`\mathbb E[(Y-\mathbb E Y)(Y-\mathbb E Y)^\top]`$），$`2ab`$ 的交叉项拆成互为转置的两项：

```math
\begin{aligned}
\mathrm{Cov}(Y)&=\mathbb E\big[\big(a(X-\mu)+bE\big)\big(a(X-\mu)+bE\big)^\top\big]\\ &=a^2\,\mathbb E[(X-\mu)(X-\mu)^\top]+ab\,\mathbb E[(X-\mu)E^\top]+ab\,\mathbb E[E(X-\mu)^\top]+b^2\,\mathbb E[EE^\top]\\ &=a^2\Sigma+0+0+b^2I .
\end{aligned}
```

交叉项为零的理由不变：$`\mathbb E[(X-\mu)E^\top]`$ 的第 $`(i,j)`$ 个元素是 $`\mathbb E[(X_i-\mu_i)E_j]=\mathbb E[X_i-\mu_i]\,\mathbb E[E_j]=0`$。

代入数字：相邻两个像素方差为 1、相关系数 0.9，仍取 $`a=0.8`$、$`b=0.6`$，

```math
\mathrm{Cov}(Y)=0.64\begin{pmatrix}1&0.9\\ 0.9&1\end{pmatrix}+0.36\begin{pmatrix}1&0\\ 0&1\end{pmatrix}=\begin{pmatrix}1&0.576\\ 0.576&1\end{pmatrix}.
```

噪声只加在对角线上，像素间的相关从 0.9 降到 0.576。加噪抹掉的正是像素之间的结构。

**直觉：** 独立的波动不会互相加强或抵消，方差直接相加；系数进入方差时要平方，因为方差的单位是坐标的平方。

**适用条件：** 只用了独立性和前两阶矩，对任意分布的 $`X`$ 成立。$`X`$ 与 $`E`$ 相关时交叉项不为零（练习 2）。

### 4.2 为什么高斯加高斯还是高斯

§4.1 给出了 $`Y`$ 的均值和协方差，没有给出 $`Y`$ 的分布形状。当 $`X`$ 本身是高斯时，$`Y`$ 也是高斯，于是均值和协方差就完全确定了它。DDPM 合并多步噪声（§4.4）靠的就是这一点。

证明分三步：标准高斯是“圆”的；圆的东西往哪个方向投影都一样，这给出标量情形；再推广到向量。第一次读可以只看前两步，向量情形记住结论即可。

**起点：标准高斯的密度只依赖半径。** $`Z\sim\mathcal N(0,I_n)`$ 的密度是

```math
p_Z(z)=(2\pi)^{-n/2}\exp\!\big(-\tfrac12\Vert z\Vert^2\big).
```

它有两个性质，各用一行证明：

1. **旋转不变。** 对正交矩阵 $`Q`$（$`Q^\top Q=I`$），$`QZ`$ 仍是 $`\mathcal N(0,I_n)`$。用 §1.4 的变量替换，$`y=Qz`$：$`p_{QZ}(y)=p_Z(Q^\top y)/\lvert\det Q\rvert`$。正交矩阵保持长度，$`\Vert Q^\top y\Vert=\Vert y\Vert`$，且 $`\lvert\det Q\rvert=1`$，所以 $`p_{QZ}(y)=p_Z(y)`$。
2. **取出前 $`k`$ 个坐标仍是标准高斯。** $`\exp(-\tfrac12\Vert z\Vert^2)=\prod_i\exp(-\tfrac12z_i^2)`$，密度是 $`n`$ 个一维标准高斯密度的乘积（每个分到一个 $`(2\pi)^{-1/2}`$）；对后 $`n-k`$ 个坐标积分，每个因子积出 1，剩下 $`\mathcal N(0,I_k)`$ 的密度。

**标量情形。** 设 $`X\sim\mathcal N(\mu,\sigma^2)`$，写成 $`X=\mu+\sigma Z_1`$；$`E=Z_2`$；$`Z=(Z_1,Z_2)\sim\mathcal N(0,I_2)`$。则

```math
Y=aX+bE=a\mu+\underbrace{a\sigma Z_1+bZ_2}_{=\ r\,(\omega^\top Z)},\qquad r=\sqrt{a^2\sigma^2+b^2},\quad \omega=\tfrac1r(a\sigma,\ b).
```

这里把系数 $`(a\sigma,b)`$ 拆成了长度 $`r`$ 和方向 $`\omega`$。$`\omega`$ 是单位向量，$`\omega^\top Z`$ 是二维标准高斯在这个方向上的投影。取一个以 $`\omega`$ 为第一行的正交矩阵 $`Q`$，由性质 1，$`QZ`$ 仍是二维标准高斯；由性质 2，它的第一个坐标 $`\omega^\top Z`$ 是 $`\mathcal N(0,1)`$。所以

```math
Y=a\mu+r\,Z',\quad Z'\sim\mathcal N(0,1)\qquad\Longrightarrow\qquad Y\sim\mathcal N\big(a\mu,\ a^2\sigma^2+b^2\big).
```

**直觉（下图左）：** 二维标准高斯的点云是圆的，从哪个方向看过去，投影都是同一条钟形曲线。两个独立高斯的线性组合，就是这团圆形点云在某个方向上的投影再乘一个长度。例如 $`3Z_1+4Z_2`$：$`r=5`$，$`\omega=(0.6,0.8)`$，结果是 $`\mathcal N(0,25)`$。

![左：二维标准高斯点云与一个投影方向，密度只依赖半径。中：X 为高斯时 Y=0.8X+0.6E 的直方图与 N(0,1) 曲线重合。右：X 取 ±1 时 Y 的直方图是双峰，方差同样是 1，但形状不是高斯](../assets/book01-gaussian-combination.png)

**向量情形：高斯向量的线性映射仍是高斯。** 高斯向量 $`\mathcal N(\mu,\Sigma)`$ 可以定义为标准高斯的仿射像：$`X=\mu+LZ`$，其中 $`LL^\top=\Sigma`$（$`L`$ 相当于“标准差矩阵”，例如 Cholesky 分解）。

$`aX+bE`$ 由两份独立的标准高斯拼成，一份藏在 $`X`$ 里，一份是 $`E`$，噪声源的个数是输出维数的两倍。所以要证的命题允许 $`n\ge D`$ 个噪声源：对任意行满秩的 $`D\times n`$ 矩阵 $`A`$ 和向量 $`\mu_Y`$，

```math
Y=\mu_Y+AZ,\quad Z\sim\mathcal N(0,I_n)\qquad\Longrightarrow\qquad Y\sim\mathcal N\big(\mu_Y,\ \Sigma_Y\big),\quad \Sigma_Y=AA^\top .
```

证明照搬标量情形：把 $`A`$ 拆成“长度”$`R`$ 乘“方向”$`U`$，长度从数 $`r`$ 变成 $`D\times D`$ 矩阵，方向从一个单位向量变成 $`D`$ 个互相垂直的单位向量。

- **拆出长度和方向。** 标量时 $`r=\sqrt{\text{方差}}`$，这里取 $`R=\Sigma_Y^{1/2}`$，即满足 $`R^2=\Sigma_Y`$ 的对称矩阵。它存在且可逆：$`\Sigma_Y`$ 对称，且对任意 $`w\ne0`$ 有 $`w^\top\Sigma_Yw=\Vert A^\top w\Vert^2>0`$（$`A`$ 行满秩，所以 $`A^\top w\ne0`$），于是能正交对角化成 $`V\,\mathrm{diag}(d_i)\,V^\top`$，$`d_i>0`$，取 $`R=V\,\mathrm{diag}(\sqrt{d_i})\,V^\top`$。令 $`U=R^{-1}A`$，则 $`A=RU`$，并且 $`UU^\top=R^{-1}AA^\top R^{-1}=R^{-1}R^2R^{-1}=I_D`$：$`U`$ 的各行确实是互相垂直的单位向量。
- **投影仍是标准高斯。** 用 Gram–Schmidt 正交化把 $`U`$ 的 $`D`$ 行补全成 $`n\times n`$ 正交矩阵 $`Q`$。由性质 1，$`QZ\sim\mathcal N(0,I_n)`$；由性质 2，它的前 $`D`$ 个坐标 $`Z'=UZ\sim\mathcal N(0,I_D)`$。
- **乘回长度。** $`Y=\mu_Y+RUZ=\mu_Y+RZ'`$，噪声源从 $`n`$ 个减到 $`D`$ 个，映射变成可逆的，可以用 §1.4 的变量替换，其中 $`z'=R^{-1}(y-\mu_Y)`$。需要两个量：由 $`\det\Sigma_Y=(\det R)^2`$ 得 $`\lvert\det R\rvert=(\det\Sigma_Y)^{1/2}`$；由 $`R^{-1}`$ 对称且 $`R^{-1}R^{-1}=\Sigma_Y^{-1}`$ 得 $`\Vert z'\Vert^2=(y-\mu_Y)^\top\Sigma_Y^{-1}(y-\mu_Y)`$。代入：

```math
p_Y(y)=\frac{p_{Z'}\big(R^{-1}(y-\mu_Y)\big)}{\lvert\det R\rvert}
=(2\pi)^{-D/2}\,(\det\Sigma_Y)^{-1/2}\exp\!\Big(-\tfrac12(y-\mu_Y)^\top\Sigma_Y^{-1}(y-\mu_Y)\Big).
```

这正是熟悉的 $`\mathcal N(\mu_Y,\Sigma_Y)`$ 密度，它只通过 $`\Sigma_Y=AA^\top`$ 依赖 $`A`$。

**直觉：** 不管用多少份噪声、怎样混合，最后只有总协方差留下来。

回到 $`Y=aX+bE`$。写 $`X=\mu+LZ_1`$、$`E=Z_2`$，则 $`Y=a\mu+[\,aL\ \ bI\,]\,(Z_1;Z_2)`$，即 $`A=[\,aL\ \ bI\,]`$。$`b\ne0`$ 时 $`bI`$ 这一块已经保证行满秩。$`AA^\top=a^2LL^\top+b^2I=a^2\Sigma+b^2I`$，与 §4.1 一致。结论：

```math
X\sim\mathcal N(\mu,\Sigma),\ E\sim\mathcal N(0,I)\ \text{独立}\qquad\Longrightarrow\qquad aX+bE\sim\mathcal N\big(a\mu,\ a^2\Sigma+b^2I\big).
```

特别地，**两个独立的零均值高斯相加，结果是高斯，方差相加**：$`c_1Z_1+c_2Z_2`$ 对应 $`A=[\,c_1I\ \ c_2I\,]`$，$`AA^\top=(c_1^2+c_2^2)I`$，所以它与 $`\sqrt{c_1^2+c_2^2}\,\epsilon`$（$`\epsilon\sim\mathcal N(0,I)`$）同分布。§4.4 用的就是这个形式。

**分工（上图中、右）：** 均值与协方差公式对任何分布的 $`X`$ 成立；“$`Y`$ 是高斯”需要 $`X`$ 本身是高斯。$`X=\pm1`$ 时 $`Y`$ 的方差同样是 1，但它是双峰的。

```python
import torch
torch.manual_seed(0)
a, b, n = 0.8, 0.6, 1_000_000
E = torch.randn(n)
for name, X in [("高斯", torch.randn(n)), ("±1", torch.randint(0, 2, (n,)) * 2.0 - 1)]:
    Y = a * X + b * E                                             # Y = aX + bE
    kurt = ((Y - Y.mean()) ** 4).mean() / Y.var() ** 2            # 四阶矩比值，高斯等于 3
    print(name, round(Y.var().item(), 3), round(kurt.item(), 3))
# 高斯  0.999  2.999   ← 方差 a²+b²=1，形状是高斯
# ±1    1.001  2.182   ← 方差仍是 1，形状不是高斯
```

### 4.3 条件是高斯，边缘是混合

这是本章最重要的一张图。固定 $`X=x`$ 后，$`ax`$ 是常数，唯一的随机性来自 $`bE`$。不管 $`X`$ 服从什么分布，都有

```math
Y\mid X=x\ \sim\ \mathcal N(ax,\ b^2I).
```

边缘分布按 §2.1 的边缘化，对 $`x`$ 积分；数据是 $`N`$ 个样本的经验分布时，积分变成求和：

```math
p_Y(y)=\int p_X(x)\,\mathcal N(y;\,ax,\,b^2I)\,dx
\quad\xrightarrow{\ p_X=\hat p_N\ }\quad
p_Y(y)=\frac1N\sum_{i=1}^N\mathcal N(y;\,a x_i,\,b^2I).
```

读法：把每个数据点缩放 $`a`$ 倍，换成一个宽度为 $`b`$ 的高斯团，再叠加起来。

**手算一个例子。** 数据等概率取 $`\pm1`$，$`a=0.8`$，$`b=0.6`$，两个团的中心在 $`\pm0.8`$。在 $`y=0.8`$ 处，右边的团密度是 $`\frac{1}{0.6\sqrt{2\pi}}\approx0.665`$，左边的团是 $`0.665\,e^{-1.6^2/(2\times0.36)}\approx0.019`$，边缘密度是两者平均 $`0.342`$。在 $`y=0`$ 处两个团都是 $`0.665\,e^{-0.8^2/(2\times0.36)}\approx0.273`$，平均也是 0.273。中间比两侧低，所以是双峰。

数据有两个模式时，$`b`$ 小，边缘分布仍是两个尖峰；$`b`$ 变大、$`a`$ 变小，两个团靠拢并融成一个接近 $`\mathcal N(0,1)`$ 的鼓包：

![数据取 ±1 时，四个噪声水平下的分布。虚线是两个条件高斯团，实线是它们的和，即边缘分布，点线是 N(0,1)。alpha_bar 从 0.99 降到 0.05，双峰逐渐融成标准高斯](../assets/book01-conditional-vs-marginal.png)

从左到右连起来看，就是主线图里的概率路径：一端是数据分布，一端是高斯噪声，中间每一时刻都是“数据点上放高斯团”的混合分布。

这张图在后面反复出现，每次问一个不同的问题：

- **它是一个潜变量模型**（§2），潜变量是干净数据 $`x`$。所以采样带噪数据很容易：挑一个数据点，加噪声。但 $`p_Y(y)`$ 是对整个数据分布的积分，对真实数据没有闭式。
- **条件量简单，边缘量复杂。** 给定 $`x`$，一切都是单个高斯，有闭式；边缘分布是 $`N`$ 个团的混合，$`N`$ 是训练集大小。生成需要的是边缘分布的 score $`\nabla_y\log p_Y(y)`$ 或速度场，它们没有简单形式，要用网络去学。
- **训练只用条件量。** 04 章（去噪 score matching）和 07 章（条件 flow matching）证明同一件事：对“给定 $`x`$ 的条件目标”做回归，得到的最优解恰好是边缘量。

最后一条值得先用数字看一眼。网络只看到 $`y=0.8`$，不知道它来自哪个数据点。按上面的密度，它来自 $`+1`$ 的概率是 $`0.665/(0.665+0.019)\approx0.97`$，来自 $`-1`$ 的概率约 0.03。让网络用平方误差猜原来的 $`x`$，最优答案是所有可能答案的加权平均 $`0.97\times1+0.03\times(-1)\approx0.94`$，因为使平方误差最小的常数就是均值。训练时每次给的标签都是某一个具体的 $`x`$，学到的却是按来源概率加权的平均。边缘 score 和边缘速度正是条件量的这种加权平均，所以能这样学到。

### 4.4 DDPM：从逐步加噪到一步到位

DDPM 的正向过程从数据 $`x_0`$ 出发，每一步缩小一点、加一点噪声（$`\beta_t\in(0,1)`$ 是第 $`t`$ 步的噪声方差，$`\alpha_t=1-\beta_t`$；$`\epsilon_1,\ldots,\epsilon_T`$ 彼此独立，也与 $`x_0`$ 独立，都服从 $`\mathcal N(0,I)`$）：

```math
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t ,\qquad t=1,\ldots,T .
```

时间方向：$`t=0`$ 是数据，$`t=T`$ 是噪声。

**问题：** 训练时要对随机的 $`t`$ 构造 $`x_t`$。逐步模拟 $`t`$ 次太慢，能否直接从 $`x_0`$ 跳到 $`x_t`$？

**两步合并。** 把 $`x_1=\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1`$ 代入 $`x_2`$：

```math
x_2=\sqrt{\alpha_2}\big(\sqrt{\alpha_1}x_0+\sqrt{1-\alpha_1}\,\epsilon_1\big)+\sqrt{1-\alpha_2}\,\epsilon_2
=\sqrt{\alpha_1\alpha_2}\,x_0+\underbrace{\sqrt{\alpha_2(1-\alpha_1)}\,\epsilon_1+\sqrt{1-\alpha_2}\,\epsilon_2}_{\text{两个独立的零均值高斯之和}} .
```

由 §4.2，下括号里的和仍是零均值高斯，方差相加：

```math
\alpha_2(1-\alpha_1)+(1-\alpha_2)=\alpha_2-\alpha_1\alpha_2+1-\alpha_2=1-\alpha_1\alpha_2 .
```

所以 $`x_2=\sqrt{\alpha_1\alpha_2}\,x_0+\sqrt{1-\alpha_1\alpha_2}\,\bar\epsilon_2`$，其中 $`\bar\epsilon_2`$ 是那个和除以它的标准差，服从 $`\mathcal N(0,I)`$。$`\bar\epsilon_2`$ 只由 $`\epsilon_1,\epsilon_2`$ 构成，与 $`x_0`$ 独立。

代入数字：$`\alpha_1=0.9`$，$`\alpha_2=0.8`$。第一步加的噪声方差 0.1，被第二步缩小成 $`0.8\times0.1=0.08`$，再加上新噪声 0.2，共 0.28，正好是 $`1-0.9\times0.8`$。

**归纳到任意 $`t`$。** 记 $`\bar\alpha_t=\prod_{s=1}^t\alpha_s`$。假设 $`t-1`$ 时成立：$`x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,x_0+\sqrt{1-\bar\alpha_{t-1}}\,\bar\epsilon_{t-1}`$，其中 $`\bar\epsilon_{t-1}\sim\mathcal N(0,I)`$ 只由 $`\epsilon_1,\ldots,\epsilon_{t-1}`$ 构成。代入一步更新：

```math
x_t=\sqrt{\alpha_t\bar\alpha_{t-1}}\,x_0+\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\bar\epsilon_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t .
```

$`\epsilon_t`$ 与 $`\bar\epsilon_{t-1}`$ 独立，后两项之和是零均值高斯，方差为

```math
\alpha_t(1-\bar\alpha_{t-1})+(1-\alpha_t)=1-\alpha_t\bar\alpha_{t-1}=1-\bar\alpha_t .
```

数据系数 $`\sqrt{\alpha_t\bar\alpha_{t-1}}=\sqrt{\bar\alpha_t}`$。于是

```math
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I)\ \text{与}\ x_0\ \text{独立},
\qquad\text{即}\qquad q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big).
```

**直觉：** 每一步把已有的一切（数据和旧噪声）乘 $`\sqrt{\alpha_t}`$，再补进方差为 $`1-\alpha_t`$ 的新噪声。数据系数是所有缩小因子的乘积；噪声不管分多少次加，合起来还是一个高斯，方差恰好补足到 $`1-\bar\alpha_t`$。

式中的 $`\epsilon`$ 是 $`t`$ 份噪声合并后的一份，与单步的 $`\epsilon_t`$ 不是同一个变量。闭式给出的是每个时刻 $`x_t`$ 的分布；训练损失每次只看一个时刻，有它就够了。

这就是 §4.1–4.3 取 $`a=\sqrt{\bar\alpha_t}`$、$`b=\sqrt{1-\bar\alpha_t}`$ 的情形（离散 DDPM 记号里 $`\alpha_t`$ 专指 $`1-\beta_t`$，数据系数是 $`\sqrt{\bar\alpha_t}`$），§4.3 的图就是它在四个时刻的边缘分布。

下图用 $`x_0=\pm1`$ 的数据核对：逐步模拟 $`t`$ 次得到的直方图，与闭式一步得到的直方图、解析的混合密度三者重合。

![数据取 ±1，在 t=100、300、1000 三个时刻，逐步加噪 t 次的直方图与闭式一步到位的直方图以及解析边缘密度重合；t=100 是双峰，t=1000 接近标准高斯](../assets/book01-one-shot-vs-iterative.png)

```python
import torch
torch.manual_seed(0)
T = 1000
beta = torch.linspace(1e-4, 0.02, T)               # β_1 … β_T（下标从 0 开始存）
alpha = 1 - beta                                   # α_t
alpha_bar = torch.cumprod(alpha, 0)                # ᾱ_t = Π_{s≤t} α_s

x0 = torch.randint(0, 2, (100_000,)) * 2.0 - 1     # 数据：等概率 ±1
t = 300
x = x0.clone()
for s in range(t):                                 # 逐步：x_s = √α_s x_{s-1} + √(1-α_s) ε_s
    x = alpha[s].sqrt() * x + (1 - alpha[s]).sqrt() * torch.randn_like(x)
eps = torch.randn_like(x0)                         # ε
x_t = alpha_bar[t - 1].sqrt() * x0 + (1 - alpha_bar[t - 1]).sqrt() * eps   # 一步闭式
print(x.var().item(), x_t.var().item())                     # 0.996  1.001   方差相同
print((x * x0).mean().item(), (x_t * x0).mean().item())     # 0.626  0.628   与 x0 的相关 ≈ √ᾱ_300 = 0.630
```

**设计取舍一：为什么系数是 $`\sqrt{\alpha_t}`$ 和 $`\sqrt{1-\alpha_t}`$。** 套 §4.1：若 $`\mathrm{Cov}(x_{t-1})=I`$，则 $`\mathrm{Cov}(x_t)=\alpha_tI+(1-\alpha_t)I=I`$。两个系数的平方和为 1，方差在每一步都保持不变，叫方差保持（variance preserving，VP）。数据归一化到单位方差附近后，网络在所有时刻看到的输入都在同一个尺度上。

换一种选择会怎样：

- 只加噪声、不缩小数据，$`x=x_0+\bar\sigma\,\epsilon`$，即 $`a=1`$、$`b=\bar\sigma`$，方差随噪声级 $`\bar\sigma`$ 增大，叫方差爆炸（variance exploding，VE）。它是 NCSN 的路径（[04 章](04-score-langevin.md)），与 VP 只差一个随时间变化的缩放（[06 章](06-sde-probability-flow.md)）；网络输入的尺度跨几个数量级，要靠输入缩放来补偿（[08 章](08-parameterization-weighting.md)）。
- 系数取线性，$`x_t=t\,x+(1-t)\,\epsilon`$（flow matching 的时间方向：$`t=0`$ 是噪声，$`t=1`$ 是数据），对应 $`a=t`$、$`b=1-t`$（换到扩散时间 $`u=1-t`$ 上就是 $`\alpha_u=1-u`$、$`\sigma_u=u`$）。单位方差数据的方差是 $`t^2+(1-t)^2`$，在中点降到 $`1/2`$，不是严格的方差保持，但始终有界；换来的是每条条件轨迹是直线（[07 章](07-flow-matching.md)）。

三者都是 $`Y=aX+bE`$，只是 $`(a,b)`$ 随时间走的曲线不同。本章的所有结论对三者同样成立。

**设计取舍二：闭式的工程意义。** 没有闭式，训练时每个样本要模拟 $`t`$ 步正向过程；有了闭式只要一行 `x_t = alpha_bar[t].sqrt() * x0 + (1 - alpha_bar[t]).sqrt() * eps`。而且 `eps` 是我们自己采的，知道它的值，正好拿来当回归目标：这就是 05 章的噪声预测损失。闭式成立靠的是“高斯加高斯还是高斯”；换成非高斯噪声，多步合并后没有这样简单的形式。

### 4.5 看数字：线性日程与信噪比

DDPM 论文用 $`T=1000`$、$`\beta_t`$ 从 $`10^{-4}`$ 线性增到 $`0.02`$。信噪比（signal-to-noise ratio，SNR）定义为数据系数平方与噪声系数平方之比，$`\mathrm{SNR}(t)=\bar\alpha_t/(1-\bar\alpha_t)`$。它大于 1 表示数据项占上风，小于 1 表示噪声占上风（后面各章把它记作 $`S`$，对数记作 $`\ell`$）：

| $`t`$ | 1 | 100 | 250 | 500 | 750 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 数据系数 $`\sqrt{\bar\alpha_t}`$ | 1.000 | 0.947 | 0.724 | 0.280 | 0.058 | 0.0064 |
| 噪声系数 $`\sqrt{1-\bar\alpha_t}`$ | 0.010 | 0.321 | 0.690 | 0.960 | 0.998 | 1.000 |
| SNR | 9999 | 8.7 | 1.1 | 0.085 | 0.0034 | 0.00004 |

![左：数据系数从 1 降到接近 0，噪声系数从 0 升到 1，两者在 t=259 相等，此处 SNR 为 1。右：log SNR 随 t 从约 9 单调下降到约 -10](../assets/book01-ddpm-schedule.png)

四点观察：

- **SNR 为 1 是一条分界线。** 对取值 $`\pm1`$ 的数据，两个团的中心相距 $`2a`$、宽度是 $`b`$，$`a>b`$ 时是双峰，$`a\le b`$ 时融成单峰。线性日程在 $`t=259`$ 前后越过这条线：§4.4 的图里 $`t=100`$ 还是双峰，$`t=300`$ 已经是单峰。
- **终点接近标准高斯。** $`\sqrt{\bar\alpha_T}\approx0.0064`$，数据项几乎消失，所以生成可以从 $`\mathcal N(0,I)`$ 出发。这依赖数据缩放到 $`[-1,1]`$：直接喂 $`[0,255]`$ 的像素，残留的数据项最大为 $`0.0064\times255\approx1.6`$，和噪声标准差 1 同量级，训练时的 $`x_T`$ 就不是标准高斯，采样起点与训练对不上。
- **终点有多干净由日程和数据尺度共同决定。** 仓库的[二维 DDPM 实验](../chapters/_archive/02-diffusion.md)用 $`T=100`$、$`\beta`$ 从 $`10^{-4}`$ 到 $`0.1`$，终点 $`\sqrt{\bar\alpha_T}\approx0.075`$，残留比上表大一个数量级。终点 SNR 不为零带来的问题在 [08 章](08-parameterization-weighting.md)讨论。
- **路径由 SNR 曲线决定。** 把 $`x_t`$ 除以 $`\sqrt{\bar\alpha_t}`$ 得 $`x_0+\epsilon/\sqrt{\mathrm{SNR}(t)}`$：缩放之后，$`x_t`$ 里关于 $`x_0`$ 的信息只取决于 SNR。比较不同噪声日程时看的就是右图这条 log SNR 曲线（06、08 章）。

**推导起点：** $`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t`$，加上“独立高斯之和是高斯，方差相加”。

## 5. 论文谱系与阅读指引

本章的内容大多是教科书概率论，没有归属论文。与论文直接对应的是 §4.4 的一步闭式和 §1.5 的单位问题。

### 必读：DDPM

Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)。

- **面对的问题：** 扩散概率模型由 Sohl-Dickstein et al. 2015（[arXiv:1503.03585](https://arxiv.org/abs/1503.03585)）提出：固定一个逐步加噪的马尔可夫链，学它的逆过程。当时样本质量远不如 GAN，训练目标是一长串逐步 KL 之和。
- **关键想法（与本章相关的部分）：** 正向过程每步是高斯，所以任意时刻的 $`q(x_t\mid x_0)`$ 有闭式；训练时随机抽一个 $`t`$，一步构造 $`x_t`$，只优化这一项。论文的主要贡献（噪声预测参数化与简化损失）建立在这个闭式之上，在 [05 章](05-ddpm.md)讲。
- **关键公式：** 式 (2) 单步正向核 $`q(x_t\mid x_{t-1})=\mathcal N(\sqrt{1-\beta_t}\,x_{t-1},\beta_tI)`$；式 (4) 一步闭式 $`q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I)`$。
- **留下的问题 → 谁接着解决：** 线性 $`\beta`$ 日程是经验选择，后半程几乎全是噪声 → cosine 日程（Improved DDPM，[05 章](05-ddpm.md)）；离散的 $`T`$ 步与 $`\beta_t`$ 是否必要 → 连续时间 SDE（Score SDE，[06 章](06-sde-probability-flow.md)）与只依赖 SNR 的表述（VDM，[06](06-sde-probability-flow.md)、[08 章](08-parameterization-weighting.md)）；高斯路径是否必须是 VP → 线性路径（flow matching，[07 章](07-flow-matching.md)）。

**读本章时怎么读这篇论文：**

1. 先读 §2 *Background* 中从式 (2) 到式 (4) 的部分。式 (2) 用分布写法给出单步正向核，对应本章 §4.4 的第一个公式；式 (3) 之后的一段引入记号 $`\alpha_t:=1-\beta_t`$、$`\bar\alpha_t:=\prod_{s=1}^t\alpha_s`$ 并给出式 (4)。论文没有写出式 (4) 的推导，本章 §4.4 的两步合并与归纳就是它的推导。读完后自己从式 (2) 推到式 (4)。
2. 再读 §3.3 *Data scaling, reverse process decoder, and L_0* 开头关于数据缩放的一句（像素线性缩放到 $`[-1,1]`$）和 §4 *Experiments* 开头、§4.1 之前的一段（$`T=1000`$，$`\beta_1=10^{-4}`$ 到 $`\beta_T=0.02`$ 线性增长），对应本章 §4.5 的表。
3. 先跳过：式 (1)、(3)、(5)–(7)（逆过程、变分界与后验）和 §3.1–§3.2、§3.4（参数化与损失），留到 [05 章](05-ddpm.md)精读。

**符号对照：** 论文与本书的 $`x_0`$、$`\beta_t`$、$`\alpha_t`$、$`\bar\alpha_t`$、$`\epsilon`$、$`T`$ 含义相同，时间方向相同（$`t=0`$ 是数据）。区别只在写法：

| 论文 | 本章 | 说明 |
| --- | --- | --- |
| $`q(x_t\mid x_{t-1})=\mathcal N(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_tI)`$，式 (2) | $`x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t`$ | 分布写法与采样写法等价（§4.3：给定 $`x_{t-1}`$，右边是高斯） |
| $`q(x_t\mid x_0)`$，式 (4) | $`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ | 同上；本章通用形式中 $`a=\sqrt{\bar\alpha_t}`$，$`b=\sqrt{1-\bar\alpha_t}`$ |
| $`q(x_t)`$（未单独命名） | 边缘分布 $`p_Y`$，§4.3 的混合 | 对 $`x_0\sim p_{\mathrm{data}}`$ 积分 |

### 了解：生成模型评价笔记

Theis, van den Oord & Bethge, *A Note on the Evaluation of Generative Models*, ICLR 2016，[arXiv:1511.01844](https://arxiv.org/abs/1511.01844)。

- **面对的问题：** 2015 年前后，生成模型用对数似然、Parzen 窗估计、样本观感三类指标评价，论文之间互相比较，但没人说清这些指标是否一致。
- **关键想法：** 三类指标在高维下基本互相独立。似然很高的模型可以产生很差的样本，样本很好的模型可以似然很低（§3.2 *Samples and log-likelihood*）；Parzen 窗估计在高维下既不接近真实似然，也不能可靠排序（§3.5 *Evaluation based on Parzen window estimates*）。评价要对应模型的用途。
- **关键公式：** §3.1 式 (3)–(6)：式 (3) 写出加均匀噪声后的数据 $`y=x+u`$ 上的平均连续对数似然，式 (4)–(5) 用 Jensen 不等式证明它不超过离散模型 $`Q`$ 的对数似然，式 (6) 定义 $`Q(x)`$ 为连续密度在单位格子上的积分。它说明连续密度的数值要连同数据处理方式一起解读，与本章 §1.5 的单位问题是同一类问题；推导在 [02 章](02-likelihood-models.md)。
- **留下的问题 → 谁接着解决：** 如果似然和观感都不可靠，用什么评价？后来的 FID、precision/recall 等基于特征的指标及其各自的缺陷见 [14 章](14-evaluation.md)。

## 6. 练习

**练习 1（推导：换一个变换）。** $`X\sim\mathcal N(0,1)`$，$`Y=e^X`$。写出 $`p_Y(y)`$。$`p_Y`$ 的峰在 $`y=1`$（即 $`x=0`$ 的像）吗？

<details><summary>提示</summary>

用 §1.3 的公式，$`g(x)=e^x`$，$`g'(x)=e^x=y`$。

</details>

<details><summary>答案</summary>

$`x=\log y`$，$`p_Y(y)=p_X(\log y)/y=\frac{1}{y\sqrt{2\pi}}\exp(-\tfrac12(\log y)^2)`$，定义在 $`y>0`$。

对 $`\log p_Y=-\log y-\tfrac12(\log y)^2+\text{常数}`$ 求导并令其为零：$`-1/y-(\log y)/y=0`$，得 $`\log y=-1`$，峰在 $`y=e^{-1}\approx0.37`$，不在 1。

原因：$`g`$ 在 $`x`$ 小的地方拉伸得少（$`g'=e^x`$ 小），密度被压浓。密度的峰值位置不随坐标变换一起搬运，“最可能的点”依赖坐标系。

</details>

**练习 2（反事实：去掉独立性）。** 标量 $`X=E\sim\mathcal N(0,1)`$，$`Y=aX+bE`$。$`\mathrm{Var}(Y)`$ 还是 $`a^2+b^2`$ 吗？对应 §4.1 推导的哪一步失效？

<details><summary>提示</summary>

直接合并同类项，再回头看交叉项。

</details>

<details><summary>答案</summary>

$`Y=(a+b)E`$，方差是 $`(a+b)^2=a^2+2ab+b^2`$。失效的是交叉项：$`\mathbb E[(X-\mu)E]=\mathbb E[E^2]=1`$，不为零，多出 $`2ab`$。$`a=0.8`$、$`b=0.6`$ 时方差是 1.96，不是 1。

推论：正向过程里每步的新噪声必须与已有的 $`x_{t-1}`$ 独立，闭式里的 $`\epsilon`$ 必须与 $`x_0`$ 独立。代码里重复使用同一个噪声张量会破坏这一点。

</details>

**练习 3（反事实：数据没归一化）。** 数据每维方差为 4，按 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ 加噪。$`x_t`$ 每维方差是多少？还是“方差保持”吗？

<details><summary>提示</summary>

套 §4.1，$`\sigma^2=4`$。

</details>

<details><summary>答案</summary>

方差为 $`4\bar\alpha_t+(1-\bar\alpha_t)=1+3\bar\alpha_t`$：$`t=0`$ 时为 4，随 $`\bar\alpha_t\to0`$ 降到 1。方差保持只在数据本身是单位方差时成立；否则输入尺度随 $`t`$ 变化，网络要同时适应不同幅度。这是潜空间扩散给潜变量乘一个缩放常数的原因（11 章）。

</details>

**练习 4（反事实：系数不开根号）。** 把正向过程改成 $`x_t=(1-\beta_t)\,x_{t-1}+\beta_t\,\epsilon_t`$。从单位方差的数据出发，方差如何演化？固定 $`\beta_t=\beta`$ 时极限是多少？

<details><summary>提示</summary>

§4.1 给出一步的方差递推 $`v_t=(1-\beta)^2v_{t-1}+\beta^2`$，求不动点。

</details>

<details><summary>答案</summary>

不动点满足 $`v=(1-\beta)^2v+\beta^2`$，解得 $`v=\beta^2/(1-(1-\beta)^2)=\beta/(2-\beta)`$。$`\beta=0.02`$ 时 $`v\approx0.01`$：方差从 1 一路塌到 0.01，终点是 $`\mathcal N(0,0.01I)`$ 附近而不是标准高斯。系数进入方差时要平方，所以保持方差需要的是平方和为 1，即一对根号系数。

</details>

**练习 5（推导：三角 Jacobian）。** 二维映射 $`y_1=x_1`$，$`y_2=x_2\,e^{s(x_1)}+m(x_1)`$，其中 $`s,m`$ 是任意可微函数。写出 Jacobian 和 $`\log\lvert\det J\rvert`$。它可逆吗？

<details><summary>提示</summary>

按 §1.4 的定义逐个元素求偏导。

</details>

<details><summary>答案</summary>

第一行是 $`(1,\ 0)`$，第二行是 $`(x_2e^{s}s'+m',\ e^{s})`$，其中 $`s,s',m'`$ 都在 $`x_1`$ 处取值。矩阵是下三角，行列式等于对角元之积 $`e^{s(x_1)}`$，$`\log\lvert\det J\rvert=s(x_1)`$。左下角那个复杂的元素完全不进入行列式。

可逆：$`x_1=y_1`$，$`x_2=(y_2-m(y_1))\,e^{-s(y_1)}`$，不需要 $`s,m`$ 本身可逆。这就是 02 章耦合层的二维版本：$`s,m`$ 可以是任意神经网络，行列式仍然只要一次加法。

</details>

**练习 6（诊断：似然数字对不上）。** 你复现一篇论文的 CIFAR-10 密度模型，论文报告负对数似然 3.0 bits/dim，你的代码算出的负对数似然约为 $`-4.0`$ bits/dim。模型训练曲线正常。最可能的原因是什么，怎么核对？

<details><summary>提示</summary>

两个数差约 7。看 §1.5 的换算，把 $`[0,1]`$ 换成 $`[-1,1]`$。

</details>

<details><summary>答案</summary>

差值约 7 bits/dim，等于 $`\log_2 127.5\approx6.99`$：你的密度定义在 $`[-1,1]`$ 坐标下，论文在 $`[0,255]`$ 坐标下报告。映射 $`y=\tfrac{2}{255}x-1`$ 的缩放因子是 $`2/255`$，每维对数密度增加 $`\log_2(255/2)`$ bit，负对数似然相应减少同样多。连续密度可以大于 1，所以负值本身不是错误。

核对：在报告前加上 $`\log_2 127.5`$，应回到 3.0 附近；若数据在 $`[0,1]`$，对应的修正是 $`\log_2 255\approx7.99`$。

</details>

**练习 7（诊断：误差条太小）。** 评价一个视频模型：200 段生成视频，每段 16 帧，对 3200 帧逐帧算一个质量分数，报告均值 ± 标准误，标准误用 $`\sigma/\sqrt{3200}`$ 计算。两次用不同随机种子生成，均值之差是所报标准误的 4 倍。哪里出了问题？

<details><summary>提示</summary>

§3.2。同一段视频内的帧相关系数大约是多少？

</details>

<details><summary>答案</summary>

同一段视频的帧高度相关，3200 帧不是 3200 个独立样本。设段内 $`\bar\rho\approx0.9`$、段间独立，每段的等效样本数是 $`16/(1+15\times0.9)\approx1.1`$，总共约 $`200\times1.1\approx220`$ 个等效样本。真实标准误约为 $`\sigma/\sqrt{220}`$，是所报值的 $`\sqrt{3200/220}\approx3.8`$ 倍。两次独立评估之差的方差是单次的 2 倍，标准差再乘 $`\sqrt2`$，约为所报标准误的 5.4 倍。所以差 4 倍只是正常波动，不能说明两次结果有别。

做法：先在每段视频内取平均，再把 200 个段均值当作独立样本计算标准误。

</details>

**练习 8（诊断：训练正常，采样失败）。** 按 DDPM 线性日程（§4.5）训练，损失正常下降，但从 $`\mathcal N(0,I)`$ 出发采样得到的图像亮度和对比度都不对。检查发现数据加载器输出的是 $`[0,255]`$ 的像素，均值约 115、标准差约 60。算出训练时 $`x_T`$ 的均值、方差和终点的有效信噪比，解释采样为什么失败。

<details><summary>提示</summary>

用 §4.1 的 $`a\mu`$ 与 $`a^2\sigma^2+b^2`$，其中 $`a=\sqrt{\bar\alpha_T}\approx0.0064`$。有效信噪比是数据项的二阶矩除以噪声项的方差。

</details>

<details><summary>答案</summary>

训练时 $`x_T`$ 的均值是 $`0.0064\times115\approx0.74`$，方差是 $`0.0064^2\times60^2+1\approx1.15`$。采样起点 $`\mathcal N(0,I)`$ 的均值是 0：网络在 $`t=T`$ 从没见过这样的输入。

终点的有效信噪比是 $`\bar\alpha_T\,\mathbb E[x_0^2]/(1-\bar\alpha_T)\approx4\times10^{-5}\times(115^2+60^2)\approx0.68`$，而不是表中的 $`4\times10^{-5}`$。训练时的 $`x_T`$ 仍然带着大量关于 $`x_0`$ 的信息，主要是整体亮度；网络学会了从输入里读出它。采样时起点里没有这份信息，读出来的是噪声的随机均值，亮度和对比度就错了。

修复：把数据缩放到 $`[-1,1]`$。此时 $`\mathbb E[x_0^2]\le1`$，终点有效信噪比不超过 $`4\times10^{-5}`$，$`x_T`$ 与 $`\mathcal N(0,I)`$ 几乎不可区分。诊断方法：用 $`a\mu`$ 和 $`a^2\sigma^2+b^2`$ 检查网络在每个时刻实际看到的输入分布。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次 5–10 分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`P(g(X)\le y)=P(X\le g^{-1}(y))`$ | 一维 $`p_Y(y)=p_X(x)/\lvert g'(x)\rvert`$；缩放时 $`p_X(y/a)/\lvert a\rvert`$ |
| 小方块里的概率映射前后相等；$`g(x+\Delta x)\approx g(x)+J_g\,\Delta x`$ | $`\log p_Y(y)=\log p_X(x)-\log\lvert\det J_g(x)\rvert`$；$`[0,255]\to[0,1]`$ 差约 8 bits/dim |
| $`p(x)=\int p(z)p(x\mid z)\,dz`$ | 采样两行、密度要积分；先验样本的命中比例随维数指数下降；三条出路 |
| $`\mathrm{Var}(\sum_mY_m)=\sum_i\sum_j\mathrm{Cov}(Y_i,Y_j)`$ | 独立时误差 $`\sigma/\sqrt M`$；相关时 $`M_{\mathrm{eff}}=M/(1+(M-1)\bar\rho)`$，极限 $`1/\bar\rho`$ |
| $`Y=aX+bE`$，独立，展开 $`\mathbb E[(a(X-\mu)+bE)^2]`$ | $`\mathrm{Var}(Y)=a^2\sigma^2+b^2`$，向量版 $`a^2\Sigma+b^2I`$ |
| 标准高斯的密度只依赖 $`\Vert z\Vert`$ | 旋转不变 → 把系数拆成长度乘方向 → 任意方向的投影是 $`\mathcal N(0,1)`$ → 独立高斯之和是高斯、方差相加 |
| 固定 $`X=x`$，只剩 $`bE`$ 随机 | $`Y\mid X=x\sim\mathcal N(ax,b^2I)`$；边缘 $`=\frac1N\sum_i\mathcal N(ax_i,b^2I)`$ 是混合 |
| $`x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,\epsilon_t`$ | 两步合并 → 归纳 → $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$；系数平方和为 1 即方差保持 |

## 一段话总结

密度是每单位体积的概率，所以坐标变换时要除以体积放大倍数 $`\lvert\det J\rvert`$；这给出了可逆映射下的精确似然，也解释了为什么换单位会让似然数字平移。一旦生成过程里有被积掉的潜变量，采样仍然容易，密度却变成高维积分，先验采样的蒙特卡洛估计随维数指数失效，这把生成模型分成了“让积分消失”“换采样分布”“不算似然”几族。所有训练目标与评价指标都是蒙特卡洛估计，误差按 $`1/\sqrt{M_{\mathrm{eff}}}`$ 缩小，相关样本的 $`M_{\mathrm{eff}}`$ 远小于 $`M`$。扩散与 flow 的概率路径由 $`Y=aX+bE`$ 构造：给定数据时它是一个高斯，对数据平均后是一个混合分布，一端是数据、一端是噪声；因为独立高斯之和仍是高斯，DDPM 的逐步加噪可以合并成一步闭式 $`x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$。条件量简单、边缘量复杂、训练只用条件量——这是后面 04、05、07 三章的共同起点。

## 来源

本章八张图由 `scripts/figures/book01_figures.py` 生成（从仓库根目录运行 `.venv/bin/python scripts/figures/book01_figures.py`）；标注“实测”的面板使用固定种子 0，其余曲线是闭式密度或日程。§4.5 表格由同一日程公式计算。正文代码在 CPU 上以所示种子运行，注释中的数字是实际输出。

- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020，[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)：正向过程、一步闭式、数据缩放与线性日程，具体位置见 §5。
- Theis, van den Oord & Bethge, *A Note on the Evaluation of Generative Models*, ICLR 2016，[arXiv:1511.01844](https://arxiv.org/abs/1511.01844)：评价指标之间互不一致，具体位置见 §5。
- Sohl-Dickstein et al., *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*, ICML 2015，[arXiv:1503.03585](https://arxiv.org/abs/1503.03585)：扩散概率模型的正向加噪过程（背景，05 章展开）。
- 延伸阅读：[扩散与流的理论衔接](../readings/diffusion-flow-bridge.md)让本章的 $`(a,b)`$ 随连续时间变化，写成 $`(\alpha_u,\sigma_u)`$，给出一般高斯路径的 score 与速度场。

下一章：[似然模型：自回归、VAE、归一化流](02-likelihood-models.md)。
