# 21 · Score distillation：用 2D 先验优化 3D

**先修：** [10 条件生成与引导](10-conditioning-guidance.md) §3（CFG）；[04 Score 与 Langevin](04-score-langevin.md) §3（噪声预测与 score 的换算、后验均值）；[20 3D 表示](20-3d-representations.md)（NeRF 与 3DGS 都是可微渲染器）。[16 分布匹配](16-distribution-matching.md)与本章共用一个梯度公式，先读哪章都可以。用到的结论在出现处重述。符号见[符号表](../notation.md)：扩散时间 $`u\in[0,1]`$，$`u=0`$ 是数据，$`x_u=\alpha_ux_0+\sigma_u\epsilon`$。

**在主线图中的位置：** 主线是“把简单分布沿概率路径运输到数据分布”。前面各章运输的是图像样本。本章把 2D 扩散模型冻结，只取它的 score，用来推动另一个空间里的变量：3D 物体的参数。换掉的是**被移动的对象**，路径、score 和网络都不变。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| SDS 梯度 $`\mathbb E[w(u)(\epsilon_\phi-\epsilon)\,\partial x_0/\partial\vartheta]`$ 是一个加权 KL 的精确梯度；U-Net Jacobian 在这条推导里从未出现 | 读任何“用扩散模型当损失”的论文；图像编辑、4D 生成里的 SDS 变体 |
| 减去 $`\epsilon`$ 不改变期望，只改变方差；它在哪些噪声水平、哪些方向上有用 | 判断一个 SDS 变体改的是期望还是方差 |
| SDS 收敛到平滑密度的峰，因此过平滑；大引导强度把峰推出数据范围，因此过饱和 | 诊断 text-to-3D 的失败样例；理解 VSD、CSD、ISM 各自在修什么 |
| Janus 多面问题来自“每个视角各自求最大似然”加上正面偏置 | [22 多视角扩散](22-multiview-reconstruction.md)为什么要让教师知道相机 |
| VSD 梯度 $`\mathbb E[w(u)(\epsilon_\phi-\epsilon_\psi)\,\partial x_0/\partial\vartheta]`$；SDS 是单粒子特例；与 DMD 是同一个公式 | [16 章](16-distribution-matching.md)的一步生成器蒸馏 |

## 先用大白话说一遍

我们想要一个 3D 物体，手里却没有 3D 数据，只有一个看过几十亿张图片的 2D 扩散模型。

办法是把它当成**美术老师**。先随便捏一团 3D 橡皮泥，从随机角度拍一张照片，往照片上撒噪点，再问老师：“你觉得哪些是噪点？”老师心里有真实照片的样子。照片越不像真的，他猜的噪点和我们撒的差得越远。这个差别就是修改意见，它告诉照片上每个像素该往哪边改。照片由橡皮泥拍出来，意见可以沿着相机传回去，改动橡皮泥本身。换个角度，再拍，再改，重复几千次。

这就是 score distillation。它有两个毛病。老师每次只给“平均意见”，所有学生都改向同一个最安全的样子，表面光滑、颜色浓重。老师又只看单张照片，不知道拍的是正面还是背面，于是每个角度都可能被改出一张脸。本章推导这个方法，再解释这两个毛病，最后讲怎样修。

## 1. 动机：为什么不能直接采样出一个 3D 物体

### 1.1 手里有什么，想要什么

先定下全章的符号：

- $`\vartheta`$：**3D 参数**。它可以是 NeRF 的网络权重，也可以是一堆 3D 高斯的位置、颜色和透明度。
- $`\xi`$：**相机**，包括方位角、俯仰角和距离。每一步随机抽一个。
- $`R`$：**可微渲染器**。$`x_0=R(\vartheta,\xi)`$ 是从相机 $`\xi`$ 看到的图像。
- $`\epsilon_\phi(x_u;c,u)`$：**教师**，一个冻结的 2D 扩散模型，输入带噪图像和文本 $`c`$，输出噪声预测。

教师的噪声预测与 score 差一个系数（04 章）：

```math
\epsilon_\phi(x;c,u)=-\sigma_u\,\nabla_x\log p_u(x\mid c),
```

其中 $`p_u(x\mid c)`$ 是把真实图像加噪到水平 $`u`$ 之后的分布。它的 score 指向“更像一张带噪真图”的方向。

目标是找到 $`\vartheta`$，使**每一个**相机看到的 $`R(\vartheta,\xi)`$ 都像一张符合描述 $`c`$ 的真实图像。

### 1.2 祖先采样为什么帮不上忙

[05 章](05-ddpm.md)的祖先采样从纯噪声出发，逐步去噪得到一张图。把它搬到 3D 有三个障碍。

**第一，它移动的是像素，不是 $`\vartheta`$。** 采样的每一步把 $`x_u`$ 换成噪声更小的 $`x_{u'}`$，状态始终是一张像素网格。算法里没有 $`\vartheta`$ 的位置。

**第二，各个视角各采各的，拼不成一个物体。** 设“一只狗”有三种可能的长相，概率是 0.5、0.3、0.2。独立采两个视角，两张图恰好是同一只狗的概率是 $`0.5^2+0.3^2+0.2^2=0.38`$。采八个视角，概率降到 $`0.5^8+0.3^8+0.2^8\approx0.004`$。真实图像的“长相”远不止三种，所以独立采样几乎必然互相矛盾。

**第三，中间状态没有对应的 3D 物体。** 一个自然的补救是每走一步就把图像拟合回 $`\vartheta`$。但采样的中间状态是带噪图像，各视角的噪声相互独立，没有哪个 $`\vartheta`$ 能渲染出它们。

于是换一个问法。不问“怎样采出一张图”，改问“给定一个 $`\vartheta`$，教师觉得它的渲染图有多好，往哪改会更好”。这是一个**优化问题**，教师扮演损失函数。

![SDS 的一次迭代：3D 参数经渲染器变成图像，加噪后送进冻结的 2D 教师；教师的噪声预测减去真实噪声得到残差，残差当作图像上的梯度，只穿过渲染器传回 3D 参数](../assets/book21-pipeline.png)

读者熟悉的 NeRF 训练也是“渲染、比较、反传”。区别只在比较对象：重建时有真实照片，这里没有照片，残差由教师现场给出。

**推导起点：** 想要的是对所有 $`\xi`$ 都合理的 $`\vartheta`$；教师只给图像空间的 score。

## 2. 第一次尝试：把扩散损失当成 $`\vartheta`$ 的损失

### 2.1 梯度的三个因子

**想要什么：** 一个对 $`\vartheta`$ 可导的标量。最现成的是训练教师时用的去噪损失。训练时图像固定、优化网络；现在反过来，网络固定、优化图像：

```math
L_{\mathrm{diff}}(\vartheta)=\mathbb E_{\xi,u,\epsilon}\Big[\tilde w(u)\,\big\Vert\epsilon_\phi(x_u;c,u)-\epsilon\big\Vert^2\Big],
\qquad x_u=\alpha_u R(\vartheta,\xi)+\sigma_u\epsilon .
```

$`\tilde w(u)\gt 0`$ 是各噪声水平的权重。直觉是：图像像真图，教师就容易猜对噪声，损失就低。

对 $`\vartheta`$ 求导。$`\epsilon`$ 不依赖 $`\vartheta`$，依赖关系只有一条链：$`\vartheta\to x_0\to x_u\to\epsilon_\phi`$。链式法则逐段相乘，并用 $`\partial x_u/\partial x_0=\alpha_uI`$：

```math
\nabla_\vartheta L_{\mathrm{diff}}=\mathbb E\Big[2\tilde w(u)\,\alpha_u\,
\underbrace{\Big(\frac{\partial x_0}{\partial\vartheta}\Big)^{\!\top}}_{\text{渲染器 Jacobian}}\,
\underbrace{\Big(\frac{\partial\epsilon_\phi}{\partial x_u}\Big)^{\!\top}}_{\text{U-Net Jacobian}}\,
\underbrace{(\epsilon_\phi-\epsilon)}_{\text{噪声残差}}\Big].
```

从右往左读：残差是教师的意见；U-Net Jacobian 把意见穿过教师网络；渲染器 Jacobian 把意见传给 3D 参数。

DreamFusion 的做法是**直接删掉中间那一项**，把常数并进权重，记 $`w(u)=2\tilde w(u)\alpha_u`$：

```math
\boxed{\ \nabla_\vartheta L_{\mathrm{SDS}}=\mathbb E_{\xi,u,\epsilon}\Big[w(u)\,\big(\epsilon_\phi(x_u;c,u)-\epsilon\big)\,\frac{\partial x_0}{\partial\vartheta}\Big]\ }
```

这里 $`(\cdot)\,\partial x_0/\partial\vartheta`$ 是向量乘 Jacobian 的简写，即上式里转置后左乘。这个更新叫 **score distillation sampling（SDS）**。

### 2.2 手算一次

取最小的例子。图像是一个数，渲染器是恒等映射（$`x_0=\vartheta`$），教师分布是 $`\mathcal N(m,s^2)`$，$`m=1`$、$`s=0.5`$。路径用线性路径 $`\alpha_u=1-u`$、$`\sigma_u=u`$，本章所有 toy 都用它。

带噪分布是 $`\mathcal N(\alpha_um,V_u)`$，方差 $`V_u=\alpha_u^2s^2+\sigma_u^2`$。它的 score 是 $`-(x-\alpha_um)/V_u`$，乘 $`-\sigma_u`$ 得教师的精确噪声预测：

```math
\epsilon_\phi(x;u)=\frac{\sigma_u\,(x-\alpha_um)}{V_u}.
```

设当前 $`x_0=0`$，$`u=0.5`$。于是 $`\alpha=\sigma=0.5`$，$`V=0.25\times0.25+0.25=0.3125`$。让噪声取两个值：

| $`\epsilon`$ | $`x_u`$ | $`\epsilon_\phi`$ | 残差 $`\epsilon_\phi-\epsilon`$ |
| --- | --- | --- | --- |
| $`+1`$ | $`0.5`$ | $`0.5\times(0.5-0.5)/0.3125=0`$ | $`-1`$ |
| $`-1`$ | $`-0.5`$ | $`0.5\times(-0.5-0.5)/0.3125=-1.6`$ | $`-0.6`$ |

平均残差是 $`-0.8`$。梯度下降沿负梯度走，$`x_0`$ 增大，朝 $`m=1`$ 移动，方向正确。这时的 U-Net Jacobian 是 $`\sigma_u/V_u=1.6`$，删掉它只改变这个例子的步长。

### 2.3 删掉 Jacobian 的理由

DreamFusion 给的实践理由有两条。穿过一个大 U-Net 反传很贵；而且低噪声时这个 Jacobian 病态。第二条可以算出来。教师准确时

```math
\frac{\partial\epsilon_\phi}{\partial x_u}=-\sigma_u\nabla_x^2\log p_u(x_u\mid c),
```

它是 $`\log p_u`$ 的二阶导数，而网络训练时只被要求拟合一阶导数。看一个 $`u=0.1`$ 的二维高斯：图像允许大幅变化的方向 $`s=0.5`$，几乎不允许变化的方向 $`s=0.05`$。Jacobian 分别是 $`0.1/0.2125=0.47`$ 和 $`0.1/0.0120=8.3`$，相差约 18 倍。梯度被它乘过之后，窄方向主导一切。

更要紧的理由是：**扩散损失本身选错了东西。** 看下图的一维分布，宽模式（标准差 0.4）占 70%，窄模式（标准差 0.1）占 30%。

![左：一维教师分布，宽模式在 -1 处占 70%，窄模式在 1 处占 30%。中：u=0.1 时 KL 在宽模式处最低，扩散损失在窄模式处最低。右：单样本信号的方差，窄方向 s=0.05 上减去噪声后方差下降几个数量级，宽方向 s=0.5 在低噪声段反而上升](../assets/book21-objective-variance.png)

中图是 $`u=0.1`$ 时两个目标随 $`x_0`$ 的变化。扩散损失在窄模式处是 0.20，在宽模式处是 0.86，它选窄模式。原因在 $`\epsilon_\phi-\epsilon`$ 的含义里：数据越窄，教师越清楚干净值是多少，剩下的就都是噪声，越容易猜。**扩散损失衡量的是“噪声好不好猜”，它不等于“图像有多合理”。** 蓝线是下一节的 KL，它选占 70% 的宽模式。

所以删掉 Jacobian 之后，得到的是**另一个目标的梯度**，而且那个目标更合适。下一节把它找出来。

**推导起点：** $`\vartheta\to x_0\to x_u\to\epsilon_\phi`$ 的链式法则，三个因子。

## 3. 严格的路线：SDS 是一个 KL 的梯度

### 3.1 换一个目标

**想要什么：** 一个标量目标，它的精确梯度就是 SDS，无需删任何项。

从 $`\vartheta`$ 和相机 $`\xi`$ 渲染出 $`x_0`$，再加噪，$`x_u`$ 服从一个中心在 $`\alpha_ux_0`$ 的高斯：

```math
q(x_u\mid x_0=R(\vartheta,\xi))=\mathcal N\big(x_u;\ \alpha_uR(\vartheta,\xi),\ \sigma_u^2I\big).
```

教师那边，真实图像加噪后的分布是 $`p_u(x_u\mid c)`$。渲染图若合理，这团高斯就应当落在 $`p_u`$ 的高密度区。用 KL 散度衡量两者的差距，再对相机和噪声水平加权平均：

```math
L_{\mathrm{SDS}}(\vartheta)=\mathbb E_{\xi,u}\Big[\,w(u)\frac{\sigma_u}{\alpha_u}\,D_{\mathrm{KL}}\big(q(x_u\mid x_0=R(\vartheta,\xi))\,\Vert\,p_u(x_u\mid c)\big)\Big].
```

系数 $`\sigma_u/\alpha_u`$ 是为了让最后的权重恰好是 $`w(u)`$。

加噪在这里必不可少。渲染图 $`x_0`$ 是一个点，直接比较一个点和一个连续分布，KL 是无穷大。而且初始的渲染图远离真实图像，那里教师没有训练过，score 不可靠（04 章 §5 的低密度区问题）。加噪把两边都抹开，让它们重叠。

### 3.2 推导

固定 $`\xi`$ 与 $`u`$，把 KL 拆成两项：

```math
D_{\mathrm{KL}}(q\Vert p_u)=\underbrace{\mathbb E_q[\log q(x_u\mid x_0)]}_{\text{负熵}}-\underbrace{\mathbb E_q[\log p_u(x_u\mid c)]}_{\text{平均对数似然}} .
```

**第一项是常数。** $`q`$ 是协方差为 $`\sigma_u^2I`$ 的高斯。高斯的熵只取决于协方差，与中心位置无关：$`\mathbb E_q[\log q]=-\tfrac D2\log(2\pi e\,\sigma_u^2)`$，$`D`$ 是像素数。移动 $`\vartheta`$ 只移动中心，所以这一项对 $`\vartheta`$ 的梯度是零。

**第二项用重参数化求导。** 把 $`x_u`$ 写成 $`\alpha_uR(\vartheta,\xi)+\sigma_u\epsilon`$，期望变成对固定分布 $`\epsilon\sim\mathcal N(0,I)`$ 求，梯度可以移进期望：

```math
\nabla_\vartheta\mathbb E_\epsilon\big[\log p_u(x_u\mid c)\big]
=\mathbb E_\epsilon\Big[\Big(\frac{\partial x_u}{\partial\vartheta}\Big)^{\!\top}\nabla_x\log p_u(x_u\mid c)\Big]
=\alpha_u\,\mathbb E_\epsilon\Big[\Big(\frac{\partial x_0}{\partial\vartheta}\Big)^{\!\top}\nabla_x\log p_u(x_u\mid c)\Big].
```

第一个等号是链式法则：外层函数是 $`\log p_u`$，它的导数**就是 score**。第二个等号用 $`\partial x_u/\partial x_0=\alpha_uI`$。

**代入教师。** 用 $`\nabla\log p_u=-\epsilon_\phi/\sigma_u`$，并记住 KL 里这一项前面有负号：

```math
\nabla_\vartheta D_{\mathrm{KL}}=\frac{\alpha_u}{\sigma_u}\,\mathbb E_\epsilon\Big[\Big(\frac{\partial x_0}{\partial\vartheta}\Big)^{\!\top}\epsilon_\phi(x_u;c,u)\Big].
```

乘上目标里的 $`w(u)\sigma_u/\alpha_u`$，系数相消，剩下 $`w(u)`$。

**补上 $`-\epsilon`$。** 给定 $`\xi,u`$，$`\partial x_0/\partial\vartheta`$ 不含 $`\epsilon`$，而 $`\mathbb E[\epsilon]=0`$，所以减去 $`\epsilon`$ 不改变期望：

```math
\nabla_\vartheta L_{\mathrm{SDS}}=\mathbb E_{\xi,u,\epsilon}\Big[w(u)\,\big(\epsilon_\phi(x_u;c,u)-\epsilon\big)\frac{\partial x_0}{\partial\vartheta}\Big].
```

与 §2.1 的框内公式完全相同。这里把 $`\epsilon_\phi`$ 当作 $`p_u`$ 的精确 score；真实网络只是近似。

**直觉：** 扩散损失把教师的输出放进平方里，求导就得再穿过教师一次。KL 需要的是 $`\log p_u`$ 的一阶导数，而教师的输出**本身就是**一阶导数，直接拿来用即可。U-Net Jacobian 没有被“近似掉”，它从一开始就不在这个梯度里。

### 3.3 代码：两边对数字

教师用上一节的一维混合，渲染器取一个非线性函数 $`R(\vartheta)=\sin 2\vartheta`$。第一个数是对 KL 自动微分，第二个数是 SDS 公式。

```python
import torch
torch.set_default_dtype(torch.float64)
MU, STD, PI = torch.tensor([-1.0, 1.0]), torch.tensor([0.4, 0.1]), torch.tensor([0.7, 0.3])

def log_p(x, u):                                       # 教师的带噪边缘 log p_u(x)，线性路径
    var = (1 - u)**2 * STD**2 + u**2
    return torch.logsumexp(PI.log() - var.log()/2 - (x[..., None] - (1 - u)*MU)**2 / (2*var), -1)

def eps_phi(x, u):                                     # 教师的噪声预测 = -sigma * score
    x = x.detach().requires_grad_(True)
    return -u * torch.autograd.grad(log_p(x, u).sum(), x)[0]

torch.manual_seed(0)
theta = torch.tensor(0.3, requires_grad=True)
render = lambda th: torch.sin(2 * th)                  # 一个非线性的“渲染器” x_0 = R(theta)
u, e = 0.4, torch.randn(200_000)
eps = torch.cat([e, -e])                               # 正负成对，样本均值恰为 0
x_u = (1 - u) * render(theta) + u * eps                # 重参数化：x_u 是 theta 的可导函数
kl = -log_p(x_u, u).mean()                             # KL 去掉与 theta 无关的熵和常数
g_kl = torch.autograd.grad(u / (1 - u) * kl, theta)[0] # 乘 sigma/alpha，对应 w(u) = 1
J = torch.autograd.grad(render(theta), theta)[0]       # 渲染器 Jacobian
print(g_kl.item(), ((eps_phi(x_u, u) - eps) * J).mean().item())
```

两个数都是 0.46702。噪声取正负成对，样本里 $`\epsilon`$ 的均值恰为零，所以它们一致到浮点误差。普通随机噪声下两者只差一个均值为零的随机量，下一节就研究它。

**推导起点：** $`D_{\mathrm{KL}}=\mathbb E_q[\log q]-\mathbb E_q[\log p_u]`$；高斯平移不改变熵；$`\log p_u`$ 的导数就是教师输出。

## 4. 减去 $`\epsilon`$ 做了什么

### 4.1 控制变量

**想要什么：** 弄清楚 $`-\epsilon`$ 不影响期望却总写在公式里的理由。答案是方差。

每次迭代只抽一个 $`\epsilon`$，梯度是随机的。有一种通用的降方差技巧叫**控制变量**（control variate）：从估计量里减去一个均值已知、并且与它高度相关的量。均值不变，共同的随机波动互相抵消。$`\epsilon`$ 的均值是零，而 $`\epsilon_\phi`$ 正是对它的预测，两者当然相关。

用 §2.2 的高斯教师算清楚。把 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$ 代入 $`\epsilon_\phi`$，分成确定部分和随机部分：

```math
\epsilon_\phi=\frac{\sigma_u\alpha_u(x_0-m)}{V_u}+\frac{\sigma_u^2}{V_u}\,\epsilon,\qquad
\epsilon_\phi-\epsilon=\frac{\sigma_u\alpha_u(x_0-m)}{V_u}-\frac{\alpha_u^2s^2}{V_u}\,\epsilon .
```

第二式用了 $`\sigma_u^2/V_u-1=-\alpha_u^2s^2/V_u`$，由 $`V_u=\alpha_u^2s^2+\sigma_u^2`$ 直接得到。$`\epsilon`$ 的方差是 1，所以

```math
\mathop{\mathrm{Var}}\nolimits(\epsilon_\phi)=\Big(\frac{\sigma_u^2}{V_u}\Big)^2,\qquad
\mathop{\mathrm{Var}}\nolimits(\epsilon_\phi-\epsilon)=\Big(\frac{\alpha_u^2s^2}{V_u}\Big)^2 .
```

代两组数字：

| 方向 | $`u`$ | $`V_u`$ | 只用 $`\epsilon_\phi`$ 的方差 | 减去 $`\epsilon`$ 后的方差 |
| --- | --- | --- | --- | --- |
| 窄，$`s=0.05`$ | 0.5 | 0.2506 | 0.995 | $`6.2\times10^{-6}`$ |
| 宽，$`s=0.5`$ | 0.1 | 0.2125 | 0.0022 | 0.91 |

第一行降了约 16 万倍，第二行反而升了约 400 倍。分界点在 $`\sigma_u=\alpha_us`$，即噪声与数据幅度相等处（§2.3 图的右图）。

图像属于第一行的情形居多：自然图像集中在低维结构附近，像素空间的绝大多数方向都很窄，加噪后教师几乎能完整认出噪声。这时 $`\epsilon_\phi\approx\epsilon`$，不相减的话，有用信号会淹没在单位方差的噪声里。实现上唯一的要求是：**相减的必须是加噪时用的同一个 $`\epsilon`$。**

### 4.2 另一种读法：朝一步去噪图像靠拢

教师的噪声预测对应一张**一步去噪图像** $`\hat x_0=(x_u-\sigma_u\epsilon_\phi)/\alpha_u`$，理想情况下它是后验均值 $`\mathbb E[x_0\mid x_u]`$（04 章的 Tweedie 公式）。把 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$ 代进去：

```math
\hat x_0=x_0+\frac{\sigma_u}{\alpha_u}(\epsilon-\epsilon_\phi)
\quad\Longrightarrow\quad
\epsilon_\phi-\epsilon=\frac{\alpha_u}{\sigma_u}\,(x_0-\hat x_0).
```

于是 SDS 等价于这样的循环：渲染图加噪，教师一步去噪得到 $`\hat x_0`$，把它当作**伪标签**，对渲染图做一次带权 MSE 回归，标签不反传。

手算核对 §2.2 的第一行：$`x_u=0.5`$，$`\epsilon_\phi=0`$，$`\hat x_0=0.5/0.5=1`$，$`(\alpha/\sigma)(0-1)=-1`$，与残差一致。

这个读法已经预告了问题。后验均值是模糊的，而且每次噪声不同，伪标签也不同。渲染图追着一群互不相同的模糊图像跑，最后停在它们的平均上。

### 4.3 代码：实现只有几行

残差已经是“图像上的梯度”，所以构造一个标量，让它对 $`x_0`$ 的导数恰好等于残差即可。下面的教师带 CFG，条件分布是 $`\mathcal N(1,0.5^2)`$，无条件分布是 $`\mathcal N(0,1)`$。

```python
import torch
def sds_loss(x0, teacher, w=100.0):                    # x0：渲染图，带着通向 theta 的计算图
    u = torch.empty(len(x0), 1).uniform_(0.02, 0.98)   # 每张图一个噪声水平
    eps = torch.randn_like(x0)
    x_u = (1 - u) * x0 + u * eps
    with torch.no_grad():                              # 教师不建计算图：没有 U-Net Jacobian
        e_c, e_0 = teacher(x_u, u, "c"), teacher(x_u, u, None)
        grad = e_0 + w * (e_c - e_0) - eps             # w(u) (eps_phi - eps)，这里 w(u) = 1
    return (grad * x0).sum() / len(x0)                 # 对 x0 求导恰好得到 grad

def teacher(x, u, c):                                  # p(x|c) = N(1, 0.5^2)，p(x) = N(0, 1)
    m, s = (1.0, 0.5) if c else (0.0, 1.0)
    return u * (x - (1 - u) * m) / ((1 - u)**2 * s**2 + u**2)

for w in (1.0, 7.5, 100.0):
    torch.manual_seed(0)
    theta = torch.zeros(1, 1, requires_grad=True)
    opt = torch.optim.SGD([theta], lr=0.02 / w)
    tail = []
    for k in range(6000):
        opt.zero_grad(); sds_loss(theta.expand(256, 1), teacher, w).backward(); opt.step()
        tail.append(theta.item())
    print(w, round(sum(tail[-1000:]) / 1000, 2))
```

输出的三行是 `1.0 1.0`、`7.5 1.85`、`100.0 2.11`：引导强度越大，SDS 停得离条件均值 1 越远。原因在 §5.4。

两个实现提醒。返回的数值不是 KL，它的大小没有意义，只有梯度有意义，训练曲线要看渲染图或单独的指标。教师若是 flow matching 模型（线性路径，预测 $`v=x_0-\epsilon`$），把 $`x_0=\epsilon+v`$ 代入 $`x_u=\alpha_ux_0+\sigma_u\epsilon`$，用 $`\alpha_u+\sigma_u=1`$ 得 $`\epsilon=x_u-\alpha_uv`$，因此 $`\epsilon_\phi-\epsilon=\alpha_u(v-\hat v)`$，其余照旧。

**推导起点：** $`\mathbb E[\epsilon]=0`$；高斯教师下 $`\epsilon`$ 的系数从 $`\sigma_u^2/V_u`$ 变成 $`-\alpha_u^2s^2/V_u`$。

## 5. SDS 收敛到哪里：过平滑与过饱和

### 5.1 它在爬山，不在采样

§3 的 KL 里熵是常数，所以最小化 KL 就是最大化剩下的那一项：

```math
\min_\vartheta L_{\mathrm{SDS}}\quad\Longleftrightarrow\quad
\max_\vartheta\ \mathbb E_{\xi,u,\epsilon}\Big[w(u)\tfrac{\sigma_u}{\alpha_u}\log p_u\big(\alpha_uR(\vartheta,\xi)+\sigma_u\epsilon\mid c\big)\Big].
```

右边是一个（加噪平滑过的）对数密度。优化它得到的是密度的**峰**（mode），所以说 SDS 是 mode-seeking 的。采样则应当按概率把整个分布走一遍。两者的差别在高斯教师上最清楚。由 §4.1，梯度的期望是 $`\sigma_u\alpha_u(x_0-m)/V_u`$，它只在 $`x_0=m`$ 处为零。不管初值、噪声和随机种子是什么，SDS 都停在均值 $`m`$。真实样本的标准差是 $`s`$，SDS 结果的标准差是 0。

### 5.2 高维里，峰不像样本

一维的峰看起来还算典型，高维就不同了。设 $`64\times64\times3`$ 的图像，$`D=12288`$，每个像素独立服从 $`\mathcal N(m_i,0.1^2)`$。那 0.1 可以理解成皮肤的毛孔、布料的纹理。

- 真实样本到均值图的距离约为 $`s\sqrt D=0.1\times110.9\approx11.1`$，几乎每个样本都是如此。
- SDS 的结果就是均值图，距离是 0，纹理全部消失。
- 均值图的对数密度比典型样本高 $`D/2=6144`$ nat，它是“最可能”的点，却没有一张真实图像长得像它。

**过平滑（over-smoothing）由此而来：** 细节是围绕均值的随机起伏，爬到峰顶等于把起伏抹平。

### 5.3 高噪声段把不同的样子平均掉

真实分布有多个模式，比如同一句描述对应红椅子和蓝椅子。取两个等权的窄高斯，中心 $`\pm1`$，标准差 0.2，只用某一个 $`u`$ 做 SDS，看它停在哪里。

![左：只用一个噪声水平时 SDS 的最优点，u 小于约 0.40 时在两个模式附近，超过后合并到中点 0；引导强度 7.5 时合并推迟到约 0.52；橙点是在一段 u 上平均时的停留点。右：最优点随引导强度增大而离开条件均值，用满噪声范围时在 w=100 达到 2.11，超出两倍标准差](../assets/book21-average-saturation.png)

左图蓝线：$`u`$ 超过约 0.40 之后，两个最优点合并到中点 0，那里几乎没有真实数据。原因是大噪声把两团抹成了一团，$`p_u`$ 只剩一个峰。用满 $`u\in[0.02,0.98]`$ 时，各噪声水平的意见相加，最终停在 $`\pm0.77`$，处于模式与中点之间（最右边的橙点）。把上限降到 0.5，停在 $`\pm0.92`$；降到 0.3，停在 $`\pm1.00`$。

这就是**时间步退火**（timestep annealing）的依据：先用大噪声定下整体形状，此时 $`p_u`$ 平滑，远处的初值也能得到有用的方向；再逐步限制到小噪声，把结果推回真正的模式。ProlificDreamer 和 DreamGaussian 都用了退火。

### 5.4 为什么要用很大的引导强度，代价是什么

DreamFusion 用的引导强度是 100，而同一个模型画图时常用 10 以下。先复述 CFG（10 章）：$`\epsilon_\varnothing`$ 是无条件预测，$`\epsilon_c`$ 是条件预测，$`w`$ 是引导强度，$`w=1`$ 表示不引导，

```math
\tilde\epsilon=\epsilon_\varnothing+w(\epsilon_c-\epsilon_\varnothing).
```

（引导强度 $`w`$ 与时间权重 $`w(u)`$ 按有无自变量区分。DreamFusion 写成 $`(1+\omega)\epsilon_c-\omega\epsilon_\varnothing`$，$`w=1+\omega`$。）

**好处：抑制平均。** 沿用上面的双模式例子，看中点 0 稳不稳定。为了能手算，暂时忽略对 $`\epsilon`$ 的平均，只看 $`\log p_u`$ 在 0 处的二阶导数：正的说明 0 是谷底，粒子会离开它走向某个模式；负的说明 0 是峰，粒子会停在那里。

记单个模式加噪后的方差为 $`V=\alpha_u^2s^2+\sigma_u^2`$。双模式的 score 是 $`-x/V+(\alpha_u/V)\tanh(\alpha_ux/V)`$，在 0 处的导数是 $`\alpha_u^2/V^2-1/V`$。无条件分布取总方差相同的单个高斯，加噪方差是 $`V+\alpha_u^2`$，二阶导数是 $`-1/(V+\alpha_u^2)`$。CFG 把两者按 $`w`$ 与 $`1-w`$ 组合：

```math
\Gamma_w=w\Big(\frac{\alpha_u^2}{V^2}-\frac1V\Big)+\frac{w-1}{V+\alpha_u^2}.
```

$`w=1`$ 时，$`\sigma_u`$ 一大，$`\Gamma_1`$ 就变负，两个模式合并。$`w`$ 很大时，$`\Gamma_w/w`$ 趋于

```math
\frac{\alpha_u^2}{V^2}-\frac1V+\frac1{V+\alpha_u^2}
=\frac{\alpha_u^2}{V^2}-\frac{\alpha_u^2}{V(V+\alpha_u^2)}
=\frac{\alpha_u^4}{V^2(V+\alpha_u^2)}\gt 0 ,
```

第一个等号把后两项通分。它**恒为正**：引导越强，中点保持不稳定的噪声范围越大，优化被迫选定一个模式。把对 $`\epsilon`$ 的平均算回来，数值结果趋势相同：合并点从 $`w=1`$ 的 $`u\approx0.40`$ 推迟到 $`w=7.5`$ 的 0.52、$`w=30`$ 的 0.60 和 $`w=100`$ 的 0.65。

**代价：过饱和。** 再看单个模式。条件分布 $`\mathcal N(m,c_s^2)`$，$`m=1`$、$`c_s=0.5`$；无条件分布 $`\mathcal N(0,1)`$。加噪方差分别是 $`V_c=\alpha_u^2c_s^2+\sigma_u^2`$ 与 $`V_\varnothing=\alpha_u^2+\sigma_u^2`$。对 $`\epsilon`$ 取期望后，两个预测的均值是 $`\sigma_u\alpha_u(x_0-m)/V_c`$ 和 $`\sigma_u\alpha_ux_0/V_\varnothing`$。令引导后的期望为零，约去公因子 $`\sigma_u\alpha_u`$：

```math
w\,\frac{x_0-m}{V_c}-(w-1)\frac{x_0}{V_\varnothing}=0
\quad\Longrightarrow\quad
x_0^\star=m\cdot\frac{w\,V_\varnothing}{w\,V_\varnothing-(w-1)V_c}.
```

$`w=1`$ 时 $`x_0^\star=m`$。$`w\gt 1`$ 时分母变小，$`x_0^\star`$ 越过 $`m`$。代 $`u=0.9`$、$`w=7.5`$：$`V_c=0.01\times0.25+0.81=0.8125`$，$`V_\varnothing=0.82`$，

```math
x_0^\star=\frac{7.5\times0.82}{7.5\times0.82-6.5\times0.8125}=\frac{6.15}{0.869}\approx7.08 .
```

条件分布的均值是 1，标准差是 0.5，高噪声段却把最优点放在 7。这和 10 章 §6 的结论一致：噪声很大时，引导把“条件均值减全局均值”放大约 $`w`$ 倍。各噪声水平平均之后（右图橙线），$`w=7.5`$ 时停在 1.85，$`w=100`$ 时停在 2.11，已在两倍标准差之外。把 $`u`$ 限制在 0.5 以下，$`w=100`$ 时降到 1.65。放到图像上，“超出条件均值”表现为颜色更浓、对比更强。

**一个有用的分解。** 把引导后的残差重新分组：

```math
\tilde\epsilon-\epsilon=\underbrace{(\epsilon_c-\epsilon)}_{\text{生成先验}}+(w-1)\underbrace{(\epsilon_c-\epsilon_\varnothing)}_{\text{隐式分类器}} .
```

$`w=100`$ 时第二项的系数是 99，它主导更新。Classifier Score Distillation（CSD，2023）因此只保留第二项，结果依然能用。换句话说，大引导强度的 SDS 主要在问“这张图像不像 $`c`$”，很少问“这张图像不像真图”。

小结成一张表：

| 现象 | 来源 | 对应的修正 |
| --- | --- | --- |
| 过平滑、缺细节 | 熵是常数，目标只剩爬峰 | 给渲染分布一个真实的熵：VSD（§7） |
| 形状含混 | 高噪声段把模式平均 | 时间步退火；提高 $`w`$ |
| 过饱和 | 提高 $`w`$ 把峰推出数据范围 | 用回普通的 $`w`$（VSD 用 7.5）；退火 |
| 换种子结果几乎一样 | 高斯情形只有一个最优点 | 多粒子 VSD |

**推导起点：** 梯度期望为零的点；高斯教师下它是 $`x_0`$ 的一次方程。

## 6. Janus 问题：每个角度都长出一张脸

### 6.1 成因

Janus 是罗马神话里的双面神。text-to-3D 常生成前后各有一张脸的动物。两个条件凑在一起就会发生。

**条件一：教师不知道相机在哪。** 文本“一只小狗”不含视角。教师给出的是所有视角混在一起的图像分布，$`p(x\mid c)=\int p(x\mid\xi',c)\,p(\xi'\mid c)\,d\xi'`$，其中 $`\xi'`$ 是照片实际的拍摄角度。

**条件二：照片的角度有偏。** 人拍小狗多拍正面，$`p(\xi'\mid c)`$ 集中在正面。

现在让相机转到物体背后。正确的渲染图是后脑勺，它在教师眼里是一张少见的照片；正面脸则是常见的照片。SDS 目标是**每个相机各自**最大化似然，相加而已，没有一项检查“正面已经有一张脸了”。背后的相机于是也往脸的方向推。

### 6.2 一个能算的环形物体

把 3D 物体简化成一个圆环，环上 72 格各有一个亮度，这就是 $`\vartheta`$。真实物体在 0 度处有一张“脸”（两只亮眼睛夹一个暗鼻子），背后偏暗。相机在环外，正投影看到面前 160 度的弧，得到 21 个像素。渲染器是线性插值，共 24 个相机。

教师是精确的高斯混合，成分是 24 个角度的标准图像。角度 $`\xi'`$ 的权重正比于 $`e^{\kappa\cos\xi'}`$，$`\kappa`$ 控制正面偏置。$`\kappa=3`$ 时，正面与正背面的权重之比是 $`e^{3-(-3)}=e^6\approx403`$：背后的相机把后脑勺改画成脸，可以赚 6 nat。

![三个圆环物体及其各角度渲染图与正面图的相关系数。真实物体只有 0 度处一张脸。教师不看相机且正面偏置强时，SDS 得到两张脸，相关系数在两个角度接近 1。教师知道相机时恢复出唯一一张脸](../assets/book21-janus.png)

各跑 8 个随机种子，数清楚有几张脸（渲染图与正面图的相关系数超过 0.8 的局部峰）：

| 教师 | 8 次的脸数 | 说明 |
| --- | --- | --- |
| 不看相机，$`\kappa=0`$（无偏置） | 全是 0 | 24 种图像等权，被平均成模糊纹理 |
| 不看相机，$`\kappa=1.5`$ | 全是 1 | 有一张脸，朝向随种子变化 |
| 不看相机，$`\kappa=3`$ | 全是 2 | Janus |
| 知道相机 $`p(x\mid\xi,c)`$ | 全是 1 | 脸在正确的 0 度 |

相邻相机的视野大片重叠，这是 toy 里唯一的 3D 约束。它能阻止两张脸挨得太近，管不了隔得远的两张脸。

### 6.3 怎样修

- **把相机写进文本。** DreamFusion 按相机角度在提示词后加 “front view”“side view”“back view”“overhead view”。教师只能部分听懂，所以能缓解，不能根除。
- **修正得分或提示词的偏置。** Perp-Neg（2023）用与主提示词方向垂直的负向提示压低正面视角；Debiased-SDS（2023）截断得分，并去掉与视角冲突的词。
- **换一个知道相机的教师。** Zero-1-to-3、MVDream 直接以相机为条件，或一次生成多个视角。这对应表格最后一行，是最彻底的办法，也是 [22 章](22-multiview-reconstruction.md)的主题。

第 7 节的 VSD 改善的是每个视角的图像质量和多样性。若教师仍不知道相机，Janus 照样出现。

**推导起点：** 目标是各相机似然之和；教师的边缘分布对拍摄角度有偏。

## 7. VSD：让 3D 物体成为一个分布

### 7.1 把点换成分布

§5 的病根是熵。SDS 的 $`q`$ 是绕着一个点的高斯，熵被锁死，KL 没法鼓励多样性。Variational score distillation（VSD，ProlificDreamer 2023）的改法是：把 $`\vartheta`$ 当作随机变量，优化它的**分布** $`\mu(\vartheta)`$。同一句描述本来就对应许多合理的物体。

实际用 $`n`$ 个**粒子** $`\vartheta_1,\ldots,\vartheta_n`$ 表示 $`\mu`$，每个粒子是一个完整的 3D 物体。固定相机 $`\xi`$，从粒子里随机抽一个、渲染、加噪，得到的 $`x_u`$ 服从**渲染分布** $`q_u^\mu(x_u\mid\xi)`$。目标形式不变，只把 $`q`$ 换掉：

```math
L_{\mathrm{VSD}}(\mu)=\mathbb E_{\xi,u}\Big[w(u)\frac{\sigma_u}{\alpha_u}D_{\mathrm{KL}}\big(q_u^\mu(x_u\mid\xi)\,\Vert\,p_u(x_u\mid c)\big)\Big].
```

### 7.2 一条引理，三个方法

**想要什么：** 熵不再是常数时 KL 的梯度。下面的引理同时覆盖 SDS、VSD 和 16 章的 DMD。

设 $`x_0`$ 由参数 $`\theta`$ 和某个与 $`\theta`$ 无关的随机源产生，$`x_u=\alpha_ux_0+\sigma_u\epsilon`$，它的密度记作 $`q_u^\theta`$。则

```math
\boxed{\ \nabla_\theta D_{\mathrm{KL}}(q_u^\theta\Vert p_u)=\alpha_u\,\mathbb E\Big[\big(\nabla_x\log q_u^\theta(x_u)-\nabla_x\log p_u(x_u)\big)\,\frac{\partial x_0}{\partial\theta}\Big]\ }
```

**推导。** 写成重参数化的期望：$`D_{\mathrm{KL}}=\mathbb E[\log q_u^\theta(x_u)-\log p_u(x_u)]`$，外层期望只对与 $`\theta`$ 无关的随机源求。$`\theta`$ 从两处进入：一处通过样本 $`x_u`$，另一处是 $`\log q_u^\theta`$ 这个函数自己随 $`\theta`$ 变形。

- *通过样本：* 链式法则给出 $`\mathbb E[\alpha_u(\partial x_0/\partial\theta)^\top(\nabla_x\log q_u^\theta-\nabla_x\log p_u)]`$，就是框里的结果。
- *函数自身变形：* 固定 $`x`$ 对 $`\theta`$ 求偏导，再对 $`x\sim q_u^\theta`$ 平均：

```math
\int q_u^\theta(x)\,\frac{\partial_\theta q_u^\theta(x)}{q_u^\theta(x)}\,dx=\partial_\theta\int q_u^\theta(x)\,dx=\partial_\theta1=0 .
```

第一步用 $`\partial\log q=\partial q/q`$，第二步交换求导与积分，第三步用密度的归一化。第二处贡献消失，推导完成。

**直觉：** 样本沿 $`\nabla\log p_u`$ 走向真实数据的高密度区，同时沿 $`-\nabla\log q_u`$ 离开自己人扎堆的地方。两股力平衡时 $`q=p`$。SDS 只有前一股力。

### 7.3 第二个 score 从哪来

$`\nabla\log p_u`$ 由教师给出，$`\nabla\log q_u^\mu`$ 没有闭式。但我们随时能从 $`q`$ 采样：渲染粒子即可。能采样就能用去噪回归学 score（04 章）。于是再养一个网络 $`\epsilon_\psi`$，专门在当前粒子的渲染图上做普通的扩散训练：

```math
\min_\psi\ \mathbb E_{i,\xi,u,\epsilon}\Big[\big\Vert\epsilon_\psi(\alpha_uR(\vartheta_i,\xi)+\sigma_u\epsilon;\ \xi,c,u)-\epsilon\big\Vert^2\Big],\qquad
\epsilon_\psi^\star=-\sigma_u\nabla\log q_u^\mu .
```

把两个 score 都换成噪声预测代入引理，乘上目标的系数 $`w(u)\sigma_u/\alpha_u`$，得到对粒子 $`\vartheta_i`$ 的更新方向（粒子均匀抽取带来的 $`1/n`$ 并入学习率）：

```math
\boxed{\ \nabla_{\vartheta_i}L_{\mathrm{VSD}}=\mathbb E_{\xi,u,\epsilon}\Big[w(u)\,\big(\epsilon_\phi(x_u;c,u)-\epsilon_\psi(x_u;\xi,c,u)\big)\frac{\partial x_0}{\partial\vartheta_i}\Big]\ }
```

训练时两步交替：用当前渲染图更新 $`\epsilon_\psi`$，再用两个预测之差更新粒子。

**为什么用 LoRA。** ProlificDreamer 把 $`\epsilon_\psi`$ 做成教师的 LoRA 微调，再加一个相机嵌入。LoRA 只训练低秩的附加权重，有三个好处：

- $`\epsilon_\psi`$ 从教师出发，已经会看图，只需学渲染图与真实图的差别，跟得上不断变化的粒子。从零训练一个扩散模型太慢。
- 更新用的是两个网络之差。共享主干时，两者共同的误差大多互相抵消。
- 显存和计算只增加一小部分。

相机嵌入让 $`\epsilon_\psi`$ 区分视角，对应目标里 $`q_u^\mu(\cdot\mid\xi)`$ 的条件 $`\xi`$。

### 7.4 SDS 是单粒子特例

取 $`n=1`$。给定相机后 $`x_0`$ 是一个确定的点，$`x_u=\alpha_ux_0+\sigma_u\epsilon`$。知道 $`x_0`$ 就能从 $`x_u`$ 精确还原噪声，所以最优的第二网络是

```math
\epsilon_\psi^\star(x_u)=\frac{x_u-\alpha_ux_0}{\sigma_u}=\epsilon .
```

代入 VSD 梯度，$`\epsilon_\phi-\epsilon_\psi`$ 变成 $`\epsilon_\phi-\epsilon`$，正是 SDS。这也给了 $`-\epsilon`$ 第三种身份：它是单点分布自己的 score。§3 里它的期望为零，对应“单点分布的熵不能改变”。

实践中 VSD 只用一个粒子也比 SDS 好。按上面的公式，精确的 $`\epsilon_\psi`$ 应当让两者相同；差别来自 LoRA 学不到精确的单点分布。它在许多相机和不断移动的 $`\vartheta`$ 上训练，学到的是一个更平滑、更宽的 $`q`$，仍然提供一部分向外的推力。

### 7.5 手算与代码：高斯情形

教师 $`\mathcal N(m,s^2)`$，渲染器取恒等映射，粒子当前服从 $`\mathcal N(m_q,s_q^2)`$。两边加噪方差分别是 $`V_p=\alpha_u^2s^2+\sigma_u^2`$、$`V_q=\alpha_u^2s_q^2+\sigma_u^2`$。看一个偏离粒子均值 $`\delta`$ 的粒子，$`x_0=m_q+\delta`$，对 $`\epsilon`$ 取期望：

```math
\mathbb E_\epsilon[\epsilon_\phi-\epsilon_\psi]=\sigma_u\alpha_u\Big[\frac{m_q-m}{V_p}+\delta\Big(\frac1{V_p}-\frac1{V_q}\Big)\Big].
```

第一项把整群粒子的均值拉向 $`m`$，与 SDS 相同。第二项管散布。粒子太集中时 $`V_q\lt V_p`$，括号为负，梯度下降把 $`\delta`$ **推大**；太分散时把它拉小；$`s_q=s`$ 时恰好为零。SDS 没有 $`-1/V_q`$，永远把 $`\delta`$ 拉小。

代数字：$`s=0.5`$，$`s_q=0.1`$，$`u=0.5`$。$`V_p=0.3125`$，$`V_q=0.25\times0.01+0.25=0.2525`$。$`\delta`$ 的系数在 VSD 下是 $`0.25\times(3.20-3.96)=-0.19`$，在 SDS 下是 $`0.25\times3.20=+0.80`$。一个向外，一个向内。

下面的代码让 2000 个粒子从标准差 0.1 出发。这里粒子分布始终是高斯，所以 $`\epsilon_\psi`$ 直接用粒子的均值和标准差写出，不必训练网络。

```python
import torch
def eps_gauss(x, u, m, s):                             # 数据为 N(m, s^2) 时的精确噪声预测
    return u * (x - (1 - u) * m) / ((1 - u)**2 * s**2 + u**2)

def distill(vsd, n=2000, steps=3000, lr=0.05):
    torch.manual_seed(0)
    x0 = 0.1 * torch.randn(n)                          # n 个粒子，渲染器取恒等映射
    for k in range(steps):
        u, eps = 0.02 + 0.96 * torch.rand(n), torch.randn(n)
        x_u = (1 - u) * x0 + u * eps
        real = eps_gauss(x_u, u, 1.0, 0.5)             # 教师 eps_phi：p = N(1, 0.5^2)
        fake = eps_gauss(x_u, u, x0.mean(), x0.std()) if vsd else eps   # eps_psi，或 SDS 的 eps
        x0 = x0 - lr * (1 - k / steps) * (real - fake)       # 渲染器 Jacobian 为 1
    return x0.mean().item(), x0.std().item()

print("SDS", distill(False)); print("VSD", distill(True))
```

SDS 的结果是均值 1.00、标准差 0.03，且随学习率趋零而继续缩小；VSD 是均值 1.00、标准差 0.50，与教师一致。

### 7.6 只对齐 2D 图像，3D 分布就对了吗

目标里只出现 2D 渲染图的分布。它达到零时，$`\mu`$ 是不是真实的 3D 物体分布？分两步看。

**第一步，去掉噪声。** 若某个 $`u\lt 1`$ 上 $`q_u=p_u`$，则干净图像的分布也相等。加噪是缩放后与高斯卷积，在频域里就是乘一个高斯：$`x_u`$ 的特征函数（密度的 Fourier 变换）等于 $`\hat q(\alpha_uk)\,e^{-\sigma_u^2\Vert k\Vert^2/2}`$，$`\hat q`$ 是 $`x_0`$ 的特征函数。高斯因子处处非零，可以除掉，所以 $`\hat q=\hat p`$。

**第二步，从图像回到物体。** 这一步取决于渲染器和相机够不够多。下一小节的 toy 里，物体是平面上的点 $`\vartheta=(\vartheta_1,\vartheta_2)`$，图像是它在某个方向上的投影。此时投影的特征函数是

```math
\mathbb E\big[e^{ik(\vartheta_1\cos\xi+\vartheta_2\sin\xi)}\big]=\hat\mu(k\cos\xi,\ k\sin\xi),
```

即物体分布的 Fourier 变换在一条过原点的直线上的切片。这正是 CT 重建用的 Fourier 切片定理。角度取遍半圈，切片铺满整个平面，$`\mu`$ 被唯一确定。相机太少就会留下空白，见练习 4。真实的 3D 渲染有遮挡，凹陷内部看不见，看不见的部分自然不受约束。

### 7.7 多相机的 toy：SDS 对 VSD

现在把所有部件放在一起。

- **物体** $`\vartheta\in\mathbb R^2`$。真实分布是三个高斯团，权重 0.5、0.3、0.2，标准差 0.25、0.15、0.20。
- **相机** 8 个角度，均匀分布在半圈内。**渲染器** $`R(\vartheta,\xi)=\vartheta_1\cos\xi+\vartheta_2\sin\xi`$，图像是一个数。
- **教师** 知道每个相机下图像的精确分布，它从未见过二维的物体。
- **第二网络** $`\epsilon_\psi(x_u;\xi,u)`$ 是一个小 MLP，每更新一次粒子，先用当前渲染图训练它两步。

400 个粒子，3000 步，引导强度 1。核心循环如下，完整代码在 `scripts/figures/book21_toy.py`。

```text
每一步：
  重复 2 次：抽 ξ, u, ε；渲染当前粒子得 x_0，加噪得 x_u
             用 ‖ε_ψ(x_u; ξ, u) − ε‖² 更新 ψ              ← 只有 VSD 有这一段
  抽 ξ, u, ε；x_0 = R(ϑ, ξ)，x_u = α_u x_0 + σ_u ε
  g = ε_φ(x_u; ξ, u) − (SDS 用 ε，VSD 用 ε_ψ(x_u; ξ, u))   ← 不建计算图
  对 (g · x_0).sum() 反传到 ϑ，更新粒子
```

![上排是二维物体空间中的 400 个粒子，下排是 22.5 度相机看到的图像分布，黑线是真值。真实分布有三团；SDS 用满噪声范围时缩成最大团边缘的一个小点；SDS 后期限制 u 不超过 0.5 时更靠近团中心，另有少量粒子卡在三团中间；VSD 覆盖三团，图像分布与真值吻合](../assets/book21-sds-vsd.png)

把每个粒子归到最近的团，统计比例和团内标准差：

| | 三团比例 | 团内标准差 | 主团粒子的位置 |
| --- | --- | --- | --- |
| 真值 | 0.50 / 0.30 / 0.20 | 0.25 / 0.15 / 0.20 | 中心 $`(-1,-0.6)`$ |
| SDS，$`u\le0.98`$ | 1.00 / 0 / 0 | 0.05 / — / — | 约 $`(-0.66,-0.44)`$ |
| SDS，后期 $`u\le0.5`$ | 0.94 / 0.04 / 0.02 | 0.06 / 0.13 / 0.04 | 更靠近中心，约 $`(-0.8,-0.5)`$ |
| VSD | 0.50 / 0.29 / 0.22 | 0.25 / 0.17 / 0.22 | 覆盖整团 |

三个现象都对应前面的推导。SDS 丢掉两团，团内标准差缩到约五分之一（§5.1）。它的停点偏离团中心，被高噪声段拉向整体均值，退火能减轻（§5.3）。VSD 用同样的教师和相机，比例与宽度都恢复到真值附近，而它从头到尾只见过一维图像。

图中退火的 SDS 还有一小群粒子卡在三团中间。那是各相机意见互相抵消的假稳定点：从每个角度看都还过得去，却不对应任何真实物体。

真实系统的 VSD 只用一到几个粒子，因为每个粒子都是一整个 NeRF。它的主要收益是单个物体的质量：引导强度能从 100 降到 7.5，颜色和细节随之恢复正常。

### 7.8 与 DMD 对照

16 章蒸馏一步生成器 $`x_0=G_\theta(z)`$，用的梯度是 $`\mathbb E[w(u)\,\alpha_u(s_{\mathrm{fake}}-s_{\mathrm{real}})\,\partial G_\theta/\partial\theta]`$。代入 $`s=-\epsilon/\sigma_u`$：

```math
\alpha_u(s_{\mathrm{fake}}-s_{\mathrm{real}})=\frac{\alpha_u}{\sigma_u}(\epsilon_\phi-\epsilon_\psi).
```

所以 DMD 与 VSD 是同一条引理，权重差一个因子：$`w_{\mathrm{VSD}}(u)=w_{\mathrm{DMD}}(u)\,\alpha_u/\sigma_u`$。

| | SDS | VSD | DMD |
| --- | --- | --- | --- |
| 被优化的 | 一个 $`\vartheta`$ | $`n`$ 个粒子 $`\vartheta_i`$ | 生成器权重 $`\theta`$ |
| $`x_0`$ 的来源 | $`R(\vartheta,\xi)`$ | $`R(\vartheta_i,\xi)`$ | $`G_\theta(z)`$ |
| 随机源（除 $`\epsilon`$ 外） | 无（给定相机） | 粒子编号 $`i`$ | 输入噪声 $`z`$ |
| “假”score | $`-\epsilon/\sigma_u`$，已知 | LoRA $`\epsilon_\psi`$，在线学 | 第二个扩散网络，在线学 |
| 用完之后得到 | 一个物体 | $`n`$ 个物体 | 能无限采样的生成器 |

差别集中在“随机源”一行。DMD 的 $`z`$ 是连续的，生成器能表示整个分布。VSD 的分布只有 $`n`$ 个点。同时期的 Diff-Instruct（2023）从生成器一侧得到同一个梯度，并指出 SDS 是生成器输出单点分布的特例。

**推导起点：** $`\nabla_\theta D_{\mathrm{KL}}=\alpha_u\mathbb E[(\text{自己的 score}-\text{教师的 score})\,\partial x_0/\partial\theta]`$，归一化让另一项消失。

## 8. 让它更清楚、更快

前面改的是梯度。另一条线不动梯度，改 $`R`$ 和 $`\vartheta`$。

### 8.1 两阶段粗到细：Magic3D

DreamFusion 的教师是 64×64 的 Imagen 基础模型，渲染图也是 64×64，细节的上限在这里。直接把分辨率提到 512，NeRF 每张图的像素多 64 倍；若每条光线取 128 个点，查询次数从 $`64^2\times128\approx52`$ 万次涨到 $`512^2\times128\approx3400`$ 万次，还要对它们全部反传。

Magic3D（2022）分两段：

| | 粗阶段 | 细阶段 |
| --- | --- | --- |
| 目标 | 定下几何与大致颜色 | 补高频细节 |
| 3D 表示 | 稀疏哈希网格加速的神经场 | 由粗结果初始化的带纹理网格（DMTet） |
| 渲染 | 体渲染，低分辨率 | 光栅化，512×512 |
| 教师 | 低分辨率像素扩散模型 | 潜空间扩散模型 |

**为什么先粗后细。** 体渲染的密度场是软的，物体可以从空白里长出来、可以改变拓扑，适合从零开始。网格光栅化很快，但梯度只在表面附近有效，需要一个像样的初值。这与 §5.3 的退火是同一个思路：先在平滑的问题上定全局，再在尖锐的问题上补细节。

**潜空间教师多一个 Jacobian。** 细阶段的 $`x_0`$ 是潜变量 $`E(R(\vartheta,\xi))`$，$`E`$ 是 VAE 编码器（[11 章](11-latent-tokenizers.md)）。残差要先穿过编码器，再穿过渲染器：$`\partial x_0/\partial\vartheta=(\partial E/\partial\text{图像})(\partial\text{图像}/\partial\vartheta)`$。编码器的 Jacobian 是目标的真实组成部分，不能删；能省的只有扩散网络那一个。

论文报告平均 40 分钟得到一个网格，DreamFusion 约 1.5 小时；用户调查中 61.7% 的评分者更喜欢 Magic3D。

### 8.2 从 NeRF 换到 3DGS：DreamGaussian

一次 SDS 迭代的时间约等于“渲染前向与反向”加“教师前向”。NeRF 的渲染要沿每条光线查询网络。3D Gaussian Splatting（3DGS，20 章）把几千到几十万个高斯直接投影到屏幕再混合，没有空白处的无效查询。

DreamGaussian（2023）的加速来自两处：单步更便宜，步数也更少。官方配置里第一阶段只有 500 步 SDS。步数少的原因在参数的局部性：

- NeRF 从一团弥散的密度开始，要花很多步把空白处清干净，论文称之为 occupancy pruning。
- 高斯从少量随机点开始，边优化边**加密**（densification），在需要细节的地方分裂出新的高斯。参数只管自己附近，改一处不影响别处。

SDS 的梯度很嘈杂，每步的伪标签都不同，直接得到的高斯仍然偏模糊。于是第二阶段换了方法：从高斯提取网格，展开 UV 纹理；渲染一张图，加中等噪声后用教师**多步**去噪得到清晰的图像，再用普通 MSE 回归到纹理上，约 50 步。对照 §4.2，SDS 的伪标签是一步去噪的模糊均值，这里换成了多步采样的清晰样本，过平滑的来源就去掉了。论文指出，在 UV 贴图上继续用 SDS 会出现过饱和的色块。

论文报告从单张图到带纹理的网格约 2 分钟，比当时的方法快约 10 倍。Janus、过饱和和烘焙进纹理的光照仍列在局限里：换渲染器不改变目标，§5、§6 的问题原样保留。

### 8.3 2023–2024 年的其他改法

它们大多在换 §4.2 里的伪标签，或换 §5.4 里的分解项：

- **NFSD（2023）** 把残差里没有信息的噪声成分去掉，从而用回普通引导强度。
- **LucidDreamer 的 ISM（2023）** 用 DDIM 反演得到 $`x_u`$，替代随机加噪，使相邻两次的伪标签一致。
- **SDI（2024）** 证明 SDS 可以看作 DDIM 采样的一种重参数化，每步用了随机噪声而不是上一步推断出的噪声；换成反演得到的噪声，过平滑明显减轻。
- **ESD（2024）** 在 VSD 上再加强跨视角的熵，鼓励不同相机看到不同的图像，用来缓解 Janus。

**它现在的位置（2026 年）。** 逐物体优化要几分钟到几小时。追求速度的 3D 资产生成已经转向 [22 章](22-multiview-reconstruction.md)的前馈重建和 [23 章](23-native-3d-4d.md)的原生 3D 扩散。Score distillation 的价值在两处：没有训练数据的新模态（只要有可微渲染器就能用），以及 §7 的引理，它是 DMD 一类少步蒸馏的核心。

## 9. 论文谱系与阅读指引

| 论文 | 面对的问题 | 关键想法 | 留下的问题 |
| --- | --- | --- | --- |
| **必读** DreamFusion（Poole et al.，2022，2209.14988） | 没有 3D 数据 | SDS：用冻结的 2D 扩散模型优化 NeRF | 过饱和、过平滑、Janus、64×64、慢 |
| 应读 Score Jacobian Chaining（Wang et al.，2022，2212.00774） | 同一问题，独立提出 | 对 score 用链式法则；渲染图是教师没见过的输入，先加噪再平均 | 同上 |
| 应读 Magic3D（Lin et al.，2022，2211.10440） | 分辨率低、慢 | 神经场到网格的两阶段；细阶段用潜空间教师 | 仍是 SDS，过饱和还在 |
| **必读** ProlificDreamer（Wang et al.，2023，2305.16213） | 过平滑、过饱和、缺多样性 | VSD：优化分布，用 LoRA 估计渲染分布的 score | 更慢；Janus 仍在 |
| 了解 Diff-Instruct（Luo et al.，2023，2305.18455） | 蒸馏一步生成器 | 沿扩散过程积分的 KL，SDS 是单点特例 | 接到 16 章 DMD |
| 应读 DreamGaussian（Tang et al.，2023，2309.16653） | 每个物体要优化很久 | 3DGS 加 SDS；网格提取与纹理细化 | Janus、过饱和 |
| 了解 CSD（2310.19415）、NFSD（2310.17590） | 为什么要大引导强度 | 分解残差，只保留有用的项 | |
| 了解 ISM（2311.11284）、SDI（2405.15891） | 伪标签不一致 | 用反演噪声替代随机噪声 | |
| 了解 Perp-Neg（2304.04968）、Debiased-SDS（2303.15413）、ESD（2401.00909） | Janus | 负向提示投影、去偏、跨视角熵 | 根治靠知道相机的教师，22 章 |

**主线一句话：** DreamFusion 用一个点去爬 2D 先验的峰；ProlificDreamer 把点换成分布，补上缺失的熵；Magic3D 与 DreamGaussian 换表示来提速；22 章换教师来解决视角。

### 阅读指引：DreamFusion

符号对照：论文的 $`\theta`$ 是本章的 $`\vartheta`$，$`g(\theta)`$ 是渲染器 $`R`$，$`z_t`$ 是 $`x_u`$，$`\hat\epsilon_\phi`$ 是带 CFG 的教师预测。

1. 先读讲“怎样在参数空间而不是像素空间采样”的那一节（引言与扩散背景之后）。它从扩散损失的梯度出发，标出三个因子，删掉 U-Net Jacobian，对应本章 §2。
2. 紧接着读**附录 A.4**。它从 KL 出发推出同一个更新，用 “sticking-the-landing” 解释 $`-\epsilon`$ 的降方差作用（式 15），对应本章 §3、§4.1。正文的删项看着像技巧，附录才说明它是精确梯度。
3. 再读讲 text-to-3D 算法的一节，关注三件事：随机相机与光照、按视角修改提示词、几何正则。读者熟悉 NeRF，体渲染细节可以跳过。
4. 带着问题读实验：哪些失败能用 §5、§6 解释。

### 阅读指引：ProlificDreamer

符号对照要小心：论文用 $`\epsilon_{\mathrm{pretrain}}`$ 表示教师，用 $`\epsilon_\phi`$ 表示 **LoRA**，即本章的 $`\epsilon_\psi`$；论文的 $`c`$ 是相机，$`y`$ 是文本。

1. 先读第 3 节的前半：把 3D 参数看成随机变量、写出变分目标，对应本章 §7.1。
2. 定理 1 说明各噪声水平的 KL 同时为零当且仅当图像分布相等，对应 §7.6 第一步。
3. 定理 2 用 Wasserstein 梯度流推出粒子更新。第一遍可以用本章 §7.2 的引理代替；粒子数趋于无穷时两者给出同一个方向。
4. 重点读 VSD 与 SDS 的比较：单点 Dirac 特例、普通引导强度、二维实验（直接优化一张图，没有 3D）。二维实验把“目标的问题”和“3D 的问题”分开了，最能说明 VSD 改了什么。
5. 设计空间一节的分辨率、退火、场景初始化可以按需查阅。

### 阅读指引：其余

- **SJC：** 看它对“渲染图不在教师训练分布里”的讨论和 perturb-and-average 的做法。它从 score 的链式法则直接得到更新，不经过扩散损失，与本章 §3 的思路最近。
- **Magic3D：** 看两阶段的方法图和粗、细阶段的教师选择。
- **DreamGaussian：** 看加密策略、网格提取，以及 UV 细化为什么放弃 SDS。
- **SDI：** 读过 [09 章](09-samplers.md)的 DDIM 之后再看，它把本章与采样器接了起来。

## 10. 练习

**练习 1（推导）：扩散损失到底在奖励什么。** 固定 $`u`$，把 $`\epsilon_\phi=-\sigma_us(x_u)`$ 代入 $`\mathbb E_\epsilon\Vert\epsilon_\phi-\epsilon\Vert^2`$，$`s=\nabla\log p_u`$。用 Stein 恒等式 $`\mathbb E[\epsilon^\top h(\epsilon)]=\mathbb E[\nabla_\epsilon\cdot h(\epsilon)]`$（对高斯分部积分得到）把它写成只含 $`s`$ 的形式，并解释 §2.3 的图。

<details><summary>提示与答案</summary>

提示：展开平方，只有交叉项需要处理，$`h(\epsilon)=s(\alpha_ux_0+\sigma_u\epsilon)`$。

展开：$`\sigma_u^2\mathbb E\Vert s\Vert^2+2\sigma_u\mathbb E[\epsilon^\top s]+D`$。链式法则给出 $`\nabla_\epsilon\cdot s=\sigma_u\nabla_x\cdot s=\sigma_u\Delta\log p_u`$，所以损失等于 $`D+\sigma_u^2\,\mathbb E\big[\Vert\nabla\log p_u\Vert^2+2\Delta\log p_u\big]`$。

在模式处梯度项接近零，损失由 $`\Delta\log p_u`$ 决定：曲率越负（峰越尖），损失越低。它奖励尖锐，与模式占多少概率无关。一维高斯在 $`x_0=m`$ 处核对：$`1+\sigma_u^2(\sigma_u^2/V_u^2-2/V_u)=(1-\sigma_u^2/V_u)^2=(\alpha_u^2s^2/V_u)^2`$，$`u=0.1`$ 时窄模式 $`(0.0081/0.0181)^2=0.20`$，宽模式 $`(0.1296/0.1396)^2=0.86`$，与图一致。

</details>

**练习 2（推导）：最优的控制变量系数。** 高斯教师下改用 $`\epsilon_\phi-b\,\epsilon`$，$`b`$ 取多少方差最小？它与 VSD 在平衡点的行为有什么关系？

<details><summary>提示与答案</summary>

提示：$`\epsilon_\phi`$ 里 $`\epsilon`$ 的系数是 $`\sigma_u^2/V_u`$。

方差是 $`(\sigma_u^2/V_u-b)^2`$，取 $`b=\sigma_u^2/V_u`$ 时为零。$`b=1`$ 在 $`\sigma_u\gg\alpha_us`$ 时接近最优，低噪声时最优的 $`b`$ 接近 0。

VSD 在 $`q=p`$ 时 $`\epsilon_\psi=\epsilon_\phi`$，差恒为零，每个样本的梯度都是零。SDS 在最优点仍有 $`-(\alpha_u^2s^2/V_u)\epsilon`$ 的随机扰动，学习率不衰减就会一直抖动。

</details>

**练习 3（诊断）：忘了 `no_grad`。** 同事把 SDS 写成 `loss = ((eps_pred - eps)**2).mean()` 直接反传，教师在计算图里。结果显存翻了几倍，物体变成几块干净的纯色。解释这两个现象，并给出一行修正。

<details><summary>提示与答案</summary>

提示：这一行写的是哪个目标？

它是 §2.1 的完整扩散损失。反传要保存教师的全部激活，所以显存大增。目标奖励“噪声好猜”，即练习 1 的尖锐模式；纯色或极平滑的图像上噪声最好猜，所以物体退化成色块。

修正：教师放进 `torch.no_grad()`，然后用 `loss = ((eps_pred - eps).detach() * x0).sum()`。

</details>

**练习 4（反事实）：只有两个相机。** §7.7 的 toy 里只留 0 度和 90 度两个相机。真实分布是 $`(1,1)`$ 和 $`(-1,-1)`$ 各占一半。VSD 达到零损失时，粒子一定对吗？

<details><summary>提示与答案</summary>

提示：两个相机分别只看见 $`\vartheta_1`$ 和 $`\vartheta_2`$ 的边缘分布。

不一定。两个边缘分布都是 $`\pm1`$ 各一半。$`(1,-1)`$ 与 $`(-1,1)`$ 各占一半的分布，或者四个角各占四分之一的分布，给出完全相同的两组图像，损失都是零。加一个 45 度相机就能分开：真实分布在那里看到 $`\pm\sqrt2`$，前一个错误分布看到的全是 0。频域的说法是，两条过原点的切片之外全是未知。

</details>

**练习 5（诊断）：换成 VSD，还是两张脸。** 某人把 SDS 换成 VSD，纹理变好了，小狗仍然前后各一张脸。他打算增加粒子数。有用吗？

<details><summary>提示与答案</summary>

提示：把 $`q=p`$ 代进去，看 $`p`$ 是什么。

没有直接作用。教师的分布 $`p_u(x\mid c)`$ 不含相机，对每个 $`\xi`$ 都偏向正面。VSD 让背面相机的渲染分布去匹配一个“大多是正面脸”的分布，匹配得越好，背面越像脸。粒子数改变的是 $`q`$ 的表达能力，问题出在 $`p`$。应当换成 $`p_u(x\mid\xi,c)`$：视角提示词、相机条件教师或多视角教师。

</details>

**练习 6（推导）：只剩分类器项。** §5.4 的高斯例子里，令 $`w\to\infty`$，等价于只用 CSD 的 $`\epsilon_c-\epsilon_\varnothing`$。求单个 $`u`$ 上的停点，并说明 $`u\to1`$ 时会怎样。

<details><summary>提示与答案</summary>

提示：在 $`x_0^\star`$ 的公式里分子分母同除以 $`w`$。

$`x_0^\star=mV_\varnothing/(V_\varnothing-V_c)`$。代入 $`V_\varnothing-V_c=\alpha_u^2(1-c_s^2)`$，得 $`x_0^\star=m\,(\alpha_u^2+\sigma_u^2)/\big(\alpha_u^2(1-c_s^2)\big)`$。$`u=0.5`$ 时是 $`0.5/(0.25\times0.75)=2.67`$。$`u\to1`$ 时 $`\alpha_u\to0`$，停点趋于无穷。

所以只用分类器项时，必须避开最高的噪声水平，或者另加约束。CSD 配合负向提示词并让其权重退火，正是在控制这一点。

</details>

## 回想骨架

只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`\Vert\epsilon_\phi(\alpha_uR(\vartheta,\xi)+\sigma_u\epsilon)-\epsilon\Vert^2`$ 对 $`\vartheta`$ 求导 | 残差、U-Net Jacobian、渲染器 Jacobian 三个因子；删掉中间一项得 SDS |
| $`D_{\mathrm{KL}}(\mathcal N(\alpha_ux_0,\sigma_u^2I)\Vert p_u)`$ | 熵是常数；$`\log p_u`$ 的导数就是教师；乘 $`w\sigma_u/\alpha_u`$，得到精确的 SDS 梯度 |
| $`\mathbb E[\epsilon]=0`$，高斯教师 | 方差从 $`(\sigma_u^2/V_u)^2`$ 变成 $`(\alpha_u^2s^2/V_u)^2`$，分界在 $`\sigma_u=\alpha_us`$ |
| $`\hat x_0=(x_u-\sigma_u\epsilon_\phi)/\alpha_u`$ | $`\epsilon_\phi-\epsilon=(\alpha_u/\sigma_u)(x_0-\hat x_0)`$，SDS 是对一步去噪伪标签的回归 |
| 引导后梯度的期望为零，两个高斯 | $`x_0^\star=m\,wV_\varnothing/(wV_\varnothing-(w-1)V_c)`$，高噪声处接近 $`wm`$，过饱和 |
| 各相机似然相加，教师的拍摄角度偏正面 | 背面也长出脸；修法是让教师知道相机 |
| $`\mathbb E[\log q_u^\theta(x_u)-\log p_u(x_u)]`$，$`\theta`$ 从两处进入 | 归一化消去一处；得 $`\alpha_u\mathbb E[(\nabla\log q-\nabla\log p)\,\partial x_0/\partial\theta]`$；VSD 与 DMD |
| 单粒子时最优的 $`\epsilon_\psi`$ | $`(x_u-\alpha_ux_0)/\sigma_u=\epsilon`$，回到 SDS |

## 一段话总结

没有 3D 数据时，可以把冻结的 2D 扩散模型当作损失函数：渲染一张图，加噪，把教师的噪声预测与真实噪声之差当作图像上的梯度，经渲染器传回 3D 参数。它最初被写成“扩散损失的梯度去掉 U-Net Jacobian”，更准确的说法是一个加权 KL 的精确梯度：渲染图加噪后的高斯熵是常数，剩下的对数密度的导数恰好就是教师的输出。减去的噪声不改变期望，只降低方差。因为熵是常数，SDS 只会爬峰，于是细节被抹平；高噪声段还会把不同模式平均，需要很大的引导强度来抵抗，而大引导强度又把峰推到数据范围之外，造成过饱和。教师不知道相机且偏爱正面，各个视角又各自优化，就出现多张脸。VSD 把单个物体换成一群物体的分布，用 LoRA 在线学习渲染分布自己的 score 来替代那个噪声项，补回了熵；单粒子时它退回 SDS，把粒子换成一步生成器就是 DMD。工程上，粗到细解决分辨率，3DGS 解决速度，视角一致性则要靠下一章里知道相机的教师。

## 来源

- Poole, Jain, Barron & Mildenhall, *DreamFusion: Text-to-3D using 2D Diffusion*，[arXiv:2209.14988](https://arxiv.org/abs/2209.14988)。
- Wang et al., *Score Jacobian Chaining: Lifting Pretrained 2D Diffusion Models for 3D Generation*，CVPR 2023，[arXiv:2212.00774](https://arxiv.org/abs/2212.00774)。
- Lin et al., *Magic3D: High-Resolution Text-to-3D Content Creation*，CVPR 2023，[arXiv:2211.10440](https://arxiv.org/abs/2211.10440)。
- Wang et al., *ProlificDreamer: High-Fidelity and Diverse Text-to-3D Generation with Variational Score Distillation*，NeurIPS 2023，[arXiv:2305.16213](https://arxiv.org/abs/2305.16213)。
- Tang et al., *DreamGaussian: Generative Gaussian Splatting for Efficient 3D Content Creation*，ICLR 2024，[arXiv:2309.16653](https://arxiv.org/abs/2309.16653)。
- Luo et al., *Diff-Instruct*，NeurIPS 2023，[arXiv:2305.18455](https://arxiv.org/abs/2305.18455)；Yu et al., *Text-to-3D with Classifier Score Distillation*，ICLR 2024，[arXiv:2310.19415](https://arxiv.org/abs/2310.19415)；*Noise-Free Score Distillation*，[arXiv:2310.17590](https://arxiv.org/abs/2310.17590)。
- *LucidDreamer: Towards High-Fidelity Text-to-3D Generation via Interval Score Matching*，CVPR 2024，[arXiv:2311.11284](https://arxiv.org/abs/2311.11284)；Lukoianov et al., *Score Distillation via Reparametrized DDIM*，NeurIPS 2024，[arXiv:2405.15891](https://arxiv.org/abs/2405.15891)。
- Armandpour et al., *Re-imagine the Negative Prompt Algorithm*（Perp-Neg），[arXiv:2304.04968](https://arxiv.org/abs/2304.04968)；Hong, Ahn & Kim, *Debiasing Scores and Prompts of 2D Diffusion for View-consistent Text-to-3D Generation*，NeurIPS 2023，[arXiv:2303.15413](https://arxiv.org/abs/2303.15413)；Wang et al., *Taming Mode Collapse in Score Distillation for Text-to-3D Generation*（ESD），CVPR 2024，[arXiv:2401.00909](https://arxiv.org/abs/2401.00909)。
- 图与正文 toy 数字由 `scripts/figures/book21_figures.py` 生成（CPU 单核约一分钟计算时间），模型在 `scripts/figures/book21_toy.py`（§7.7）与 `scripts/figures/book21_janus.py`（§6.2），均从仓库根目录运行。§3.3、§4.3、§7.5 的代码块可以单独运行。

上一章：[20 3D 表示](20-3d-representations.md)。下一章：[22 多视角扩散与前馈重建](22-multiview-reconstruction.md)。
