# 03 · GAN 与对抗训练

**先修：** 期望、KL 散度与变量替换（[01 概率工具](01-probability-tools.md)）；最大似然等价于最小化 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)`$（[02 章 §0.1](02-likelihood-models.md#01-最大似然在优化什么)）。用到时就地复述。符号见[符号表](../notation.md)。

**本章的记号。**

- $`z\sim p_Z=\mathcal N(0,I)`$ 是潜变量，$`g_\theta:z\mapsto x`$ 是生成器，$`p_g`$ 是 $`g_\theta(z)`$ 的分布。
- 判别器写成 $`D_\phi(x)=\sigma(h_\phi(x))`$。$`h_\phi`$ 是任意实数（logit），$`\sigma(h)=1/(1+e^{-h})`$ 把它压到 0 和 1 之间。WGAN 的 critic 就是不接 sigmoid 的 $`h_\phi`$，所以沿用同一个字母。
- 分布的**支撑**（support）指概率不为零的区域。讨论两个一般分布时写 $`p,q`$；$`\pi`$ 是它们的耦合（联合分布），与 [07 章](07-flow-matching.md)一致。
- 本章没有时间变量，也没有噪声系数：$`\sigma(\cdot)`$ 只表示 sigmoid，$`D_\phi`$ 只表示判别器，与 08 章 EDM 去噪器 $`D_\theta`$ 无关。

## 本章带走的五件事

| 读完要能自己推出 | 后面在哪里用 |
| --- | --- |
| 固定生成器时最优判别器是密度比 $`D^*=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_g)`$，代回得 $`-\log4+2D_{\mathrm{JS}}`$；判别器的 logit 是 $`\log(p_{\mathrm{data}}/p_g)`$ | 16 章：$`\nabla_xh^*=\nabla_x\log p_{\mathrm{data}}-\nabla_x\log p_g`$，分布匹配蒸馏直接用这个 score 之差（§7.2） |
| 饱和损失对 logit 的梯度是 $`-D`$，非饱和损失是 $`-(1-D)`$；前者在判别器占优时消失 | 11、16 章的对抗项用非饱和或 hinge 形式（§6.4） |
| 支撑不相交时 JS 恒为 $`\log2`$，没有梯度；$`W_1`$ 随距离线性变化 | 04 章“加噪让分布重叠”的动机；16 章在加噪样本上做判别 |
| Kantorovich–Rubinstein 对偶把 $`W_1`$ 写成对 1-Lipschitz 函数的上确界；权重裁剪、梯度惩罚、谱归一化都是在实现这个约束 | 11 章 tokenizer 判别器的正则；07 章的耦合与最优传输 |
| 模式崩溃来自 $`\min\max`$ 被做成了 $`\max\min`$：对固定的判别器，生成器的最优回应是一个点 | [14 章 §4](14-evaluation.md#4-precision-与-recall把质量和覆盖拆开) 的 precision / recall；11、16 章为什么对抗项总和一个“锚”搭配 |

每节末尾给出**推导起点**，章末的[回想骨架](#回想骨架)把它们汇总。

## 先用大白话说一遍

想象一个造假币的人和一个验钞员。造假者从一把随机数出发造币；验钞员手里有真币，学着分辨真假，并告诉造假者“往哪个方向改会更像真的”。两人轮流进步，直到验钞员只能靠猜。全程没有人写出“真币长什么样”的公式。GAN 的想法就是这个：**用一个会学习的裁判代替概率公式。**

这个办法会在两个地方出毛病。第一，真假差得太远时，裁判一眼看穿，只会说“假的”，给不出改进的方向。补救办法是要求裁判的打分随距离平缓变化，像一道处处有坡度的山坡，造假者站在哪里都知道往哪边走。第二，造假者发现某一种面额最容易蒙混过关，就只造这一种。裁判一张一张地看，看不出“种类不全”。

本章把裁判给出的信号、打分的坡度、种类不全这三件事依次写成公式。

## 1. 动机：不写密度，也能把噪声运到数据吗

全书主线是把简单分布运输到数据分布。02 章的三类模型都通过似然来训练，为此各自付出代价：自回归模型采样逐维进行，步数等于数据维数；归一化流要求映射可逆、Jacobian 行列式好算；VAE 只能优化下界，高斯解码器输出条件均值，样本偏糊。

GAN（generative adversarial network）把问题倒过来：

1. **运输映射随便选。** 生成器 $`g_\theta`$ 是任意网络，$`z`$ 的维数可以远低于 $`x`$，不要求可逆。采样只要一次前向。
2. **不写密度。** 这样的 $`g_\theta`$ 没有可用的 $`p_g(x)`$ 表达式（[01 章 §1.4](01-probability-tools.md#14-推导d-维与-jacobian) 的变量替换公式要求映射可逆、两侧维数相同，这里用不上），似然算不了。
3. **用另一个网络来比较两个分布。** 判别器只看样本：一批来自数据，一批来自生成器，它学着分辨；生成器学着让它分不出来。

在主线图里，GAN 是一条**一步走完的运输**：没有中间的概率路径，没有 score 或速度场，训练信号来自判别器。04 章起的扩散与 flow 把这一步拆成许多小步，每一小步用回归来学，稳定得多；到 15、16 章，少步蒸馏又要把许多步压回一步，对抗损失在那里重新出现。所以本章是主线旁的一条支线，也是后面两处的工具箱：

- [11 潜空间与 tokenizer](11-latent-tokenizers.md)：自编码器的解码器用“重建 + 感知 + 对抗”三项损失训练（VQGAN）。
- [16 分布匹配与对抗蒸馏](16-distribution-matching.md)：把多步扩散模型蒸馏成一步生成器时，用判别器或 score 之差对齐分布。

本章要回答四个问题：判别器的信号在数学上是什么（§3）；它什么时候会失效（§4、§5）；Wasserstein 距离怎样修补（§6）；为什么 GAN 会丢模式（§7）。§8、§9 讲 GAN 怎样做到高质量，以及它为什么从“一类生成模型”变成了“一种损失”。

## 2. 生成器是一步运输映射

### 2.1 推前分布

抽 $`z\sim p_Z`$，算 $`x=g_\theta(z)`$。$`x`$ 的分布 $`p_g`$ 叫 $`p_Z`$ 在 $`g_\theta`$ 下的**推前分布**（pushforward）。对它我们只会做一件事：采样。但这已经足够计算任何期望，因为对任意函数 $`F`$，

```math
\mathbb E_{x\sim p_g}\big[F(x)\big]=\mathbb E_{z\sim p_Z}\big[F(g_\theta(z))\big].
```

左边要先知道 $`p_g`$，右边只要会采 $`z`$。用小例子核对：$`z`$ 在 $`[0,1]`$ 上均匀，$`g(z)=2z`$，于是 $`x`$ 在 $`[0,2]`$ 上均匀。取 $`F(x)=x^2`$，左边是 $`\int_0^2x^2\cdot\tfrac12\,\mathrm dx=\tfrac43`$，右边是 $`\int_0^1(2z)^2\,\mathrm dz=\tfrac43`$。

后面每个 GAN 损失都是这种形式，所以都能用小批量样本估计，并且能对 $`\theta`$ 求梯度：梯度穿过 $`F`$ 再穿过 $`g_\theta`$，与 02 章 VAE 的重参数化是同一个技巧。

![左：一维生成器 x = g(z) 的曲线，把标准高斯搬成双峰分布，中间陡峭的一段把 z = 0 附近的质量分到两侧。中：g(z) 的直方图与双峰数据密度重合。右：一维潜变量经过网络映到二维，生成样本落在一条曲线上，数据落在另一条曲线（圆）上，两条曲线只在几个点相交](../assets/book03-pushforward.png)

左、中两图是一维的例子：存在一个单调的 $`g`$ 把 $`\mathcal N(0,1)`$ 恰好搬成双峰分布。做法是按分位数对齐：$`z=1`$ 是标准高斯的 84% 分位点，就把它送到数据分布的 84% 分位点。写成公式是 $`g=F_{\mathrm{data}}^{-1}\circ\Phi`$，其中 $`\Phi`$ 和 $`F_{\mathrm{data}}`$ 是两边的累积分布函数。$`g`$ 在 $`z=0`$ 附近很陡，把那里密集的质量拉开，分到两个峰里。GAN 要做的就是用网络找到这样一个映射，而且不借助任何密度公式。

右图是本章反复用到的几何事实：$`z`$ 的维数低于 $`x`$ 时，$`p_g`$ 的全部质量落在一个低维曲面上（图中是一条曲线）。数据分布通常也集中在低维结构附近。两个低维曲面在高维空间里几乎不重叠，这是 §5 的出发点。

### 2.2 两个网络的博弈

判别器 $`D_\phi(x)\in(0,1)`$ 输出“$`x`$ 来自数据”的概率。把数据标为 1、生成样本标为 0，它的二分类对数似然是

```math
V(\theta,\phi)=\mathbb E_{x\sim p_{\mathrm{data}}}\big[\log D_\phi(x)\big]+\mathbb E_{z\sim p_Z}\big[\log\big(1-D_\phi(g_\theta(z))\big)\big].
```

代几个数感受它的大小。真样本得 0.9、假样本得 0.1 时，$`V=\log0.9+\log0.9\approx-0.21`$；判别器完全靠猜、处处输出 0.5 时，$`V=2\log0.5\approx-1.39`$。

判别器要让 $`V`$ 大（分得准），生成器要让 $`V`$ 小（让 $`D_\phi(g_\theta(z))`$ 接近 1，第二项趋向 $`-\infty`$）。GAN 的目标是

```math
\min_\theta\max_\phi V(\theta,\phi).
```

次序是先 $`\max`$ 后 $`\min`$：生成器面对的是一个已经针对它调到最好的判别器。这个次序在 §7 是关键。

训练时无法真的把内层 $`\max`$ 做完，实际做法是交替：判别器走 $`k`$ 步梯度上升，生成器走一步梯度下降（原论文 Algorithm 1，实验取 $`k=1`$）。

### 2.3 最小代码

二维八高斯环上的完整训练循环（生成器损失用的是 §4 的非饱和形式）：

```python
import torch
from torch import nn
from torch.nn.functional import softplus          # softplus(-h) = -log σ(h)，softplus(h) = -log(1 - σ(h))

def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out))

g, h = mlp(2, 2), mlp(2, 1)                        # 生成器 g_θ: z ↦ x；判别器 logit h_φ，D = σ(h)
opt_g = torch.optim.Adam(g.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_h = torch.optim.Adam(h.parameters(), lr=1e-3, betas=(0.5, 0.999))
for step in range(6000):
    x, z = ring(256), torch.randn(256, 2)          # x ~ p_data（半径 2 的八高斯环），z ~ p_Z
    loss_h = softplus(-h(x)).mean() + softplus(h(g(z).detach())).mean()   # -V：判别器做梯度下降
    opt_h.zero_grad(); loss_h.backward(); opt_h.step()
    loss_g = softplus(-h(g(torch.randn(256, 2)))).mean()                  # -E log D(g(z))
    opt_g.zero_grad(); loss_g.backward(); opt_g.step()
```

`ring(n)` 从八个中心（半径 2 的圆上均匀分布）里随机选一个，加上标准差 0.05 的高斯噪声，定义在脚本里。三处与公式的对应：`detach()` 让判别器这一步不更新生成器；`loss_h` 是 $`-V`$ 的小批量估计；生成器这一步的梯度穿过 `h` 回到 `g`，但只更新 `g` 的参数（`opt_g` 只管 `g`）。

单线程 CPU 约 5 秒。这次运行（`scripts/figures/book03_figures.py --only snippet`，种子 0）结束时 97.8% 的样本落在某个模式中心 0.3 的半径内，判别器损失 1.21，接近“完全分不出”时的 $`2\log2\approx1.39`$。但八个模式只覆盖了六个。样本质量好、覆盖不全，这是 GAN 的典型状态，§7 解释原因。

**推导起点：** $`\mathbb E_{p_g}[F(x)]=\mathbb E_{p_Z}[F(g_\theta(z))]`$；二分类对数似然 $`V`$。

## 3. 最优判别器与 JS 散度

**问题。** 生成器固定时，最好的判别器长什么样？这时 $`V`$ 的值在度量什么？

### 3.1 推导：最优判别器

目标：固定 $`p_g`$，在所有函数 $`D`$ 里找出让 $`V`$ 最大的那一个。

**第一步，把两个期望写到同一个积分里。** 用 §2.1 的等式把第二项换成对 $`x\sim p_g`$ 的期望，再把期望写成积分：

```math
V=\int\Big[p_{\mathrm{data}}(x)\log D(x)+p_g(x)\log\big(1-D(x)\big)\Big]\mathrm dx .
```

**第二步，逐点最大化。** $`D`$ 在每个 $`x`$ 处的取值可以独立选择，所以对每个 $`x`$ 单独最大化被积函数。记 $`a=p_{\mathrm{data}}(x)`$，$`b=p_g(x)`$，要最大化的是一元函数

```math
\varphi(D)=a\log D+b\log(1-D),\qquad \varphi'(D)=\frac aD-\frac b{1-D}.
```

令 $`\varphi'(D)=0`$ 得 $`a(1-D)=bD`$，即 $`D=a/(a+b)`$。二阶导数 $`-a/D^2-b/(1-D)^2`$ 为负，所以这是最大值点。于是

```math
D^*(x)=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_g(x)} .
```

这里假设判别器能取任意函数，实际网络只能逼近；两个密度都为零的地方 $`D`$ 取什么值都不影响 $`V`$。

**直觉。** $`D^*`$ 是贝叶斯后验：把数据和生成样本各取一半混在一起，$`D^*(x)`$ 是看到 $`x`$ 后它来自数据的概率。换成 logit 更清楚：

```math
h^*(x)=\log\frac{D^*(x)}{1-D^*(x)}=\log\frac{p_{\mathrm{data}}(x)}{p_g(x)} .
```

**判别器是一个密度比估计器。** 两个密度谁都算不出来，但只凭两边的样本做二分类，就能学到它们的对数之比。GAN 用这个比值代替了似然。

**手算例子。** 设 $`x`$ 只有 A、B 两个取值，数据以概率 $`(0.8,0.2)`$ 取它们，生成器以概率 $`(0.2,0.8)`$ 取它们。那么 $`D^*(\mathrm A)=0.8/(0.8+0.2)=0.8`$，$`D^*(\mathrm B)=0.2`$；logit 是 $`h^*(\mathrm A)=\log4\approx1.39`$，$`h^*(\mathrm B)=-1.39`$。logit 为正表示“这里生成得太少”，为负表示“这里生成得太多”。

![左：双峰数据密度与单峰生成密度，以及最优判别器曲线：数据多的地方接近 1，生成样本多的地方接近 0，两者相等处为 0.5。中：固定一点上 a log D + b log(1−D) 关于 D 的曲线，最大值在 a/(a+b)。右：训练 3000 步的 MLP 判别器与闭式最优判别器在有样本的区域重合](../assets/book03-optimal-discriminator.png)

右图是数值核对：对固定的 $`p_g=\mathcal N(0.5,1)`$ 和双峰数据训练一个 MLP 判别器，在 $`p_{\mathrm{data}}+p_g>0.01`$ 的区域与闭式 $`D^*`$ 的最大偏差为 0.05。在两边都没有样本的地方（$`x\lt -3`$），网络的输出没有受到任何约束。

### 3.2 推导：代回得到 JS 散度

判别器取到最好时，$`V`$ 剩下的值只取决于两个分布。我们想知道它在度量什么。

把 $`D^*`$ 代回 $`V`$。记混合分布 $`m=\tfrac12(p_{\mathrm{data}}+p_g)`$，则 $`D^*=p_{\mathrm{data}}/(2m)`$，$`1-D^*=p_g/(2m)`$：

```math
\max_DV=\mathbb E_{p_{\mathrm{data}}}\Big[\log\frac{p_{\mathrm{data}}}{2m}\Big]+\mathbb E_{p_g}\Big[\log\frac{p_g}{2m}\Big].
```

两项都用 $`\log\tfrac{p}{2m}=\log\tfrac pm-\log2`$ 拆开。常数 $`-\log2`$ 的期望是它自己，两项合计 $`-2\log2=-\log4`$；剩下的 $`\mathbb E_p[\log(p/m)]`$ 按定义就是 KL 散度：

```math
\max_DV=-\log4+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert m)+D_{\mathrm{KL}}(p_g\Vert m)=-\log4+2\,D_{\mathrm{JS}}(p_{\mathrm{data}}\Vert p_g).
```

最后一步用的是 **Jensen–Shannon 散度**的定义 $`D_{\mathrm{JS}}(p\Vert q)=\tfrac12D_{\mathrm{KL}}(p\Vert m)+\tfrac12D_{\mathrm{KL}}(q\Vert m)`$。它的意思是：两个分布各自离它们的平均有多远。

用上面的 A、B 例子核对。直接代入 $`D^*`$：$`V=2\,(0.8\log0.8+0.2\log0.2)\approx-1.001`$。另一边，$`m=(0.5,0.5)`$，$`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert m)=0.8\log1.6+0.2\log0.4\approx0.193`$，由对称性另一个 KL 相同，所以 $`D_{\mathrm{JS}}\approx0.193`$，$`-1.386+2\times0.193\approx-1.001`$。两边一致。上图左的连续例子里，数值积分给出 $`\max_DV=-0.9949`$ 与 $`-\log4+2D_{\mathrm{JS}}=-0.9949`$，$`D_{\mathrm{JS}}=0.196`$。

JS 散度有两个后面要用的性质：

- $`D_{\mathrm{JS}}\ge0`$，等号当且仅当 $`p=q`$（KL 散度的性质）。所以 $`\min_\theta\max_\phi V`$ 的全局最优是 $`p_g=p_{\mathrm{data}}`$，此时 $`D^*\equiv\tfrac12`$，$`V=-\log4`$。
- $`D_{\mathrm{JS}}\le\log2`$。因为 $`m\ge\tfrac12p`$，所以 $`\log(p/m)\le\log2`$，$`D_{\mathrm{KL}}(p\Vert m)\le\log2`$，另一项同理。**等号在两个分布的支撑不相交时取到**：在 $`p`$ 有质量的地方 $`q=0`$，$`m=\tfrac12p`$，$`\log(p/m)`$ 恒等于 $`\log2`$。

**结论。** 判别器训练到最优时，生成器在最小化 $`p_g`$ 与 $`p_{\mathrm{data}}`$ 之间的 JS 散度。对比 02 章：最大似然最小化 $`D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)`$，漏掉数据的模式会受到无穷大的惩罚；JS 散度有上界 $`\log2`$，漏掉模式的代价有限（练习 2）。

### 3.3 设计取舍

**为什么可以不要密度。** 似然训练需要 $`p_\theta(x)`$ 的值，这限制了模型结构。GAN 只需要从 $`p_g`$ 采样，于是生成器可以是任意网络。代价是失去了似然这个统一的评价指标，训练目标也从一个最小化问题变成了一个博弈。

**为什么是二分类。** 换一个判别器损失就换一个散度：最小二乘损失在标签取 $`(-1,1,0)`$（假样本的目标、真样本的目标、生成器希望假样本得到的值）时对应 Pearson $`\chi^2`$ 散度（LSGAN §3.2.2，练习 1），f-GAN（Nowozin et al. 2016）把这个对应关系推广到整个 $`f`$-散度族。它们共享同一个结构：内层最大化给出某个散度的变分估计，外层最小化这个散度。§6 的 Wasserstein 距离是这个结构下换掉“函数族”的结果。

**推导起点：** 把 $`V`$ 写成 $`\int[a\log D+b\log(1-D)]\,\mathrm dx`$，逐点求导。

## 4. 生成器的梯度：饱和与非饱和

**问题。** §3 说生成器应当最小化 $`\mathbb E_z\log(1-D(g_\theta(z)))`$。原论文 §3 随即指出这个损失在训练早期给不出梯度，建议改为最大化 $`\mathbb E_z\log D(g_\theta(z))`$。两者的梯度差在哪里？

### 4.1 推导：对 logit 求导

想知道的是：判别器很强时，每种损失还能传给生成器多大的梯度。两个生成器损失是

```math
L_G^{\mathrm{sat}}=\mathbb E_z\big[\log\big(1-D(g_\theta(z))\big)\big],\qquad L_G^{\mathrm{ns}}=-\mathbb E_z\big[\log D(g_\theta(z))\big].
```

上标 sat 指饱和（saturating），ns 指非饱和（non-saturating）。把 $`D=\sigma(h)`$ 代入，用 $`\sigma'(h)=\sigma(h)(1-\sigma(h))`$ 对 logit 求导：

```math
\frac{\partial}{\partial h}\log\big(1-\sigma(h)\big)=\frac{-\sigma(h)(1-\sigma(h))}{1-\sigma(h)}=-\sigma(h)=-D,
```

```math
\frac{\partial}{\partial h}\big(-\log\sigma(h)\big)=-\frac{\sigma(h)(1-\sigma(h))}{\sigma(h)}=-(1-D).
```

代入数字看差别。判别器给一个假样本打出 $`h=-5`$，即 $`D=\sigma(-5)\approx0.0067`$：饱和损失的梯度大小是 0.0067，非饱和损失是 0.9933，相差约 150 倍。判别器拿不准时（$`h=0`$，$`D=0.5`$），两者都是 0.5。

生成器参数的梯度由链式法则得到：损失 → logit $`h`$ → 样本 $`x`$ → 参数 $`\theta`$。记 $`x=g_\theta(z)`$、$`J_\theta(z)=\partial g_\theta(z)/\partial\theta`$：

```math
\nabla_\theta L_G^{\mathrm{sat}}=-\mathbb E_z\Big[D(x)\,J_\theta(z)^{\top}\nabla_xh(x)\Big],\qquad \nabla_\theta L_G^{\mathrm{ns}}=-\mathbb E_z\Big[\big(1-D(x)\big)\,J_\theta(z)^{\top}\nabla_xh(x)\Big].
```

从右往左读：$`\nabla_xh(x)`$ 说样本该往哪边挪，$`J_\theta(z)^{\top}`$ 把“样本怎么挪”翻译成“参数怎么改”，最前面的标量决定这个样本说话的音量。

两个梯度在每个样本上方向相同：都让样本沿 $`\nabla_xh`$ 移动，即朝判别器 logit 升高的方向走。差别只在每个样本前面的标量权重，$`D`$ 对 $`1-D`$。

**饱和损失什么时候消失。** 训练早期生成样本很差，判别器轻松认出它们，$`D(g_\theta(z))\approx0`$。这时饱和损失的权重 $`D\approx0`$，梯度消失；非饱和损失的权重 $`1-D\approx1`$，梯度完整保留。**最需要学习信号的时候，饱和损失给的信号最弱。** 反过来，当生成器骗过判别器（$`D\approx1`$）时非饱和损失的权重变小，而这时本来也不需要大的更新。

![左：两种生成器损失关于判别器 logit 的曲线；训练早期 logit 很负，饱和损失 log(1−D) 是平的，非饱和损失 −log D 是斜率为 −1 的直线。中：两种损失对 logit 的梯度，在 logit 很负时一个趋于 0、一个趋于 −1。右：数据为标准高斯、生成分布为平移了 θ 的高斯、判别器取最优时，两种损失对 θ 的梯度；饱和损失的梯度在 θ 约 1.6 处达到最大后衰减到 0，非饱和损失的梯度贴近直线 θ](../assets/book03-saturation.png)

### 4.2 一个能算到底的例子

取 $`p_{\mathrm{data}}=\mathcal N(0,1)`$，生成器 $`g_\theta(z)=\theta+z`$，所以 $`p_g=\mathcal N(\theta,1)`$，$`\theta`$ 是两个分布的距离。最优判别器的 logit 是两个高斯对数密度之差：

```math
h^*(x)=-\frac{x^2}{2}+\frac{(x-\theta)^2}{2}=-\theta x+\frac{\theta^2}{2},\qquad \nabla_xh^*=-\theta .
```

代入 §4.1 的梯度公式（$`J_\theta=1`$，$`\nabla_xh^*=-\theta`$ 是常数，可以提到期望外面）：

```math
\frac{\partial L_G^{\mathrm{sat}}}{\partial\theta}=\theta\,\mathbb E_z\big[D^*(\theta+z)\big],\qquad \frac{\partial L_G^{\mathrm{ns}}}{\partial\theta}=\theta\,\mathbb E_z\big[1-D^*(\theta+z)\big].
```

上图右是这两个量随 $`\theta`$ 的变化，下表是数值积分的结果：

| $`\theta`$ | $`\mathbb E_zD^*(g(z))`$ | 饱和损失的梯度 | 非饱和损失的梯度 |
| --- | --- | --- | --- |
| 1 | 0.40 | 0.40 | 0.60 |
| 2 | 0.225 | 0.45 | 1.55 |
| 4 | 0.034 | 0.14 | 3.86 |
| 6 | 0.0021 | 0.012 | 5.99 |

饱和损失的梯度在 $`\theta\approx1.6`$ 之后随距离增大而**减小**：分布离得越远，拉回来的力越弱。非饱和损失的梯度近似随距离线性增长。

### 4.3 非饱和损失实际在最小化什么

换了损失，§3.2 的“最小化 JS 散度”就不再成立。Arjovsky 与 Bottou（2017）算出了替代它的结论：判别器取当前生成器 $`\theta_0`$ 对应的 $`D^*`$ 并固定时，

```math
\nabla_\theta L_G^{\mathrm{ns}}\Big|_{\theta_0}=\nabla_\theta\Big[D_{\mathrm{KL}}(p_{g_\theta}\Vert p_{\mathrm{data}})-2\,D_{\mathrm{JS}}(p_{\mathrm{data}}\Vert p_{g_\theta})\Big]_{\theta_0}.
```

**推导。** 思路是分别求出 KL 和 JS 的梯度，都写成“$`\nabla_\theta\mathbb E_{x\sim p_\theta}`$ 作用在一个固定函数上”的形式，再相减。记 $`p_0=p_{g_{\theta_0}}`$（当前这一刻的生成分布，不随 $`\theta`$ 变），$`p_\theta=p_{g_\theta}`$（随 $`\theta`$ 变），分三步。

第一步，KL 项。$`D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{data}})=\int p_\theta\log(p_\theta/p_{\mathrm{data}})\,\mathrm dx`$，$`\theta`$ 出现在两个 $`p_\theta`$ 里。用乘积法则求导，第二项用到 $`p_\theta\,\nabla_\theta\log p_\theta=\nabla_\theta p_\theta`$：

```math
\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{data}})\Big|_{\theta_0}=\int\nabla_\theta p_\theta\,\log\frac{p_0}{p_{\mathrm{data}}}\,\mathrm dx+\int\nabla_\theta p_\theta\,\mathrm dx .
```

第二个积分是 $`\nabla_\theta\int p_\theta\,\mathrm dx=\nabla_\theta1=0`$。第一个积分里对数因子已经固定在 $`\theta_0`$，所以它等于 $`\nabla_\theta\mathbb E_{x\sim p_\theta}\big[\log(p_0/p_{\mathrm{data}})\big]`$。

第二步，JS 项。由 §3.2，$`2D_{\mathrm{JS}}(p_{\mathrm{data}}\Vert p_\theta)=\max_DV(\theta,D)+\log4`$。$`\theta`$ 通过两条路影响这个最大值：直接改变 $`V`$，以及改变最优的 $`D^*`$。第二条路的贡献是“$`V`$ 对 $`D`$ 的导数”乘以“$`D^*`$ 的变化”，而 $`D^*`$ 是最大值点，前一个因子为零。所以求导时可以把 $`D`$ 固定在 $`D^*`$ 上（**包络定理**）。$`V`$ 里只有第二项含 $`\theta`$：

```math
\nabla_\theta\,2D_{\mathrm{JS}}\Big|_{\theta_0}=\nabla_\theta\mathbb E_{x\sim p_\theta}\big[\log(1-D^*(x))\big]=\nabla_\theta\mathbb E_{x\sim p_\theta}\Big[\log\frac{p_0}{p_{\mathrm{data}}+p_0}\Big].
```

顺带得到：饱和损失的梯度恰好是 $`2D_{\mathrm{JS}}`$ 的梯度。

第三步，相减。两个对数相减，$`p_0`$ 消去：

```math
\nabla_\theta\Big[D_{\mathrm{KL}}-2D_{\mathrm{JS}}\Big]_{\theta_0}=\nabla_\theta\mathbb E_{x\sim p_\theta}\Big[\log\frac{p_{\mathrm{data}}+p_0}{p_{\mathrm{data}}}\Big]=\nabla_\theta\mathbb E_{x\sim p_\theta}\big[-\log D^*(x)\big]=\nabla_\theta L_G^{\mathrm{ns}}\Big|_{\theta_0}.
```

**核对。** §4.2 的例子里 $`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})=\theta^2/2`$，梯度是 $`\theta`$。表中每一行都满足“非饱和梯度 = $`\theta`$ − 饱和梯度”，例如 $`\theta=2`$ 时 $`1.55=2-0.45`$。这里的 2 是 KL 的梯度，0.45 是 $`2D_{\mathrm{JS}}`$ 的梯度；减去的 JS 项把分布往外推，但力气小于 KL 项。

**读法。** JS 项有界（$`2D_{\mathrm{JS}}\le2\log2`$），KL 项没有上界，所以主导项是 $`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})`$，方向与最大似然的 KL 相反。它在“生成了数据没有的东西”时惩罚重（$`p_g>0`$ 而 $`p_{\mathrm{data}}\to0`$），在“数据有而没生成”时几乎不罚（$`p_g\to0`$ 处被积函数为零）。这样的目标偏好**少而准**：宁可只生成一部分模式，也不生成模式之间的东西。这是 GAN 样本锐利的一个原因，也是 §7 模式崩溃的一个原因。

**推导起点：** $`\partial_h\log(1-\sigma(h))=-\sigma(h)`$，$`\partial_h(-\log\sigma(h))=-(1-\sigma(h))`$。

## 5. 支撑不相交：JS 给不出梯度

### 5.1 问题不只在损失的写法

§4 的修补针对的是“判别器比生成器强一些”。更根本的问题出在 JS 散度本身。回到 §2.1 右图：$`p_g`$ 和 $`p_{\mathrm{data}}`$ 各自集中在高维空间的低维曲面上，两个曲面几乎不相交。这时：

- 存在一个**完美判别器**：在数据的曲面上取 1，在生成器的曲面上取 0。它的准确率是 100%。
- 由 §3.2，支撑不相交时 $`D_{\mathrm{JS}}=\log2`$，**与两个曲面相距多远无关**。生成器把自己的曲面向数据挪近一点，JS 散度一点不变。常数没有梯度。

最极端的手算例子是两个点质量：$`p`$ 全在 0，$`q`$ 全在 $`\theta\ne0`$。混合分布 $`m`$ 在两点各有一半质量，所以 $`D_{\mathrm{KL}}(p\Vert m)=1\cdot\log\tfrac1{1/2}=\log2`$，$`q`$ 同理，$`D_{\mathrm{JS}}=\log2`$。算式里没有出现 $`\theta`$：相距 0.001 与相距 1000 得分相同。（Arjovsky & Bottou 2017 的定理 2.3：两个流形不完全对齐时 $`D_{\mathrm{JS}}=\log2`$，两个方向的 KL 都是无穷，无论它们靠得多近。）

![左：两对高斯，宽度 s 分别为 0.05 和 0.3，中心相距 θ。中：JS 散度随 θ 的变化，s 越小曲线越快贴到 log 2 上，s = 0.02 时几乎是一个台阶。右：Wasserstein-1 距离等于 θ，是一条斜率为 1 的直线，与 s 无关](../assets/book03-js-vs-wasserstein.png)

上图用一维高斯把这件事量化。$`p=\mathcal N(0,s^2)`$，$`q=\mathcal N(\theta,s^2)`$，$`s`$ 越小越接近“支撑不相交”：

| 宽度 $`s`$ | $`D_{\mathrm{JS}}`$ 在 $`\theta=1`$ | $`\log2-D_{\mathrm{JS}}`$ 在 $`\theta=2`$ | $`\partial D_{\mathrm{JS}}/\partial\theta`$ 在 $`\theta=2`$ |
| --- | --- | --- | --- |
| 0.3 | 0.571 | $`1.2\times10^{-3}`$ | $`7.4\times10^{-3}`$ |
| 0.02 | 0.693 | 约 $`10^{-544}`$ | 约 $`10^{-541}`$ |

$`s=0.02`$ 时，两个分布只要相距 1（50 个标准差），JS 散度与 $`\log2\approx0.693`$ 的差就只有约 $`10^{-137}`$；相距 2 时的差和梯度已经小到双精度浮点数无法表示，计算机里就是 0。作为训练信号，它只说“不一样”，不说“差多远、往哪边走”。

### 5.2 两种损失各自的后果

Arjovsky 与 Bottou（2017）把后果分开讨论：

- **饱和损失：** 判别器越接近完美，生成器梯度越接近零（他们的定理 2.4）。这解释了一个早期就被观察到的现象：判别器训练得越好，生成器学得越差。
- **非饱和损失：** 权重 $`1-D\approx1`$ 不消失，但梯度的大小由 $`\nabla_xh`$ 决定，而完美判别器的 logit 在两个曲面之间可以任意陡。判别器稍有误差，梯度就大幅波动：定理 2.6 把判别器写成“最优判别器加噪声”，证明这时生成器的更新量服从期望与方差都不存在的 Cauchy 分布。

于是 GAN 训练需要小心维持平衡：判别器太弱，$`h`$ 不是好的密度比；判别器太强，生成器的梯度要么消失要么爆炸。

### 5.3 两条出路

**让分布重叠。** 给判别器的两路输入都加噪声，支撑就重叠了，JS 散度重新有梯度（Arjovsky & Bottou 2017 §3；Sønderby et al. 2016 的 instance noise）。这个想法在本书里会以更系统的形式出现两次：[04 章](04-score-langevin.md)用多个噪声级的加噪数据定义处处有意义的 score；[16 章](16-distribution-matching.md)的对抗蒸馏把判别器放在加噪样本或加噪特征上（前沿，2023–2024 年）。

**换一个度量。** 找一个在支撑不相交时仍随距离连续变化的量。上图右的 Wasserstein 距离就是，这是下一节。

**推导起点：** 支撑不相交 ⇒ 在 $`p`$ 的支撑上 $`m=\tfrac12p`$ ⇒ $`D_{\mathrm{KL}}(p\Vert m)=\log2`$。

## 6. Wasserstein 距离与 Lipschitz 约束

### 6.1 定义：搬运质量的最小代价

把 $`p`$ 看成一堆土，$`q`$ 看成要填的坑。一个搬运方案是联合分布 $`\pi(x,y)`$：从 $`x`$ 处取土运到 $`y`$ 处，要求两个边缘分别是 $`p`$ 和 $`q`$（这样的 $`\pi`$ 叫**耦合**，全体记作 $`\Pi(p,q)`$）。**Wasserstein-1 距离**是最省的方案的平均搬运距离：

```math
W_1(p,q)=\inf_{\pi\in\Pi(p,q)}\mathbb E_{(x,y)\sim\pi}\big[\Vert x-y\Vert\big].
```

$`\inf`$（下确界）在这里读作“最小值”，下一小节的 $`\sup`$（上确界）读作“最大值”。

**手算例子。** $`p`$ 在 0 和 4 各放一半质量，$`q`$ 在 1 和 5 各放一半质量。方案一：$`0\to1`$，$`4\to5`$，平均搬运距离是 $`\tfrac12(1+1)=1`$。方案二：$`0\to5`$，$`4\to1`$，平均是 $`\tfrac12(5+3)=4`$。两个方案都是合法的耦合，也可以按比例混用，最省的是方案一，$`W_1=1`$。

这与 [07 章](07-flow-matching.md) §7 的最优传输是同一个问题（那里的代价是 $`\Vert x-y\Vert^2`$）。

**高斯的例子。** $`p=\mathcal N(0,s^2)`$，$`q=\mathcal N(\theta,s^2)`$。整体平移 $`y=x+\theta`$ 是一个耦合，代价是 $`\lvert\theta\rvert`$，所以 $`W_1\le\lvert\theta\rvert`$。反过来，要说明没有更省的方案。对任何耦合，由 Jensen 不等式（范数是凸函数，所以“先取范数再平均”不小于“先平均再取范数”），$`\mathbb E_\pi\Vert x-y\Vert\ge\Vert\mathbb E_\pi[x-y]\Vert=\lvert\theta\rvert`$。所以

```math
W_1(p,q)=\lvert\theta\rvert .
```

它与 $`s`$ 无关，$`s\to0`$ 变成两个点质量时仍然成立，对 $`\theta`$ 的梯度恒为 $`\pm1`$。JS 散度比较的是“同一个位置上两边各有多少质量”，位置对不上就一律判为最远；Wasserstein 距离比较的是“质量要挪多远”，用到了空间本身的几何。

### 6.2 Kantorovich–Rubinstein 对偶

定义里的 $`\inf`$ 是对所有耦合取的，高维下无法直接算。**Kantorovich–Rubinstein 对偶**把它换成一个对函数的优化，而函数正好可以用网络来表示：

```math
W_1(p,q)=\sup_{\Vert h\Vert_L\le1}\Big(\mathbb E_{x\sim p}\big[h(x)\big]-\mathbb E_{y\sim q}\big[h(y)\big]\Big),
```

其中 $`\Vert h\Vert_L\le1`$ 表示 $`h`$ 是 **1-Lipschitz** 的：对任意两点，$`\lvert h(x)-h(y)\rvert\le\Vert x-y\Vert`$。

直观上，$`h`$ 是一家运输公司的价目表：在 $`x`$ 处取走一单位土收费 $`h(x)`$，在 $`y`$ 处卸下时退还 $`h(y)`$，净收运费 $`h(x)-h(y)`$。Lipschitz 条件规定运费不能超过路程，否则客户宁可自己搬。对偶说的是：**这样定价能收到的最高总运费，等于最省的搬运成本。**

**证明右边不超过左边**只有一行。任取一个 1-Lipschitz 的 $`h`$ 和一个耦合 $`\pi`$。$`\pi`$ 的边缘是 $`p`$ 和 $`q`$，所以两个期望可以合并成 $`\pi`$ 下的一个期望，再用 Lipschitz 条件：

```math
\mathbb E_p[h(x)]-\mathbb E_q[h(y)]=\mathbb E_\pi\big[h(x)-h(y)\big]\le\mathbb E_\pi\big[\Vert x-y\Vert\big].
```

左边对 $`h`$ 取上确界、右边对 $`\pi`$ 取下确界，不等式仍成立。**反方向**（存在 $`h`$ 使等号成立）是线性规划强对偶的无穷维版本，证明见 Villani《Optimal Transport: Old and New》第 5 章（Kantorovich 对偶，代价取距离时就是这里的公式；WGAN 论文的式 2 也引自这本书）；本章只用结论。

**在手算例子上核对。** $`p`$ 在 0、4，$`q`$ 在 1、5。取 $`h(x)=-x`$，它是 1-Lipschitz 的。$`\mathbb E_ph=\tfrac12(0-4)=-2`$，$`\mathbb E_qh=\tfrac12(-1-5)=-3`$，差是 1，正好等于 $`W_1`$，上确界取到。

**为什么必须有 Lipschitz 约束。** 没有约束时，把 $`h`$ 乘以任意大的常数，两个期望之差跟着放大，上确界是无穷。Lipschitz 约束规定了 $`h`$ 的“量纲”：它的值每单位距离最多变化 1，所以 $`h`$ 在两点上的差永远不超过把质量从一点运到另一点的代价。约束放宽成 $`K`$-Lipschitz 时，上确界是 $`K\cdot W_1`$，只差一个常数，梯度方向不变。

### 6.3 WGAN：判别器变成 critic

把对偶式里的 $`h`$ 换成网络 $`h_\phi`$，$`p=p_{\mathrm{data}}`$，$`q=p_g`$，得到 WGAN 的目标：

```math
\min_\theta\ \max_{\phi:\ \Vert h_\phi\Vert_L\le1}\ \mathbb E_{x\sim p_{\mathrm{data}}}\big[h_\phi(x)\big]-\mathbb E_z\big[h_\phi(g_\theta(z))\big].
```

与 §2.2 的 GAN 逐项对比：

| | GAN | WGAN |
| --- | --- | --- |
| 判别器输出 | 概率 $`D=\sigma(h)`$ | 实数 $`h`$（称为 critic，不做分类） |
| 判别器损失 | 二分类对数似然 | 两边输出的均值之差 |
| 对判别器的约束 | 无 | 1-Lipschitz |
| 内层最大化估计的量 | $`2D_{\mathrm{JS}}-\log4`$ | $`W_1`$ |
| 生成器收到的逐样本梯度 | $`-(1-D)\nabla_xh`$ 或 $`-D\nabla_xh`$ | $`-\nabla_xh`$ |

生成器损失是 $`-\mathbb E_z[h_\phi(g_\theta(z))]`$。它对样本的梯度是 $`-\nabla_xh`$，前面没有 sigmoid 带来的权重，不存在饱和；而 Lipschitz 约束保证 $`\Vert\nabla_xh\Vert\le1`$，也不会爆炸。critic 可以放心地训练到接近最优，不必维持 §5.2 那种平衡，因此 WGAN 的 Algorithm 1 让 critic 每轮走 $`n_{\mathrm{critic}}=5`$ 步。附带的好处是 critic 的损失是 $`W_1`$ 的估计，会随样本质量改善而下降，可以当训练曲线看；GAN 的判别器损失没有这个性质。

![左：两个分开的一维分布上训练出的 GAN 判别器，是一个台阶，在数据和生成样本所在的位置都是平的。中：同样数据上训练出的 WGAN critic，梯度惩罚版本接近斜率为 −1 的直线，权重裁剪版本斜率在中间大、两侧小。右：生成器从每个位置的样本上收到的梯度大小（对数纵轴），饱和损失在生成样本处低于 1e-10，非饱和损失约为 23，梯度惩罚 critic 约为 1](../assets/book03-critic.png)

上图是数值实验：$`p_{\mathrm{data}}=\mathcal N(-1.5,0.3^2)`$，$`p_g=\mathcal N(1.5,0.3^2)`$，$`W_1=3`$，三个结构相同的 MLP 各训练 4000 步。

| | 生成样本中心 $`x=1.5`$ 处 | 估计的距离 $`\mathbb E_{p_{\mathrm{data}}}h-\mathbb E_{p_g}h`$ |
| --- | --- | --- |
| GAN 判别器 | $`D=1.6\times10^{-19}`$；饱和损失的梯度 $`3.6\times10^{-18}`$；非饱和损失的梯度 22.9 | —（logit 之差为 84，没有距离含义） |
| critic，梯度惩罚 $`\lambda=10`$ | 斜率 $`-1.16`$ | 3.48 |
| critic，权重裁剪 $`c=0.1`$ | 斜率 $`-0.61`$（全域最大 1.74） | 3.58 |

GAN 判别器的 logit 之差随训练不断增大，生成器从非饱和损失得到的梯度大小取决于判别器恰好训练到了哪一步。梯度惩罚 critic 的斜率接近 1，估计的距离接近真值 3；惩罚是软约束，斜率略高于 1，估计值相应偏大。权重裁剪估计的是 $`K\cdot W_1`$，$`K`$ 随 $`c`$ 和网络结构变化，这里与 3 接近是因为 $`c=0.1`$ 恰好让 $`K`$ 接近 1。

### 6.4 怎样实现 Lipschitz 约束

**权重裁剪（WGAN）。** 每次更新后把 critic 的所有权重截断到 $`[-c,c]`$。原理：一个线性层 $`x\mapsto Wx`$ 的 Lipschitz 常数是 $`W`$ 的最大奇异值，权重有界则它有界；ReLU 是 1-Lipschitz 的；Lipschitz 函数的复合仍是 Lipschitz 的，常数相乘。所以整个网络是 $`K`$-Lipschitz 的，$`K`$ 由 $`c`$ 和结构决定，目标变成 $`K\cdot W_1`$。

问题在于这个约束太粗：它限制的是参数，而我们想限制的是函数。各层的放大倍数会相乘：每层 0.5 倍，十层后只剩约千分之一；每层 2 倍，十层后约一千倍。所以 $`c`$ 小了梯度消失，$`c`$ 大了梯度爆炸，合适的区间很窄；裁剪后的 critic 还倾向于只表示很简单的函数（WGAN-GP §3.1、§3.2 的实验）。WGAN 原文自己的评价是“a clearly terrible way to enforce a Lipschitz constraint”。

**梯度惩罚（WGAN-GP）。** 可微函数是 1-Lipschitz 的，当且仅当处处 $`\Vert\nabla_xh\Vert\le1`$（一个方向由导数的定义得到，另一个方向沿线段积分 $`\nabla h`$ 得到）。所以可以直接约束梯度。更进一步，最优 critic 在特定位置的梯度范数**恰好等于 1**：

> 设 $`\pi^*`$ 是最优耦合，$`h^*`$ 是最优 critic（可微）。对 $`\pi^*`$ 下的一对 $`(x,y)`$，连接它们的线段上每一点 $`x_s=(1-s)y+sx`$ 都有 $`\nabla h^*(x_s)=(x-y)/\Vert x-y\Vert`$。

放到手算例子里看：数据点 $`x=0`$ 配生成点 $`y=1`$，$`(x-y)/\Vert x-y\Vert=-1`$，正是 $`h^*(x)=-x`$ 的斜率。

**推导。** §6.2 证明里的不等式对每一对 $`(x,y)`$ 都是 $`h(x)-h(y)\le\Vert x-y\Vert`$；在最优处两边的平均相等，每一对就都得取等号。所以对 $`\pi^*`$ 下几乎所有的 $`(x,y)`$ 有 $`h^*(x)-h^*(y)=\Vert x-y\Vert`$。把这个差沿线段拆成两段：

```math
h^*(x)-h^*(y)=\big[h^*(x)-h^*(x_s)\big]+\big[h^*(x_s)-h^*(y)\big]\le\Vert x-x_s\Vert+\Vert x_s-y\Vert=\Vert x-y\Vert .
```

中间的不等号是对两段分别用 Lipschitz 条件，最后的等号是因为 $`x_s`$ 在线段上。整条链两端相等，所以两段都取等号：$`h^*`$ 沿线段以恰好为 1 的速率上升。记单位方向 $`e=(x-y)/\Vert x-y\Vert`$，方向导数 $`e^{\top}\nabla h^*=1`$。由 Cauchy–Schwarz 不等式，$`1=e^{\top}\nabla h^*\le\Vert\nabla h^*\Vert\le1`$，处处取等号，梯度只能是 $`e`$ 本身。这是 WGAN-GP 的命题 1。

直觉：最优 critic 沿着每一条“搬运路线”以最大允许的斜率变化，这样才能把搬运距离完整地记到 $`h`$ 的差里。WGAN-GP 据此把约束换成一项惩罚，在真假样本连线上的随机点处把梯度范数拉向 1：

```math
L_{\mathrm{critic}}=\mathbb E_z\big[h_\phi(g_\theta(z))\big]-\mathbb E_{x\sim p_{\mathrm{data}}}\big[h_\phi(x)\big]+\lambda\,\mathbb E_{\hat x}\Big[\big(\Vert\nabla_{\hat x}h_\phi(\hat x)\Vert-1\big)^2\Big],
```

其中 $`\hat x=\varepsilon x+(1-\varepsilon)\,g_\theta(z)`$，$`\varepsilon\sim U[0,1]`$，论文取 $`\lambda=10`$。真假样本是随机配对的，不是最优耦合，所以这是一个启发式的取点方式。

```python
x, x_fake = ring(256), g(torch.randn(256, 2)).detach()        # x ~ p_data，g(z) ~ p_g
eps = torch.rand(256, 1)                                      # ε ~ U[0, 1]
x_hat = (eps * x + (1 - eps) * x_fake).requires_grad_(True)   # x̂ = ε x + (1 - ε) g(z)
grad, = torch.autograd.grad(h(x_hat).sum(), x_hat, create_graph=True)   # ∇_x̂ h(x̂)，保留计算图
penalty = ((grad.norm(dim=1) - 1) ** 2).mean()                # (‖∇h‖ - 1)²
loss_h = h(x_fake).mean() - h(x).mean() + 10 * penalty        # L_critic，λ = 10
loss_g = -h(g(torch.randn(256, 2))).mean()                    # 生成器：-E h(g(z))
```

`create_graph=True` 是必须的：惩罚项是梯度的函数，对它再求导需要二阶信息。惩罚是对每个样本单独定义的，所以 critic 里不能用 batch normalization（它让一个样本的输出依赖同批的其他样本），WGAN-GP 改用 layer normalization。

**谱归一化（SN-GAN，Miyato et al. 2018）。** 每次前向时把每层权重除以它的最大奇异值（用幂迭代估计），每一层都是 1-Lipschitz 的，整个网络也是。不需要二阶导数，成本低，是 BigGAN 等后续模型的默认选择。

**Hinge 损失。** BigGAN 搭配谱归一化使用的损失（Lim & Ye 2017）：判别器最小化 $`\mathbb E_{p_{\mathrm{data}}}[\max(0,1-h(x))]+\mathbb E_z[\max(0,1+h(g_\theta(z)))]`$，生成器最小化 $`-\mathbb E_z[h(g_\theta(z))]`$。生成器一侧与 WGAN 相同，逐样本梯度是 $`-\nabla_xh`$，没有 sigmoid 权重；判别器一侧只推那些还没被分开到间隔 1 以外的样本，$`h`$ 不会无限增大。11 章的 tokenizer 判别器与 16 章的对抗蒸馏多用这个形式。

**R1 惩罚（Mescheder et al. 2018）。** 只在真实数据上惩罚 logit 的梯度 $`\tfrac\gamma2\mathbb E_{p_{\mathrm{data}}}\Vert\nabla_xh(x)\Vert^2`$（论文里的 $`D`$ 指 sigmoid 之前的输出，即本章的 $`h`$），把梯度拉向 0 而不是 1。它与原始的非饱和损失搭配，目的是让判别器在数据流形上平坦，从而让博弈在平衡点附近收敛。StyleGAN 系列用的是这个组合，而不是 Wasserstein 损失。

两项大规模对比实验给这条线做了小结。Lucic et al.（2018）在充分调参后没有发现哪一种损失稳定地胜过原始的非饱和损失；Kurach et al.（2019）比较损失、正则与归一化的组合，结论是非饱和损失在各数据集和超参数下已足够稳定，谱归一化能提升质量，建议把“非饱和损失 + 谱归一化”作为默认起点。也就是说，**损失函数的具体形式不那么重要，对判别器做某种梯度或 Lipschitz 正则才重要。** Wasserstein 距离留下的主要遗产是这个认识，以及“判别器的梯度场是生成器唯一的信息来源，要让它处处有用”这个视角。

**推导起点：** 任取 1-Lipschitz 的 $`h`$ 与耦合 $`\pi`$，$`\mathbb E_p h-\mathbb E_q h=\mathbb E_\pi[h(x)-h(y)]\le\mathbb E_\pi\Vert x-y\Vert`$。

## 7. 模式崩溃

**现象。** 生成器只产生数据的一部分模式：极端情况下所有 $`z`$ 映到几乎同一个 $`x`$（原论文 §6 称为 Helvetica scenario），温和的情况下丢掉若干模式（mode dropping）。§2.3 的代码在八个模式里丢了两个。

### 7.1 机制一：$`\min\max`$ 被做成了 $`\max\min`$

§3 的分析假定次序是 $`\min_\theta\max_\phi`$：判别器先针对当前生成器调到最优，生成器再动。这时生成器要骗过一个完全适应它的对手，只能匹配整个分布。

把次序反过来，看 $`\max_\phi\min_\theta`$：判别器先固定，生成器针对它调到最优。生成器的损失是 $`\mathbb E_z[\rho(h(g_\theta(z)))]`$，其中 $`\rho`$ 是减函数：饱和损失 $`\rho(h)=\log(1-\sigma(h))`$、非饱和损失 $`\rho(h)=-\log\sigma(h)`$、WGAN 与 hinge 的 $`\rho(h)=-h`$ 都是。每个 $`z`$ 对损失的贡献可以独立地降到最低，方法是把 $`g_\theta(z)`$ 放到 $`h`$ 最大的那个点上：

```math
g^{\mathrm{best}}(z)=\mathop{\mathrm{arg\,max}}\nolimits_xh(x)\qquad\text{对所有 }z .
```

**手算例子。** 数据有 A、B 两个等权模式，相距 1；critic 固定为 $`h(\mathrm A)=2`$、$`h(\mathrm B)=1`$，损失是 $`-\mathbb E[h]`$。全部生成 A 得 $`-2`$，A、B 各一半得 $`-1.5`$，所以生成器选择只生成 A。换回先 $`\max`$ 的次序：critic 针对每个生成器重新调到最优，损失变成 $`W_1`$。只生成 A 时要把一半质量搬到 B，$`W_1=0.5`$；各一半时 $`W_1=0`$，生成器选择全覆盖。同一个损失，次序不同，答案相反。

**对一个固定的判别器，生成器的最优回应是把全部质量放在一个点上。** 损失里没有任何一项奖励多样性：它只问“每个生成样本看起来真不真”，不问“生成样本合起来像不像数据分布”。多样性的压力完全来自判别器的**更新**：判别器发现某个点上生成样本太多，降低那里的 $`h`$，生成器才被迫离开。

交替梯度更新介于两种次序之间。生成器相对判别器走得越快，越接近 $`\max\min`$，于是出现循环：生成器坍到判别器当前最高的点 → 判别器学会压低这个点 → 最高点换到另一个模式 → 生成器追过去。

![上排：生成器每轮走 5 步时第 1000 到 5000 步的生成样本，每一幅里样本都挤成一小团，这一团在五个时刻位于环上五个不同的位置；底色是判别器输出，样本所在处颜色浅，远处颜色深。下排：生成器与判别器各走 1 步时的生成样本，分布在八个模式上，模式之间有少量连线。右：三种设置各 3 个种子的覆盖模式数随训练的变化，生成器领先的设置长时间在 0 和 1 之间跳动，其中两个种子在约 2000 步和 3000 步后升到 6 至 8 个，另一个种子始终没有恢复；均衡设置稳定在 7 到 8 个；WGAN-GP 稳定在 8 个](../assets/book03-mode-collapse.png)

上图是八高斯环上的实验，三种设置各跑 3 个种子，6000 步：

| 设置 | 最后 1000 步平均覆盖的模式数（3 个种子） | 落在模式内的样本比例 |
| --- | --- | --- |
| 非饱和 GAN，生成器每轮走 5 步 | 6.0、0.4、6.3 | 0.94、0.40、0.89 |
| 非饱和 GAN，两边各走 1 步 | 7.0、8.0、8.0 | 0.95、0.96、0.98 |
| WGAN-GP，critic 每轮走 5 步 | 8.0、8.0、8.0 | 0.78、0.77、0.79 |

上排画的是种子 1：样本始终挤成一团，这一团在不同时刻出现在环上不同的位置，底色显示判别器正在压低它脚下的输出、抬高别处，循环持续了 6000 步。另外两个种子崩溃了两三千步后才展开，最后仍缺两个模式。让判别器跟得上（下排）基本消除了崩溃。WGAN-GP 的三个种子都覆盖了全部模式，但落在模式内的样本比例较低：它的样本更分散，模式之间有连线。**覆盖与锐利之间的取舍**在这张表里已经出现，14 章用 precision 和 recall 分别度量这两头。

这个实验也解释了一条经验法则：让判别器学得比生成器快（更大的学习率，或每轮多走几步；Heusel et al. 2017 的 TTUR）。

### 7.2 机制二：梯度是局部的

即使判别器是最优的，生成器的每个样本也只沿着自己所在位置的 $`\nabla_xh`$ 移动。由 §3.1，最优 logit 是 $`h^*=\log p_{\mathrm{data}}-\log p_g`$，所以

```math
\nabla_xh^*(x)=\nabla_x\log p_{\mathrm{data}}(x)-\nabla_x\log p_g(x).
```

**最优判别器 logit 的梯度是两个 score 之差，数据的 score 减去生成分布的 score。** 生成样本沿 $`+\nabla_xh^*`$ 移动（§4.1）：顺着数据的 score 走向数据密度高的地方，同时逆着自己分布的 score 离开生成样本扎堆的地方。

例如 $`p_{\mathrm{data}}=\mathcal N(0,1)`$，$`p_g=\mathcal N(2,1)`$，看位于 $`x=3`$ 的生成样本。单位方差高斯的 score 是“均值减位置”：数据的 score 是 $`-3`$（往左走向数据），生成分布的 score 是 $`2-3=-1`$，差是 $`-3-(-1)=-2`$。样本往左走，步幅恰好是两个中心的距离。

这个差对应一个具体的散度。下面说明：沿它移动样本，就是在减小反向 KL。把反向 KL 写成对 $`z`$ 的期望，$`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})=\mathbb E_z\big[\log p_g(g_\theta(z))-\log p_{\mathrm{data}}(g_\theta(z))\big]`$，对 $`\theta`$ 求导。$`\theta`$ 出现在两处：样本位置 $`x=g_\theta(z)`$，以及密度 $`p_g`$ 本身。后一处的贡献是 $`\mathbb E_{x\sim p_g}[\nabla_\theta\log p_g(x)]=\int p_g\,\tfrac{\nabla_\theta p_g}{p_g}\,\mathrm dx=\nabla_\theta\int p_g\,\mathrm dx=0`$，因为总概率恒为 1。只剩前一处的链式法则：

```math
\nabla_\theta D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})=\mathbb E_z\Big[J_\theta(z)^{\top}\big(\nabla_x\log p_g(x)-\nabla_x\log p_{\mathrm{data}}(x)\big)\Big]=-\mathbb E_z\Big[J_\theta(z)^{\top}\nabla_xh^*(x)\Big],\qquad x=g_\theta(z).
```

所以**让每个生成样本沿 $`\nabla_xh^*=\nabla_x\log p_{\mathrm{data}}-\nabla_x\log p_g`$ 走、权重为 1，就是对反向 KL 做梯度下降。**

这与 §4 对得上。饱和损失给这个方向乘权重 $`D`$，它的梯度是 $`\nabla2D_{\mathrm{JS}}`$；非饱和损失乘 $`1-D`$，它的梯度是 $`\nabla(D_{\mathrm{KL}}-2D_{\mathrm{JS}})`$。两者相加，权重是 1，JS 项抵消，剩下 $`\nabla D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})`$。§4.2 的例子里 $`-\mathbb E_z[\nabla_xh^*]=\theta`$，正是 $`D_{\mathrm{KL}}=\theta^2/2`$ 的导数。

两个 score 是 04 章的主角。16 章的分布匹配蒸馏（DMD）不训练判别器来得到 $`\nabla_xh^*`$，而是用两个扩散模型分别估计 $`\nabla_x\log p_{\mathrm{data}}`$ 与 $`\nabla_x\log p_g`$（都在加噪后的分布上），把上式右端直接当作生成器的梯度。

这个表达式同时说明了局限。一个被漏掉的模式在远处，那里 $`h^*`$ 很高，但生成样本感受到的只是脚下的斜率。在模式之间的空白区域，$`p_{\mathrm{data}}\approx0`$，判别器在那里没有见过真实样本，$`\nabla_x\log p_{\mathrm{data}}`$ 的估计没有依据。信息传不到需要它的地方。04 章会在 score 模型上遇到同一个问题（低密度区的 score 学不准），并用多个噪声级解决。

### 7.3 机制三：目标本身不罚丢模式

§4.3 已经看到非饱和损失的主导项是 $`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})`$。设数据是 $`K`$ 个等权、互不重叠的模式，生成器精确复现其中 $`k`$ 个、其余的完全不生成。（这里 $`K`$、$`k`$ 是模式数，与 §6 的 Lipschitz 常数、§2.2 的判别器步数无关。）在保留的模式上 $`p_g=(K/k)\,p_{\mathrm{data}}`$，对数比是常数 $`\log(K/k)`$，它在 $`p_g`$ 下的期望就是自己；反方向上，丢掉的模式处 $`p_{\mathrm{data}}>0`$ 而 $`p_g=0`$，对数比是无穷大。所以

```math
D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})=\log\frac Kk,\qquad D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_g)=\infty\ \ (k\lt K).
```

$`K=8`$、$`k=1`$ 时前者是 $`\log8\approx2.08`$，一个有限的数；最大似然的 KL 是无穷大。JS 散度同样有限（练习 2 算出 $`k=1`$ 时为 0.497，低于完全不重叠时的 0.693）。在这些目标下，只生成一个真实的模式比生成一堆不像数据的东西得分更高。

### 7.4 对策

| 对策 | 针对哪个机制 | 做法 |
| --- | --- | --- |
| 让判别器跟上（TTUR、多步判别器） | 一 | 更接近 $`\min\max`$ 的次序 |
| Unrolled GAN（Metz et al. 2017） | 一 | 生成器更新时预演判别器接下来几步的反应 |
| Minibatch discrimination / minibatch 标准差（Salimans et al. 2016；ProGAN） | 一 | 让判别器看到一整批样本的统计量，直接察觉“样本都一样” |
| Wasserstein 损失、梯度惩罚 | 二 | 让远处的生成样本也收到指向数据的梯度 |
| 条件生成（类别、文本） | 三 | 每个条件下的分布模式更少，丢模式的空间更小 |
| 加一个覆盖所有样本的锚（重建损失、教师模型） | 三 | 见 §9 |

这些对策缓解了问题，没有根除。用 precision（生成样本有多少像真的）和 recall（真实样本有多少被覆盖到）来看：ImageNet $`256^2`$ 上 BigGAN-deep 的 precision 是 0.87、recall 是 0.28，同一张表里扩散模型 ADM 是 0.69 与 0.63，加分类器引导后是 0.82 与 0.52（Dhariwal & Nichol 2021 表 5；$`128^2`$ 与 $`512^2`$ 上 recall 的差距相同）。该文引言据 VQ-VAE-2 等工作指出，GAN 捕捉到的多样性低于同期的似然模型。覆盖上的差距是 2021 年之后扩散模型取代 GAN 的一个主要原因（§9）。

**推导起点：** 固定 $`h`$，逐个 $`z`$ 最小化 $`\rho(h(g(z)))`$。

## 8. 从理论到能用的 GAN

§3–§7 的分析没有告诉我们怎样在 $`1024^2`$ 的图像上把 GAN 训练出来。2015–2020 年的进展主要来自架构与正则，按“解决了什么”读这条线：

**能训起来：DCGAN（2015）。** 全卷积的生成器与判别器、batch normalization、生成器用 ReLU 而判别器用 LeakyReLU。这组经验规则让 GAN 第一次稳定地生成 $`64^2`$ 图像。

**分辨率：ProGAN（2017）。** 高分辨率下 §5 的问题更严重：维数越高，两个分布的支撑越容易分开，判别器越容易完美。ProGAN 从 $`4^2`$ 开始训练，逐步加层到 $`1024^2`$，低分辨率阶段两个分布重叠得多。它还引入了 minibatch 标准差。

**规模与类别条件：BigGAN（2018）。** 在 ImageNet 上用谱归一化、大 batch、类别条件做到当时最好的结果，并提出**截断技巧**（truncation trick）：采样时把 $`z`$ 限制在靠近原点的范围，用多样性换质量。这是“保真度–多样性旋钮”的第一个版本，10 章的 classifier-free guidance 是它在扩散模型里的对应物。

**解耦的潜空间：StyleGAN（2018）与 StyleGAN2（2019）。** StyleGAN 不把 $`z`$ 直接送进卷积网络，而是先用一个 MLP（mapping network）映到中间潜空间 $`w`$，再用 $`w`$ 调制每一层的特征统计量；每层另外注入逐像素噪声来生成随机细节。$`w`$ 空间比 $`z`$ 空间更线性，沿某个方向移动对应语义属性的连续变化。StyleGAN2 修掉了三个问题：

- 用**权重解调**（weight demodulation，论文 §2.2 式 1–3）代替 AdaIN（先把每个特征通道归一化，再按 $`w`$ 给出的均值和方差缩放），消除水滴状伪影。做法是把“按风格缩放特征”改写成“按风格缩放卷积权重，再把权重归一化”。
- 用**路径长度正则**（§3.2 式 4）让 $`w\mapsto x`$ 的 Jacobian 接近各向同性，潜空间里走同样的距离，图像变化的幅度也相同。
- 去掉渐进式训练（§4），改用跳连生成器与残差判别器。

损失是非饱和损失加 R1 惩罚（§6.4），R1 每 16 步算一次（lazy regularization，§3.1）。FFHQ 人脸 $`1024^2`$ 上的 FID（生成与真实图像在特征空间里的距离，越低越好，[14 章](14-evaluation.md)）从 StyleGAN 的 4.40 降到 2.84（论文表 1）。StyleGAN2 是 GAN 在单一类别数据上的高点。

**与神经场的交汇（前沿，2021 年）。** StyleGAN3 把生成器的每一层都当作连续信号的离散采样来设计，按采样定理处理上采样与非线性，使细节随物体而不是随像素网格移动，这与 INR 领域处理混叠的思路相同。3D-aware GAN（π-GAN、EG3D）让生成器输出一个神经场（EG3D 用 tri-plane 表示），渲染成图像后再交给二维判别器。**对抗损失只要求“渲染出来的图像的分布”对得上，所以只用无姿态标注的二维图像集合就能学到三维分布。** 这个性质在 [20 章](20-3d-representations.md)和 [23 章](23-native-3d-4d.md)还会用到。

**大规模、多样数据（前沿，2022–2023 年）。** StyleGAN-XL（2022）把 StyleGAN3 扩展到 ImageNet，靠的是在预训练特征空间里做判别（Projected GAN）和重新启用渐进式训练，做到 $`1024^2`$。GigaGAN（2023）把 GAN 扩展到文生图：生成一张 $`512^2`$ 的图 0.13 秒，并保留了可插值、可风格混合的潜空间。两篇论文证明 GAN 可以放大，同时也显示了代价：需要大量专门的稳定化设计，而同期的扩散模型用一个回归损失就能训练。

## 9. 扩散时代的 GAN：从模型变成损失

### 9.1 为什么主角换了

2021 年 Dhariwal 与 Nichol 的《Diffusion Models Beat GANs on Image Synthesis》在 ImageNet 上用扩散模型超过了 BigGAN。把两类模型放回主线图里比较：

| | GAN | 扩散 / flow（04–09 章） |
| --- | --- | --- |
| 运输 | 一步，$`x=g_\theta(z)`$ | 沿概率路径走许多步 |
| 训练信号 | 另一个同时在训练的网络 | 固定的回归目标（去噪、速度） |
| 优化问题 | 鞍点（博弈） | 最小化 |
| 覆盖 | 目标不罚丢模式（§7.3） | 源自似然下界，漏掉数据要付代价 |
| 采样成本 | 一次前向 | 几十到上千次前向 |
| 条件与规模 | 每扩大一次都要重新稳定化 | 换条件、加规模基本不改训练方式 |

扩散模型把“一步学会整个运输”换成“每一小步学一个去噪回归”，用采样成本换来了稳定的训练和完整的覆盖。GAN 留下的优势是两条：**一步生成**和**锐利**。此后对抗训练主要以损失项的形式出现在两个地方，两处都正好需要这两条优势。

### 9.2 用途一：tokenizer 的解码器

[11 章](11-latent-tokenizers.md)的潜空间模型先训练一个自编码器，把图像压缩到潜变量再解码回来（11 章把这个潜变量写作 $`z`$；本章的 $`z`$ 已经是生成器的输入，这里改写 $`c`$）。压缩是有损的：给定 $`c`$，原图 $`x`$ 的细节有多种可能。[02 章 §2.7](02-likelihood-models.md#27-vae-的设计取舍) 已经指出，平方误差下解码器的最优输出是条件均值 $`\mathbb E[x\mid c]`$，所有可能的细节被平均，结果是模糊的。

![左：数据在一个圆上，条件是横坐标，解码器只用 MSE 训练时输出全部落在水平直径上，是上下两个可能位置的平均，不在数据上。右：加上对抗损失后，输出落在下半圆上，每个横坐标选定了一个位置，在数据上；MSE 从 1.99 升到 3.92](../assets/book03-regression-vs-adversarial.png)

上图是这件事的最小版本。数据在半径 2 的圆上，条件 $`c=x_1`$ 丢掉了 $`x_2`$ 的符号，解码器要补出 $`x_2`$。给定 $`c`$，$`x_2`$ 有上下两个等可能的取值：

取 $`c=0`$ 手算：$`x_2=\pm2`$ 各一半。输出平均值 0，误差恒为 $`2^2=4`$；固定输出 $`-2`$，误差一半是 0、一半是 $`4^2=16`$，平均 8，恰好两倍。对所有 $`c`$ 平均就是图中的两个数字：

- **只用 MSE：** 解码器输出两个取值的平均 $`x_2=0`$。重建落在直径上，离数据的平均距离 0.72。MSE 为 1.99（理论值 $`\mathbb E[x_2^2]=2`$）。
- **MSE + 0.5 × 对抗损失：** 判别器认得出“不在圆上”的点，解码器被推回圆上，为每个 $`c`$ 选定一个分支。离数据的平均距离 0.03。MSE 升到 3.92（理论值 4：一半的样本选错分支，误差是 $`(2x_2)^2`$）。

MSE 翻倍而输出落回了数据上。失真最小的重建不在数据分布里，落在数据分布里的重建失真更大，这个矛盾叫 **perception–distortion tradeoff**（Blau & Michaeli 2018）。Tokenizer 需要的是后者：下游的生成模型只负责产生 $`c`$，解码出的图像必须是锐利的。

VQGAN（Esser et al. 2021）的做法成了标准配方：重建损失换成感知损失（在预训练网络的特征空间里比较），再加一个 patch 判别器的对抗项（论文 §3.1 式 5、6），对抗项的权重按两项损失在解码器最后一层的梯度范数之比自动设定（式 7）。Stable Diffusion 的 VAE 沿用了这个配方。

对抗损失在这里很好训练，原因正是 §7 的反面：**重建损失是一个锚。** 凡是 $`c`$ 里保留下来的信息，都必须在输出里对得上，解码器无法把不同的输入都画成同一张图。锚管不到的是 $`c`$ 已经丢掉的信息：上图右只剩下半圆，正负号仍然塌到了一个分支上。实际 tokenizer 丢掉的主要是高频纹理，选定一种逼真的纹理就够用。判别器只负责局部纹理的真实性，任务也比判断整张图容易。

### 9.3 用途二：把多步模型蒸馏成一步

[15 章](15-trajectory-distillation.md)和 [16 章](16-distribution-matching.md)要把需要几十步的扩散模型压到一至四步。一步学生模型 $`g_\theta:\epsilon\mapsto x`$ 就是一个 GAN 生成器，问题回到了本章开头，只是现在多了一个训练好的教师。

- 只用回归损失让学生拟合教师的输出，学生在少步时输出模糊，原因与 §9.2 相同。
- **Adversarial Diffusion Distillation（ADD，2023）** 给学生加上判别器损失来保证一步输出的锐利度，同时保留来自教师的 score 蒸馏损失作为锚。
- **DMD（2023）与 DMD2（2024）** 用 §7.2 的 score 之差 $`\nabla\log p_{\mathrm{data}}-\nabla\log p_g`$ 直接更新学生，即最小化一个近似的反向 KL：教师提供 $`\nabla\log p_{\mathrm{data}}`$ 的估计，另一个在线训练的扩散模型提供 $`\nabla\log p_g`$ 的估计；DMD 另加一项回归损失稳定大尺度结构。DMD2 去掉了回归项，加回一个判别器损失让学生能从真实数据中学习。

教师在这里的角色与重建损失相同：它提供覆盖全分布的信号，对抗项只管锐利。

### 9.4 一句话的规律

单独使用的对抗损失要同时负责“像不像数据”和“全不全”，后者是它的弱项。**与一个能保证覆盖的损失搭配**时，它只需要负责前者，这是它在 2021 年之后的标准用法。反方向的融合也存在：Denoising Diffusion GAN（Xiao et al. 2021）让每个去噪步由一个条件 GAN 完成，从而用很少的大步走完扩散路径。

## 10. 论文谱系与阅读指引

### 10.1 谱系

| 时间 | 论文 | 分级 | 面对的问题 | 关键想法 | 关键公式（本章记号） | 留下的问题 |
| --- | --- | --- | --- | --- | --- | --- |
| 2014-06 | Goodfellow et al., *Generative Adversarial Nets*（[1406.2661](https://arxiv.org/abs/1406.2661)） | 必读 | 似然模型要么采样慢、要么结构受限、要么只有下界 | 生成器与判别器的博弈；只需采样与反向传播 | $`\min_\theta\max_\phi V`$；$`D^*=\tfrac{p_{\mathrm{data}}}{p_{\mathrm{data}}+p_g}`$；$`-\log4+2D_{\mathrm{JS}}`$ | 训练不稳定；模式崩溃；没有评价指标 |
| 2015-11 | Radford, Metz, Chintala, *DCGAN*（[1511.06434](https://arxiv.org/abs/1511.06434)） | 了解 | 卷积 GAN 训不起来 | 一组架构规则 | — | 分辨率；稳定性仍靠经验 |
| 2016-06 | Salimans et al., *Improved Techniques for Training GANs*（[1606.03498](https://arxiv.org/abs/1606.03498)） | 了解 | 模式崩溃；无评价指标 | minibatch discrimination；Inception Score | — | 指标的缺陷（14 章） |
| 2017-01 | Arjovsky, Bottou, *Towards Principled Methods for Training GANs*（[1701.04862](https://arxiv.org/abs/1701.04862)） | 应读 | 为什么判别器越好生成器越差 | 低维支撑 ⇒ 完美判别器；两种损失各自的失效方式 | $`\nabla L_G^{\mathrm{ns}}=\nabla[D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})-2D_{\mathrm{JS}}]`$ | 该换成什么度量 |
| 2017-01 | Arjovsky, Chintala, Bottou, *Wasserstein GAN*（[1701.07875](https://arxiv.org/abs/1701.07875)） | 应读 | JS 在支撑不相交时无梯度 | 用 $`W_1`$；KR 对偶；critic；权重裁剪 | $`\max_{\Vert h\Vert_L\le1}\mathbb E_{p_{\mathrm{data}}}h-\mathbb E_{p_g}h`$ | 权重裁剪太粗 |
| 2017-03 | Gulrajani et al., *Improved Training of Wasserstein GANs*（[1704.00028](https://arxiv.org/abs/1704.00028)） | 应读 | 裁剪导致容量浪费与梯度问题 | 最优 critic 沿耦合连线梯度范数为 1 ⇒ 梯度惩罚 | $`\lambda\,\mathbb E_{\hat x}(\Vert\nabla h(\hat x)\Vert-1)^2`$ | 二阶导数的成本；取点是启发式的 |
| 2017-06 | Heusel et al., *TTUR*（[1706.08500](https://arxiv.org/abs/1706.08500)） | 了解 | 交替更新的收敛性；评价 | 判别器用更大的学习率；提出 FID | — | — |
| 2017-10 | Karras et al., *ProGAN*（[1710.10196](https://arxiv.org/abs/1710.10196)） | 了解 | 高分辨率 | 渐进式加层；minibatch 标准差 | — | 渐进式训练的伪影 |
| 2018-01 | Mescheder, Geiger, Nowozin, *Which Training Methods for GANs do actually Converge?*（[1801.04406](https://arxiv.org/abs/1801.04406)） | 了解 | 哪些正则让博弈局部收敛 | R1 惩罚 | $`\tfrac\gamma2\mathbb E_{p_{\mathrm{data}}}\Vert\nabla_xh\Vert^2`$ | — |
| 2018-02 | Miyato et al., *Spectral Normalization*（[1802.05957](https://arxiv.org/abs/1802.05957)） | 了解 | 廉价的 Lipschitz 约束 | 每层权重除以最大奇异值 | — | — |
| 2018-09 | Brock, Donahue, Simonyan, *BigGAN*（[1809.11096](https://arxiv.org/abs/1809.11096)） | 了解 | ImageNet 规模 | 大 batch、谱归一化、hinge 损失、截断技巧 | — | recall 低（§7.4） |
| 2018-12 | Karras, Laine, Aila, *StyleGAN*（[1812.04948](https://arxiv.org/abs/1812.04948)） | 了解 | 潜空间纠缠 | mapping network；逐层风格调制 | — | 水滴伪影 |
| 2019-12 | Karras et al., *StyleGAN2*（[1912.04958](https://arxiv.org/abs/1912.04958)） | 应读 | StyleGAN 的伪影 | 权重解调；路径长度正则；去掉渐进式训练 | 论文式 (1)–(4) | 多样、大规模数据 |
| 2020-12 | Esser, Rombach, Ommer, *VQGAN*（[2012.09841](https://arxiv.org/abs/2012.09841)） | 应读（11 章必读） | 自编码器重建模糊 | 感知损失 + patch 对抗损失 + 自适应权重 | 论文式 (5)–(7) | — |
| 2021-05 | Dhariwal, Nichol, *Diffusion Models Beat GANs*（[2105.05233](https://arxiv.org/abs/2105.05233)） | 了解（10 章必读） | 扩散模型质量不及 GAN | 架构改进 + classifier guidance | — | 采样慢 |
| 2022-02 | Sauer, Schwarz, Geiger, *StyleGAN-XL*（[2202.00273](https://arxiv.org/abs/2202.00273)） | 了解 | StyleGAN 在 ImageNet 上失效 | 预训练特征空间判别 + 渐进式训练 | — | 文本条件 |
| 2023-03 | Kang et al., *GigaGAN*（[2303.05511](https://arxiv.org/abs/2303.05511)） | 了解 | GAN 能否做文生图 | 可扩展的新架构；$`512^2`$ 图像 0.13 秒 | — | 训练难度仍高于扩散 |
| 2023-11 | Sauer et al., *ADD*（[2311.17042](https://arxiv.org/abs/2311.17042)） | 了解（16 章必读） | 少步扩散输出模糊 | score 蒸馏 + 对抗损失 | — | 见 16 章 |
| 2024-05 | Yin et al., *DMD2*（[2405.14867](https://arxiv.org/abs/2405.14867)） | 了解（16 章应读） | DMD 依赖回归损失 | score 之差 + 判别器 | — | 见 16 章 |

### 10.2 必读：GAN（1406.2661）

论文只有 9 页，理论部分 2 页，建议整篇读完。

**记号对照。**

| 论文 | 本章 |
| --- | --- |
| $`G(z;\theta_g)`$，$`p_z(z)`$ | $`g_\theta(z)`$，$`p_Z`$ |
| $`D(x;\theta_d)`$ | $`D_\phi(x)=\sigma(h_\phi(x))`$ |
| $`p_g`$，$`p_{\mathrm{data}}`$ | 相同 |
| $`V(G,D)`$，$`C(G)=\max_DV(G,D)`$ | $`V(\theta,\phi)`$，$`\max_DV`$ |
| $`k`$（每轮判别器步数） | 相同 |

**阅读顺序。**

1. **§3 Adversarial nets。** 式 (1) 是博弈的值函数。Algorithm 1 是交替更新，注意判别器做 $`k`$ 步、生成器做 1 步。图 1 的四幅小图画的正是本章 §3.1 的一维情形：判别器收敛到 $`D^*`$，最后变成常数 $`\tfrac12`$。式 (1) 之后的一段提出把生成器目标换成最大化 $`\log D(G(z))`$，理由是早期梯度饱和，对应本章 §4；论文没有给推导，本章 §4.1 补上了。
2. **§4.1 Global Optimality。** 命题 1 与式 (2) 是最优判别器，证明里的式 (3) 是本章 §3.1 的积分形式。式 (4) 定义 $`C(G)`$。定理 1 说全局最优当且仅当 $`p_g=p_{\mathrm{data}}`$，证明中的式 (5)、(6) 就是本章 §3.2 的两步。
3. **§4.2 Convergence of Algorithm 1。** 命题 2：若每一步判别器都达到最优，且直接在分布空间里更新 $`p_g`$，则收敛到 $`p_{\mathrm{data}}`$。对照本章 §7.1：模式崩溃正发生在第一个前提不成立的时候。
4. **§6 Advantages and disadvantages。** 一段话，提到了 Helvetica scenario 和“$`D`$ 必须与 $`G`$ 保持同步”。

**可以跳过：** §2 相关工作；§5 实验里用 Parzen 窗估计似然的评价方法已不再使用（14 章）。

### 10.3 应读论文怎么读

- **Towards Principled Methods（1701.04862）。** 读 §2。§2 开头的引理 1 说生成器的像是低维的；§2.1 的定理 2.1、2.2 说支撑不相交或落在不对齐的低维流形上时存在完美判别器，定理 2.3 说这时 JS 散度恒为 $`\log2`$、两个方向的 KL 为无穷（本章 §5.1）。§2.2.1 的定理 2.4 是饱和损失的梯度消失；§2.2.2 的定理 2.5 是本章 §4.3 推导的结果，定理 2.6 是非饱和损失在判别器带噪声时的不稳定（Cauchy 分布的更新量）。记号：$`\mathbb P_r`$ 是 $`p_{\mathrm{data}}`$，$`\mathbb P_g`$ 是 $`p_g`$。§3 的加噪方案读到定理 3.2 即可。
- **WGAN（1701.07875）。** §2 的 Example 1（平行线）是全文的核心例子，对应本章 §5.1 与练习 3；式 (1) 是 $`W_1`$ 的定义；定理 1 说 $`W_1`$ 关于 $`\theta`$ 连续且几乎处处可微，定理 2 比较几种距离诱导的拓扑强弱。§3 的式 (2) 是 KR 对偶，式 (3) 是参数化后的目标，定理 3 给出生成器梯度 $`-\mathbb E_z\nabla_\theta f(g_\theta(z))`$，Algorithm 1 的默认值是 RMSProp、学习率 $`5\times10^{-5}`$、$`c=0.01`$、$`n_{\mathrm{critic}}=5`$；图 2 是本章 §6.3 图的原型。记号：论文的 $`f_w`$ 是本章的 $`h_\phi`$，$`\gamma`$ 是 $`\pi`$。附录的证明可以跳过。
- **WGAN-GP（1704.00028）。** §2.3 的命题 1 与推论 1 是本章 §6.4 的推导；§3 的图 1 展示权重裁剪的两个问题（§3.1 容量浪费，§3.2 梯度爆炸或消失）；§4 的式 (3) 是带惩罚的目标，Algorithm 1 的默认值是 $`\lambda=10`$、$`n_{\mathrm{critic}}=5`$、Adam（$`\alpha=10^{-4}`$，$`\beta_1=0`$，$`\beta_2=0.9`$）。§4 后半的四段（取点分布、惩罚系数、critic 不用 batch normalization、双侧惩罚）值得细读。记号：论文的 $`D`$ 是 critic，即本章的 $`h_\phi`$；$`\tilde x`$ 是生成样本。
- **StyleGAN2（1912.04958）。** 先看 StyleGAN 论文的架构图了解 mapping network 与风格调制，再读本文 §2（权重解调，式 1–3）、§3（lazy regularization 与路径长度正则，式 4）、§4（去掉渐进式训练）。§5 的图像投影可以先跳过。训练损失在附录 B：非饱和损失加 R1。
- **StyleGAN-XL 与 GigaGAN。** 读摘要与方法概览图，知道它们各自为了扩大规模加了哪些部件即可。

## 11. 练习

**练习 1（推导）。** LSGAN 把判别器损失换成最小二乘：最小化 $`\mathbb E_{p_{\mathrm{data}}}[(D(x)-1)^2]+\mathbb E_{p_g}[D(x)^2]`$，$`D`$ 的输出不受限制。求最优判别器，并说明这种损失对离判别边界很远的生成样本给出什么样的梯度。

<details><summary>提示与答案</summary>

提示：仿照 §3.1，逐点最小化。

答案：逐点最小化

$`a(D-1)^2+bD^2`$，

对 $`D`$ 求导得 $`2a(D-1)+2bD=0`$，所以

$`D^*=a/(a+b)=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_g)`$，

与原始 GAN 相同。生成器最小化 $`\mathbb E_z[(D(g(z))-1)^2]`$，对判别器输出的导数是 $`2(D-1)`$：输出离目标值 1 越远，梯度越大，没有 sigmoid 的饱和。它对应的仍是一个逐点比较密度的散度，支撑不相交时同样没有随距离变化的信号。

散度的具体形式取决于标签。LSGAN 的一般写法是判别器把假、真样本分别回归到 $`a_{\mathrm f}`$、$`b_{\mathrm r}`$，生成器希望假样本得到 $`c_{\mathrm g}`$。同样逐点最小化得

$`D^*=(b_{\mathrm r}\,p_{\mathrm{data}}+a_{\mathrm f}\,p_g)/(p_{\mathrm{data}}+p_g)`$。

取 $`(a_{\mathrm f},b_{\mathrm r},c_{\mathrm g})=(-1,1,0)`$，则 $`D^*=(p_{\mathrm{data}}-p_g)/(p_{\mathrm{data}}+p_g)`$。给生成器目标补上一项与生成器无关的真样本项，代入 $`D^*`$：

$`\mathbb E_{p_{\mathrm{data}}}[D^{*2}]+\mathbb E_{p_g}[D^{*2}]=\int\frac{(p_{\mathrm{data}}-p_g)^2}{p_{\mathrm{data}}+p_g}\,\mathrm dx=\chi^2_{\mathrm{Pearson}}(p_{\mathrm{data}}+p_g\,\Vert\,2p_g)`$。

这是 LSGAN §3.2.2 的结果，条件是 $`b_{\mathrm r}-c_{\mathrm g}=1`$、$`b_{\mathrm r}-a_{\mathrm f}=2`$。本题的 0–1 编码 $`(0,1,1)`$ 不满足这个条件，论文的实验用的却正是它（两种编码效果相近）。

</details>

**练习 2（反事实）。** 数据是 $`K`$ 个等权、互不重叠的模式。生成器精确复现其中 $`k`$ 个（各占 $`1/k`$），其余不生成。求 $`D_{\mathrm{JS}}(p_{\mathrm{data}}\Vert p_g)`$，并在 $`K=8`$ 时比较 $`k=1`$、$`k=4`$ 与“生成样本完全不在数据上”三种情况。

<details><summary>提示与答案</summary>

提示：在保留的模式上 $`p_g=(K/k)p_{\mathrm{data}}`$，在丢掉的模式上 $`p_g=0`$；分别算 $`p/m`$。

答案：在保留的模式上，

$`m=\tfrac12(1+K/k)\,p_{\mathrm{data}}`$，

所以 $`p_{\mathrm{data}}/m=2k/(k+K)`$，$`p_g/m=2K/(k+K)`$。在丢掉的模式上 $`m=\tfrac12p_{\mathrm{data}}`$，$`p_{\mathrm{data}}/m=2`$。数据有 $`k/K`$ 的质量在保留的模式上，于是

$`D_{\mathrm{JS}}=\tfrac12\big[\tfrac kK\log\tfrac{2k}{k+K}+(1-\tfrac kK)\log2+\log\tfrac{2K}{k+K}\big]`$。

$`K=8`$：$`k=1`$ 时为 0.497，$`k=4`$ 时为 0.216，$`k=8`$ 时为 0。完全不在数据上时为 $`\log2=0.693`$。只生成一个模式的得分比生成不像数据的样本好，且每多覆盖一个模式的收益是有限的。在最大似然的 KL 下，任何 $`k\lt K`$ 都是无穷大。

</details>

**练习 3（推导）。** WGAN 的平行线例子：$`u\sim U[0,1]`$，$`p`$ 是 $`(0,u)`$ 的分布，$`q_\theta`$ 是 $`(\theta,u)`$ 的分布。对 $`\theta\ne0`$ 求 $`W_1`$、$`D_{\mathrm{JS}}`$、$`D_{\mathrm{KL}}(p\Vert q_\theta)`$，并写出一个达到 KR 对偶上确界的 $`h`$。

<details><summary>提示与答案</summary>

提示：两条线段不相交；仿照 §6.1 的例子用平移耦合和 Jensen 不等式。

答案：平移耦合 $`(0,u)\mapsto(\theta,u)`$ 的代价是 $`\lvert\theta\rvert`$；任何耦合的代价至少是两个分布均值之差的范数 $`\lvert\theta\rvert`$。所以

$`W_1=\lvert\theta\rvert`$。

支撑不相交，$`D_{\mathrm{JS}}=\log2`$，$`D_{\mathrm{KL}}=\infty`$，都与 $`\theta`$ 的大小无关；$`\theta=0`$ 时三者都是 0。只有 $`W_1`$ 在 $`\theta\to0`$ 时连续地趋于 0。对偶中取

$`h(x_1,x_2)=-\mathrm{sign}(\theta)\,x_1`$，

它是 1-Lipschitz 的，$`\mathbb E_ph-\mathbb E_{q_\theta}h=\lvert\theta\rvert`$。

</details>

**练习 4（诊断）。** 训练一个原始 GAN，生成器用饱和损失。几百步后判别器损失接近 0、判别准确率 100%，生成样本仍是噪声并且不再变化。说明原因，并给出两种不同层面的修法。

<details><summary>提示与答案</summary>

提示：看 §4.1 的权重和 §5.1 的完美判别器。

答案：判别器已经接近完美，$`D(g(z))\approx0`$。饱和损失对 logit 的梯度是 $`-D\approx0`$，生成器没有学习信号；从散度的角度看，两个分布的支撑不相交，JS 散度停在 $`\log2`$ 上。修法一（损失层面）：换成非饱和损失，权重变成 $`1-D\approx1`$。修法二（度量或正则层面）：给判别器加梯度惩罚或谱归一化，或改用 Wasserstein 损失，让判别器在两个分布之间保持有限的斜率；也可以给判别器输入加噪声让支撑重叠。只做修法一时梯度的大小仍取决于判别器的陡峭程度，训练可能不稳定。

</details>

**练习 5（反事实）。** WGAN 的 critic 不加任何 Lipschitz 约束，直接最大化 $`\mathbb E_{p_{\mathrm{data}}}h-\mathbb E_{p_g}h`$。会发生什么？如果约束成 $`K`$-Lipschitz（$`K`$ 未知）呢？

<details><summary>提示与答案</summary>

提示：把一个可行的 $`h`$ 乘以常数。

答案：只要存在一个 $`h`$ 使差为正，把它乘以常数 $`A`$，差就变成 $`A`$ 倍，上确界是无穷。训练中表现为 critic 的输出和权重不断增大，损失发散，生成器收到的梯度大小没有意义。约束成 $`K`$-Lipschitz 时，$`h/K`$ 是 1-Lipschitz 的，上确界是 $`K\cdot W_1`$：生成器的梯度方向正确，大小差一个常数，可以被学习率吸收。这是权重裁剪虽然粗糙却能工作的原因。

</details>

**练习 6（推导）。** $`p_{\mathrm{data}}=\mathcal N(0,1)`$，$`p_g=\mathcal N(\theta,s^2)`$。用 §7.2 的公式写出最优判别器给位于 $`x`$ 的生成样本的梯度 $`\nabla_xh^*(x)`$。分别讨论 $`s=1`$ 和 $`s\lt1`$ 时样本怎样运动，并验证 $`p_g=p_{\mathrm{data}}`$ 时梯度为零。

<details><summary>提示与答案</summary>

提示：高斯 $`\mathcal N(\mu,s^2)`$ 的 score 是 $`-(x-\mu)/s^2`$。

答案：

$`\nabla_xh^*(x)=-x+(x-\theta)/s^2`$。

$`s=1`$ 时它等于 $`-\theta`$，与位置无关：所有样本整体向数据平移，形状不变。$`s\lt1`$ 时写成

$`(1/s^2-1)\,x-\theta/s^2`$，

$`x`$ 的系数为正：它在 $`x_c=\theta/(1-s^2)`$ 处为零，样本被推离 $`x_c`$。$`\theta>0`$ 时 $`x_c`$ 在生成分布中心的右侧，所以大部分样本向左（朝数据）移动，并且离 $`x_c`$ 越远走得越快，分布被拉宽，直到方差与数据相同。$`\theta=0`$、$`s=1`$ 时梯度恒为零，$`p_g=p_{\mathrm{data}}`$ 是不动点。第二项 $`-\nabla\log p_g`$ 的作用是让生成样本互相散开，它是最优判别器提供的多样性压力；§7.1 的崩溃发生在判别器来不及更新、这一项跟不上的时候。

</details>

**练习 7（推导）。** §9.2 中，给定条件 $`c`$，解码器输出 $`\hat x`$。比较两种解码器的期望平方误差：(a) 输出条件均值 $`\hat x=\mathbb E[x\mid c]`$；(b) 输出一个从 $`p(x\mid c)`$ 独立抽取的样本。证明 (b) 的误差恰好是 (a) 的两倍。

<details><summary>提示与答案</summary>

提示：记 $`\mu=\mathbb E[x\mid c]`$，把 $`x-\hat x`$ 写成 $`(x-\mu)-(\hat x-\mu)`$。

答案：(a) 的误差是条件方差

$`\mathbb E[\Vert x-\mu\Vert^2\mid c]=V_c`$。

(b) 中 $`\hat x`$ 与 $`x`$ 在给定 $`c`$ 时独立同分布，展开平方，交叉项的期望是两个零均值独立量乘积的期望，为零：

$`\mathbb E\Vert x-\hat x\Vert^2=\mathbb E\Vert x-\mu\Vert^2+\mathbb E\Vert\hat x-\mu\Vert^2=2V_c`$。

所以输出“一个真实可能的样本”的失真是最小失真的两倍。§9.2 的实验里解码器是确定性的，对每个 $`c`$ 固定选一个分支；两个分支到均值的距离相等，$`\Vert\hat x-\mu\Vert^2`$ 恰好等于 $`V_c`$，所以期望误差同样是两倍，MSE 从 1.99 变成 3.92。这说明用 PSNR 这类失真指标评价带对抗损失的解码器会低估它，14 章讨论该用什么指标。

</details>

## 回想骨架

隔 1 天、3 天、7 天各做一次，每次十分钟：只看左列，在白纸上推到右列。

| 起点 | 推到 |
| --- | --- |
| $`V=\int[p_{\mathrm{data}}\log D+p_g\log(1-D)]\,\mathrm dx`$，逐点求导 | $`D^*=\tfrac{p_{\mathrm{data}}}{p_{\mathrm{data}}+p_g}`$，$`h^*=\log\tfrac{p_{\mathrm{data}}}{p_g}`$；代回得 $`-\log4+2D_{\mathrm{JS}}`$ |
| $`m\ge\tfrac12p`$ | $`D_{\mathrm{JS}}\le\log2`$，支撑不相交时取等号，与距离无关 |
| $`\partial_h\log(1-\sigma(h))`$ 与 $`\partial_h(-\log\sigma(h))`$ | $`-D`$ 与 $`-(1-D)`$；判别器占优时前者消失 |
| $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert p_{\mathrm{data}})`$ 与包络定理下的 $`\nabla_\theta2D_{\mathrm{JS}}`$ | 非饱和损失的梯度 $`=\nabla[D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})-2D_{\mathrm{JS}}]`$；偏好少而准 |
| 平移耦合给上界，Jensen 给下界 | 两个相距 $`\theta`$ 的同形分布 $`W_1=\lvert\theta\rvert`$ |
| 1-Lipschitz 的 $`h`$ 与任意耦合 $`\pi`$：$`\mathbb E_\pi[h(x)-h(y)]\le\mathbb E_\pi\Vert x-y\Vert`$ | KR 对偶的弱对偶方向；去掉约束上确界为无穷；$`K`$-Lipschitz 给 $`K\cdot W_1`$ |
| 最优处 $`h^*(x)-h^*(y)=\Vert x-y\Vert`$，沿线段拆成两段 | 线段上 $`\nabla h^*`$ 是单位向量 ⇒ 梯度惩罚 $`(\Vert\nabla h\Vert-1)^2`$ |
| 固定 $`h`$，逐个 $`z`$ 最小化 $`\rho(h(g(z)))`$ | 最优回应是点质量；$`\max\min`$ 次序 ⇒ 模式崩溃与追逐 |
| $`h^*=\log p_{\mathrm{data}}-\log p_g`$ 求梯度 | $`\nabla_xh^*=\nabla\log p_{\mathrm{data}}-\nabla\log p_g`$；沿它走（权重 1）是对 $`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})`$ 做梯度下降；梯度是局部的 |
| 平方误差的最优解是条件均值 | 回归 ⇒ 模糊；改为输出一个真实可能的样本（从 $`p(x\mid c)`$ 抽取），MSE 恰好翻倍 |

## 一段话总结

GAN 把生成看成一步运输 $`x=g_\theta(z)`$，不写密度，用一个同时训练的判别器比较生成分布与数据分布。固定生成器时，最优判别器是密度比 $`p_{\mathrm{data}}/(p_{\mathrm{data}}+p_g)`$，博弈的值是 $`-\log4+2D_{\mathrm{JS}}`$。这个信号有两处失效。饱和损失的权重 $`D`$ 在判别器占优时趋于零，换成权重为 $`1-D`$ 的非饱和损失后，主导项变成 $`D_{\mathrm{KL}}(p_g\Vert p_{\mathrm{data}})`$。更根本的是，支撑不相交时 JS 散度恒为 $`\log2`$，与距离无关。Wasserstein 距离度量质量要搬多远，对偶形式把它写成对 1-Lipschitz 函数的上确界；权重裁剪、梯度惩罚、谱归一化都是在实现这个约束。模式崩溃来自博弈的次序：对固定的判别器，生成器的最优回应是一个点；加上梯度是局部的、目标又不罚丢模式，覆盖只能靠判别器及时更新来维持。2021 年之后扩散模型以稳定的回归训练和完整的覆盖取代了 GAN，对抗训练转而作为损失项，与重建损失或教师模型这样的锚搭配，用在 tokenizer 解码器和少步蒸馏里，只负责让输出落在数据分布上。

## 来源

- Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair, Courville, Bengio, *Generative Adversarial Nets*, NeurIPS 2014，[arXiv:1406.2661](https://arxiv.org/abs/1406.2661)：§3 式 (1)、Algorithm 1、图 1；§4.1 命题 1、式 (2)–(6)、定理 1；§4.2 命题 2；§6。
- Arjovsky, Bottou, *Towards Principled Methods for Training Generative Adversarial Networks*, ICLR 2017，[arXiv:1701.04862](https://arxiv.org/abs/1701.04862)：§2 定理 2.1、2.2、2.4、2.5、2.6，引理 1；§3。
- Arjovsky, Chintala, Bottou, *Wasserstein GAN*, ICML 2017，[arXiv:1701.07875](https://arxiv.org/abs/1701.07875)：§2 Example 1、式 (1)、定理 1–2；§3 式 (2)–(3)、定理 3、Algorithm 1、图 2。
- Gulrajani, Ahmed, Arjovsky, Dumoulin, Courville, *Improved Training of Wasserstein GANs*, NeurIPS 2017，[arXiv:1704.00028](https://arxiv.org/abs/1704.00028)：§2.3 命题 1、推论 1；§3；§4 式 (3)、Algorithm 1。
- Karras, Laine, Aittala, Hellsten, Lehtinen, Aila, *Analyzing and Improving the Image Quality of StyleGAN*, CVPR 2020，[arXiv:1912.04958](https://arxiv.org/abs/1912.04958)：§2–§4，式 (1)–(4)，表 1，附录 B。
- Karras, Laine, Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks*, CVPR 2019，[arXiv:1812.04948](https://arxiv.org/abs/1812.04948)。
- Karras et al., *Alias-Free Generative Adversarial Networks*（StyleGAN3）, NeurIPS 2021，[arXiv:2106.12423](https://arxiv.org/abs/2106.12423)。
- Chan et al., *Efficient Geometry-aware 3D Generative Adversarial Networks*（EG3D）, CVPR 2022，[arXiv:2112.07945](https://arxiv.org/abs/2112.07945)；Chan et al., *pi-GAN*, CVPR 2021，[arXiv:2012.00926](https://arxiv.org/abs/2012.00926)。
- Sauer, Schwarz, Geiger, *StyleGAN-XL: Scaling StyleGAN to Large Diverse Datasets*, SIGGRAPH 2022，[arXiv:2202.00273](https://arxiv.org/abs/2202.00273)。
- Kang, Zhu, Zhang, Park, Shechtman, Paris, Park, *Scaling up GANs for Text-to-Image Synthesis*, CVPR 2023，[arXiv:2303.05511](https://arxiv.org/abs/2303.05511)。
- Radford, Metz, Chintala, *DCGAN*, [arXiv:1511.06434](https://arxiv.org/abs/1511.06434)；Salimans et al., *Improved Techniques for Training GANs*, [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)；Nowozin, Cseke, Tomioka, *f-GAN*, [arXiv:1606.00709](https://arxiv.org/abs/1606.00709)；Sønderby et al., *Amortised MAP Inference for Image Super-resolution*, [arXiv:1610.04490](https://arxiv.org/abs/1610.04490)；Mao et al., *Least Squares Generative Adversarial Networks*（LSGAN）, [arXiv:1611.04076](https://arxiv.org/abs/1611.04076)：§3.2.2 式 (4)–(7)、§3.2.3 式 (8)–(9)；Metz et al., *Unrolled GAN*, [arXiv:1611.02163](https://arxiv.org/abs/1611.02163)；Heusel et al., *TTUR*, [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)；Karras et al., *ProGAN*, [arXiv:1710.10196](https://arxiv.org/abs/1710.10196)；Mescheder, Geiger, Nowozin, [arXiv:1801.04406](https://arxiv.org/abs/1801.04406)；Miyato et al., *Spectral Normalization*, [arXiv:1802.05957](https://arxiv.org/abs/1802.05957)；Brock, Donahue, Simonyan, *BigGAN*, [arXiv:1809.11096](https://arxiv.org/abs/1809.11096)。
- Lucic, Kurach, Michalski, Gelly, Bousquet, *Are GANs Created Equal? A Large-Scale Study*, NeurIPS 2018，[arXiv:1711.10337](https://arxiv.org/abs/1711.10337)；Kurach, Lucic, Zhai, Michalski, Gelly, *A Large-Scale Study on Regularization and Normalization in GANs*, ICML 2019，[arXiv:1807.04720](https://arxiv.org/abs/1807.04720)：§3.1、§6；Lim, Ye, *Geometric GAN*（hinge 损失）, [arXiv:1705.02894](https://arxiv.org/abs/1705.02894)。
- Blau, Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018，[arXiv:1711.06077](https://arxiv.org/abs/1711.06077)。
- Esser, Rombach, Ommer, *Taming Transformers for High-Resolution Image Synthesis*（VQGAN）, CVPR 2021，[arXiv:2012.09841](https://arxiv.org/abs/2012.09841)：§3.1 式 (4)–(7)。
- Dhariwal, Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021，[arXiv:2105.05233](https://arxiv.org/abs/2105.05233)：表 5；Razavi, van den Oord, Vinyals, *Generating Diverse High-Fidelity Images with VQ-VAE-2*, [arXiv:1906.00446](https://arxiv.org/abs/1906.00446)；Xiao, Kreis, Vahdat, *Tackling the Generative Learning Trilemma with Denoising Diffusion GANs*, ICLR 2022，[arXiv:2112.07804](https://arxiv.org/abs/2112.07804)。
- Sauer, Lorenz, Blattmann, Rombach, *Adversarial Diffusion Distillation*, 2023，[arXiv:2311.17042](https://arxiv.org/abs/2311.17042)；Yin et al., *One-step Diffusion with Distribution Matching Distillation*, CVPR 2024，[arXiv:2311.18828](https://arxiv.org/abs/2311.18828)；Yin et al., *Improved Distribution Matching Distillation for Fast Image Synthesis*, NeurIPS 2024，[arXiv:2405.14867](https://arxiv.org/abs/2405.14867)。
- Villani, *Optimal Transport: Old and New*, Springer 2009：第 5 章（Kantorovich 对偶）、第 6 章（Wasserstein 距离）。

图与数字：`scripts/figures/book03_figures.py`（全部七张图与正文引用的数字；单线程 CPU、固定种子，共约 5 分钟，其中 §7 的九次训练约 4 分钟；`--only NAME` 只跑一张图，`--only snippet` 跑 §2.3 的代码）。

上一章：[02 似然模型](02-likelihood-models.md)。下一章：[04 Score 与 Langevin 动力学](04-score-langevin.md)。
