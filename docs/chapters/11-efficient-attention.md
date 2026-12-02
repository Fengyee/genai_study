# 11 · 高效 attention：精确分块、块稀疏、校准 mask 与窗口

**先修：** [条件注意力专题](../readings/conditioning-attention.md)的 Q/K/V 轴约定与加性 mask；[空间token专题](../readings/spatial-tokens-and-position.md)的 patch 网格与展平顺序；softmax 与矩阵乘法的 FLOPs 计数。

**学习目标：** 推出 FlashAttention 的 online softmax 递推并说明它为什么精确；推出块稀疏 attention 的输出误差恒等式与上界，用它解释 CalibAtt 的 energy 阈值；说明非对称 mask 为什么允许条件 token 的 KV 跨去噪步缓存；证明 Swin 的 roll + 窗口 mask 等于一个稠密 mask，并说明窗口在 token 重排后变成块对角；把同一个 mask 写成 FlexAttention 的 `mask_mod`，读懂 full/partial block 计数。

**范围：** 单头、行向量约定，全部在 CPU 小张量上验证代数与 tile 计数。tile 计数是块稀疏 kernel 能跳过的工作量，GPU 加速倍数来自所引论文的报告，本章没有测量 GPU 时间。线性 attention（SANA）与 token 削减放在下一章。

配套代码：[`efficient_attention.py`](../../src/genai_study/efficient_attention.py)，测试：[`test_efficient_attention.py`](../../tests/test_efficient_attention.py)。

## 0. 两小时用法

| 时间 | 做什么 | 产出 |
| --- | --- | --- |
| 30 分钟 | 纸上推 §2 的递推和 §3 的误差恒等式，不看答案 | 两页推导 |
| 15 分钟 | 运行演示（§9 的命令），逐行对照 §2–§7 解释输出 | 能说出每一行数字的含义 |
| 45 分钟 | 读 §4–§7，每节改一个参数重跑或改一行测试 | 至少一处自己预测、再验证 |
| 30 分钟 | 做 §10 练习；G 题出声讲一遍，限时 2 分钟 | 练习答案与一段口述 |

## 1. 成本模型：attention 什么时候是主导项

一层 Transformer，$`N`$ 个 token，宽度 $`d`$（各头宽度之和）。按"一次乘加计 2 FLOPs"：

```math
F_{\mathrm{attn}} = \underbrace{2N^2d}_{QK^\top} + \underbrace{2N^2d}_{PV} = 4N^2d,\qquad F_{\mathrm{lin}} = 2N\,(3d^2 + d^2 + 8d^2) = 24Nd^2.
```

$`F_{\mathrm{lin}}`$ 含 QKV 投影、输出投影与 4 倍宽 MLP。两者相等时 $`N = 6d`$；比值 $`F_{\mathrm{attn}}/F_{\mathrm{lin}} = N/(6d)`$。所以 attention 优化只在 token 数超过宽度的几倍时才是主要矛盾，这是高分辨率图像和视频才频繁谈稀疏 attention 的原因（理论分析，忽略 softmax、归一化与交叉注意力）。

FlashAttention 不改变 $`F_{\mathrm{attn}}`$。FA1（Dao et al., 2022）把 $`N\times N`$ 分数矩阵切成 tile 留在片上 SRAM，HBM 访问从 $`\Theta(N^2)`$ 降到 $`\Theta(N^2d^2/M)`$，$`M`$ 为 SRAM 容量；FA2 改进并行划分，FA3 在 Hopper 上让数据搬运与矩阵乘异步重叠。稀疏方法要和 FA3 这条稠密基线比才有说服力。

## 2. 精确分块：online softmax 递推

固定一个查询行，分数 $`s_j = q\cdot k_j/\sqrt{d_h}`$，输出 $`o = \sum_j e^{s_j} v_j / \sum_j e^{s_j}`$。kernel 一次只能看一个 key tile，因此维护三元状态：已见集合 $`T`$ 上的

```math
m_T = \max_{j\in T}s_j,\qquad \ell_T = \sum_{j\in T} e^{s_j-m_T},\qquad a_T = \sum_{j\in T} e^{s_j-m_T}\,v_j .
```

读入新 tile $`J`$ 后，令 $`m' = \max(m_T, \max_{j\in J}s_j)`$，$`\alpha = e^{m_T-m'}`$：

```math
\ell' = \alpha\,\ell_T + \sum_{j\in J}e^{s_j-m'},\qquad a' = \alpha\,a_T + \sum_{j\in J}e^{s_j-m'}v_j .
```

**为什么精确：** $`\alpha\,e^{s_j-m_T} = e^{s_j-m'}`$，所以更新后的 $`(\ell',a')`$ 恰好等于在 $`T\cup J`$ 上按定义重算的值。归纳到全部 tile 后 $`o = a/\ell`$，与稠密 softmax 逐位相同，只差浮点舍入。减去运行最大值保证每个指数不超过 1，避免 $`e^{s}`$ 溢出（测试 `test_tiled_is_stable_where_naive_exp_overflows` 用分数约 $`6\times10^4`$ 的例子检查）。

代码 `tiled_attention` 就是这个循环。递推的结论对块稀疏最重要：**输出只依赖访问过的 tile 集合，与访问顺序无关**。从循环里删掉一个 tile，得到的是"只在剩余 key 上做 softmax"的精确结果，所以块稀疏 kernel 的实现就是给每个 query tile 一张要访问的 key tile 列表。

tile 内只有部分元素被 mask 时，kernel 仍要做完整的 tile 矩阵乘，再逐元素置 $`-\infty`$。能省时间的只有整块跳过的 tile。**有效稀疏度 = 空 tile 的比例**，元素级零的比例不算数。FlexAttention 区分 full block（不用逐元素 mask）与 partial block（要 mask），就是为了只在 partial block 上付 mask 的开销。

## 3. 块稀疏的误差：丢掉的 attention 质量

设查询保留 key 集合 $`S`$，$`p_j`$ 为稠密 softmax 概率，$`P_S = \sum_{j\in S}p_j`$。在 $`S`$ 上重新做 softmax 得到 $`e^{s_j}/\sum_{i\in S}e^{s_i} = p_j/P_S`$，所以稀疏输出是 $`o_S = \sum_{j\in S}p_jv_j/P_S`$。把稠密输出按 $`S`$ 与补集 $`S^c`$ 拆开：

```math
o = P_S\,o_S + (1-P_S)\,o_{S^c}\quad\Longrightarrow\quad o - o_S = (1-P_S)\,(o_{S^c} - o_S).
```

$`o_S`$ 和 $`o_{S^c}`$ 都是 $`\{v_j\}`$ 的凸组合，范数不超过 $`\max_j\Vert v_j\Vert`$，于是

```math
\Vert o - o_S\Vert \le 2\,(1-P_S)\,\max_j \Vert v_j\Vert .
```

结论：**稀疏误差由丢掉的 attention 质量线性控制**，与丢掉多少 key 无关。若每个查询保留质量 $`P_S\ge\varepsilon`$，误差不超过 $`2(1-\varepsilon)\max_j\Vert v_j\Vert`$。这是"保留累计 energy 达到 $`\varepsilon`$ 的最少 tile"这一选择规则的依据。上界在 $`o_{S^c}`$ 与 $`o_S`$ 方向相反、长度都取到最大时取等。测试 `test_sparse_output_error_identity_and_bound` 逐元素检查恒等式和上界。

**block energy。** 对 query tile $`i`$ 与 key tile $`j`$，$`E_{ij}`$ 定义为 tile $`i`$ 内各查询落在 tile $`j`$ 上的概率之和，再对查询取平均；每行和为 1（`block_energy`）。`topmass_block_mask` 对每行按 energy 降序保留，直到累计达到 $`\varepsilon`$。$`E`$ 是 tile 内平均，个别查询的保留质量可以低于 $`\varepsilon`$，§9 的演示里会看到这一点。

## 4. CalibAtt：离线校准块稀疏 mask

CalibAtt（*Accelerating Text-to-Video Generation with Calibrated Sparse Attention*，Apple 与 Tel Aviv University，arXiv 2603.05503）的观察：视频 DiT 中大量 tile 跨输入一致地接近零，这个模式随 layer、head、timestep 变化，跨 prompt 和 seed 稳定。于是 mask 可以离线算一次，推理时直接读：

1. 在 64 条 calibration prompt 上跑稠密模型（16 条也够，calibration 成本从 89.6 降到 13.7 H100 GPU-hours）。
2. 对每个 (timestep, layer, head) 的每个 query tile 行，保留累计 energy 达到 $`\varepsilon(t)`$ 的最少 key tile；$`\varepsilon(t)`$ 随去噪步按指数 schedule 变化，Wan 上约 0.99 到 0.84。
3. 各 prompt 的二值 mask 取平均，被至少一半 prompt 选中（一致率 0.5）的 tile 保留。代码 `calibrate_block_mask` 的 `rho` 参数就是这个一致率。
4. 部分头里同一帧不同空间行的 attention 几乎相同（与最近锚行余弦大于 0.87），每帧只算 5 个锚行，其余行复制锚行输出。
5. 只用条件分支 calibrate，同一 mask 用于 CFG 的两个分支。

推理基于 FA3，加载预计算的只读 skip list；被保留的 tile 仍按当前输入稠密计算（mask 静态，数值动态）。论文报告 H100 单卡上 Wan 2.1 14B 720p 稀疏度 62.5%、端到端 1.58×，4 步蒸馏模型 720p 1.57×，VBench 与稠密持平。在线预测 mask 的 SVG2 在 Mochi 与 4 步蒸馏 480p 上比稠密还慢（0.79×、0.60×）：步数越少，每步的 mask 预测开销越难摊销，这是选择离线校准的工程理由。代价是 mask 存储：Wan 720p 未压缩约 52 GB，经过逐层裁剪、区间合并与跨 timestep 共享降到 2.2–3.6 GB。

**玩具模型里的同一现象。** 演示用随机 Fourier 特征给 16×16 网格编码位置：$`\phi(r) = [\cos 2\pi Br,\ \sin 2\pi Br]/\sqrt{F}`$，频率矩阵 $`B`$ 的行从 $`\mathcal N(0,b^2I)`$ 抽取。内积 $`\phi(r)\cdot\phi(r') = \frac1F\sum_f\cos 2\pi B_f(r-r')`$ 只依赖位移，近似高斯核 $`\exp(-2\pi^2b^2\Vert r-r'\Vert^2)`$（Rahimi & Recht, 2007）。Q 与 K 共享这段位置码，再加上每个 "prompt" 不同的内容噪声，所以 attention 的局部性来自位置核，跨 prompt 稳定；带宽 $`b`$ 越大核越窄，attention 越局部，需要的 tile 越少。RoPE 把相对位置写成各频率上的相位差，是同一种"logit 是位移的函数"结构。

这也说明 calibration 适用的边界：**与内容无关的模式**（局部性、sink 列、头的类型）可以离线固定；随输入几何变化的模式（例如参考图补全中 hole 对应到参考图的哪一块）要在线生成，或者由几何对应关系直接给出。

## 5. 非对称 attention：条件 token 的 KV 跨步缓存

序列 $`[X; C]`$，$`X`$ 是 $`N_x`$ 个带噪 target token，$`C`$ 是 $`N_c`$ 个条件（参考图）token。非对称 mask：

| query \ key | $`X`$ | $`C`$ |
| --- | --- | --- |
| $`X`$ | 可见 | 可见 |
| $`C`$ | 屏蔽 | 可见 |

**为什么能缓存：** 第 $`\ell`$ 层里 $`C`$ 的输出只读 $`C`$ 的第 $`\ell`$ 层特征，MLP 和归一化逐 token 作用。对层数归纳，$`C`$ 在每一层的特征只依赖输入条件，以及该分支收到的 timestep 调制。条件分支使用固定的 timestep 嵌入时，$`C`$ 在所有层的 K/V 与去噪步无关，第一步算完存下，后续每步只计算 $`X`$ 的 query 对 $`[X;C]`$ 的 attention。条件分支随 $`t`$ 调制时缓存失效。

**成本：** 每步 attention 从 $`4(N_x+N_c)^2d`$ 降到 $`4N_x(N_x+N_c)d`$，还省掉 $`C`$ 上全部线性层与 MLP（$`24N_cd^2`$）。$`N_x = N_c`$ 时 attention 部分减半（演示第 [3] 行）。OminiControl2（arXiv 2503.08280）报告条件开销降低 90% 以上，多条件下整体 5.9×。不加 mask 直接缓存会掉质量：无 mask 时条件特征会随去噪轻微变化，训练与推理不一致。所以训练时就要带这个 mask。

测试 `test_asymmetric_condition_outputs_ignore_noisy_tokens` 换掉整个 $`X`$，检查 $`C`$ 的输出不变、$`X`$ 的输出改变。

## 6. Swin 窗口：重排之后就是块对角

Swin（Liu et al., 2021）在不重叠的 $`M\times M`$ 窗口内做 attention，复杂度 $`O(NM^2d)`$，全局为 $`O(N^2d)`$。相邻层把窗口平移 $`\lfloor M/2\rfloor`$ 让信息跨窗口流动。实现上先把特征图循环平移（`torch.roll`），平移后右下边界的窗口里拼进了原本不相邻的 token，再用区域标签 mask 掉这些跨区域的配对。

`window_mask` 直接在光栅序上写出这个稠密 mask：token $`(r,c)`$ 平移到 $`((r-s)\bmod H, (c-s)\bmod W)`$，两个 token 相连当且仅当平移后落在同一窗口且区域标签相同。测试 `test_swin_roll_partition_equals_dense_window_mask` 对 $`s\in\{0,1,2\}`$ 检查 roll + 分窗 + 窗内 mask 的实现与稠密 mask 输出一致；`test_shifted_window_never_links_wrapped_tokens` 检查循环拼进来的 token 不会相连。

**布局决定稀疏能不能变成速度。** 16×16 网格、窗口 4、tile 16 时（演示第 [4] 行，实测计数）：

| 移位 | token 顺序 | full | partial | 空 |
| --- | --- | --- | --- | --- |
| 0 | 光栅序 | 0 | 64 | 192 |
| 0 | 窗口优先 | 16 | 0 | 240 |
| 2 | 光栅序 | 0 | 56 | 200 |
| 2 | 未平移的窗口优先 | 0 | 100 | 156 |
| 2 | 平移后的窗口优先 | 9 | 7 | 240 |

光栅序下一个 16-token tile 是一整行，窗口切过它，于是每个非空 tile 都是 partial。按窗口重排后，一个 tile 恰好是一个窗口，mask 变成块对角的 full tile。移位窗口要用平移后坐标的窗口序才能重新连续，这正是 Swin 的 `roll` 在做的事。剩下 7 个 partial tile 是边界上被区域标签切开的窗口。Sparse VideoGen 把视频 temporal head 的跨帧条带转置成连续块、SVG2 用 k-means 聚类后重排 token，都是"先重排、让稀疏对齐 tile"。

相关形式：Neighborhood Attention 让每个 query 以自己为中心取邻域（平移等变，tile 不规整）；GNA 加入 stride，stride 等于窗口时退化为分块 attention；Sliding Tile Attention（STA）把滑窗定义在 tile 级，3D 视频上也能整块跳过，报告 attention 比 FA3 快 1.6–10×。

## 7. FlexAttention：把 mask 写成函数

PyTorch FlexAttention（Dong et al., arXiv 2412.05496）把注意力变体写成两类函数：`score_mod(score, b, h, q_idx, kv_idx)` 修改 softmax 前的分数（相对位置偏置、ALiBi、soft-capping），`mask_mod(b, h, q_idx, kv_idx)` 返回是否参与。`create_block_mask` 把 `mask_mod` 求值成 `BlockMask`：每个 query block 要访问的 KV block 数与索引，并单独记录 full block。

```python
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from genai_study.efficient_attention import window_mask

mask = window_mask(16, 16, window=4, shift=2)          # (256, 256) bool lookup table

def mask_mod(b, h, q_idx, kv_idx):
    return mask[q_idx, kv_idx]

block_mask = create_block_mask(mask_mod, None, None, 256, 256, device="cpu", BLOCK_SIZE=16)
out = flex_attention(q, k, v, block_mask=block_mask)   # q, k, v: (B, H, 256, d)
```

在 GPU 上，`torch.compile` 把这些函数融合进 Triton 版 FlashAttention 模板，自动生成反向，跳过空 block；博客报告前向约为 FA2 的 90%。mask 改变时只需重建 `BlockMask`，不需要重新编译。本章在 CPU eager 模式下运行，只核对语义：演示第 [5] 行的 `BlockMask` 有 0 个 full、56 个 partial block，与第 [4] 行光栅序的手算计数一致。

CalibAtt 的 skip list、非对称 mask、对应关系引导的稀疏 mask 都能写成查表式 `mask_mod`。先用 FlexAttention 验证质量与加速，确认值得再写专用 kernel，是常见的研究路径。

## 8. 衔接 token 削减

attention 成本正比于 $`L_q L_k d`$。块稀疏减少被计算的 $`(q,k)`$ 对；token 削减直接减小 $`L_q`$ 或 $`L_k`$：ToDo 只对 K/V 空间下采样（$`L_k`$ 变为 1/4，$`L_q`$ 不变），补全任务里已知区域的 token 只当 K/V、不当 query（减小 $`L_q`$），高压缩 VAE 与大 patch 从源头减小 $`N`$。非对称缓存属于第二类：$`C`$ 不再作为 query。下一章展开 token 削减、多分辨率由粗到细与少步蒸馏。

## 9. 运行与实测记录

```bash
cd ~/workspace/genai_study
.venv/bin/python -m genai_study.efficient_attention
.venv/bin/python -m pytest -q tests/test_efficient_attention.py
```

实测（2026-12-02，macOS arm64，Python 3.12，torch 2.6.0 CPU；演示约 1 秒，18 项测试通过）：

```text
[1] tiled vs dense: max|diff|=1.19e-06, tiles=256/256
[2] calibration on 16 prompts, rho=0.5; held-out 8 prompts
    eps    kept tiles  min mass  mean mass  max rel err  bound holds
    0.8      49/256       0.672     0.828       0.3008  True
    0.9      74/256       0.900     0.956       0.0652  True
    0.95     74/256       0.900     0.956       0.0652  True
    0.99    126/256       0.975     0.992       0.0100  True
[3] asymmetric, N_x=N_c=1024: per-step attention FLOPs cached/full = 0.50
[4] window=4 shift=0: (full, partial, empty) tiles raster=(0, 64, 192) window-major=(16, 0, 240) rolled window-major=(16, 0, 240)
[4] window=4 shift=2: (full, partial, empty) tiles raster=(0, 56, 200) window-major=(0, 100, 156) rolled window-major=(9, 7, 240)
[5] FlexAttention (eager, CPU) shifted window: max|diff| vs dense=2.38e-07, BlockMask full=0 partial=56
```

读法：[1] 递推精确，差异是 float32 舍入。[2] 在 16 个 prompt 上校准、8 个新 prompt 上检验；$`\varepsilon=0.9`$ 时只算 29% 的 tile，相对输出误差 6.5%，每个查询都满足 §3 的上界。$`\varepsilon=0.8`$ 时最小保留质量 0.672 低于 0.8，这是 tile 内平均带来的差距。0.9 与 0.95 给出同一个 mask，因为离散的 tile 集合在两者之间没有变化。这是玩具分布上的实测，说明机制，不代表视频 DiT 的数值。

## 10. 练习与参考答案

### A. 交叉点

(1) 由 §1 的两式推出 $`N=6d`$。(2) FLUX.1 宽度 $`d=3072`$；1024² 图像经 8 倍 VAE 与 2×2 patch 得 4096 个图像 token，加 512 个文本 token，attention 占一层 FLOPs 的比例约多少？(3) 若一个视频 DiT 宽度 5120、序列 75,600 token，比例又是多少？

<details>
<summary>答案</summary>

(1) 令 4N²d = 24Nd²。(2) N = 4608，N/(6d) = 0.25，attention 约占 0.25/1.25 = 20%。(3) 75600/30720 = 2.46，约 71%。第二种规模下稀疏 attention 才是端到端加速的主要来源；Wan 2.1 14B 720p 的公开配置接近这个量级 [待核：宽度与 token 数按配置文件核对]。

</details>

### B. 递推的两个细节

(1) 若某个 key tile 的所有分数都小于当前 $`m_T`$，状态如何更新？(2) 为什么跳过一个 tile 之后不需要任何修正项？

<details>
<summary>答案</summary>

(1) m 不变，α = 1，只累加新 tile 的项。(2) 状态 (m, ℓ, a) 定义在"已访问集合"上，跳过等于该 tile 从集合中删除，最终输出就是在剩余集合上的精确 softmax，误差全部由 §3 的丢失质量描述。

</details>

### C. 上界取等

构造一个两 key 的例子使 §3 的上界取等。

<details>
<summary>答案</summary>

令 v₁ = u，v₂ = −u（单位向量 u），S = {1}，概率 p₁ = P。则 o_S = u，o_{S^c} = −u，o − o_S = (1−P)(−2u)，范数 2(1−P)，等于上界 2(1−P)·max‖v‖。

</details>

### D. 让每个查询都满足 $`\varepsilon`$

演示中 ε = 0.8 的最小保留质量是 0.672。改写 `topmass_block_mask` 的输入，使 tile 行内每个查询都保证 ε。

<details>
<summary>提示与答案</summary>

按查询逐个求最少 tile 集合，再对 tile 行内的查询取并集；等价写法是用每个查询的 tile 质量分别排序后合并。代价是 mask 更稠密。CalibAtt 选择对查询平均的 energy，再用跨 prompt 投票和随步变化的 ε(t) 控制质量，最终以 VBench 等端到端指标验收。

</details>

### E. 带 timestep 调制的条件分支

条件 token 若经过 AdaLN(t) 调制，§5 的缓存还成立吗？怎样恢复？

<details>
<summary>答案</summary>

不成立：C 的每层特征依赖 t，每步都要重算。做法是条件分支喂固定的 timestep 嵌入（例如 t 取干净端），训练时同样使用，同时保留非对称 mask，训练与推理一致后缓存成立。

</details>

### F. 移位窗口剩下的 partial tile

平移后窗口优先序仍有 7 个 partial tile。它们来自哪些窗口？有没有办法让它们也变成 full？

<details>
<summary>答案</summary>

来自最后一行和最后一列的窗口（4 + 4 − 1 = 7）：循环平移把原本分处两侧的 token 拼进同一窗口，区域标签把窗口切成 2 或 4 块。在窗口内再按区域标签排序，可以把每块排成连续段，但段长不再是 tile 大小的整数倍。另一种做法是对边界窗口补齐（padding）而不是循环平移，代价是多算一些无效 token。

</details>

### G. 口述题（限时 2 分钟）

"为什么 token 级 sliding window 在 GPU 上往往不省时间，CalibAtt 和 STA 分别怎么解决？"

<details>
<summary>参考要点</summary>

先给结论：kernel 以 tile 为单位做矩阵乘，只有整块为空的 tile 能跳过。token 级 2D/3D 滑窗展平后切碎了每个 tile，几乎全是 partial，省 FLOPs 不省时间。STA 把滑窗定义在 tile 级，让稀疏天然对齐；CalibAtt 离线统计 tile 级 energy，把跨输入稳定的空 tile 写成 skip list，在线开销为零，所以在少步蒸馏模型上也有 1.57×。再补一句误差：丢掉的质量线性控制输出误差，这是 energy 阈值的依据。

</details>

### H. 带宽与稀疏度

先预测，再运行 `--bandwidth 0.5` 与 `--bandwidth 2.0`，比较 ε = 0.9 时保留的 tile 数。

<details>
<summary>答案</summary>

带宽越大，位置核越窄，attention 越局部，保留的 tile 越少；带宽小时核变宽，接近全局，块稀疏收益消失。高频位置编码让 attention 更局部，对应着更高的可稀疏度。

</details>

## 11. 来源

- Dao et al. *FlashAttention*, arXiv 2205.14135；Dao, *FlashAttention-2*, arXiv 2307.08691；Shah et al. *FlashAttention-3*, arXiv 2407.08608。
- Yehezkel et al. *Accelerating Text-to-Video Generation with Calibrated Sparse Attention*（CalibAtt），arXiv 2603.05503。
- Tan et al. *OminiControl2: Efficient Conditioning for Diffusion Transformers*，arXiv 2503.08280。
- Liu et al. *Swin Transformer*，arXiv 2103.14030；Hassani et al. *Neighborhood Attention Transformer*，arXiv 2204.07143。
- Zhang et al. *Fast Video Generation with Sliding Tile Attention*，arXiv 2502.04507；Xi et al. *Sparse VideoGen*，arXiv 2502.01776；Yang et al. *Sparse VideoGen2*，arXiv 2505.18875。
- Dong et al. *Flex Attention: A Programming Model for Generating Optimized Attention Kernels*，arXiv 2412.05496。
- Rahimi & Recht. *Random Features for Large-Scale Kernel Machines*，NeurIPS 2007。
