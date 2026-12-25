# 术语表

读书时忘了一个词，在这里查。每条用一句话说清它是什么，再链接到书中定义或推导它的那一节；推导、条件和例子都在那一节里。

- 只记得英文缩写，先查下面的[缩写索引](#英文缩写索引)。
- 只记得中文或英文全称，用浏览器的页内搜索。条目按书的九个部分排列，放在第一次正式讲它的那一章下面。
- 忘了符号的含义，查[符号表](notation.md)。

三种时间的方向在全书固定不变：离散步 $`t`$ 从 0（数据）数到 $`T`$（噪声），扩散时间 $`u`$ 从 0（数据）走到 1（噪声），流时间 $`t`$ 从 0（噪声）走到 1（数据）。换算见[符号表](notation.md#时间方向不可混用)。

## 英文缩写索引

| 缩写 | 全称 | 定义在 |
| --- | --- | --- |
| 3DGS | 3D Gaussian splatting | [20 §3](book/20-3d-representations.md#3-3d-高斯泼溅把求和从射线搬到物体上) |
| AdaGN | adaptive group normalization | [12 §2.4](book/12-architectures.md#24-时间怎样进入残差块) |
| adaLN | adaptive layer normalization | [12 §3.3](book/12-architectures.md#33-adaln-zero每个块从恒等映射出发) |
| ADD | adversarial diffusion distillation | [16 §7.1](book/16-distribution-matching.md#71-方法) |
| AR | autoregressive model | [02 §1.1](book/02-likelihood-models.md#11-链式分解) |
| bits/dim | bits per dimension | [02 §1.2](book/02-likelihood-models.md#12-teacher-forcing一次前向算出全部-d-项) |
| CD | consistency distillation | [15 §4.1](book/15-trajectory-distillation.md#41-一致性蒸馏cd) |
| CFG | classifier-free guidance | [10 §3](book/10-conditioning-guidance.md#3-classifier-free-guidance) |
| CFM | conditional flow matching | [07 §4.1](book/07-flow-matching.md#41-两个损失) |
| CG | classifier guidance | [10 §2.2](book/10-conditioning-guidance.md#22-classifier-guidance) |
| CM | consistency model | [15 §3.1](book/15-trajectory-distillation.md#31-定义两个条件) |
| CMMD | CLIP maximum mean discrepancy | [14 §5.1](book/14-evaluation.md#51-同均值同协方差的两个分布) |
| CNF | continuous normalizing flow | [02 §4.1](book/02-likelihood-models.md#41-从残差层到-ode) |
| CT | consistency training | [15 §4.2](book/15-trajectory-distillation.md#42-一致性训练ct不要教师) |
| D3PM | discrete denoising diffusion probabilistic models | [19 §6.1](book/19-discrete-autoregressive.md#61-正向过程) |
| DC-AE | deep compression autoencoder | [11 §6.5](book/11-latent-tokenizers.md#65-设计取舍与当前的三条路20242025) |
| DDIM | denoising diffusion implicit models | [09 §2.3](book/09-samplers.md#23-生成过程以及为什么不用重训) |
| DDPM | denoising diffusion probabilistic model, ancestral sampling | [05 §7.1](book/05-ddpm.md#71-祖先采样) |
| DDPO | denoising diffusion policy optimization | [10 §10.4](book/10-conditioning-guidance.md#104-边采样边学ddpo-与-flow-grpo) |
| DF | diffusion forcing | [18 §9.2](book/18-video-dit.md#92-做法每帧一个独立的噪声水平) |
| DiT | diffusion transformer | [12 §3](book/12-architectures.md#3-dit把去噪网络换成标准-transformer) |
| DMD | distribution matching distillation | [16 §2.2](book/16-distribution-matching.md#22-加噪之后) |
| DMD2 | improved distribution matching distillation | [16 §6.3](book/16-distribution-matching.md#63-dmd2两者相加) |
| DPM-Solver | diffusion probabilistic model solver | [09 §5.4](book/09-samplers.md#54-二阶dpm-solver-2) |
| DPM-Solver++ (2M) | multistep method | [09 §5.5](book/09-samplers.md#55-数据预测形式与多步法dpm-solver) |
| DPO | direct preference optimization | [10 §10.3](book/10-conditioning-guidance.md#103-从偏好学dpo-与-diffusion-dpo) |
| DSM | denoising score matching | [04 §3.4](book/04-score-langevin.md#34-推导去噪-score-matching-与显式-score-matching-只差常数) |
| EBM | energy-based model | [04 §0](book/04-score-langevin.md#0-动机不知道归一化常数怎样表示一个分布) |
| EDM | EDM preconditioning | [08 §5.2](book/08-parameterization-weighting.md#52-推导) |
| EG3D | efficient geometry-aware 3D GAN | [20 §4.4](book/20-3d-representations.md#44-eg3d只有-2d-照片也能学出-3d-分布) |
| ELBO | evidence lower bound | [02 §2.2](book/02-likelihood-models.md#22-推导一jensen-不等式) |
| ESM | explicit score matching | [04 §2.1](book/04-score-langevin.md#21-目标与困难) |
| FID | Fréchet Inception distance | [14 §2.7](book/14-evaluation.md#27-fid把它用在-inception-特征上) |
| FiLM | feature-wise linear modulation | [12 §2.4](book/12-architectures.md#24-时间怎样进入残差块) |
| FLOPs | floating-point operations | [12 §5.2](book/12-architectures.md#52-flops每块-24ld24l2d) |
| FM | flow matching | [07 §4.1](book/07-flow-matching.md#41-两个损失) |
| FPS | farthest point sampling | [23 §3.4](book/23-native-3d-4d.md#34-编码器把任意多个点收进-m-个向量) |
| FSQ | finite scalar quantization | [19 §2.3](book/19-discrete-autoregressive.md#23-tokenizer-的码本vqfsqlfq) |
| FVD | Fréchet video distance | [14 §7](book/14-evaluation.md#7-fvd同一个公式视频特征) |
| GAN | generative adversarial network | [03 §2.2](book/03-gans.md#22-两个网络的博弈) |
| GRPO | group relative policy optimization | [10 §10.4](book/10-conditioning-guidance.md#104-边采样边学ddpo-与-flow-grpo) |
| HBM | high-bandwidth memory | [13 §6.2](book/13-high-resolution-efficiency.md#62-硬件模型慢的大内存快的小缓存) |
| I2V | image-to-video | [17 §8](book/17-video-diffusion.md#8-一个完整的系统stable-video-diffusion) |
| iCT | improved consistency training | [15 §4.4](book/15-trajectory-distillation.md#44-设计取舍) |
| IKL | integral KL divergence | [16 §2.2](book/16-distribution-matching.md#22-加噪之后) |
| IS | Inception Score | [14 §2.7](book/14-evaluation.md#27-fid把它用在-inception-特征上) |
| ISM | implicit score matching | [04 §2.2](book/04-score-langevin.md#22-推导一维) |
| ISM（3D） | interval score matching | [21 §8.3](book/21-score-distillation.md#83-20232024-年的其他改法) |
| IWAE | importance weighted autoencoder | [02 §2.6](book/02-likelihood-models.md#26-iwae多采几个样本收紧下界) |
| JS | Jensen–Shannon divergence | [03 §3.2](book/03-gans.md#32-推导代回得到-js-散度) |
| JVP | Jacobian–vector product | [15 §5.1](book/15-trajectory-distillation.md#51-推导deltato0-的极限) |
| KID | kernel Inception distance | [14 §5.1](book/14-evaluation.md#51-同均值同协方差的两个分布) |
| KL | Kullback–Leibler divergence | [02 §2.3](book/02-likelihood-models.md#23-推导二log-p-减去一个-kl) |
| KL-reg | KL-regularized autoencoder | [11 §3.1](book/11-latent-tokenizers.md#31-模型与损失) |
| KR | Kantorovich–Rubinstein duality | [03 §6.2](book/03-gans.md#62-kantorovichrubinstein-对偶) |
| LADD | latent adversarial diffusion distillation | [16 §7.3](book/16-distribution-matching.md#73-所以判别器在补什么) |
| LCM | latent consistency model | [15 §4.4](book/15-trajectory-distillation.md#44-设计取舍) |
| LDM | latent diffusion model | [11 §1.6](book/11-latent-tokenizers.md#16-与扩散的关系两段分工) |
| LFQ | lookup-free quantization | [19 §2.3](book/19-discrete-autoregressive.md#23-tokenizer-的码本vqfsqlfq) |
| LGM | large multi-view Gaussian model | [22 §7.1](book/22-multiview-reconstruction.md#71-把-3d-输出变成一张图) |
| LoRA | low-rank adaptation | [21 §7.3](book/21-score-distillation.md#73-第二个-score-从哪来) |
| LPIPS | learned perceptual image patch similarity | [11 §5.5](book/11-latent-tokenizers.md#55-感知损失与对抗损失各做什么) |
| LRM | large reconstruction model | [22 §6.3](book/22-multiview-reconstruction.md#63-lrm图像到三平面的-transformer) |
| MAR | masked autoregressive model | [19 §5.4](book/19-discrete-autoregressive.md#54-从自回归到掩码自回归) |
| MaskGIT | masked generative image transformer | [19 §3.1](book/19-discrete-autoregressive.md#31-训练目标) |
| MDLM | masked diffusion language model | [19 §6.3](book/19-discrete-autoregressive.md#63-推导elbo-化为带权的填空损失) |
| MDM | Matryoshka diffusion models | [13 §4.2](book/13-high-resolution-efficiency.md#42-matryoshka把各分辨率一起扩散) |
| Min-SNR | Min-SNR weighting | [08 §7.3](book/08-parameterization-weighting.md#73-例几份常见配方) |
| MMD | maximum mean discrepancy | [14 §5.1](book/14-evaluation.md#51-同均值同协方差的两个分布) |
| MMDiT | multimodal diffusion transformer | [12 §4.2](book/12-architectures.md#42-mmdit-块) |
| NCSN | noise conditional score network | [04 §5.4](book/04-score-langevin.md#54-解决一列噪声水平从大到小退火) |
| NeRF | neural radiance field | [20 §2.6](book/20-3d-representations.md#26-nerf-剩下的两件事以及它的成本) |
| NF | normalizing flow | [02 §3](book/02-likelihood-models.md#3-归一化流用可逆变换精确计算密度) |
| NFE | number of function evaluations | [09 动机](book/09-samplers.md#动机同一个网络1000-步还是-20-步) |
| NLL | negative log-likelihood | [02 §0.1](book/02-likelihood-models.md#01-最大似然在优化什么) |
| ODE | ordinary differential equation | [02 §4.1](book/02-likelihood-models.md#41-从残差层到-ode) |
| OT | optimal transport coupling | [07 §7.1](book/07-flow-matching.md#71-最优传输耦合的直线不交叉) |
| PD | progressive distillation | [15 §2.1](book/15-trajectory-distillation.md#21-问题与做法) |
| PF-ODE | probability flow ODE | [06 §5.1](book/06-sde-probability-flow.md#51-概率流-ode同样的边缘分布没有噪声) |
| POMDP | partially observable Markov decision process | [26 §1.3](book/26-world-models.md#13-与-pomdp-的关系隐状态就是信念) |
| PSNR | peak signal-to-noise ratio | [11 §5.3](book/11-latent-tokenizers.md#53-推导从后验采样mse-恰好翻倍) |
| RAS | region-adaptive sampling | [25 §5.3](book/25-efficient-high-resolution.md#53-两种落地方式) |
| REINFORCE | score-function estimator | [02 §2.5](book/02-likelihood-models.md#25-重参数化让梯度穿过采样) |
| REPA | representation alignment | [11 §7](book/11-latent-tokenizers.md#7-表示对齐repa) |
| RF | rectified flow | [07 §6.1](book/07-flow-matching.md#61-rectification换耦合不换边缘) |
| rFID | reconstruction FID | [11 §5.7](book/11-latent-tokenizers.md#57-设计取舍) |
| RoPE | rotary position embedding | [18 §6.2](book/18-video-dit.md#62-推导一维) |
| RSSM | recurrent state-space model | [26 §2.1](book/26-world-models.md#21-问题与直觉) |
| SASNet | spatially-adaptive sinusoidal network | [24 §9.2](book/24-signal-frequency.md#92-做法冻结频率学习位置) |
| sCM | simplified, stabilized, scaled consistency models | [15 §5.3](book/15-trajectory-distillation.md#53-让它训得动scm) |
| SDE | stochastic differential equation | [06 §2.2](book/06-sde-probability-flow.md#22-itô-sde-与-eulermaruyama) |
| SDF | signed distance function | [20 §5.1](book/20-3d-representations.md#51-带符号距离场) |
| SDS | score distillation sampling | [21 §2.1](book/21-score-distillation.md#21-梯度的三个因子) |
| sg | stop-gradient | [11 §4.3](book/11-latent-tokenizers.md#43-直通估计) |
| SLAT | structured latent, TRELLIS | [23 §4.1](book/23-native-3d-4d.md#41-表示一组贴在表面格子上的向量) |
| SN | spectral normalization | [03 §6.4](book/03-gans.md#64-怎样实现-lipschitz-约束) |
| SNR | signal-to-noise ratio | [01 §4.5](book/01-probability-tools.md#45-看数字线性日程与信噪比) |
| SQNR | signal-to-quantization-noise ratio | [25 §8.1](book/25-efficient-high-resolution.md#81-推导量化噪声-delta212) |
| STE | straight-through estimator | [11 §4.3](book/11-latent-tokenizers.md#43-直通估计) |
| SVD | Stable Video Diffusion | [17 §8](book/17-video-diffusion.md#8-一个完整的系统stable-video-diffusion) |
| ToMe | token merging | [25 §2.1](book/25-efficient-high-resolution.md#21-问题与直觉) |
| TTUR | two time-scale update rule | [16 §4.3](book/16-distribution-matching.md#43-双时间尺度更新) |
| VAE | variational autoencoder | [02 §2](book/02-likelihood-models.md#2-vae给难积分找一个可优化的下界) |
| VAR | visual autoregressive modeling, next-scale prediction | [19 §4.3](book/19-discrete-autoregressive.md#43-next-scale-预测与块因果掩码) |
| VDM | variational diffusion models | [06 §8](book/06-sde-probability-flow.md#8-vdmsnr-视角与连续时间-elbo) |
| VE | variance exploding SDE | [06 §3.2](book/06-sde-probability-flow.md#32-ncsn-的极限是-ve-sde) |
| VecSet | vector set, 3DShape2VecSet | [23 §3.2](book/23-native-3d-4d.md#32-关键一步不再存位置) |
| VP | variance preserving SDE | [06 §3.1](book/06-sde-probability-flow.md#31-ddpm-的极限是-vp-sde) |
| VQ | vector quantization | [11 §4.2](book/11-latent-tokenizers.md#42-模型) |
| VQ-VAE | vector-quantized variational autoencoder | [11 §4](book/11-latent-tokenizers.md#4-vq-vae离散瓶颈) |
| VQGAN | vector-quantized GAN | [11 §5](book/11-latent-tokenizers.md#5-为什么-l2-重建是模糊的vqgan-的两项损失) |
| VSD | variational score distillation | [21 §7.2](book/21-score-distillation.md#72-一条引理三个方法) |
| WGAN | Wasserstein GAN | [03 §6.3](book/03-gans.md#63-wgan判别器变成-critic) |
| WGAN-GP | Wasserstein GAN with gradient penalty | [03 §6.4](book/03-gans.md#64-怎样实现-lipschitz-约束) |
| W₁ | earth mover's distance | [03 §6.1](book/03-gans.md#61-定义搬运质量的最小代价) |
| ZOH | zero-order hold | [25 §6.2](book/25-efficient-high-resolution.md#62-推导缓存是零阶保持误差正比于保持时长) |

## 一 · 基础

### 01 概率工具

- **变量替换**（change of variables）：可逆变换之后的密度，等于原密度除以体积的放大倍数，这个倍数是 Jacobian 行列式的绝对值。[01 §1.4](book/01-probability-tools.md#14-推导d-维与-jacobian)
- **经验分布**（empirical distribution）：把概率平均放在有限个训练样本上的分布。[01 动机](book/01-probability-tools.md#动机主线图的原材料)
- **潜变量模型**（latent-variable model）：先抽一个看不见的变量 $`z`$，再由它生成 $`x`$ 的模型；采样容易，边缘似然难算。[01 §2.1](book/01-probability-tools.md#21-条件化与边缘化)
- **重要性采样**（importance sampling）：换一个更常抽到重要区域的分布来采样，再乘密度比修正。[01 §2.3](book/01-probability-tools.md#23-三条出路) · [02 §2.1](book/02-likelihood-models.md#21-从重要性采样接上)
- **蒙特卡洛估计**（Monte Carlo estimation）：用 $`M`$ 个样本的平均代替期望，误差按 $`1/\sqrt M`$ 下降。[01 §3.1](book/01-probability-tools.md#31-独立样本1sqrt-m)
- **等效样本数**（effective sample size）：一批相关样本提供的精度，相当于多少个独立样本。[01 §3.2](book/01-probability-tools.md#32-相关样本等效样本数)
- **条件分布与边缘分布**（conditional and marginal distribution）：固定一张图加噪得到单个高斯，这是条件分布；对所有图平均得到高斯混合，这是边缘分布。[01 §4.3](book/01-probability-tools.md#43-条件是高斯边缘是混合)
- **信噪比**（signal-to-noise ratio, SNR）：信号系数与噪声系数的平方比 $`\alpha^2/\sigma^2`$，本书记作 $`S`$。[01 §4.5](book/01-probability-tools.md#45-看数字线性日程与信噪比) · [06 §3.3](book/06-sde-probability-flow.md#33-两者是同一族)

### 02 似然模型：自回归、VAE、归一化流

- **最大似然**（maximum likelihood）：选参数让训练数据在模型下的概率最大，等价于最小化数据分布到模型的 KL 散度。[02 §0.1](book/02-likelihood-models.md#01-最大似然在优化什么)
- **自回归模型**（autoregressive model, AR）：用链式法则把联合分布拆成一串“给定前面、预测下一个”的条件分布。[02 §1.1](book/02-likelihood-models.md#11-链式分解)
- **教师强制**（teacher forcing）：训练时把真实的前缀喂给网络，各位置的损失一次前向并行算完。[02 §1.2](book/02-likelihood-models.md#12-teacher-forcing一次前向算出全部-d-项)
- **每维比特数**（bits per dimension, bits/dim）：负对数似然除以维数再换成比特，是图像似然的通用单位。[02 §1.2](book/02-likelihood-models.md#12-teacher-forcing一次前向算出全部-d-项)
- **因果掩码**（causal mask）：让每个位置只能读取它之前的输入，防止答案泄漏。[02 §1.3](book/02-likelihood-models.md#13-输入移位与因果掩码)
- **证据下界**（evidence lower bound, ELBO）：对数似然的一个可以计算、可以优化的下界。[02 §2.2](book/02-likelihood-models.md#22-推导一jensen-不等式)
- **变分自编码器**（variational autoencoder, VAE）：用编码器给出近似后验、解码器重建数据，以 ELBO 为目标训练的潜变量模型。[02 §2](book/02-likelihood-models.md#2-vae给难积分找一个可优化的下界)
- **摊销推断**（amortized inference）：用一个网络直接输出每个样本的近似后验，省去逐样本优化。[02 §2.4](book/02-likelihood-models.md#24-重建项与-kl-项)
- **重参数化**（reparameterization trick）：把随机样本写成固定噪声的确定性函数，让梯度穿过采样回到分布参数。[02 §2.5](book/02-likelihood-models.md#25-重参数化让梯度穿过采样)
- **REINFORCE 估计**（score-function estimator, REINFORCE）：用“函数值乘对数概率的梯度”估计期望的梯度，不要求函数可导，方差较大。[02 §2.5](book/02-likelihood-models.md#25-重参数化让梯度穿过采样)
- **重要性加权自编码器**（importance weighted autoencoder, IWAE）：每个数据多抽几个潜变量再取对数平均，得到更紧的下界。[02 §2.6](book/02-likelihood-models.md#26-iwae多采几个样本收紧下界)
- **后验坍缩**（posterior collapse）：编码器输出退回先验、潜变量不携带信息的 VAE 失效方式。[02 §2.7](book/02-likelihood-models.md#27-vae-的设计取舍)
- **归一化流**（normalizing flow, NF）：用一串可逆变换把噪声变成数据，并用变量替换精确算密度。[02 §3](book/02-likelihood-models.md#3-归一化流用可逆变换精确计算密度)
- **耦合层**（coupling layer）：一半坐标不动，用它们决定另一半怎样缩放平移，使 Jacobian 成为三角矩阵。[02 §3.3](book/02-likelihood-models.md#33-耦合层三角-jacobian)
- **去量化**（dequantization）：给整数像素加 $`[0,1)`$ 内的噪声，让连续密度模型可以合法地拟合离散数据。[02 §3.5](book/02-likelihood-models.md#35-离散数据均匀去量化)
- **连续归一化流**（continuous normalizing flow, CNF）：把流的层数推到无穷，用一个 ODE 的解充当可逆变换。[02 §4.1](book/02-likelihood-models.md#41-从残差层到-ode)
- **Hutchinson 迹估计**（Hutchinson trace estimator）：用随机向量与 Jacobian 的乘积无偏估计矩阵的迹，省去逐维求导。[02 §4.4](book/02-likelihood-models.md#44-计算似然增广-ode-与散度的成本)

### 03 GAN 与对抗训练

- **生成对抗网络**（generative adversarial network, GAN）：生成器把噪声变成样本，判别器分辨真假，两者交替训练。[03 §2.2](book/03-gans.md#22-两个网络的博弈)
- **最优判别器**（optimal discriminator）：生成器固定时最好的判别器，它的 logit 等于真假两个密度之比的对数。[03 §3.1](book/03-gans.md#31-推导最优判别器)
- **Jensen–Shannon 散度**（Jensen–Shannon divergence, JS）：两个分布各自到它们平均分布的 KL 散度的平均。[03 §3.2](book/03-gans.md#32-推导代回得到-js-散度)
- **非饱和损失**（non-saturating loss）：生成器改为最大化“假样本被判为真”的对数概率，在判别器占上风时仍有梯度。[03 §4.1](book/03-gans.md#41-推导对-logit-求导)
- **Wasserstein-1 距离**（earth mover's distance, W₁）：把一堆质量搬成另一堆所需的最小“质量乘距离”。[03 §6.1](book/03-gans.md#61-定义搬运质量的最小代价)
- **Kantorovich–Rubinstein 对偶**（Kantorovich–Rubinstein duality, KR）：把最小搬运成本改写成在所有 1-Lipschitz 函数上取最大的期望之差。[03 §6.2](book/03-gans.md#62-kantorovichrubinstein-对偶)
- **Lipschitz 约束**（Lipschitz constraint）：限制函数输出的变化不超过输入变化的固定倍数。[03 §6.2](book/03-gans.md#62-kantorovichrubinstein-对偶)
- **WGAN**（Wasserstein GAN）：用 Wasserstein-1 距离训练的 GAN，判别器换成输出实数分数的 critic。[03 §6.3](book/03-gans.md#63-wgan判别器变成-critic)
- **梯度惩罚**（gradient penalty）：惩罚 critic 的梯度范数偏离 1，用来近似实现 Lipschitz 约束；WGAN 加上它就是 WGAN-GP。[03 §6.4](book/03-gans.md#64-怎样实现-lipschitz-约束)
- **谱归一化**（spectral normalization, SN）：把每层权重除以它的最大奇异值，从结构上控制 Lipschitz 常数。[03 §6.4](book/03-gans.md#64-怎样实现-lipschitz-约束)
- **模式崩溃**（mode collapse）：生成器只产出少数几类样本，丢掉其余种类。[03 §7](book/03-gans.md#7-模式崩溃)

## 二 · 扩散与流

### 04 Score 与 Langevin 动力学

- **能量模型**（energy-based model, EBM）：用一个不受约束的能量函数表示未归一化的密度。[04 §0](book/04-score-langevin.md#0-动机不知道归一化常数怎样表示一个分布)
- **score**（score function）：对数密度对样本的梯度 $`\nabla_x\log p(x)`$，指向密度上升最快的方向。[04 §1.1](book/04-score-langevin.md#11-定义与直觉)
- **隐式 score matching**（implicit score matching, ISM）：用分部积分把未知的真实 score 换成模型自身的散度，只需样本就能训练。[04 §2.2](book/04-score-langevin.md#22-推导一维)
- **去噪 score matching**（denoising score matching, DSM）：给数据加噪，回归加噪核的 score；最优解就是带噪边缘分布的 score。[04 §3.4](book/04-score-langevin.md#34-推导去噪-score-matching-与显式-score-matching-只差常数)
- **Tweedie 公式**（Tweedie's formula）：给定带噪样本时干净数据的平均值，等于带噪样本加上噪声方差乘 score。[04 §3.3](book/04-score-langevin.md#33-tweedie-公式最优去噪器是后验均值)
- **后验均值去噪器**（posterior-mean denoiser）：均方误差下的最优去噪器，输出所有可能原图的加权平均。[04 §3.3](book/04-score-langevin.md#33-tweedie-公式最优去噪器是后验均值)
- **Langevin 动力学**（Langevin dynamics）：反复沿 score 走一小步并加一点新噪声，最终按目标分布出样本。[04 §4.1](book/04-score-langevin.md#41-更新规则)
- **流形假设**（manifold hypothesis）：自然数据集中在高维空间里的低维曲面附近。[04 §5.1](book/04-score-langevin.md#51-困难一数据在低维流形上score-没有定义)
- **退火 Langevin 采样**（annealed Langevin dynamics）：从大噪声到小噪声逐级运行 Langevin，先定大局再补细节。[04 §5.4](book/04-score-langevin.md#54-解决一列噪声水平从大到小退火)
- **噪声条件 score 网络**（noise conditional score network, NCSN）：一个网络以噪声水平为输入，同时学习所有噪声级的 score。[04 §5.4](book/04-score-langevin.md#54-解决一列噪声水平从大到小退火)

### 05 DDPM：离散时间扩散的定义、训练与采样

- **正向过程**（forward process）：按固定规则逐步给数据加高斯噪声，直到接近纯噪声的马尔可夫链。[05 §2.1](book/05-ddpm.md#21-定义与一步闭式)
- **噪声日程**（noise schedule）：规定每个时刻信号留多少、噪声加多少的一组系数。[05 §2.1](book/05-ddpm.md#21-定义与一步闭式) · [08 §6.1](book/08-parameterization-weighting.md#61-日程是什么它影响哪里)
- **扩散后验**（forward-process posterior）：已知原图和当前带噪图时，上一步的分布 $`q(x_{t-1}\mid x_t,x_0)`$，它是高斯。[05 §3.3](book/05-ddpm.md#33-推导配方)
- **反向过程**（reverse process）：从噪声出发、每步用网络给出的高斯往回走的生成链。[05 §4.1](book/05-ddpm.md#41-模型)
- **扩散 ELBO**（diffusion ELBO）：把扩散模型的负对数似然上界拆成每一步一个 KL 散度。[05 §5.5](book/05-ddpm.md#55-把期望写成-kl)
- **ε 预测**（noise prediction）：让网络猜加进去的噪声，再由它换算出去噪均值。[05 §6.2](book/05-ddpm.md#62-ε-参数化)
- **简化损失**（simple loss, $`L_{\mathrm{simple}}`$）：去掉 ELBO 各步权重后的噪声均方误差，是 DDPM 实际使用的目标。[05 §6.4](book/05-ddpm.md#64-丢掉权重l_mathrmsimple)
- **DDPM 与祖先采样**（denoising diffusion probabilistic model, ancestral sampling, DDPM）：DDPM 是用上面这套正反向链训练的模型；祖先采样指按反向链一步步抽样，每步加一次新噪声。[05 §7.1](book/05-ddpm.md#71-祖先采样)
- **cosine 日程**（cosine schedule）：让信号系数按余弦曲线下降，避免线性日程后段过早变成纯噪声。[05 §8.3](book/05-ddpm.md#83-cosine-日程)

### 06 SDE 统一视角与概率流 ODE

- **布朗运动**（Wiener process）：连续时间的随机游走，一段时间内的增量是方差等于时长的高斯。[06 §2.1](book/06-sde-probability-flow.md#21-噪声项为什么是-sqrtdelta-u)
- **随机微分方程**（stochastic differential equation, SDE）：每一瞬间由确定的漂移和随机的扩散两部分推动的方程。[06 §2.2](book/06-sde-probability-flow.md#22-itô-sde-与-eulermaruyama)
- **Euler–Maruyama 方法**（Euler–Maruyama method）：模拟 SDE 的最简单办法：每步加上漂移乘步长，再加标准差为步长平方根倍的噪声。[06 §2.2](book/06-sde-probability-flow.md#22-itô-sde-与-eulermaruyama)
- **方差保持 SDE**（variance preserving SDE, VP）：DDPM 的连续极限，信号缩小、噪声增大，单位方差的数据总方差不变。[06 §3.1](book/06-sde-probability-flow.md#31-ddpm-的极限是-vp-sde)
- **方差爆炸 SDE**（variance exploding SDE, VE）：NCSN 的连续极限，信号不缩放，只不断叠加噪声。[06 §3.2](book/06-sde-probability-flow.md#32-ncsn-的极限是-ve-sde)
- **Fokker–Planck 方程**（Fokker–Planck equation）：描述 SDE 的样本密度怎样随时间变化的方程。[06 §4.2](book/06-sde-probability-flow.md#42-完整推导)
- **概率流 ODE**（probability flow ODE, PF-ODE）：与扩散 SDE 每个时刻边缘分布都相同的确定性方程。[06 §5.1](book/06-sde-probability-flow.md#51-概率流-ode同样的边缘分布没有噪声)
- **反向时间 SDE**（reverse-time SDE）：从噪声端走回数据端的随机方程，漂移里多出一项 score。[06 §5.2](book/06-sde-probability-flow.md#52-反向时间-sde)
- **变分扩散模型**（variational diffusion models, VDM）：用信噪比改写扩散 ELBO，说明连续时间的 ELBO 只取决于日程的两个端点。[06 §8](book/06-sde-probability-flow.md#8-vdmsnr-视角与连续时间-elbo)

### 07 Flow matching 与 rectified flow

- **连续性方程**（continuity equation）：概率不凭空产生的数学写法：某处密度的减少等于净流出的概率。[07 §2.2](book/07-flow-matching.md#22-多维散度)
- **散度**（divergence）：速度场在一点向外净流出的强度。[07 §2.2](book/07-flow-matching.md#22-多维散度)
- **耦合**（coupling）：规定哪个噪声与哪个数据配成一对的联合分布。[07 §3.1](book/07-flow-matching.md#31-条件路径一对端点一条直线)
- **条件速度场**（conditional velocity）：端点固定时路径的速度；直线路径上就是常数 $`x-\epsilon`$。[07 §3.1](book/07-flow-matching.md#31-条件路径一对端点一条直线)
- **边缘速度场**（marginal velocity）：经过同一位置的所有条件速度的平均，它推动整个分布从噪声走到数据。[07 §3.3](book/07-flow-matching.md#33-推导哪个速度场生成边缘路径)
- **流匹配**（flow matching, FM）：用网络回归速度场来学习从噪声到数据的运输。[07 §4.1](book/07-flow-matching.md#41-两个损失)
- **条件流匹配**（conditional flow matching, CFM）：改为回归单对端点的条件速度，梯度与回归边缘速度相同，而且算得出来。[07 §4.1](book/07-flow-matching.md#41-两个损失)
- **高斯路径**（Gaussian probability path）：形如“系数乘数据加系数乘高斯噪声”的概率路径，扩散与流匹配都属于它。[07 §5.1](book/07-flow-matching.md#51-一般的高斯路径)
- **整流**（rectification）：用学到的 ODE 把每个噪声点送到终点，以新的起止点重新配对，边缘分布不变。[07 §6.1](book/07-flow-matching.md#61-rectification换耦合不换边缘)
- **整流流**（rectified flow, RF）：在噪声与数据的直线连线上回归速度得到的 ODE。[07 §6.1](book/07-flow-matching.md#61-rectification换耦合不换边缘)
- **回流**（reflow）：重复做整流，用新配对再训练，让轨迹越来越直。[07 §6.2](book/07-flow-matching.md#62-reflow把-rectification-迭代起来)
- **直度**（straightness）：轨迹速度与首尾连线速度的平均平方差，为零时一步 Euler 就精确。[07 §6.2](book/07-flow-matching.md#62-reflow把-rectification-迭代起来)
- **最优传输耦合**（optimal transport coupling, OT）：总搬运距离平方最小的配对方式，配对直线互不交叉。[07 §7.1](book/07-flow-matching.md#71-最优传输耦合的直线不交叉)
- **随机插值**（stochastic interpolant）：在任意两个分布的样本之间插值并可加中途噪声的统一框架。[07 §8.1](book/07-flow-matching.md#81-interpolant)

### 08 参数化、噪声日程与损失加权

- **对数信噪比**（log-SNR）：$`\ell=\log(\alpha^2/\sigma^2)`$，比较不同日程时唯一有内容的坐标。[08 §1.2](book/08-parameterization-weighting.md#12-snr-是唯一有内容的坐标)
- **预测目标**（prediction target, parameterization）：网络可以输出干净图、噪声、$`v`$、score 或流速度，它们可以线性互换。[08 §2.1](book/08-parameterization-weighting.md#21-五个目标都是-x_0-与-epsilon-的线性组合)
- **v 预测**（v-prediction）：预测噪声与数据的一个旋转组合，在纯噪声端和纯数据端都不退化。[08 §4.2](book/08-parameterization-weighting.md#42-推导v-的换算系数有界两端标签都有内容) · [08 §2.3](book/08-parameterization-weighting.md#23-vp-路径上的几何v-是转过-90-的方向)
- **隐式权重**（implicit weighting）：换一种预测目标的均方误差，等于给干净图误差乘上一个信噪比的函数。[08 §3.1](book/08-parameterization-weighting.md#31-推导)
- **EDM 预条件化**（EDM preconditioning, EDM）：在网络外包一层随噪声水平变化的缩放，使输入和回归目标都是单位方差。[08 §5.2](book/08-parameterization-weighting.md#52-推导)
- **零终端信噪比**（zero terminal SNR）：要求训练日程的最后一步是真正的纯噪声，与采样起点一致。[08 §6.2](book/08-parameterization-weighting.md#62-问题终端-snr-不为零) · [08 §6.4](book/08-parameterization-weighting.md#64-修正)
- **有效权重**（effective weight）：把日程、时间采样、损失权重和预测目标合成一条对数信噪比上的曲线。[08 §7.2](book/08-parameterization-weighting.md#72-推导换到-log-s-坐标一份配方化成一条曲线)
- **logit-normal 采样**（logit-normal timestep sampling）：训练时多抽中间时刻、少抽两端的时间分布。[08 §7.3](book/08-parameterization-weighting.md#73-例几份常见配方)
- **Min-SNR 加权**（Min-SNR weighting, Min-SNR）：把信噪比截断在一个上限，避免低噪声步主导训练。[08 §7.3](book/08-parameterization-weighting.md#73-例几份常见配方)

### 09 采样器

- **函数求值次数**（number of function evaluations, NFE）：采样一次要调用网络多少次，是比较采样器的成本单位。[09 动机](book/09-samplers.md#动机同一个网络1000-步还是-20-步) · [27 §4.4](book/27-research.md#44-公平的-nfe-比较)
- **离散化误差**（discretization error）：用有限步代替连续方程造成的偏差，步数增加时减小。[09 动机](book/09-samplers.md#动机同一个网络1000-步还是-20-步)
- **截断误差**（truncation error）：数值格式每走一步丢掉的 Taylor 高阶项；Euler 单步是 $`O(h^2)`$，累积后是 $`O(h)`$。[09 §4.2](book/09-samplers.md#42-euler局部-oh2全局一阶)
- **DDIM**（denoising diffusion implicit models）：保持每个时刻边缘分布不变的一族采样器，用同一个 DDPM 网络，可以跳步。[09 §2.3](book/09-samplers.md#23-生成过程以及为什么不用重训) · [09 §2.5](book/09-samplers.md#25-跳步)
- **随机性参数 η**（eta）：DDIM 里控制每步新加多少噪声的旋钮：0 为确定性采样，1 为祖先采样。[09 §2.4](book/09-samplers.md#24-参数-eta从-ddpm-到确定性采样)
- **Heun 方法**（Heun's method）：先试走一步，再用起终点斜率的平均重走，每步两次调用的二阶方法。[09 §4.3](book/09-samplers.md#43-heun局部-oh3全局二阶)
- **指数积分器**（exponential integrator）：精确解出方程的线性部分，只对网络那一部分做近似。[09 §5.2](book/09-samplers.md#52-推导常数变易法)
- **DPM-Solver**（diffusion probabilistic model solver）：在半对数信噪比坐标上做指数积分的高阶扩散求解器。[09 §5.4](book/09-samplers.md#54-二阶dpm-solver-2)
- **多步法**（multistep method, DPM-Solver++ (2M)）：复用前几步的网络输出提高精度，每步仍只调用一次网络。[09 §5.5](book/09-samplers.md#55-数据预测形式与多步法dpm-solver)
- **ρ 网格**（EDM ρ-schedule）：用一个参数控制噪声水平的疏密，把更多步数放在低噪声端。[09 §6.3](book/09-samplers.md#63-edm-的-rho-网格)
- **churn**（stochastic churn）：每步先加一点噪声抬高噪声水平，再确定性地走下来，用随机性修正累积误差。[09 §8.3](book/09-samplers.md#83-edm-的-churn先加噪再确定地走)

### 10 条件生成与引导

- **引导**（guidance）：采样时有意加强条件的影响，用多样性换取质量与条件一致性。[10 §1.2](book/10-conditioning-guidance.md#12-缺口学到的条件分布太宽)
- **分类器引导**（classifier guidance, CG）：在 score 上加一个带噪图像分类器的梯度，把样本推向目标类别。[10 §2.2](book/10-conditioning-guidance.md#22-classifier-guidance)
- **无分类器引导**（classifier-free guidance, CFG）：把带条件与不带条件的两次预测之差放大 $`w`$ 倍；$`w=1`$ 就是不引导。[10 §3](book/10-conditioning-guidance.md#3-classifier-free-guidance)
- **条件丢弃**（condition dropout）：训练时以小概率把条件换成空条件，让一个网络同时学会两种预测。[10 §3.2](book/10-conditioning-guidance.md#32-一个网络同时学两个模型条件丢弃)
- **负向提示词**（negative prompt）：把引导里的空条件换成不想要的描述，使样本远离它。[10 §3.3](book/10-conditioning-guidance.md#33-推导换参数化式子不变)
- **引导蒸馏**（guidance distillation）：把引导强度作为网络输入，让学生一次前向给出引导后的结果。[10 §3.4](book/10-conditioning-guidance.md#34-代码引导采样)
- **过饱和**（oversaturation）：引导过强时颜色和对比度超出真实范围的现象。[10 §6](book/10-conditioning-guidance.md#6-大引导强度为什么过饱和在数据预测空间看)
- **动态阈值**（dynamic thresholding）：按高分位数裁剪并缩放预测的干净图，把越界像素拉回合法范围。[10 §6.3](book/10-conditioning-guidance.md#63-修正方法)
- **引导区间**（guidance interval）：只在中间一段噪声水平做引导，减少多样性损失与过饱和。[10 §7.1](book/10-conditioning-guidance.md#71-guidance-interval)
- **自引导**（autoguidance）：用同一条件下更差的模型代替空条件分支，提升质量而少损失多样性。[10 §7.2](book/10-conditioning-guidance.md#72-autoguidance)
- **交叉注意力**（cross-attention）：图像特征当查询，文本 token 当键和值，让每个位置各取所需。[10 §8.1](book/10-conditioning-guidance.md#81-三种接口)
- **ControlNet**：复制一份预训练编码器接收边缘、姿态等条件图，再加回冻结的主干。[10 §9.2](book/10-conditioning-guidance.md#92-结构)
- **零初始化**（zero initialization）：把新支路的输出层初始化为零，起步时不改变原模型，但梯度不为零。[10 §9.3](book/10-conditioning-guidance.md#93-推导零初始化为什么既不改输出又能学)
- **IP-Adapter**（image prompt adapter）：为参考图新增一组交叉注意力的键与值，让冻结模型接受图像提示。[10 §9.6](book/10-conditioning-guidance.md#96-相邻方案)
- **奖励作弊**（reward hacking）：优化得太狠时，模型去钻打分器的漏洞，分数上涨而真实质量下降。[10 §10.1](book/10-conditioning-guidance.md#101-目标与最优解) · [26 §10.3](book/26-world-models.md#103-打分选最好同一个陷阱)
- **直接偏好优化**（direct preference optimization, DPO）：用“两个输出哪个更好”的标注直接微调生成模型，不单独训练奖励模型；扩散版把似然比换成去噪误差之差。[10 §10.3](book/10-conditioning-guidance.md#103-从偏好学dpo-与-diffusion-dpo)
- **去噪扩散策略优化**（denoising diffusion policy optimization, DDPO）：把采样链当成一串决策，用每步高斯的对数概率做策略梯度，打分器可以是黑箱。[10 §10.4](book/10-conditioning-guidance.md#104-边采样边学ddpo-与-flow-grpo)
- **组相对策略优化**（group relative policy optimization, GRPO）：同一提示词采一组样本，用组内归一化的得分作优势；Flow-GRPO 先把 ODE 换成边缘相同的 SDE 再用它。[10 §10.4](book/10-conditioning-guidance.md#104-边采样边学ddpo-与-flow-grpo)

## 三 · 表示与架构

### 11 潜空间与 tokenizer

- **率失真**（rate–distortion）：给定允许的误差，最少要用多少比特来描述数据。[11 §1.2](book/11-latent-tokenizers.md#12-推导单个高斯分量)
- **逆注水**（reverse water-filling）：只给方差高于水位的分量分配比特，其余分量直接丢掉。[11 §1.3](book/11-latent-tokenizers.md#13-推导多个分量与逆注水)
- **潜空间扩散**（latent diffusion model, LDM）：先把图像压缩成小的潜变量，再在潜变量上做扩散。[11 §1.6](book/11-latent-tokenizers.md#16-与扩散的关系两段分工)
- **KL 正则自编码器**（KL-regularized autoencoder, KL-reg）：给潜变量加很弱的 KL 约束，只限制幅度，几乎不损失重建。[11 §3.1](book/11-latent-tokenizers.md#31-模型与损失)
- **缩放因子**（scaling factor）：乘在潜变量上的常数，使其标准差接近 1，与噪声日程匹配。[11 §3.2](book/11-latent-tokenizers.md#32-问题潜变量的尺度不是-1)
- **向量量化**（vector quantization, VQ）：把连续向量换成码本里离它最近的一个码，从而得到离散 token。[11 §4.2](book/11-latent-tokenizers.md#42-模型)
- **直通估计**（straight-through estimator, STE）：前向用量化后的值，反向当作没有量化，让梯度传到编码器。[11 §4.3](book/11-latent-tokenizers.md#43-直通估计)
- **停止梯度**（stop-gradient, sg）：前向照常取值、反向梯度为零的运算。[11 §4.3](book/11-latent-tokenizers.md#43-直通估计)
- **承诺损失**（commitment loss）：把编码器输出拉向它选中的码，使直通估计保持准确。[11 §4.4](book/11-latent-tokenizers.md#44-推导三项损失梯度各去哪里)
- **码本坍缩**（codebook collapse）：只有少数码被反复使用，大部分码从不被选中。[11 §4.6](book/11-latent-tokenizers.md#46-码本坍缩)
- **VQGAN**（vector-quantized GAN）：在 VQ 自编码器上加感知损失和对抗损失，重建更清晰。[11 §5](book/11-latent-tokenizers.md#5-为什么-l2-重建是模糊的vqgan-的两项损失)
- **感知损失**（learned perceptual image patch similarity, LPIPS）：在预训练网络的特征空间里比较两张图，对微小错位比逐像素误差宽容。[11 §5.5](book/11-latent-tokenizers.md#55-感知损失与对抗损失各做什么)
- **重建 FID**（reconstruction FID, rFID）：用自编码器的重建图与原图算出的 FID，衡量 tokenizer 本身的损失。[11 §5.7](book/11-latent-tokenizers.md#57-设计取舍)
- **压缩率**（downsampling factor）：潜变量边长缩小的倍数；f8c4 表示边长缩 8 倍、4 个通道。[11 §6.1](book/11-latent-tokenizers.md#61-记账三个数)
- **表示对齐**（representation alignment, REPA）：训练时让扩散网络的中间特征贴近预训练视觉模型对干净图的特征。[11 §7](book/11-latent-tokenizers.md#7-表示对齐repa)

### 12 网络架构：U-Net 到 DiT

- **U-Net**：先逐级降分辨率再逐级升回来的卷积网络，同级之间用跳连传递细节。[12 §2.1](book/12-architectures.md#21-结构)
- **时间嵌入**（timestep embedding）：用一组不同频率的正弦余弦把时间标量变成向量。[12 §2.3](book/12-architectures.md#23-时间嵌入)
- **特征调制**（FiLM / AdaGN）：由条件算出缩放和平移系数，作用在归一化后的特征上。[12 §2.4](book/12-architectures.md#24-时间怎样进入残差块)
- **扩散 Transformer**（diffusion transformer, DiT）：用标准 Transformer 处理图像 patch 的去噪网络。[12 §3](book/12-architectures.md#3-dit把去噪网络换成标准-transformer)
- **patch 化**（patchify）：把潜变量切成小方块，每块线性映射成一个 token。[12 §3.1](book/12-architectures.md#31-patchify从网格到-token)
- **adaLN-Zero**（adaptive layer norm with zero initialization）：由时间和类别产生缩放、平移与门控，门控初始为零，每个块从恒等映射起步。[12 §3.3](book/12-architectures.md#33-adaln-zero每个块从恒等映射出发)
- **多模态 DiT**（multimodal diffusion transformer, MMDiT）：文本与图像各有一套权重，但在同一次注意力里互相读取。[12 §4.2](book/12-architectures.md#42-mmdit-块)
- **浮点运算量**（floating-point operations, FLOPs）：一次前向的乘法与加法总次数，一次乘加记 2 次；DiT 每块约为 $`24Ld^2+4L^2d`$，$`L`$ 是 token 数，$`d`$ 是宽度。[12 §5.2](book/12-architectures.md#52-flops每块-24ld24l2d)

### 13 高分辨率生成与效率

- **日程平移**（schedule shift）：分辨率升高时把对数信噪比整体下移，使各分辨率看到同样的破坏程度。[13 §2.1](book/13-high-resolution-efficiency.md#21-推导在-ell-上平移-2log-r)
- **时间步平移**（timestep shifting）：线性路径上的日程平移，把时间网格向噪声端推，为高分辨率多留高噪声步。[13 §2.2](book/13-high-resolution-efficiency.md#22-推导线性路径上的时间步平移sd3) · [24 §6.2](book/24-signal-frequency.md#62-时间平移从截止频率推出来)
- **级联扩散**（cascaded diffusion）：先生成小图，再由若干超分辨率扩散模型逐级放大。[13 §3.1](book/13-high-resolution-efficiency.md#31-级联把一个难问题拆成几个条件生成问题)
- **噪声条件增强**（noise conditioning augmentation）：给上一级的输出加噪再当条件，缩小训练与测试时条件的差距。[13 §3.3](book/13-high-resolution-efficiency.md#33-推导给条件加噪缩小两种分布的差距)
- **重叠分块融合**（MultiDiffusion）：在大画布的重叠窗口上分别去噪，重叠处取平均。[13 §5.2](book/13-high-resolution-efficiency.md#52-推导融合步是最小二乘解是逐像素平均)
- **FlashAttention**：结果与普通注意力相同，但不把 $`N\times N`$ 分数写回显存的分块实现。[13 §6.6](book/13-high-resolution-efficiency.md#66-flashattention-改了什么没改什么)
- **线性注意力**（linear attention）：把相似度写成特征内积，先汇总键和值，使成本随 token 数线性增长。[13 §7.1](book/13-high-resolution-efficiency.md#71-推导线性注意力)

### 14 评价

- **Fréchet 距离**（Fréchet distance）：两个高斯之间的 2-Wasserstein 距离，由均值差和协方差算出。[14 §2.1](book/14-evaluation.md#21-定义最便宜的配对)
- **FID**（Fréchet Inception distance）：在 Inception 特征上，把真实图与生成图各拟合成高斯再算 Fréchet 距离的平方，越低越好。[14 §2.7](book/14-evaluation.md#27-fid把它用在-inception-特征上)
- **Inception Score**（IS）：奖励单张图类别明确、整体类别多样的指标，不与真实数据比较。[14 §2.7](book/14-evaluation.md#27-fid把它用在-inception-特征上)
- **FID∞**（FID infinity）：用几个样本数算 FID，再外推到无穷多样本，去掉有限样本偏差。[14 §3.4](book/14-evaluation.md#34-后果与-fid-外推)
- **精度与召回**（precision and recall）：精度看生成样本是否落在真实数据的范围里，召回看真实数据是否被生成分布覆盖。[14 §4.1](book/14-evaluation.md#41-定义两个支撑集互相检验)
- **最大均值差异**（maximum mean discrepancy, MMD）：用核函数直接比较两批样本的相似度，不假设高斯；KID 与 CMMD 都是它的应用。[14 §5.1](book/14-evaluation.md#51-同均值同协方差的两个分布)
- **CLIP 分数**（CLIP score）：图像与文本在 CLIP 空间里的余弦相似度，衡量图文是否对应。[14 §6.1](book/14-evaluation.md#61-定义)
- **FVD**（Fréchet video distance）：把 FID 的特征网络换成视频网络 I3D，用来评价一批视频。[14 §7](book/14-evaluation.md#7-fvd同一个公式视频特征) · [17 §9.3](book/17-video-diffusion.md#93-fvd-的内容偏好)
- **记忆**（memorization）：模型复述训练样本；有限训练集上损失的精确最小值点就是记忆。[14 §8.1](book/14-evaluation.md#81-训练目标的经验最优解就是记忆)

## 四 · 少步生成

### 15 轨迹蒸馏与一致性模型

- **流映射**（flow map）：把 ODE 在一个时刻的状态直接送到另一个时刻的函数。[15 §1.1](book/15-trajectory-distillation.md#11-求解器的下限)
- **渐进蒸馏**（progressive distillation, PD）：学生一步模仿教师两步，每轮步数减半。[15 §2.1](book/15-trajectory-distillation.md#21-问题与做法)
- **一致性函数**（consistency function）：把同一条轨迹上的任意一点都送到同一个终点（数据端）的函数。[15 §3.1](book/15-trajectory-distillation.md#31-定义两个条件)
- **一致性模型**（consistency model, CM）：用网络拟合一致性函数，从而一步或几步生成。[15 §3.1](book/15-trajectory-distillation.md#31-定义两个条件)
- **一致性蒸馏**（consistency distillation, CD）：用教师走一小步得到相邻点，要求学生在两点输出相同。[15 §4.1](book/15-trajectory-distillation.md#41-一致性蒸馏cd)
- **一致性训练**（consistency training, CT）：不用教师，用同一对数据和噪声构造相邻两点来训练一致性模型。[15 §4.2](book/15-trajectory-distillation.md#42-一致性训练ct不要教师)
- **潜空间一致性模型**（latent consistency model, LCM）：在潜空间上做带引导的一致性蒸馏。[15 §4.4](book/15-trajectory-distillation.md#44-设计取舍)
- **Jacobian 向量积**（Jacobian–vector product, JVP）：函数沿给定方向的导数，一次前向模式微分即可得到。[15 §5.1](book/15-trajectory-distillation.md#51-推导deltato0-的极限)
- **sCM**（simplified, stabilized, scaled consistency models）：换用三角函数坐标 TrigFlow 并稳定切向量，让连续时间一致性模型可以大规模训练。[15 §5.3](book/15-trajectory-distillation.md#53-让它训得动scm)
- **平均速度**（average velocity）：一段轨迹的位移除以时长，知道它就能一步跨过这段。[15 §7.1](book/15-trajectory-distillation.md#71-想法直接学平均速度)
- **MeanFlow**：利用平均速度与瞬时速度的恒等式，从头训练一步生成模型。[15 §7.2](book/15-trajectory-distillation.md#72-推导meanflow-恒等式)
- **shortcut 模型**（shortcut model）：把步长也作为输入，要求走一大步等于连走两小步。[15 §8.1](book/15-trajectory-distillation.md#81-推导d-与-2d-自洽)

### 16 分布匹配与对抗蒸馏

- **分布匹配蒸馏**（distribution matching distillation, DMD）：让少步学生的输出分布对齐教师，更新方向是真实分布与学生分布的 score 之差。[16 §2.2](book/16-distribution-matching.md#22-加噪之后) · [21 §7.8](book/21-score-distillation.md#78-与-dmd-对照)
- **fake score**：在学生当前输出上用去噪回归在线训练的扩散网络，用来估计学生分布的 score。[16 §4.1](book/16-distribution-matching.md#41-一个现成的工具去噪回归)
- **双时间尺度更新**（two time-scale update rule, TTUR）：让 fake score 或判别器比学生更新得更快，避免学生跟着过时的估计来回振荡。[16 §4.3](book/16-distribution-matching.md#43-双时间尺度更新) · [03 §7.1](book/03-gans.md#71-机制一minmax-被做成了-maxmin)
- **反向 KL 与追逐模式**（reverse KL, mode-seeking）：期望取在学生分布上的 KL，只检查学生去过的地方，因此倾向于漏掉部分模式。[16 §5.1](book/16-distribution-matching.md#51-反向-kl-追逐模式)
- **回归正则**（regression regularizer）：让学生在少量固定噪声上复现教师的多步输出，用来防止丢模式。[16 §5.2](book/16-distribution-matching.md#52-回归正则)
- **DMD2**（improved distribution matching distillation）：去掉 DMD 的回归项，改用双时间尺度更新，并加上看真实图像的判别器。[16 §6.3](book/16-distribution-matching.md#63-dmd2两者相加)
- **对抗扩散蒸馏**（adversarial diffusion distillation, ADD）：用判别器损失保证少步输出锐利，用教师的 score 蒸馏损失当锚。[16 §7.1](book/16-distribution-matching.md#71-方法) · [03 §9.3](book/03-gans.md#93-用途二把多步模型蒸馏成一步)
- **反向模拟**（backward simulation）：训练多步学生时按推理流程自己走前几步，得到与推理一致的中间输入。[16 §8.3](book/16-distribution-matching.md#83-反向模拟)

## 五 · 视频

### 17 视频扩散基础：加上时间轴

- **时间一致性**（temporal consistency）：相邻帧的内容、身份和运动连贯。[17 §1.3](book/17-video-diffusion.md#13-三件事)
- **因子化时空注意力**（factorized spatio-temporal attention）：先在每帧内做空间注意力，再在同一位置跨帧做时间注意力。[17 §3.1](book/17-video-diffusion.md#31-三种注意力各连接哪些-token-对)
- **图像模型扩成视频模型**（inflation, inflate）：保留图像模型的空间层，在中间插入新的时间层。[17 §4.1](book/17-video-diffusion.md#41-结构)
- **运动模块**（motion module, AnimateDiff）：训练一次就能插进各种个性化图像模型的时间层插件。[17 §6](book/17-video-diffusion.md#6-运动模块animatediff)
- **图生视频**（image-to-video, I2V）：以一张图为首帧条件生成后续画面，Stable Video Diffusion（SVD）是代表。[17 §8](book/17-video-diffusion.md#8-一个完整的系统stable-video-diffusion)

### 18 视频 DiT 与大规模视频模型

- **因果 3D VAE**（causal 3D VAE）：时间卷积只看过去的视频自编码器，把 $`1+4k`$ 帧压成 $`1+k`$ 个潜帧，单张图也能编码。[18 §2.2](book/18-video-dit.md#22-推导因果补帧与-14kto1k)
- **全 3D 注意力**（full 3D attention）：视频的所有时空 token 互相可见，表达力强，成本随 token 数平方增长。[18 §5.1](book/18-video-dit.md#51-两种做法)
- **旋转位置编码**（rotary position embedding, RoPE）：按位置旋转 query 与 key，使注意力分数只取决于相对位置；视频用时间、高、宽三轴版本。[18 §6.2](book/18-video-dit.md#62-推导一维) · [18 §6.3](book/18-video-dit.md#63-三维)
- **diffusion forcing**（DF）：训练时给每帧独立的噪声水平，让一个模型既能整段生成也能逐帧续写。[18 §9.2](book/18-video-dit.md#92-做法每帧一个独立的噪声水平)
- **KV 缓存**（KV cache）：保存已生成 token 的键和值，续写时不再重算历史。[18 §9.6](book/18-video-dit.md#96-代码) · [26 §6.2](book/26-world-models.md#62-把窗口拉长要多少内存)
- **曝光偏差**（exposure bias）：训练时看真实上下文、生成时看自己的输出，两者分布不同带来的误差。[18 §9.7](book/18-video-dit.md#97-没有独立噪声水平会怎样) · [13 §3.2](book/13-high-resolution-efficiency.md#32-问题训练时的条件来自数据测试时来自模型)
- **self forcing**：训练时就让模型以自己生成的帧为条件滚动，再用分布层面的损失监督。[18 §9.9](book/18-video-dit.md#99-self-forcing直接在自己的滚动结果上训练)

## 六 · 离散与自回归

### 19 自回归、掩码与离散生成

- **困惑度**（perplexity）：交叉熵取指数，表示模型平均在几个等可能的选项里犹豫；用在码本上则表示等效用了几个码。[19 §2.2](book/19-discrete-autoregressive.md#22-推导bittoken-与-bitsdim-的换算) · [11 §4.6](book/11-latent-tokenizers.md#46-码本坍缩)
- **有限标量量化**（finite scalar quantization, FSQ）：把每一维压到有界区间再舍入到几个档位，不需要可学码本。[19 §2.3](book/19-discrete-autoregressive.md#23-tokenizer-的码本vqfsqlfq)
- **无查表量化**（lookup-free quantization, LFQ）：每一维只取正负号，$`d`$ 维直接给出 $`2^d`$ 个码。[19 §2.3](book/19-discrete-autoregressive.md#23-tokenizer-的码本vqfsqlfq)
- **掩码生成**（masked generative image transformer, MaskGIT）：随机遮住一部分 token，用双向 Transformer 同时预测它们。[19 §3.1](book/19-discrete-autoregressive.md#31-训练目标)
- **并行解码**（parallel decoding）：从全掩码出发，每轮预测全部位置，只留下置信度高的一批，几轮完成。[19 §3.2](book/19-discrete-autoregressive.md#32-并行解码与余弦日程)
- **逐尺度自回归**（visual autoregressive modeling, next-scale prediction, VAR）：从小图到大图，每次并行预测一整个尺度的 token。[19 §4.3](book/19-discrete-autoregressive.md#43-next-scale-预测与块因果掩码)
- **掩码自回归**（masked autoregressive model, MAR）：按随机顺序分批生成连续 token，不需要向量量化。[19 §5.4](book/19-discrete-autoregressive.md#54-从自回归到掩码自回归)
- **扩散损失**（diffusion loss）：用一个小扩散网络代替 softmax，建模每个连续 token 的条件分布。[19 §5.3](book/19-discrete-autoregressive.md#53-推导扩散损失顶替交叉熵)
- **吸收态**（absorbing state）：进去就不再离开的状态；离散扩散里 token 变成掩码后保持为掩码。[19 §6.1](book/19-discrete-autoregressive.md#61-正向过程)
- **离散扩散**（discrete diffusion）：用随机替换或掩码作为噪声的扩散模型；代表是 D3PM 和 MDLM，掩码版的 ELBO 是带权的填空损失。[19 §6.3](book/19-discrete-autoregressive.md#63-推导elbo-化为带权的填空损失)

## 七 · 3D

### 20 3D 表示：从生成的角度

- **体渲染**（volume rendering）：沿视线累加每一点的颜色，权重是光能到达该点并在此被挡住的概率。[20 §2.1](book/20-3d-representations.md#21-透射率的-ode)
- **透射率**（transmittance）：光线走到某处还没有被挡住的概率，记作 $`T`$。[20 §2.1](book/20-3d-representations.md#21-透射率的-ode)
- **alpha 合成**（alpha compositing）：体渲染的离散形式：由近到远按不透明度叠加颜色。[20 §2.2](book/20-3d-representations.md#22-离散化为什么是-1-e-varsigmadelta)
- **神经辐射场**（neural radiance field, NeRF）：用网络把空间点和视线方向映射到密度与颜色，再由体渲染成图。[20 §2.6](book/20-3d-representations.md#26-nerf-剩下的两件事以及它的成本)
- **3D 高斯泼溅**（3D Gaussian splatting, 3DGS）：用大量带颜色和不透明度的半透明椭球表示场景，投影到屏幕后合成，渲染很快。[20 §3](book/20-3d-representations.md#3-3d-高斯泼溅把求和从射线搬到物体上)
- **自适应密度控制**（adaptive density control）：训练 3DGS 时按梯度复制、分裂或删除高斯，弥补梯度只在脚下的缺点。[20 §3.6](book/20-3d-representations.md#36-代价梯度只在脚下)
- **三平面**（triplane）：用三张互相垂直的特征图表示 3D 场，查询时投影、插值、相加。[20 §4.1](book/20-3d-representations.md#41-从体素到三张图)
- **规范自由度**（gauge freedom）：参数变了而表示的物体不变，使同一物体对应许多组参数。[20 §4.3](book/20-3d-representations.md#43-同一个场无穷多组三平面)
- **带符号距离场**（signed distance function, SDF）：每个点到表面的距离，内外符号相反，表面是零等值面。[20 §5.1](book/20-3d-representations.md#51-带符号距离场)
- **marching cubes**：逐格查表，把距离场的零等值面变成三角网格。[20 §5.3](book/20-3d-representations.md#53-marching-cubes从场到网格)

### 21 Score distillation：用 2D 先验优化 3D

- **分数蒸馏采样**（score distillation sampling, SDS）：给渲染图加噪，把教师预测的噪声减去所加的噪声当作梯度，传回 3D 参数。[21 §2.1](book/21-score-distillation.md#21-梯度的三个因子) · [21 §3.2](book/21-score-distillation.md#32-推导)
- **过平滑**（over-smoothing）：SDS 停在密度的峰附近，而高维里的峰缺少样本该有的细节。[21 §5.2](book/21-score-distillation.md#52-高维里峰不像样本)
- **时间步退火**（timestep annealing）：优化后期降低所用噪声水平的上限，避免把不同模式平均掉。[21 §5.3](book/21-score-distillation.md#53-高噪声段把不同的样子平均掉)
- **Janus 问题**（Janus problem）：每个角度都长出一张正脸，因为 2D 教师单独评判每个视角。[21 §6.1](book/21-score-distillation.md#61-成因)
- **变分分数蒸馏**（variational score distillation, VSD）：把 3D 物体当成一个分布来优化，梯度是教师 score 与渲染图 score 之差。[21 §7.2](book/21-score-distillation.md#72-一条引理三个方法)
- **低秩适配**（low-rank adaptation, LoRA）：冻结原权重，只训练附加的低秩矩阵；VSD 用它学习当前渲染图的 score。[21 §7.3](book/21-score-distillation.md#73-第二个-score-从哪来)

### 22 多视角扩散与前馈重建

- **Plücker 坐标**（Plücker coordinates）：用方向 $`\mathbf d`$ 和矩 $`\mathbf o\times\mathbf d`$ 共六个数表示一条光线，与线上取哪一点无关。[22 §2.2](book/22-multiview-reconstruction.md#22-逐像素的相机plücker-光线嵌入)
- **多视角联合扩散**（multi-view diffusion）：把多张视图当成一个样本一起去噪，让各视角互相读取。[22 §4.1](book/22-multiview-reconstruction.md#41-把-v-张图当成一个样本)
- **极线**（epipolar line）：一个像素的视线投影到另一视角得到的直线，对应点只可能在这条线上。[22 §5.1](book/22-multiview-reconstruction.md#51-问题与直觉)
- **前馈重建**（feed-forward reconstruction）：训练一个网络，一次前向就从图像输出 3D，代替逐物体优化。[22 §6.1](book/22-multiview-reconstruction.md#61-两种得到-3d-的办法)
- **大规模重建模型**（large reconstruction model, LRM）：用 Transformer 把单张图的特征变成三平面的前馈重建模型。[22 §6.3](book/22-multiview-reconstruction.md#63-lrm图像到三平面的-transformer)
- **逐像素高斯**（pixel-aligned Gaussians）：输入图的每个像素沿视线放一个 3D 高斯，把 3D 输出变成多通道图。[22 §7.1](book/22-multiview-reconstruction.md#71-把-3d-输出变成一张图)
- **重投影残差**（reprojection residual）：把估计的 3D 点投回图像，与观测位置的差；它看不出各视角一致的错误。[22 §8.3](book/22-multiview-reconstruction.md#83-一致的错误与不一致的错误)

### 23 原生 3D 生成与 4D

- **可交换分布**（exchangeable distribution）：元素重新排列后概率不变的分布，点云就应当服从这种分布。[23 §1.1](book/23-native-3d-4d.md#11-问题集合没有顺序数组有)
- **置换等变**（permutation equivariance）：输入换序时输出跟着同样换序；不加位置编码的自注意力有这个性质。[23 §1.2](book/23-native-3d-4d.md#12-推导对称的噪声加等变的速度得到对称的分布) · [20 §6.3](book/20-3d-representations.md#63-无序重排可以交给网络结构)
- **向量集**（vector set, 3DShape2VecSet, VecSet）：用一组没有显式位置的潜向量表示形状，空间点用交叉注意力读出占据值。[23 §3.2](book/23-native-3d-4d.md#32-关键一步不再存位置)
- **最远点采样**（farthest point sampling, FPS）：每次挑离已选点最远的点，得到均匀铺开的子集。[23 §3.4](book/23-native-3d-4d.md#34-编码器把任意多个点收进-m-个向量)
- **结构化潜变量**（structured latent, TRELLIS, SLAT）：只在表面穿过的活跃体素上各存一个潜向量，先生成位置，再生成内容。[23 §4.1](book/23-native-3d-4d.md#41-表示一组贴在表面格子上的向量)
- **纹理烘焙**（texture baking）：把多视角图像的颜色按可见性和朝向加权，搬到网格表面。[23 §5.3](book/23-native-3d-4d.md#53-推导从多视角图烘焙到表面会漏掉多少)
- **4D 生成**（4D generation）：生成随时间变化的 3D，等于填满一张“视角 × 时刻”的画面表。[23 §6.2](book/23-native-3d-4d.md#62-4d一张视角乘时间的表)
- **变形场**（deformation field）：只存一份标准状态的场景，用小网络给出每个点在各时刻的位移。[23 §6.6](book/23-native-3d-4d.md#66-变形场用一份场景讲完整段时间)

## 八 · 专题

### 24 信号视角：频谱、Wiener 滤波与由粗到细

- **卷积定理**（convolution theorem）：空域里的卷积等于频域里的逐点相乘。[24 §1.2](book/24-signal-frequency.md#12-推导循环卷积的-dft)
- **Wiener 滤波**（Wiener filter）：对每个频率乘上“信号功率除以信号加噪声功率”，是均方误差最小的线性去噪。[24 §2.2](book/24-signal-frequency.md#22-推导最优折扣)
- **功率谱**（power spectrum）：各频率上能量的分布；自然图像大致按 $`1/f^2`$ 随频率衰减。[24 §3.1](book/24-signal-frequency.md#31-1f2-从哪来)
- **倍频程**（octave）：频率从 $`f`$ 到 $`2f`$ 的一段；$`1/f^2`$ 谱在每个倍频程里能量相同。[24 §3.1](book/24-signal-frequency.md#31-1f2-从哪来)
- **截止频率**（cutoff frequency）：信号功率与噪声功率相等的频率，高于它的细节已被噪声淹没。[24 §3.2](book/24-signal-frequency.md#32-推导截止频率)
- **Laplacian 金字塔**（Laplacian pyramid）：把图像拆成一张小的低频图和逐级的高频残差，可以无损还原。[24 §7.1](book/24-signal-frequency.md#71-laplacian-金字塔)
- **热耗散与模糊扩散**（inverse heat dissipation, blurring diffusion）：用逐渐模糊代替加噪，或与加噪叠加，把由粗到细写进正向过程。[24 §7.4](book/24-signal-frequency.md#74-用模糊代替加噪)
- **频带掩码**（frequency-band mask）：每个频带、每个位置一个 0 到 1 的系数，等于局部的 Wiener 增益。[24 §8.2](book/24-signal-frequency.md#82-推导每个频带一张掩码就是局部-wiener-增益)
- **频率泄漏**（frequency leakage）：正弦网络的高频成分扩散到全图，在平坦区域产生波纹。[24 §9.1](book/24-signal-frequency.md#91-问题正弦神经元管不住自己的范围)
- **SASNet**（spatially-adaptive sinusoidal network）：冻结第一层频率，再学一张空间掩码来决定各频率在哪里起作用。[24 §9.2](book/24-signal-frequency.md#92-做法冻结频率学习位置)

### 25 高效高分辨率生成：冗余、稀疏与部署

- **token 合并**（token merging, ToMe）：注意力之前把相似的 token 平均成一个，算完再复制回去。[25 §2.1](book/25-efficient-high-resolution.md#21-问题与直觉)
- **按组大小加权的注意力**（proportional attention）：给合并 token 的分数加上组大小的对数，使它按原来的成员数计票。[25 §2.2](book/25-efficient-high-resolution.md#22-推导合并就是投影)
- **窗口注意力**（window attention）：每个 token 只看同一窗口内的 token，长程信息靠多层接力。[25 §3.4](book/25-efficient-high-resolution.md#34-几种稀疏形状)
- **特征缓存**（feature caching）：相邻采样步的网络特征相近，隔几步才重算一次。[25 §6.2](book/25-efficient-high-resolution.md#62-推导缓存是零阶保持误差正比于保持时长)
- **零阶保持**（zero-order hold, ZOH）：采样一次后保持不变，直到下次更新；直接沿用缓存就是这种近似。[25 §6.2](book/25-efficient-high-resolution.md#62-推导缓存是零阶保持误差正比于保持时长)
- **屋顶线模型**（roofline model）：可达速度取“算力上限”和“带宽乘运算强度”中较小的一个。[25 §7.1](book/25-efficient-high-resolution.md#71-roofline两条上限取小的那条)
- **运算强度**（operational intensity）：每在内存与芯片之间搬一个字节，做多少次浮点运算。[25 §7.1](book/25-efficient-high-resolution.md#71-roofline两条上限取小的那条)
- **量化**（quantization）：用低位宽整数存权重或激活，均匀量化的误差方差是步长平方除以 12。[25 §8.1](book/25-efficient-high-resolution.md#81-推导量化噪声-delta212)
- **量化信噪比**（signal-to-quantization-noise ratio, SQNR）：信号功率与量化误差功率之比，每多一位约提高 6 dB。[25 §8.1](book/25-efficient-high-resolution.md#81-推导量化噪声-delta212)

### 26 世界模型与生成系统

- **世界模型**（world model）：给定过去的画面和动作，预测下一帧画面的条件分布。[26 §1.1](book/26-world-models.md#11-写下来)
- **信念**（belief）：看过全部历史后，对看不见的当前状态的概率判断，是世界模型的记忆该装的内容。[26 §1.3](book/26-world-models.md#13-与-pomdp-的关系隐状态就是信念)
- **循环状态空间模型**（recurrent state-space model, RSSM）：Dreamer 系的潜空间动力学，由确定性的循环状态和随机潜变量组成。[26 §2.1](book/26-world-models.md#21-问题与直觉)
- **潜动作**（latent action）：从无标注视频的相邻帧里，用很小的码本自动学出的动作编号。[26 §3.1](book/26-world-models.md#31-问题与直觉)
- **滚动**（rollout）：模型反复以自己的输出为下一步输入，单步误差会沿途累积。[26 §5.1](book/26-world-models.md#51-推导单步误差怎样累积) · [18 §9.8](book/18-video-dit.md#98-推导上下文带噪把误差增益从-rho-降到-rho1kappa2)
- **空间记忆**（spatial memory）：用检索旧帧或显式 3D 保存见过的地方，使转身之后场景不变。[26 §6.3](book/26-world-models.md#63-三条路线)
- **验证器**（verifier）：流水线里判断输出是否合格的部件，可以是规则、专用模型、视觉语言模型或人。[26 §9.1](book/26-world-models.md#91-问题)
- **误收率与误拒率**（false acceptance and false rejection rate）：不合格品被放过的概率，与合格品被扔掉的概率。[26 §10.1](book/26-world-models.md#101-推导验证器通过之后合格的概率是多少)
- **N 选一**（best-of-N）：生成 $`N`$ 个候选，交付通过检查或得分最高的一个，质量上限取决于验证器。[26 §10.3](book/26-world-models.md#103-打分选最好同一个陷阱) · [26 §10.2](book/26-world-models.md#102-推导重试-n-次)

## 九 · 研究

### 27 进入研究

- **配对种子**（paired seeds）：两种方法用同一组随机种子各跑一遍，只统计差值，抵消共同的运气成分。[27 §4.2](book/27-research.md#42-推导配对差值的置信区间)
- **统计功效**（statistical power）：差异真实存在时实验能看出它的概率，决定需要多少个种子。[27 §4.3](book/27-research.md#43-推导要多少个种子)
- **消融实验**（ablation study）：逐个加上或拿掉方法的零件，看每个零件贡献多少。[27 §4.5](book/27-research.md#45-消融拆开看每个零件)
