# Wave 1 editor notes
## ch01 (done)
- notation opt: M_eff, SNR(t)=ᾱ/(1-ᾱ). glossary: 变量替换/Jacobian, 等效样本数, VP/VE, SNR
- verify: DDPM §2 eq(2)(4), §3.3, §4 refs via ar5iv summary; Theis §3.1 eq(3)-(5); §4.2 proof rigor (affine image of std gaussian)
- dropped old §5 reproducibility -> move to 24 or labs
## ch05 (done)
- notation: μ̃_t, β̃_t, σ_t^2, L_T/L_{t-1}/L_0/L_simple, s_θ, q_t. glossary: 祖先采样, 后验方差, L_simple
- verify: Sohl-Dickstein eq(14),(44),(47)-(51) & §2.2 claim; iDDPM stop-grad on L_vlb mean, β clip 0.999
- note: toy schedule T=100 vs DDPM T=1000 mixed in chapter (labeled); §7.3 ELBO σ_t²=β_t vs sampler β̃_t
- §7.1 Langevin step convention must match ch04
## ch04 (done, 769 lines)
- notation: s, s_θ(x,σ); a,b for single noise level (vs α_t,σ_t global -> decide: 01/04 keep a,b locally, 06/08 α_t σ_t; add note); σ_1>..>σ_L, γ, p_σ; η Langevin step, z; J_ESM/ISM/DSM, λ(σ), r_k
- glossary: score matching, DSM, Tweedie, posterior mean denoiser, Langevin, annealed Langevin, NCSN, manifold hypothesis, Fisher divergence, EBM
- verify: Vincent 2011 section names/notation from memory (PDF timed out); NCSN/Improved techniques eq numbers via ar5iv summary; two unverified claims §5.6 (σ1=1 too small; final Tweedie denoise helps FID); Tweedie history (Robbins/Efron); §5.5 code 0.2295 vs 0.20
- requires ch06 to actually derive Fokker–Planck (ch04 §4.2 says "06 章推导")
- extra "延伸" section outside template
## ch06 (done)
- time var u (0 data,1 noise), α(u),σ(u) promoted from bridge card; f,g; W_u, W̄_u; β(u), B(u); ṽ(x,u) = existing w_u (unify?); τ=1-u (conflicts MeanFlow τ); η stochasticity (conflicts ch04 η Langevin step); r<u; w(v), S_min/max
- glossary: Brownian, Itô SDE, Euler–Maruyama, drift/diffusion, perturbation kernel, VP/VE-SDE, FP, continuity eq, PF-ODE, reverse SDE, likelihood weighting, Hutchinson, SNR
- verify: Score SDE appendix D eq (35)-(37),(39),(40); VDM bits/dim 2.65 from memory; VDM appendix eq; Anderson not opened; extra paper 2101.09258
- FP derived §4 -> satisfies ch04 dependency
- notation conflicts to resolve: η (04 step vs 06 stochasticity), τ
## ch02 (done, 963 lines)
- notation: q_φ, 𝓛, 𝓛_K, w(z); f_θ latent->data (ch01 uses g); J_f; s,t,h_a,h_b; CNF x_0 = noise (conflict DDPM x_0 data!) -> notation "时间方向" note; local u (dequant) & varepsilon (Hutchinson)
- glossary: teacher forcing, causal mask, input shift, ELBO, amortized inference, reparam, posterior collapse, IWAE, normalizing flow, coupling layer, dequantization, bits/dim, CNF, instantaneous CoV, Hutchinson
- extra papers 了解: 1511.01844, 1505.05770, 1902.00275, 1802.04537 -> decide; sync curriculum+zotero (verify ids)
- verify: NICE/Glow/FFJORD/Theis no eq numbers; NICE "ICLR 2015 Workshop", Glow HW·log|det W| from memory; §4.2 Leibniz det expansion step; two figs not re-viewed after fix (elbo-gap, cnf-divergence)
- continuity eq derivation left to 07
- source section links old audit file (maybe remove)
## ch08 (done, 853 lines)
- !! uses x_t=α_t x0+σ_t ε with α_t=√ᾱ_t -> CONFLICTS notation α_t=1-β_t (my brief caused it). Fix: switch to α(u),σ(u) as in ch06, or rename
- notation: ℓ=log S (papers use λ), w_y, w_ε(ℓ), Δ=αb−σa, EDM D_θ F_θ c_skip/out/in/noise σ_data, u_t FM label (conflicts u time) -> rename
- glossary: implicit weight, effective weight, preconditioning, zero terminal SNR, logit-normal, Min-SNR, v-pred
- verify: EDM eq (7),(8) numbering guessed (ar5iv shows 11,12); 了解 papers 2301.11093, 2312.02696, 2204.00227 from memory; Kingma&Gao monotone weighting claim; §7.3 bell-shape explanation uncited; "几十种配方"
## ch07 (done, 914 lines)
- !! data notation: 07 uses x=data, x_0=noise start; 05/06/08 use x_0=data. GLOBAL DECISION needed. Proposal: x_0 means data only in DDPM/SDE time (t/u=0 data); FM chapter: data x (or x_1), noise ε, never x_0 for noise in prose; add notation note
- notation: y fixed position, κ_t, x̂/ε̂ (align with 08), α_t/σ_t flow-direction (α_0=0) + λ_t log SNR (conflicts λ weight & 08 ℓ!), π/π*/π_B, S straightness (conflicts S SNR) -> rename straightness, C
- glossary: continuity eq, flux, conditional/marginal velocity, CFM, coupling, reflow, straightness, minibatch OT, stochastic interpolant
- verify: RF def 3.1/3.2, thm 3.6, lemma 3.9, thm 3.10, prop 3.11; OT-CFM eq (8)-(17); SI thm 2.6–2.8; unopened 2209.15571, 2304.14772, 2401.08740, 2309.06380; §7.3 OT conditional mismatch claim; SD3 no reflow claim
- SciPy not in venv: §7.2 snippet uses scipy linear_sum_assignment -> decide (prefer self-contained or mark optional)
## Sync queue (curriculum + zotero)
- ch02 kept: 1511.01844, 1505.05770, 1902.00275, 1802.04537
- ch06 kept: 2101.09258 (延伸)
- ch07 added: 2503.10636 (C²OT); also cites 2209.15571, 2304.14772, 2401.08740, 2309.06380, 2412.06264 (titles unverified)
- ch08 writer: 2301.11093, 2312.02696, 2204.00227 (await reviewer)
## Glossary rebuild at end
- local symbols: ch02 c_t, r(z); ch06 V(u), ℓ(u); ch07 κ_t, ρ, z_t
- ch04 added: 2009.05475 (Jolicoeur-Martineau 2020, final denoise); Robbins 1956 (no arXiv)
- ch04 local: δ_L, K; ch05 local κ (precision), λ_t ELBO weight
## ch14 (draft committed) — review items
- verify CMMD §3–§6 + Table 3; Carlini §4.3 (Imagen 23 imgs / 1000 most-dup prompts); Stein section names; Carlini calibrated l2 formula
- unsourced: FVD temporal insensitivity ("后续研究"), FVD 2048/256 videos, CLIP 77 tokens
- extra papers: 1911.07023 (verified), 2104.11222, 1801.01401, 1606.03498, 1511.01844; from memory: 1806.00035, 2002.09797, 2210.01936, 2212.03860, 2310.02557
- forward refs to honour: 10 (FID–CLIP curve under guidance, CLIP intro), 11 (rFID), 17 (video eval)
- local: r/g subscripts, K, h, FD. glossary: coupling, support, P/R, MMD, memorization, FID∞, rFID
## ch13 (draft committed) — review items
- own derivations to check: §3.3 cond. augmentation (1+κ²)^-2; §4.1 Haar-band weights Σ_{s≥b}1/s; §6.4 IO constants (own counting model)
- unverified: FlashAttn SRAM 100–200KB, 2–4× A100; simple diffusion §3.3/§3.5; Sana F32P1 claim; FLUX dynamic shift μ 0.5→1.15 (diffusers); SD3 base-res assumption "理论值 4"; widths 3072/5120, 75,600 tokens (old lab 待核)
- cross-check vs ch11/12 final: F8/F32 token counts, FLOPs model 4N²d/24Nd²
- §6 d = model width; S,P local score/prob matrices (S collides with SNR!) -> rename in review
- extra papers: 2403.03206, 2301.10972, 2410.10733, 2205.14756, 2104.07636, 2311.16973, 2410.19324, 2307.08691, 2407.08608
- glossary: 日程平移, 条件增强, 曝光偏差, online softmax, HBM/SRAM, 线性注意力
## ch08/09 reviewed. local: c_x,c_ε, Δ, w_ε(ℓ); ch09 c_0,c_t, σ̃_t, x̄=x/α, λ=ℓ/2. conflict: ch08 terminal-SNR fig x̄_0 (image mean) vs ch09 x̄=x/α; ch09 dots vs ch06 primes (noted)
## ch10 (draft committed) — review items
- w (w=1 unguided; CFG paper w'=w-1), ∅, p_∅, ε_c/ε_∅, x̂_0^w, p̃_u; ControlNet local g,h (g collides with generative map!) -> rename
- snippets §3.4 §4.3 import book10_toy (needs PYTHONPATH) -> make self-contained
- unverified: ADM App G result; ControlNet supp zero-conv gradient section; Kontext page not fetched; §8.3 model-system table (SD/SDXL/SD3/FLUX embeddings) from memory -> cross-check with ch12
- extra papers: 2112.10741, 2205.11487, 2210.03142, 2305.08891, 2408.09000, 2410.02416
- glossary: CG, CFG, 条件丢弃, 隐式分类器, 锐化分布, 负向提示词, guidance interval, autoguidance, 动态阈值, CFG rescale, zero conv, adaLN/AdaGN/FiLM
## ch12 (draft committed) — review items
- §2.2 x_t = x_0 + σ̄ε: t should not be used for VE level -> write x_σ̄ or x_u per sheet
- local: L, d, h/d_h, N, p, e, adaLN γ β α (α collides w/ schedule, declared), P(f), G(f); 𝓛 loss
- own claims: FID ∝ Gflops^-0.37 fit; SD3 ≈8.1B estimate; FLUX double/single stream; Wan cross-attn; P(f)∝f^-2 uncited
- consistency: ch10 §9.3 zero-init principle vs ch12 §3.3; ch10 §8.3 model-system table vs ch12
- extra papers: 1505.04597, 1709.07871, 2006.11239, 1706.03762, 2010.11929, 1706.02677, 1901.09321, 2003.04887, 2102.09672, 2112.10752, 2401.08740, 2312.02696, 2104.09864
## ch03 (draft committed) — review items
- local: h_φ logit/critic, D_φ (clashes letter w/ EDM D_θ), p_g, V, W_1, π, L_G^sat/ns
- unverified IDs (from memory): 1511.06434 1606.03498 1606.00709 1610.04490 1611.04076 1611.02163 1706.08500 1710.10196 1801.04406 1802.05957 1809.11096 1812.04948 2106.12423 2112.07945 2012.00926 1711.06077 2105.05233 2112.07804 2311.18828; abstract-level: 2311.17042, 2405.14867; verified: 1701.04862, 2012.09841
- unsourced: GAN recall below likelihood/diffusion; "after 2018 regulariser > loss form"; LSGAN-χ² wording; GigaGAN 0.13s; Villani KR theorem number
- cross-ref by section number to 02 §0, §2 (fragile) -> use anchors
- consistency w/ ch16: optimal-D logit gradient = score difference sign
## ch11 (draft committed) — review items
- local: r downsample, κ scale (κ also ch10? ch07 κ_t, ch05 κ precision — all local), s, C, ℓ_eff, 𝓔/𝓓, D_ψ, e_k/K, sg, z_e/z_q, β commit, φ
- unverified: VQGAN App B/C, REPA Table 7 (truncated pages); SD3/FLUX shift factor; ViT-VQGAN l2 codes; LFQ 2^18; DALL·E dVAE; β 0.25–1 typical; f8c4 vs f16c16 equal recon claim
- anchors assumed: 04 §3.3, 07 §3.4 §4.3, 08 §1.2 §5 §6 §6.5, 02 §2.4 -> check after reviews
- extra papers: 2403.03206 2501.01423 2502.09509 2510.11690 1711.06077 1801.03924 1611.07004 1308.3432 1906.00446 2110.04627 2309.15505 2310.05737
## ch13/14 reviewed (09ad53b). added papers: 2404.12391, 2112.14683, 2503.20314. local: ch13 A, Π, N=tokens; ch14 gen subscript, dist
## ch10/12 reviewed (0f9b86d). added: Field 1987 doi, 2311.15127, 2307.01952 (ch10 sources). local: ch12 τ, ψ(τ), n_h, ρ; ch10 κ, ρ, ς, λ_ip
- final pass: check cross-chapter section pointers 08 §2.2/§5/§6, 09 §3/§5.5 from ch10/12
## ch03/11 reviewed (8b62b23). added ch03: 1711.10337, 1807.04720, 1705.02894, 1906.00446 (+ previously listed); ch11: 2102.12092, 2006.11239. local ch03 h_φ, ρ(h), V_c; ch11 ν_i, Δ_i, ω
## ch18 (draft committed) — review items
- symbol clashes: S tokens/frame (S=SNR!), g error gain (g map), a AR coef (a book-local), K schedule matrix, bold u noise vector
- unverified: Wan RoPE 44/42/42 (third line from memory); Hunyuan 1×2×2 via LTX table; MAGVIT-v2 origin of causal first frame; CogVideoX d_ff=4d; decoder upsampling description; CogVideoX RoPE extrapolation reason; 256×384 stage 49 frames; Wan sizes from configs
- view book18-latent-tokens.png
- cross: ch12 §5.5 83% (d=1152) vs ch18 52% (Wan real) — add reconciling sentence
- added: 2310.05737, 2412.07772, 2104.09864
## ch15 (unfinished, caeb5d0): §1–§5.2 done; §4.4, §5.3, §6–§9, lineage, exercises, skeleton, summary, sources 待写. unused: book15-meanflow.png, book15-students.png. local Φ, f (consistency fn — clashes f=g^{-1}), w=dx/du=−v, w̄
## ch17 (draft, ad17995): all sections; unverified CogVideoX full-attn motivation, LAION scale; noise-levers png not re-viewed; local r_u, N, c_s/c_t, F_z, ρ (clashes ch08 ρ). added 2210.02303 2305.10474 2303.13439 2404.12391
## ch19 (draft): all sections; view book19-schedule.png, book19-two-token.png; from memory: MaskGIT Gumbel 4.5, VAR 680 tokens, MaskGIT FID 6.18/15.78, DALL·E/Parti numbers, figure numbers MaskGIT Fig2 VAR Fig4 MAR Figs 2/3/6; S symbol clash; α_u reused as survival prob. added 2301.00704 2203.01941 2312.02116 2110.02037

# 2026-12-25 尚未对照原文的论文细节

写作环境打不开 arxiv.org，下面各条只经过搜索摘要、官方代码或记忆核对。格式为“章 | 说法 | 论文”。核对后逐条删除。

- 07 | 使用噪声方向路径 x_u=(1−u)x_0+uε | SD3
- 18 | 256×384 阶段用 49 帧（§8.1 的假设）；d_ff=4d；Table 5 步数与 batch；35M 视频 / 2B 图像 | CogVideoX
- 18 | "§3.3" 稳定化 | Diffusion Forcing
- 18 | "§5.6" 流式队列；约 50% 数据被过滤 | Wan
- 18 | 默认 shift 7 | HunyuanVideo
- 18 | 梯度截断、滚动 KV cache | Self Forcing
- 06 | 两份阅读指引的节号与式号；CIFAR-10 2.99 / 2.65 bits/dim | Score SDE、VDM
- 19 | 阅读指引的节号 | MaskGIT、VAR、MAR、D3PM
- 19 | AR 基线 FID 15.78 | MaskGIT
- 19 | O(n⁶) 对 O(n⁴)、尺度表、K=4096 | VAR
- 19 | FID 3.50 / 8.79 / 7.82；64/100/1000 步；每 token 4 个 t | MAR
- 19 | K=8192（Parti 的 32×32、DALL·E）；FID 2.18 在 384 生成、w=1.65（LlamaGen）；2⁹+2⁹ 拆分（MAGVIT-v2）；CFG 随解码增强（Muse）；固定顺序掩码退化为 AR（D3PM）
- 27 | Table 1 的排名怎样汇总 | SD3
- 27 | 含有类似的 toy 实验 | JiT (2511.13720)
- 27 | FID 24.7 对 58.6 | 2608.24881
- 27 | FID 与 Chamfer 排名不一致 | 2611.40442
- 27 | 约 50 万资产（项目页） | TRELLIS
- 27 | 2510.16325、2608.27328 仅见于一次搜索
- 10 | 引导 SDE 的 Langevin 目标强度 2w−1（本书自推，未对照原文） | Bradley & Nakkiran 2024
- 20 | triplane 256²；6 通道双判别器输入；表情与姿态相关 | EG3D
- 20 | L=16、F=2、T=2^19 | Instant-NGP；8 潜通道 | TRELLIS；α=1/β | VolSDF；16×16 tile、周期性降不透明度 | 3DGS；MLP 主干 | DreamFusion；无位置编码 | Point-E；阅读指引小节名 | NeRF、3DGS、EG3D
- 20 | 512×32 = 16,384 潜变量（审稿改） | 3DShape2VecSet
- 24 | 阅读指引的小节内容；小噪声、DCT、无通量边界；样本质量落后于标准扩散 | 2206.13397、2006.10739、2209.05557、2006.09661
- 24 | 1/f²（仅二手来源） | Field 1987
- 22 | 四维相机编码过线性层 | Zero-1-to-3；256² 与四视角相隔 90° | MVDream；1025 token、3×64²×80、adaLN 相机调制、MSE+LPIPS | LRM；14 通道、输入 256 输出 128、相机抖动 | LGM；12 通道 | GS-LRM；不透明度等于桶概率 | pixelSplat；LPIPS 与按距离降权 | CAT3D；3D 特征体与逐物体优化 | SyncDreamer、SV3D
- 15 | LPIPS 使 FID 有偏；EMA 论证用可解例 | iCT；c=0.1、c_noise=ψ、嵌入与归一化改动 | sCM；蒸馏用 LPIPS、教师带引导采样 | InstaFlow；§4 内容 | PD；最小步 1/128 | Shortcut；引导写进训练目标 | MeanFlow；原始 CT 远差于 CD | CM
- 25 | 规则目标网格的伪影与随机化；tomesd 省去 log-size 项 | ToMe for SD；图的指引 | DeepCache、TeaCache、Q-Diffusion；逐块延迟分析、解码器压缩、CFG 感知蒸馏 | SnapFusion；FLUX.1 57 层宽 3072、T5-XXL 约 4.7B、CLIP-L 约 0.12B、DiT-XL 675M | 模型配置
- 17 | FVD 202.28/68.11/57.84；1000 万带描述视频 | VDM；656M/1521M 参数、150k/100k 步、多视角数据、引导 1→2.5 | SVD；3.6–35.7%、1460→1705、FID 差 1.1% 以内 | FVD content bias；十亿级图文对 | Make-A-Video；16 帧、式 (4)(5) | AnimateDiff；初始 α | Video LDM；节号表号图号
- 21 | 引导权重 100、视角提示词、(1+ω)ε_c−ωε_∅ | DreamFusion；定理 1、2 的内容与记号、单粒子 VSD 胜过 SDS | ProlificDreamer；500 步 SDS、约 50 步细化 | DreamGaussian；退火分类器项 | CSD

**15 (reviewer)**

- 15 | §3/§4 and Algorithm 1–2 locations | 2202.00512
- 15 | two-stage distillation | 2210.03142
- 15 | 1-step quality clearly below 4-step | 2310.04378
- 15 | c=0.1 and 10k warmup (confirmed only via third-party paper) | 2410.11081
- 15 | LPIPS used in the distillation step | 2309.06380

**22 (reviewer)**

- 22 | 64×64×80 triplane, 1025 tokens, MSE+LPIPS, why DINO over CLIP | LRM
- 22 | 256→128 U-Net resolution | LGM
- 22 | raymap = origin + direction | CAT3D
- 22 | LPIPS tolerates small misalignment (§8.5) | no source
- 22 | 12-channel split | GS-LRM
- 22 | camera angles added to noise embedding | SV3D
- 22 | Plücker rays in a neural field | Light Field Networks

**24 (reviewer)**

- 24 | spectrum discussion includes scale invariance | Field 1987
- 24 | NTK and bandwidth reading guide | Fourier Features 2006.10739
- 24 | initialization derivation reading guide | SIREN 2006.09661
- 24 | t=0 is data | SD3 2403.03206
- 24 | first SIREN smooth, second adds detail | ImplicitTerrain

**21 (reviewer)**

- 21 | two reasons for dropping the U-Net Jacobian; A.4 sticking-the-landing | DreamFusion 2209.14988
- 21 | about 500 first-stage SDS steps | DreamGaussian 2309.16653
- 21 | fine stage renders at 512×512 | Magic3D 2211.10440
- 21 | section/theorem numbering in the reading guide | ProlificDreamer 2305.16213
- 21 | mechanism details | NFSD, ISM, Perp-Neg, Debiased-SDS

**25 (reviewer)**

- 25 | inactive tokens' K/V are read from cache | RAS 2502.10389
- 25 | compares several indicators in a figure | TeaCache 2411.19108
- 25 | 57 blocks, width 3072 | FLUX.1
- 25 | T5-XXL encoder ≈4.7B parameters | T5
- 25 | A100 80 GB: 312 TFLOP/s, ≈2.0 TB/s | NVIDIA datasheet

**23 (reviewer; replaces the writer list)**

- 23 | guidance formula and row/column alternating sampling | CAT4D 2411.18613
- 23 | learnable vs point queries, KL-channel ablation | 3DShape2VecSet
- 23 | editing and ablation sections in reading guide | TRELLIS
- 23 | NeRF-first, then mesh-head training order | Shap-E
- 23 | method summaries, from memory | Luo & Hu 2103.01458, PVD 2104.03670, LION 2210.06978, Equivariant Flows 2006.02425, Equivariant FM 2306.15030, D-NeRF 2011.13961, Deformable 3DGS 2309.13101, 4DGS 2310.08528
- 23 | dataset sizes | LAION-5B, Objaverse, Objaverse-XL

**26 (reviewer; replaces the writer list)**

- 26 | 8 latent codes; additive action embeddings; PSNR-difference metric | Genie
- 26 | actions enter through cross-attention | GameNGen
- 26 | both state types needed | PlaNet 1811.04551
- 26 | short branched rollouts | MBPO 1906.08253

**10 §10 (writer)**

- 10 | forward-process sampling, Jensen bound, dropped weights, shared u/ε | Diffusion-DPO 2311.12908
- 10 | objective has no KL term | DDPO 2305.13301
- 10 | (r−mean)/std advantage | GRPO 2402.03300
- 10 | same SDE family as 07 §8.2 | Flow-GRPO 2505.05470
- 10 | κ=(1−t)/t memoryless; large noise needs small steps | Adjoint Matching 2409.08861
- 10 | ReFL backpropagates only late steps | ImageReward 2304.05977

**16 (reviewer; replaces the writer list)**

- 16 | original DMD does one fake update per student update | 2311.18828
- 16 | student noise levels are a few fixed values including pure noise; hinge and R1; ablation rows | ADD 2311.17042
