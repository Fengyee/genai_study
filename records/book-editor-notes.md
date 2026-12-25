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

# 2026-12-25 论文细节核对

arxiv.org 开放后，10 章 §10、15–27 章的阅读指引、数字与方法描述，以及 06、07 章的遗留条目，都已对照原文并改正。仍未对照论文原文的条目：

- 15 | CTM 一行只粗读 | 2310.02279
- 16 | fake 网络的引导强度为 1 只见于官方代码 | DMD2；Self Forcing 只粗读
- 17 | AnimateDiff 训练帧数（在补充材料里）；Video LDM 混合系数 α 的初值
- 18 | Wan-14B 尺寸与 RoPE 的 44/42/42 拆分、CogVideoX-5B 配置取自官方代码；CogVideoX 256×384 阶段 49 帧是按 6 秒 8 fps 的假设；Sora 技术报告网页打不开
- 20 | Marching Cubes 的 15 类（1987 年原文不在 arXiv）；EWA Volume Splatting 只经 3DGS 的引用确认
- 24 | Field 1987 只有二手来源；SASNet 的 Tiger 图 PSNR 与默认配置取自 GitHub 仓库
- 25 | FLUX.1 尺寸与 tomesd 的平均方式取自官方代码
- 26 | Genie 3 的 24 fps、720p、约一分钟记忆来自官方网页的搜索摘要；Cobbe 2021 未打开
- 23 | TRELLIS 的 ±0.75 体素与 32,768 上限、Hunyuan3D 的 5120+5120 点与六相机、3DShape2VecSet 的近表面权重 0.1 与 24 层、Shap-E 的 `pos_emb` 取自官方代码或模型卡
