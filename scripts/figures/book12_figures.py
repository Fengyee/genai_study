"""Figures for docs/book/12-architectures.md (diagrams and closed-form plots, no training).

    .venv/bin/python scripts/figures/book12_figures.py --outdir docs/assets

Writes book12-unet.png, book12-time-embedding.png, book12-skip-spectrum.png, book12-dit.png,
book12-mmdit.png and book12-flops.png. The FID / Gflops points in book12-flops.png are copied
from Table 4 of the DiT paper (arXiv:2212.09748); everything else is computed here.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
_NOTO = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _NOTO.exists():  # Linux; mathtext titles only look at the first matching family
    font_manager.fontManager.addfont(str(_NOTO))
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"]
plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#7d4fa3", "#8a8a8a"
LIGHT = {BLUE: "#dbe8f4", ORANGE: "#fbe6d4", GREEN: "#dcefe2", RED: "#f6dcd9", PURPLE: "#e9e0f2", GRAY: "#ececec"}
DPI = 160


def box(ax, x, y, w, h, text, color=GRAY, fontsize=10, **kw):
    """Rounded box centred at (x, y)."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=LIGHT[color], ec=color, lw=1.3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, **kw)


def arrow(ax, p, q, color="k", lw=1.2, style="-|>", ls="-", rad=0.0):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls,
                                                    shrinkA=0, shrinkB=0,
                                                    connectionstyle=f"arc3,rad={rad}"))


def plus(ax, x, y, r=0.16):
    ax.add_patch(plt.Circle((x, y), r, fc="white", ec="k", lw=1.2, zorder=3))
    ax.text(x, y, "+", ha="center", va="center", fontsize=12, zorder=4)


def canvas(ax, xlim, ylim, title=None):
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=12)


# ---------------------------------------------------------------- U-Net
def fig_unet(path):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4), layout="constrained", width_ratios=[1.45, 1])

    a = ax[0]
    canvas(a, (-0.8, 12.4), (-1.2, 8.6), "扩散 U-Net：编码器降采样，解码器升采样，同分辨率之间有跳连")
    res = ["64×64", "32×32", "16×16", "8×8"]
    chans = ["C", "2C", "3C", "4C"]
    heights = [2.2, 1.7, 1.25, 0.9]
    ys = [6.2, 4.0, 2.3, 0.95]
    xe, xd = [1.0, 2.4, 3.8, 5.0], [11.0, 9.6, 8.2, 7.0]
    for i in range(4):
        attn = i >= 2
        col = PURPLE if attn else BLUE
        label = f"Res×2\n{'+ 注意力' if attn else ''}".strip()
        box(a, xe[i], ys[i], 1.1, heights[i], label, col, 9)
        box(a, xd[i], ys[i], 1.1, heights[i], label, col, 9)
        a.text(xe[i] - 0.75, ys[i], f"{res[i]}\n{chans[i]}", ha="right", va="center", fontsize=8.5, color=GRAY)
        arrow(a, (xe[i] + 0.6, ys[i]), (xd[i] - 0.6, ys[i]), ORANGE, 1.6, ls=(0, (4, 2)))
        if i < 3:
            arrow(a, (xe[i] + 0.25, ys[i] - heights[i] / 2 - 0.05), (xe[i + 1] - 0.25, ys[i + 1] + heights[i + 1] / 2 + 0.05))
            arrow(a, (xd[i + 1] + 0.25, ys[i + 1] + heights[i + 1] / 2 + 0.05), (xd[i] - 0.25, ys[i] - heights[i] / 2 - 0.05))
    box(a, 6.0, -0.55, 1.9, 0.7, "Res–注意力–Res", PURPLE, 9)
    arrow(a, (5.0, ys[3] - 0.5), (5.5, -0.15))
    arrow(a, (6.5, -0.15), (7.0, ys[3] - 0.5))
    a.text(6.0, 6.45, "跳连：编码器特征拼接到解码器输入", color=ORANGE, ha="center", fontsize=10)
    a.text(1.0, 8.05, "$x_t$", ha="center", fontsize=12)
    arrow(a, (1.0, 7.9), (1.0, ys[0] + 1.15))
    a.text(11.0, 8.05, r"$\epsilon_\theta$ / $v_\theta$", ha="center", fontsize=12)
    arrow(a, (11.0, ys[0] + 1.15), (11.0, 7.9))
    a.text(2.6, -0.55, "降采样 ↓2", ha="center", fontsize=9, color=GRAY)
    a.text(9.4, -0.55, "升采样 ↑2", ha="center", fontsize=9, color=GRAY)
    box(a, 6.0, 7.75, 5.6, 0.6, "时间嵌入 $e(t)$：进入每一个 Res 块", GREEN, 9.5)

    b = ax[1]
    canvas(b, (-1.6, 8.2), (-0.6, 7.4), "残差块：时间嵌入调制归一化层")
    xs = 2.6
    names = [("GroupNorm → SiLU → Conv 3×3", BLUE), ("GroupNorm", BLUE),
             (r"$\times\,y_s\ \ +\,y_b$   （scale / shift）", GREEN),
             ("SiLU → Conv 3×3（零初始化）", RED)]
    yy = [5.6, 4.3, 3.0, 1.7]
    b.text(xs, 7.15, "$h_{\\mathrm{in}}$", ha="center", fontsize=12)
    arrow(b, (xs, 6.95), (xs, yy[0] + 0.4))
    for (name, col), y in zip(names, yy):
        box(b, xs, y, 4.4, 0.75, name, col, 10)
    for y0, y1 in zip(yy[:-1], yy[1:]):
        arrow(b, (xs, y0 - 0.4), (xs, y1 + 0.4))
    plus(b, xs, 0.45)
    arrow(b, (xs, yy[-1] - 0.4), (xs, 0.62))
    arrow(b, (xs, 0.28), (xs, -0.45))
    b.text(xs + 0.3, -0.3, "$h_{\\mathrm{out}}$", ha="left", fontsize=12)
    # residual path
    b.plot([xs, -0.1, -0.1], [6.6, 6.6, 0.45], color="k", lw=1.2)
    arrow(b, (-0.1, 0.45), (xs - 0.17, 0.45))
    b.text(-0.3, 3.6, "恒等\n支路", fontsize=9, color=GRAY, ha="right", va="center")
    box(b, 6.9, 4.3, 2.0, 1.5, "$e(t)$\n↓ Linear\n$(y_s,\\ y_b)\\in\\mathbb{R}^{2C}$", GREEN, 10)
    arrow(b, (6.9, 3.5), (xs + 2.25, 3.0), GREEN, 1.4, rad=-0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- time embedding
def sinusoidal(t, dim=256, max_period=10000.0):
    omega = np.exp(-np.log(max_period) * np.arange(dim // 2) / (dim // 2))
    ang = np.asarray(t, dtype=float)[..., None] * omega
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=-1)


def fig_time_embedding(path):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7), layout="constrained")
    t = np.arange(0, 1000)
    emb = sinusoidal(t, 128)
    im = ax[0].imshow(emb[:, 64:].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, origin="lower",
                      extent=(0, 1000, 0, 64))
    ax[0].set(xlabel="time step $\\tau$", ylabel="frequency index $i$", title=r"$\sin(\omega_i\tau)$：每一维一个频率")
    fig.colorbar(im, ax=ax[0], shrink=0.85)

    delta = np.arange(-300, 301)
    for t0, col, lw in ((100, BLUE, 5), (500, ORANGE, 2.5), (900, "k", 1)):
        sim = (sinusoidal([t0], 128) * sinusoidal(t0 + delta, 128)).sum(-1) / 64
        ax[1].plot(delta, sim, color=col, lw=lw, alpha=0.8, label=f"$\\tau={t0}$")
    ax[1].set(xlabel=r"$\Delta\tau=\tau'-\tau$", ylabel=r"$\psi(\tau)\cdot\psi(\tau')\,/\,(d_e/2)$",
              title="内积只依赖时间差：三条曲线重合")
    ax[1].legend(frameon=False)

    # what an MLP sees: raw scalar vs embedding distance for nearby t
    dt = np.logspace(0, 3, 60)
    dist_emb = np.linalg.norm(sinusoidal(dt, 128) - sinusoidal([0.0], 128), axis=-1) / np.sqrt(128)
    ax[2].loglog(dt, dt / 1000, color=GRAY, lw=2, label="标量输入 $|\\Delta\\tau|/1000$")
    ax[2].loglog(dt, dist_emb, color=RED, lw=2, label=r"嵌入距离 $\Vert\psi(\tau)-\psi(\tau')\Vert/\sqrt{d_e}$")
    ax[2].set(xlabel=r"$|\Delta\tau|$", title="相邻时间步在嵌入里被拉开")
    ax[2].legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- spectrum / Wiener gain
def fig_skip_spectrum(path):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9), layout="constrained")
    f = np.logspace(0, np.log10(128), 300)          # cycles per image, Nyquist of a 256-px image
    power = 1.0 / f**2                              # natural-image-like spectrum, P(1) = 1
    sigmas = [0.3, 0.1, 0.03, 0.01]
    cols = [RED, ORANGE, GREEN, BLUE]
    ax[0].loglog(f, power, color="k", lw=2, label="图像功率谱 $P(f)=f^{-2}$")
    for s, c in zip(sigmas, cols):
        ax[0].axhline(s**2, color=c, lw=1.4, ls="--")
        ax[0].plot([1 / s], [s**2], "o", color=c)
        ax[0].text(1.1, s**2 * 1.25, f"白噪声 $\\bar\\sigma^2$，$\\bar\\sigma={s}$", color=c, fontsize=9)
    ax[0].set(xlabel="spatial frequency $f$ (cycles / image)", ylabel="power", ylim=(3e-5, 2),
              title="交点 $f_c=1/\\bar\\sigma$ 以上，噪声盖过信号")
    ax[0].legend(frameon=False, loc="upper right")

    for s, c in zip(sigmas, cols):
        ax[1].semilogx(f, power / (power + s**2), color=c, lw=2, label=f"$\\bar\\sigma={s}$")
    ax[1].set(xlabel="spatial frequency $f$", ylabel="gain $G(f)$",
              title=r"$\hat x_0$ 的最优线性增益：低通，截止频率随 $\bar\sigma$ 移动")
    ax[1].legend(frameon=False, loc="lower left")

    for s, c in zip(sigmas, cols):
        ax[2].semilogx(f, s**2 / (power + s**2), color=c, lw=2, label=f"$\\bar\\sigma={s}$")
    ax[2].set(xlabel="spatial frequency $f$", ylabel=r"gain of $\bar\sigma\hat\epsilon$ on $x_t$",
              title=r"$\hat\epsilon$ 的增益：高频直接从输入抄过来")
    ax[2].legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- DiT
def fig_dit(path):
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 6.2), layout="constrained", width_ratios=[1, 1.25])

    a = ax[0]
    canvas(a, (-0.6, 8.6), (-0.5, 10.2), "DiT：潜变量 → token → $N$ 个相同的块 → 潜变量")
    x0 = 3.2
    stages = [("带噪潜变量  $z_t$：$H\\times W\\times C$（32×32×4）", GRAY),
              ("Patchify + Linear：$L=\\frac{H}{p}\\cdot\\frac{W}{p}$ 个 token，各 $d$ 维", BLUE),
              ("+ 二维 sin-cos 位置编码", BLUE),
              ("DiT 块  × $N$", PURPLE),
              ("adaLN → Linear：每个 token 输出 $p^2\\cdot 2C$ 维（零初始化）", RED),
              ("Unpatchify：$H\\times W\\times 2C$  →  $\\epsilon_\\theta$ 与 $\\Sigma_\\theta$", GRAY)]
    ys = [9.3, 7.7, 6.3, 4.6, 2.6, 1.0]
    hs = [0.8, 0.9, 0.7, 1.5, 0.9, 0.8]
    for (name, col), y, h in zip(stages, ys, hs):
        box(a, x0, y, 6.9, h, name, col, 9.5)
    for i in range(5):
        arrow(a, (x0, ys[i] - hs[i] / 2 - 0.03), (x0, ys[i + 1] + hs[i + 1] / 2 + 0.03))
    box(a, 7.75, 6.3, 1.4, 1.5, "时间 $t$\n类别 $y$\n↓\n$e=e_t+e_y$", GREEN, 9)
    arrow(a, (7.75, 5.5), (6.7, 4.75), GREEN, 1.4, rad=-0.2)
    arrow(a, (7.75, 5.5), (6.7, 2.8), GREEN, 1.4, rad=-0.25)

    b = ax[1]
    canvas(b, (-1.0, 11.2), (-0.5, 10.2), "adaLN-Zero 块：条件只通过 $(\\gamma,\\beta,\\alpha)$ 进入")
    xs = 3.3
    rows = [("LayerNorm（无可学参数）", BLUE, 8.6), (r"$\times(1+\gamma_1)\ +\beta_1$", GREEN, 7.6),
            ("多头自注意力", PURPLE, 6.6), (r"$\times\,\alpha_1$      （初始为 0）", RED, 5.6),
            ("LayerNorm（无可学参数）", BLUE, 3.9), (r"$\times(1+\gamma_2)\ +\beta_2$", GREEN, 2.9),
            ("MLP：$d\\to4d\\to d$", PURPLE, 1.9), (r"$\times\,\alpha_2$      （初始为 0）", RED, 0.9)]
    for name, col, y in rows:
        box(b, xs, y, 4.3, 0.66, name, col, 10)
    for i in (0, 1, 2, 4, 5, 6):
        arrow(b, (xs, rows[i][2] - 0.35), (xs, rows[i + 1][2] + 0.35))
    b.text(xs, 10.0, "$h$", ha="center", fontsize=12)
    arrow(b, (xs, 9.8), (xs, 8.95))
    plus(b, xs, 4.75)
    arrow(b, (xs, 5.25), (xs, 4.92))
    arrow(b, (xs, 4.58), (xs, 4.25))
    plus(b, xs, 0.05)
    arrow(b, (xs, 0.55), (xs, 0.22))
    b.plot([xs, 0.2, 0.2], [9.4, 9.4, 4.75], color="k", lw=1.2)
    arrow(b, (0.2, 4.75), (xs - 0.17, 4.75))
    b.plot([xs, 0.2, 0.2], [4.42, 4.42, 0.05], color="k", lw=1.2)
    arrow(b, (0.2, 0.05), (xs - 0.17, 0.05))
    arrow(b, (xs + 0.17, 0.05), (xs + 1.5, 0.05))
    b.text(xs + 1.6, 0.05, "$h'$", va="center", fontsize=12)
    b.text(-0.75, 7.0, "恒等\n支路", fontsize=9, color=GRAY, ha="center")
    box(b, 8.7, 4.75, 3.6, 2.6,
        "$e=e_t+e_y\\in\\mathbb{R}^d$\n↓ SiLU → Linear（$d\\to6d$）\n权重与偏置零初始化\n↓\n$(\\gamma_1,\\beta_1,\\alpha_1,\\gamma_2,\\beta_2,\\alpha_2)$",
        GREEN, 9.5)
    for y, rad in ((7.6, 0.25), (5.6, 0.1), (2.9, -0.1), (0.9, -0.25)):
        arrow(b, (6.9, 4.75 + np.sign(y - 4.75) * 0.9), (xs + 2.2, y), GREEN, 1.2, rad=rad)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- MMDiT
def fig_mmdit(path):
    fig, a = plt.subplots(figsize=(12.5, 6.0), layout="constrained")
    canvas(a, (-2.6, 16.2), (-0.9, 9.4), "MMDiT 块：两套权重，一次注意力")
    xt, xi = 2.2, 9.8
    a.text(xt, 9.0, "文本 token $c$：$L_c\\times d$", ha="center", fontsize=11, color=ORANGE)
    a.text(xi, 9.0, "图像 token $h$：$L_x\\times d$", ha="center", fontsize=11, color=BLUE)
    for x, col, tag in ((xt, ORANGE, "c"), (xi, BLUE, "x")):
        box(a, x, 7.7, 4.4, 0.7, f"adaLN$_{tag}$ 调制", GREEN, 10)
        box(a, x, 6.6, 4.4, 0.7, f"$W_Q^{tag},\\ W_K^{tag},\\ W_V^{tag}$", col, 10)
        box(a, x, 3.4, 4.4, 0.7, f"$W_O^{tag}$，$\\times\\,\\alpha_1^{tag}$，残差相加", col, 10)
        box(a, x, 2.2, 4.4, 0.7, f"adaLN$_{tag}$ 调制 → MLP$_{tag}$", col, 10)
        box(a, x, 1.0, 4.4, 0.7, f"$\\times\\,\\alpha_2^{tag}$，残差相加", col, 10)
        arrow(a, (x, 8.75), (x, 8.08))
        arrow(a, (x, 7.33), (x, 6.97))
        arrow(a, (x, 3.03), (x, 2.57))
        arrow(a, (x, 1.83), (x, 1.37))
        arrow(a, (x, 0.63), (x, -0.4))
    a.text(xt, -0.7, "$c'$", ha="center", fontsize=12, color=ORANGE)
    a.text(xi, -0.7, "$h'$", ha="center", fontsize=12, color=BLUE)
    box(a, 6.0, 5.0, 9.6, 1.0,
        "拼接成 $L_c+L_x$ 个 token → 一次多头注意力 $\\mathrm{softmax}(QK^\\top/\\sqrt{d_h})\\,V$ → 按模态拆开",
        PURPLE, 10.5)
    for x in (xt, xi):
        arrow(a, (x, 6.23), (x, 5.53))
        arrow(a, (x, 4.47), (x, 3.77))
    box(a, 14.4, 7.7, 2.6, 1.5, "$e$：时间 +\n池化文本向量\n（两条流共用）", GREEN, 9.5)
    arrow(a, (13.08, 7.7), (xi + 2.25, 7.7), GREEN, 1.3)
    arrow(a, (14.4, 6.93), (xi + 2.25, 2.3), GREEN, 1.3, rad=-0.3)
    a.text(-2.4, 5.0, "两条流\n在这里\n交换信息", fontsize=10, color=PURPLE, ha="center", va="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- FLOPs
def block_flops(L, d):
    """Forward FLOPs of one pre-LN block, one multiply-add = 2 FLOPs."""
    return 24 * L * d**2 + 4 * L**2 * d


DIT = {"S": (12, 384), "B": (12, 768), "L": (24, 1024), "XL": (28, 1152)}
# (model, patch): (Gflops, FID-50K at 400K steps), DiT paper Table 4.
TABLE4 = {("S", 8): (0.36, 153.60), ("S", 4): (1.41, 100.41), ("S", 2): (6.06, 68.40),
          ("B", 8): (1.42, 122.74), ("B", 4): (5.56, 68.38), ("B", 2): (23.01, 43.47),
          ("L", 8): (5.01, 118.87), ("L", 4): (19.70, 45.64), ("L", 2): (80.71, 23.33),
          ("XL", 8): (7.39, 106.41), ("XL", 4): (29.05, 43.01), ("XL", 2): (118.64, 19.47)}


def fig_flops(path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    N, d = DIT["XL"]
    side = np.array([256, 512, 1024, 2048, 4096])            # image side in pixels, VAE factor 8
    for p, c in zip((1, 2, 4, 8), (RED, ORANGE, GREEN, BLUE)):
        L = (side / 8 / p) ** 2
        ax[0].loglog(side, N * block_flops(L, d) / 1e9, "o-", color=c, lw=2, label=f"$p={p}$")
    ref = side[:3]
    ax[0].loglog(ref, 5.0 * (ref / 256) ** 2, color=GRAY, ls=":", lw=1.5)
    ax[0].text(560, 9, "slope 2", color=GRAY, fontsize=9)
    ref = side[2:]
    ax[0].loglog(ref, 2.2e6 * (ref / 1024) ** 4, color=GRAY, ls="--", lw=1.5)
    ax[0].text(1150, 1.3e7, "slope 4", color=GRAY, fontsize=9)
    ax[0].set(xlabel="image side (pixels), VAE factor 8", ylabel="forward GFLOPs",
              title="DiT-XL：分辨率与 patch 边长")
    ax[0].set_xticks(side, [str(s) for s in side])
    ax[0].minorticks_off()
    ax[0].legend(frameon=False, title="patch")

    L = np.logspace(1, 5.3, 300)
    for d_, c in zip((384, 1152, 2432), (BLUE, ORANGE, RED)):
        share = 4 * L**2 * d_ / block_flops(L, d_)
        ax[1].semilogx(L, share, color=c, lw=2, label=f"$d={d_}$")
        ax[1].plot([6 * d_], [0.5], "o", color=c)
    ax[1].axhline(0.5, color=GRAY, lw=0.8, ls=":")
    for name, Lv in (("image 256²", 256), ("image 1024²", 4096), ("video 81×480×832", 32760)):
        ax[1].axvline(Lv, color=GRAY, lw=0.8)
        ax[1].text(Lv * 0.93, 0.03, name, fontsize=8.5, color=GRAY, va="bottom", ha="right", rotation=90)
    ax[1].set(xlabel="tokens $L$", ylabel=r"share of the $4L^2d$ term", ylim=(0, 1),
              title="注意力矩阵项的占比：$L=6d$ 时过半")
    ax[1].legend(frameon=False, loc="upper left")

    marks = {2: "o", 4: "s", 8: "^"}
    cols = {"S": BLUE, "B": GREEN, "L": ORANGE, "XL": RED}
    for (m, p), (g, fid) in TABLE4.items():
        ax[2].loglog(g, fid, marks[p], color=cols[m], ms=8)
    x = np.log([v[0] for v in TABLE4.values()])
    y = np.log([v[1] for v in TABLE4.values()])
    slope, icpt = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    gx = np.array([0.3, 150])
    ax[2].loglog(gx, np.exp(icpt) * gx**slope, color=GRAY, lw=1, ls="--")
    ax[2].set(xlabel="Gflops (DiT paper convention)", ylabel="FID-50K at 400K steps",
              title=f"DiT 的 12 个模型：log–log 相关系数 {r:.2f}")
    ax[2].set_yticks([20, 40, 80, 160], ["20", "40", "80", "160"])
    ax[2].minorticks_off()
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f"DiT-{m}") for m, c in cols.items()]
    handles += [plt.Line2D([], [], marker=mk, ls="", color="k", label=f"$p={p}$") for p, mk in marks.items()]
    ax[2].legend(handles=handles, frameon=False, ncol=2, fontsize=9, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return slope, r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    fig_unet(out / "book12-unet.png")
    fig_time_embedding(out / "book12-time-embedding.png")
    fig_skip_spectrum(out / "book12-skip-spectrum.png")
    fig_dit(out / "book12-dit.png")
    fig_mmdit(out / "book12-mmdit.png")
    slope, r = fig_flops(out / "book12-flops.png")
    print(f"Table 4 log-log fit: FID ~ Gflops^{slope:.3f}, r = {r:.3f}")


if __name__ == "__main__":
    main()
