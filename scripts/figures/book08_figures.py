"""Draw the five figures used by docs/book/08-parameterization-weighting.md.

All curves are closed-form except two Monte Carlo panels with fixed seeds.
Run from the repository root:

    .venv/bin/python scripts/figures/book08_figures.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# mathtext uses only the first family it can resolve, so keep just the installed CJK fonts.
for _font in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJK-Regular.ttc"):
    font_manager.fontManager.addfont(str(_font))
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [name for name in (
    "PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK JP") if name in _INSTALLED] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_X0 = "#1f5f99"
C_EPS = "#da6a18"
C_V = "#2a9d5c"
C_FM = "#8e44ad"
C_SCORE = "#b03a2e"
C_REF = "#8a8a8a"
DPI = 160


def normal_pdf(x, mean=0.0, std=1.0):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def rotation(path):
    """Left: x_u and V_VP as a rotated basis. Right: conversion gains."""
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")

    a = ax[0]
    angle = np.linspace(0, np.pi / 2, 200)
    a.plot(np.cos(angle), np.sin(angle), color=C_REF, lw=1, ls="--")
    phi = np.deg2rad(35)
    al, si = np.cos(phi), np.sin(phi)
    arrow = dict(arrowstyle="-|>", lw=2.2, mutation_scale=16)
    for (x, y), color in [((1, 0), C_X0), ((0, 1), C_EPS), ((al, si), "#222222"), ((-si, al), C_V)]:
        a.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(color=color, **arrow))
    a.text(1.03, -0.02, "$x_0$ 方向", color=C_X0, fontsize=12, va="top", ha="right")
    a.text(0.04, 1.04, r"$\epsilon$ 方向", color=C_EPS, fontsize=12)
    a.text(al + 0.04, si + 0.03, r"$x_u=\alpha x_0+\sigma\epsilon$", fontsize=12)
    a.text(-si - 0.02, al + 0.05, r"$V_{\mathrm{VP}}=\alpha\epsilon-\sigma x_0$", color=C_V,
           fontsize=12, ha="center")
    arc = np.linspace(0, phi, 50)
    a.plot(0.3 * np.cos(arc), 0.3 * np.sin(arc), color="#222222", lw=1)
    a.text(0.33, 0.08, r"$\varphi$", fontsize=12)
    a.plot([al, al], [0, si], color=C_REF, lw=1, ls=":")
    a.plot([0, al], [si, si], color=C_REF, lw=1, ls=":")
    a.text(al / 2, -0.07, r"$\alpha=\cos\varphi$", ha="center", fontsize=10, color=C_REF)
    a.text(-0.04, si, r"$\sigma=\sin\varphi$", ha="right", va="center", fontsize=10, color=C_REF)
    a.set(xlim=(-0.95, 1.6), ylim=(-0.18, 1.25), aspect="equal",
          title="VP 路径：$(x_u, V_{\\mathrm{VP}})$ 是 $(x_0,\\epsilon)$ 转过 $\\varphi$ 角")
    a.set_xlabel("$x_0$ 的系数")
    a.set_ylabel(r"$\epsilon$ 的系数")
    a.grid(alpha=0.25)

    a = ax[1]
    ell = np.linspace(-12, 12, 600)
    snr = np.exp(ell)
    alpha, sigma = np.sqrt(snr / (1 + snr)), np.sqrt(1 / (1 + snr))
    a.semilogy(ell, sigma / alpha, color=C_EPS, lw=2.2,
               label=r"$\epsilon$ 预测 → $\hat x_0$：放大 $\sigma/\alpha$")
    a.semilogy(ell, alpha / sigma, color=C_X0, lw=2.2,
               label=r"$x_0$ 预测 → $\hat\epsilon$：放大 $\alpha/\sigma$")
    a.semilogy(ell, sigma, color=C_V, lw=2.2, label=r"$v$ 预测 → $\hat x_0$：放大 $\sigma\leq 1$")
    a.semilogy(ell, alpha, color=C_V, lw=2.2, ls="--",
               label=r"$v$ 预测 → $\hat\epsilon$：放大 $\alpha\leq 1$")
    a.axhline(1, color=C_REF, lw=1)
    a.set(ylim=(1e-3, 1e3), xlabel=r"$\log\mathrm{SNR}=\log(\alpha^2/\sigma^2)$    （左：纯噪声端，右：数据端）",
          ylabel="网络输出误差被放大的倍数", title="换算时的误差放大倍数")
    a.legend(fontsize=9.5, loc="upper center")
    a.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def implicit_weights(path):
    """Left: x0-currency weight of each unweighted MSE. Right: Bayes loss."""
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    ell = np.linspace(-10, 10, 600)
    snr = np.exp(ell)

    a = ax[0]
    a.semilogy(ell, np.ones_like(ell), color=C_X0, lw=2.2, label=r"$x_0$ 预测：$1$")
    a.semilogy(ell, snr, color=C_EPS, lw=2.2, label=r"$\epsilon$ 预测：$S$")
    a.semilogy(ell, 1 + snr, color=C_V, lw=2.2, label=r"$v$ 预测（VP）：$1+S$")
    a.semilogy(ell, (1 + np.sqrt(snr)) ** 2, color=C_FM, lw=2.2,
               label=r"FM 速度（线性路径）：$(1+\sqrt{S})^2$")
    a.semilogy(ell, snr * (1 + snr), color=C_SCORE, lw=2.2, label=r"score（VP）：$S(1+S)$")
    a.semilogy(ell, np.minimum(snr, 5), color=C_REF, lw=1.8, ls="--",
               label=r"Min-SNR-5：$\min(S,5)$")
    a.set(ylim=(1e-5, 1e9), xlabel=r"$\log S$    （左：纯噪声端，右：数据端）",
          ylabel=r"乘在 $\Vert\hat x_0-x_0\Vert^2$ 上的权重",
          title=r"无权重 MSE 的隐式权重（以 $x_0$ 误差计）")
    a.legend(fontsize=9.5, loc="upper left")
    a.grid(alpha=0.25)

    a = ax[1]
    a.plot(ell, 1 / (1 + snr), color=C_X0, lw=2.2, label=r"$x_0$ 预测：$\sigma^2$")
    a.plot(ell, snr / (1 + snr), color=C_EPS, lw=2.2, label=r"$\epsilon$ 预测：$\alpha^2$")
    a.plot(ell, np.ones_like(ell), color=C_V, lw=2.2, label=r"$v$ 预测（VP）：$1$")
    a.plot(ell, (1 + np.sqrt(snr)) ** 2 / (1 + snr), color=C_FM, lw=2.2,
           label=r"FM 速度（线性路径）：$(1+\sqrt{S})^2/(1+S)$")
    a.set(ylim=(-0.05, 3.2), xlabel=r"$\log S$",
          ylabel="最优预测器的每维 MSE",
          title=r"数据为 $\mathcal{N}(0,1)$ 时各目标的最小可达损失")
    a.legend(fontsize=9.5, loc="upper left")
    a.grid(alpha=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def edm_precond(path):
    """Left: the four coefficients. Right: std of raw vs preconditioned I/O."""
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    sigma_data = 0.5
    sigma = np.logspace(np.log10(0.002), np.log10(80), 400)
    total = sigma ** 2 + sigma_data ** 2
    c_skip, c_out, c_in = sigma_data ** 2 / total, sigma * sigma_data / np.sqrt(total), 1 / np.sqrt(total)

    a = ax[0]
    a.semilogx(sigma, c_skip, color=C_X0, lw=2.2, label=r"$c_{\mathrm{skip}}$")
    a.semilogx(sigma, c_out, color=C_EPS, lw=2.2, label=r"$c_{\mathrm{out}}$")
    a.semilogx(sigma, c_in, color=C_V, lw=2.2, label=r"$c_{\mathrm{in}}$")
    a.axvline(sigma_data, color=C_REF, lw=1, ls=":")
    a.text(sigma_data * 1.15, 1.75, r"$\bar\sigma=\sigma_{\mathrm{data}}$", color=C_REF, fontsize=10)
    a.text(0.0025, 1.2, "低噪声：输出 ≈ 输入 + 小修正\n（网络在预测噪声）", fontsize=9.5)
    a.text(3.2, 0.62, "高噪声：丢掉输入\n（网络在预测 $x_0$）", fontsize=9.5)
    a.set(ylim=(-0.05, 2.1), xlabel=r"噪声级 $\bar\sigma$", ylabel="系数",
          title=r"EDM 预条件化系数（$\sigma_{\mathrm{data}}=0.5$）")
    a.legend(fontsize=10, loc="upper right")
    a.grid(alpha=0.25, which="both")

    # Monte Carlo on bimodal data with std 0.5: the result needs only variances.
    rng = np.random.default_rng(0)
    probe = np.logspace(np.log10(0.002), np.log10(80), 12)
    y = rng.choice([-1.0, 1.0], size=200_000) * 0.48 + 0.14 * rng.standard_normal(200_000)
    y *= sigma_data / y.std()
    in_std, target_std = [], []
    for s in probe:
        n = s * rng.standard_normal(y.shape)
        tot = s ** 2 + sigma_data ** 2
        cs, co, ci = sigma_data ** 2 / tot, s * sigma_data / np.sqrt(tot), 1 / np.sqrt(tot)
        in_std.append((ci * (y + n)).std())
        target_std.append(((y - cs * (y + n)) / co).std())

    a = ax[1]
    a.loglog(sigma, np.sqrt(total), color=C_V, lw=1.8, ls="--", label=r"原始输入 $x=x_0+n$ 的标准差")
    a.loglog(sigma, sigma, color=C_EPS, lw=1.8, ls="--", label=r"直接回归噪声 $n$ 时目标的标准差")
    a.loglog(probe, in_std, "o", color=C_V, ms=7, label=r"预条件化后的输入 $c_{\mathrm{in}}x$（实测）")
    a.loglog(probe, target_std, "s", color=C_EPS, ms=5, label=r"预条件化后的目标 $F^\star$（实测）")
    a.axhline(1, color=C_REF, lw=1)
    a.set(ylim=(1e-3, 1e3), xlabel=r"噪声级 $\bar\sigma$", ylabel="每维标准差",
          title="预条件化前后网络输入与目标的尺度")
    a.legend(fontsize=9.5, loc="upper left")
    a.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def schedules():
    """Return {name: (t, alpha_bar)} for discrete schedules with T=1000."""
    T = 1000
    t = np.arange(1, T + 1) / T
    out = {}
    beta = np.linspace(1e-4, 0.02, T)
    out["ddpm"] = np.cumprod(1 - beta)
    beta = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T) ** 2
    out["sd"] = np.cumprod(1 - beta)
    f = lambda u: np.cos((u + 0.008) / 1.008 * np.pi / 2) ** 2
    steps = np.arange(T + 1) / T
    beta = np.clip(1 - f(steps[1:]) / f(steps[:-1]), 0, 0.999)
    out["cosine"] = np.cumprod(1 - beta)
    root = np.sqrt(out["sd"])
    root = (root - root[-1]) * root[0] / (root[0] - root[-1])
    out["sd_zero"] = root ** 2
    return t, out


def terminal_snr(path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    t, sched = schedules()
    a = ax[0]
    style = {
        "ddpm": (C_X0, "-", "DDPM 线性 $\\beta$"),
        "sd": (C_EPS, "-", "Stable Diffusion scaled-linear"),
        "cosine": (C_V, "-", "cosine（IDDPM）"),
        "sd_zero": (C_EPS, "--", "SD 日程平移缩放到零终端 SNR"),
    }
    for name, (color, ls, label) in style.items():
        ab = sched[name]
        with np.errstate(divide="ignore"):
            ell = np.log(ab) - np.log1p(-ab)
        a.plot(t, ell, color=color, ls=ls, lw=2, label=label)
    tt = np.linspace(1e-4, 1 - 1e-4, 500)
    a.plot(tt, 2 * np.log((1 - tt) / tt), color=C_FM, lw=2, label=r"线性路径 $\alpha_u=1-u,\ \sigma_u=u$")
    sd_end = np.log(sched["sd"][-1] / (1 - sched["sd"][-1]))
    a.annotate(f"SD 终点：$\\log S={sd_end:.2f}$\n$\\sqrt{{\\bar\\alpha_T}}={np.sqrt(sched['sd'][-1]):.4f}$",
               xy=(1.0, sd_end), xytext=(0.52, 4.5), fontsize=10,
               arrowprops=dict(arrowstyle="->", color=C_EPS))
    a.set(ylim=(-16, 11), xlabel="扩散时间 $u$（0 数据端，1 噪声端）", ylabel=r"$\log S$",
          title=r"各噪声日程的 $\log\mathrm{SNR}$ 曲线")
    a.legend(fontsize=9, loc="lower left")
    a.grid(alpha=0.25)

    a = ax[1]
    D = 4 * 64 * 64
    root = np.sqrt(sched["sd"][-1])
    noise_std = np.sqrt(1 - sched["sd"][-1]) / np.sqrt(D)
    grid = np.linspace(-0.075, 0.075, 800)
    rng = np.random.default_rng(0)
    for mean, color, label in [(-0.5, "#333333", "暗图：$\\bar x_0=-0.5$"), (0.5, C_EPS, "亮图：$\\bar x_0=+0.5$")]:
        a.plot(grid, normal_pdf(grid, root * mean, noise_std), color=color, lw=2, label=label)
        draws = root * mean + np.sqrt(1 - sched["sd"][-1]) * rng.standard_normal((300, D)).mean(axis=1)
        a.hist(draws, bins=20, density=True, color=color, alpha=0.25)
    a.plot(grid, normal_pdf(grid, 0, 1 / np.sqrt(D)), color=C_X0, lw=2, ls="--",
           label="采样起点：纯噪声 $\\mathcal{N}(0,I)$")
    a.set(xlabel=r"$x_T$ 的全图均值 $\bar x_T$", ylabel="密度", ylim=(0, 88),
          title=f"SD 日程终点的全图均值（$D={D}$）")
    a.legend(fontsize=9.5, loc="upper center", ncol=1)
    a.grid(alpha=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def rho_lambda(path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    a = ax[0]
    s = np.linspace(1e-4, 1 - 1e-4, 800)
    logit = np.log(s / (1 - s))
    a.plot(s, np.ones_like(s), color=C_REF, lw=2, label="均匀")
    for (m, sd), color in [((0.0, 1.0), C_FM), ((0.5, 0.6), C_EPS), ((-0.5, 1.0), C_X0)]:
        a.plot(s, normal_pdf(logit, m, sd) / (s * (1 - s)), color=color, lw=2,
               label=f"logit-normal($m={m:+.1f}$, $s={sd:.1f}$)")
    a.set(xlabel=r"扩散时间 $u$（线性路径，$\sigma_u=u$；0 数据端，1 噪声端）", ylabel=r"采样密度 $\rho$",
          title="时间步采样密度", ylim=(0, 3.2))
    a.legend(fontsize=9.5)
    a.grid(alpha=0.25)

    a = ax[1]
    ell = np.linspace(-10, 10, 800)
    curves = [
        ("ELBO：常数", np.ones_like(ell), "#222222", ":"),
        (r"$\epsilon$ 预测 + cosine + 均匀 $u$", 1 / np.cosh(ell / 2), C_EPS, "-"),
        (r"$v$ 预测 + cosine，或 FM + 均匀 $u$", np.exp(-ell / 2), C_V, "-"),
        ("FM + logit-normal(0,1)（SD3）", normal_pdf(ell, 0, 2) * (1 + np.exp(-ell / 2)) ** 2, C_FM, "-"),
        ("EDM", normal_pdf(ell, 2.4, 2.4) * (np.exp(-ell) + 0.25), C_X0, "-"),
        ("Min-SNR-5 + cosine", np.minimum(1, 5 * np.exp(-ell)) / np.cosh(ell / 2), C_REF, "--"),
    ]
    mid = np.argmin(np.abs(ell))
    for label, w, color, ls in curves:
        a.semilogy(ell, w / w[mid], color=color, ls=ls, lw=2, label=label)
    a.set(ylim=(1e-6, 1e3), xlabel=r"$\ell=\log S$    （左：纯噪声端，右：数据端）",
          ylabel=r"$w_\epsilon(\ell)$（各自除以 $\ell=0$ 处的值）",
          title=r"有效权重 $w_\epsilon(\ell)$：每单位 $\log S$ 上乘在 $\epsilon$ 误差上的权重")
    a.legend(fontsize=9, loc="lower left")
    a.grid(alpha=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rotation(args.outdir / "book08-rotation.png")
    implicit_weights(args.outdir / "book08-implicit-weights.png")
    edm_precond(args.outdir / "book08-edm-precond.png")
    terminal_snr(args.outdir / "book08-terminal-snr.png")
    rho_lambda(args.outdir / "book08-rho-lambda.png")
    t, sched = schedules()
    for name, ab in sched.items():
        print(f"{name}: sqrt(alpha_bar_T)={np.sqrt(ab[-1]):.6f}  SNR_T={ab[-1] / max(1 - ab[-1], 1e-300):.6g}")


if __name__ == "__main__":
    main()
