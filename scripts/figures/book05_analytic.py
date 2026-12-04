"""Closed-form figures for docs/book/05-ddpm.md (no training).

Run from the repository root:

    .venv/bin/python scripts/figures/book05_analytic.py

Writes docs/assets/book05-{forward,posterior,reverse-shape,weights,schedule-variance}.png.
Only the forward-process scatter uses random numbers (fixed seed 0).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("docs/assets")
DATA, NOISE, POST, REF = "#1f5f99", "#da6a18", "#222222", "#9a9a9a"


def linear_schedule(T, beta_1, beta_T):
    """Arrays indexed by t = 0..T; entry 0 is the clean-data convention (abar_0 = 1)."""
    beta = np.concatenate(([0.0], np.linspace(beta_1, beta_T, T)))
    alpha = 1 - beta
    return beta, alpha, np.cumprod(alpha)


def cosine_abar(T, s=0.008):
    f = np.cos((np.arange(T + 1) / T + s) / (1 + s) * np.pi / 2) ** 2
    return f / f[0]


def normal_pdf(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def forward(path):
    rng = np.random.default_rng(0)
    T = 100
    _, _, abar = linear_schedule(T, 1e-4, 0.1)
    angles = np.arange(8) * 2 * np.pi / 8
    centers = 2 * np.stack((np.cos(angles), np.sin(angles)), axis=1)
    labels = rng.integers(8, size=3000)
    x0 = centers[labels] + 0.08 * rng.standard_normal((3000, 2))
    eps = rng.standard_normal((3000, 2))
    steps = [0, 5, 15, 30, 100]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.7), layout="constrained")
    for ax, t in zip(axes, steps):
        xt = np.sqrt(abar[t]) * x0 + np.sqrt(1 - abar[t]) * eps
        ax.scatter(xt[:, 0], xt[:, 1], s=2, c=labels, cmap="tab10", alpha=0.6, linewidths=0)
        ax.add_patch(plt.Circle((0, 0), 2 * np.sqrt(abar[t]), fill=False, color=REF, lw=1, ls="--"))
        ax.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
        snr = "∞" if t == 0 else f"{abar[t] / (1 - abar[t]):.2g}"
        ax.set_title(f"t = {t}\n数据系数 {np.sqrt(abar[t]):.2f}，SNR {snr}", fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def posterior(path):
    T = 100
    beta, alpha, abar = linear_schedule(T, 1e-4, 0.1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    grid = np.linspace(-0.6, 2.4, 2000)
    x0 = 1.5
    for ax, t, xt in zip(axes[:2], (5, 60), (0.9, 0.45)):
        m_prior, v_prior = np.sqrt(abar[t - 1]) * x0, 1 - abar[t - 1]
        m_like, v_like = xt / np.sqrt(alpha[t]), beta[t] / alpha[t]
        w = beta[t] / (1 - abar[t])
        m_post, v_post = w * m_prior + (1 - w) * m_like, beta[t] * (1 - abar[t - 1]) / (1 - abar[t])
        curves = ((m_prior, v_prior, DATA, "由 $x_0$ 预测：$q(x_{t-1}|x_0)$"),
                  (m_like, v_like, NOISE, "由 $x_t$ 回推：$q(x_t|x_{t-1})$ 看作 $x_{t-1}$ 的函数"),
                  (m_post, v_post, POST, "后验 $q(x_{t-1}|x_t,x_0)$"))
        for mean, var, color, label in curves:
            pdf = normal_pdf(grid, mean, var)
            ax.plot(grid, pdf / pdf.max(), color=color, lw=2.4 if color == POST else 1.8, label=label)
            ax.axvline(mean, color=color, lw=0.8, ls=":")
        ax.set(xlabel="$x_{t-1}$", yticks=[], ylim=(0, 1.45), xlim=(-0.6, 2.4))
        ax.set_title(f"t = {t}：$x_0$ 一侧的权重 $\\beta_t/(1-\\bar\\alpha_t)$ = {w:.2f}", fontsize=11)
        ax.set_ylabel("密度（各自按峰值归一）")
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    ts = np.arange(2, T + 1)
    w = beta[ts] / (1 - abar[ts])
    axes[2].plot(ts, w, color=DATA, lw=2, label="$x_0$ 一侧权重 $\\beta_t/(1-\\bar\\alpha_t)$")
    axes[2].plot(ts, 1 - w, color=NOISE, lw=2, label="$x_t$ 一侧权重 $\\alpha_t(1-\\bar\\alpha_{t-1})/(1-\\bar\\alpha_t)$")
    axes[2].plot(ts, beta[ts] * (1 - abar[ts - 1]) / (1 - abar[ts]) / beta[ts], color=POST, lw=2, ls="--",
                 label="方差比 $\\tilde\\beta_t/\\beta_t$")
    axes[2].set(xlabel="t", xscale="log", ylim=(-0.02, 1.02))
    axes[2].set_title("两个权重相加为 1；t 小时后验几乎就是 $x_0$", fontsize=11)
    axes[2].legend(loc="center right", frameon=False, fontsize=9)
    fig.suptitle("后验 = 两个高斯相乘：均值是精度加权插值，后验比两者都窄（一维示意，$x_0=1.5$，T=100 的 toy 日程）", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def reverse_shape(path):
    """True q(x_{t-1} | x_t) for data at +-1, same abar_{t-1}, small versus large beta_t."""
    grid = np.linspace(-2.2, 2.2, 4000)
    abar_prev = 0.7
    prior = 0.5 * normal_pdf(grid, np.sqrt(abar_prev), 1 - abar_prev) \
        + 0.5 * normal_pdf(grid, -np.sqrt(abar_prev), 1 - abar_prev)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    for ax, beta_t, xt in zip(axes, (0.01, 0.6), (0.15, 0.1)):
        like = normal_pdf(xt, np.sqrt(1 - beta_t) * grid, beta_t)
        post = prior * like
        post /= post.sum() * (grid[1] - grid[0])
        mean = (post * grid).sum() * (grid[1] - grid[0])
        var = (post * (grid - mean) ** 2).sum() * (grid[1] - grid[0])
        ax.plot(grid, prior, color=REF, lw=1.5, label="上一时刻边缘 $q_{t-1}(x_{t-1})$")
        ax.plot(grid, post, color=POST, lw=2.4, label="真实反向条件 $q(x_{t-1}|x_t)$")
        ax.plot(grid, normal_pdf(grid, mean, var), color=NOISE, lw=1.8, ls="--", label="同均值同方差的高斯")
        ax.axvline(xt, color=DATA, lw=1, ls=":")
        ax.text(xt + 0.05, ax.get_ylim()[1] * 0.04, "$x_t$", color=DATA, fontsize=11)
        ax.set(xlabel="$x_{t-1}$", ylabel="密度", xlim=(-2.2, 2.2))
        ax.set_title(f"单步噪声 $\\beta_t$ = {beta_t}：" + ("近似高斯" if beta_t < 0.1 else "双峰，单个高斯装不下"), fontsize=11)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("反向一步为什么能用高斯：数据取 ±1，$\\bar\\alpha_{t-1}=0.7$，只改变单步噪声大小", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def weights(path):
    T = 1000
    beta, alpha, abar = linear_schedule(T, 1e-4, 0.02)
    ts = np.arange(1, T + 1)
    w_big = beta[ts] / (2 * alpha[ts] * (1 - abar[ts]))            # sigma_t^2 = beta_t
    w_small = beta[ts[1:]] / (2 * alpha[ts[1:]] * (1 - abar[ts[1:] - 1]))   # sigma_t^2 = beta_tilde_t, t >= 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].plot(ts, w_big, color=DATA, lw=2, label="ELBO 权重，$\\sigma_t^2=\\beta_t$")
    axes[0].plot(ts[1:], w_small, color=NOISE, lw=2, ls="--", label="ELBO 权重，$\\sigma_t^2=\\tilde\\beta_t$（t ≥ 2）")
    axes[0].axhline(w_big[-1], color=REF, lw=0.8, ls=":")
    axes[0].set(xscale="log", yscale="log", xlabel="t", ylabel="$\\|\\epsilon-\\epsilon_\\theta\\|^2$ 前的系数")
    axes[0].set_title(f"ELBO 给小 t 的权重是大 t 的 {w_big[0] / w_big[-1]:.0f} 倍", fontsize=11)
    axes[0].legend(frameon=False, fontsize=10)
    rel = 1 / w_big
    axes[1].plot(ts, rel / rel.max(), color=POST, lw=2)
    axes[1].set(xlabel="t", ylabel="$L_{simple}$ 权重 ÷ ELBO 权重（按最大值归一）", ylim=(0, 1.05))
    axes[1].set_title("换成 $L_{simple}$：相对 ELBO，小噪声步被压低", fontsize=11)
    fig.suptitle("噪声 MSE 前的权重（DDPM 日程：T=1000，$\\beta_t$ 从 $10^{-4}$ 线性到 0.02）", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def schedule_variance(path):
    T = 1000
    beta, _, abar = linear_schedule(T, 1e-4, 0.02)
    abar_cos = cosine_abar(T)
    ts = np.arange(T + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    axes[0].plot(ts / T, abar, color=DATA, lw=2, label="线性 $\\beta_t$（DDPM）")
    axes[0].plot(ts / T, abar_cos, color=NOISE, lw=2, label="cosine（Improved DDPM）")
    axes[0].axhline(0.01, color=REF, lw=0.8, ls=":")
    first = int(np.argmax(abar < 0.01))
    axes[0].annotate(f"线性日程在 t/T = {first / T:.2f} 处\n$\\bar\\alpha_t$ 已低于 0.01", xy=(first / T, 0.01),
                     xytext=(0.5, 0.45), fontsize=10, arrowprops={"arrowstyle": "->", "color": REF})
    axes[0].set(xlabel="t / T", ylabel="$\\bar\\alpha_t$（保留的信号比例）")
    axes[0].set_title("线性日程的后段几乎是纯噪声", fontsize=11)
    axes[0].legend(frameon=False, fontsize=10)
    t2 = np.arange(2, T + 1)
    ratio = (1 - abar[t2 - 1]) / (1 - abar[t2])
    axes[1].plot(t2, ratio, color=POST, lw=2)
    axes[1].set(xscale="log", xlabel="t", ylabel="$\\tilde\\beta_t/\\beta_t$", ylim=(0, 1.05))
    axes[1].set_title("两种固定方差只在前几十步有差别", fontsize=11)
    axes[1].annotate("最优反向方差落在\n$\\tilde\\beta_t$ 与 $\\beta_t$ 之间", xy=(3, ratio[1]), xytext=(12, 0.35), fontsize=10,
                     arrowprops={"arrowstyle": "->", "color": REF})
    fig.suptitle("噪声日程与反向方差（T=1000）", fontsize=12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    forward(OUT / "book05-forward.png")
    posterior(OUT / "book05-posterior.png")
    reverse_shape(OUT / "book05-reverse-shape.png")
    weights(OUT / "book05-weights.png")
    schedule_variance(OUT / "book05-schedule-variance.png")
    T = 1000
    beta, alpha, abar = linear_schedule(T, 1e-4, 0.02)
    w = beta[1:] / (2 * alpha[1:] * (1 - abar[1:]))
    print("ELBO weight t=1, 10, 100, 1000:", w[0], w[9], w[99], w[999])
    print("first t with abar<0.01 (linear):", int(np.argmax(abar < 0.01)), "abar_T linear", abar[-1], "cos abar[900]", cosine_abar(T)[900])
    _, _, abar_toy = linear_schedule(100, 1e-4, 0.1)
    print("toy abar at 5,15,30,100:", abar_toy[[5, 15, 30, 100]])
