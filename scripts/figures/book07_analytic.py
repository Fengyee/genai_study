"""Closed-form figures for docs/book/07-flow-matching.md (no training).

    .venv/bin/python scripts/figures/book07_analytic.py --outdir docs/assets

Writes book07-continuity.png, book07-crossing-1d.png, book07-paths-2d.png and
book07-fm-diffusion.png. Random draws use fixed NumPy seeds.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book07_common import (ACCENT, DATA, DPI, GREY, NOISE, eight_gaussians, integrate,  # noqa: E402
                           marginal_velocity, plt, posterior)


def normal_pdf(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def continuity(path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")

    grid = np.linspace(-3, 4, 500)
    p = normal_pdf(grid, 0.6, 1.0)
    a, b = 0.9, 1.9
    ax[0].plot(grid, p, color=DATA, lw=2)
    inside = (grid >= a) & (grid <= b)
    ax[0].fill_between(grid[inside], p[inside], color=DATA, alpha=0.25)
    for edge in (a, b):
        ax[0].plot([edge, edge], [0, normal_pdf(edge, 0.6, 1.0)], color=DATA, lw=1)
    y = -0.035
    ax[0].annotate("", xy=(a + 0.02, y), xytext=(a - 0.95, y),
                   arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2.2))
    ax[0].annotate("", xy=(b + 0.65, y), xytext=(b - 0.02, y),
                   arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.4))
    ax[0].text(a - 1.1, y, "流入 $p\\,v\\,|_{x}$", ha="right", va="center", color=ACCENT, fontsize=11)
    ax[0].text(b + 0.8, y, "流出 $p\\,v\\,|_{x+\\Delta x}$", ha="left", va="center", color=ACCENT,
               fontsize=11)
    ax[0].text((a + b) / 2, 0.1, "盒内质量\n$\\approx p\\,\\Delta x$", ha="center", fontsize=11)
    ax[0].set(title="一维小盒子：质量变化 = 流入 − 流出", xlabel="x", ylabel="密度 $p_t(x)$",
              ylim=(-0.07, 0.45), xticks=[a, b], xticklabels=["$x$", "$x+\\Delta x$"])

    # Check on eps ~ N(0,1), data ~ N(1.5, 0.5^2), x_t = (1-t) eps + t x.
    mean, std, t, h = np.array([[1.5]]), 0.5, 0.4, 1e-4
    grid = np.linspace(-3, 3.5, 800)

    def density(time):
        return normal_pdf(grid, time * mean[0, 0], (1 - time) ** 2 + time**2 * std**2)

    dp_dt = (density(t + h) - density(t - h)) / (2 * h)
    flux = density(t) * marginal_velocity(grid[:, None], t, mean, std)[:, 0]
    ax[1].fill_between(grid, density(t), color=GREY, alpha=0.2, label="$p_t(x)$，t = 0.4")
    ax[1].plot(grid, dp_dt, color=DATA, lw=4, alpha=0.45, label="$\\partial_t p_t$（差分）")
    ax[1].plot(grid, -np.gradient(flux, grid), color=ACCENT, lw=1.5, ls="--",
               label="$-\\partial_x(p_t v_t)$")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set(title="高斯到高斯的直线路径：两条曲线重合", xlabel="x")
    ax[1].legend(fontsize=9, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def crossing_1d(path):
    means, std = np.array([[-1.5], [1.5]]), 0.12
    rng = np.random.default_rng(0)
    n = 48
    eps = np.sort(rng.normal(size=n))
    x1 = means[rng.integers(2, size=n), 0] + std * rng.normal(size=n)
    time = np.linspace(0, 1, 401)
    color = lambda end: DATA if end > 0 else NOISE  # noqa: E731

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    for e, x in zip(eps, x1):
        ax[0].plot([0, 1], [e, x], color=color(x), lw=0.8, alpha=0.7)

    # All conditional lines through (t*, x*) and their posterior-weighted mean slope.
    ts, xs = 0.45, 0.35
    w, x1_hat, eps_hat = posterior(np.array([[xs]]), ts, means, std)
    for k in range(2):
        slope = (x1_hat - eps_hat)[0, k, 0]
        ax[0].plot([ts - 0.16, ts + 0.16], [xs - 0.16 * slope, xs + 0.16 * slope],
                   color=color(means[k, 0]), lw=3)
    v = marginal_velocity(np.array([[xs]]), ts, means, std)[0, 0]
    ax[0].annotate("", xy=(ts + 0.2, xs + 0.2 * v), xytext=(ts, xs),
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=2.2), zorder=6)
    ax[0].plot(ts, xs, "o", color="k", ms=5, zorder=7)
    ax[0].text(0.0, -3.72, f"过黑点的两族条件直线：后验权重 {w[0, 1]:.2f}（去 +1.5）、"
               f"{w[0, 0]:.2f}（去 −1.5）\n黑箭头 = 加权平均斜率 = 边缘速度", fontsize=9.5,
               va="bottom")
    ax[0].set(title="条件路径：每对 (ε, x) 一条直线，互相交叉", xlabel="t（0 = 噪声，1 = 数据）",
              ylabel="x", ylim=(-3.8, 2.8))

    traj = integrate(lambda x, t: marginal_velocity(x, t, means, std), eps[:, None])[:, :, 0]
    for i in range(n):
        ax[1].plot(time, traj[:, i], color=color(traj[-1, i]), lw=0.8, alpha=0.8)
    ax[1].set(title="边缘速度场的 ODE 轨迹：弯曲，但不交叉", xlabel="t（0 = 噪声，1 = 数据）")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def paths_2d(path):
    means, std = eight_gaussians()
    rng = np.random.default_rng(1)
    n = 150
    eps = rng.normal(size=(n, 2))
    x1 = means[rng.integers(8, size=n)] + std * rng.normal(size=(n, 2))
    fig, ax = plt.subplots(1, 3, figsize=(12.9, 4.9), layout="constrained")

    def frame(axis, title):
        axis.scatter(means[:, 0], means[:, 1], s=260, facecolors="none", edgecolors=GREY, lw=1)
        axis.set(title=title, xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal",
                 xticks=[], yticks=[])

    ax[0].plot(np.stack((eps[:, 0], x1[:, 0])), np.stack((eps[:, 1], x1[:, 1])),
               color=GREY, lw=0.6, alpha=0.7)
    ax[0].scatter(*eps.T, s=7, color=NOISE, zorder=3, label="噪声 ε")
    ax[0].scatter(*x1.T, s=7, color=DATA, zorder=3, label="数据 x")
    ax[0].legend(fontsize=9, loc="upper right", framealpha=0.9)
    frame(ax[0], "训练时的条件路径（独立配对）")

    # Posterior average at one query point.
    t, query = 0.5, np.array([[0.9, 0.35]])
    w, x1_hat, eps_hat = posterior(query, t, means, std)
    cond = (x1_hat - eps_hat)[0]
    scale = 0.42
    for k in np.argsort(w[0]):
        if w[0, k] < 0.01:
            continue
        ax[1].plot([query[0, 0], means[k, 0]], [query[0, 1], means[k, 1]], color=GREY, lw=0.6, ls=":")
        ax[1].annotate("", xy=query[0] + scale * cond[k], xytext=query[0],
                       arrowprops=dict(arrowstyle="-|>", color=DATA, lw=0.8 + 5 * w[0, k],
                                       alpha=0.35 + 0.65 * w[0, k] / w[0].max()))
        ax[1].text(*(means[k] * 1.27), f"{w[0, k]:.2f}", ha="center", va="center", fontsize=10,
                   color=DATA)
    v = (w[0, :, None] * cond).sum(0)
    ax[1].annotate("", xy=query[0] + scale * v, xytext=query[0],
                   arrowprops=dict(arrowstyle="-|>", color="k", lw=2.6), zorder=6)
    ax[1].plot(*query[0], "o", color="k", ms=5, zorder=7)
    ax[1].text(-3.0, -3.0, "蓝箭头：去各个模式的条件速度\n（粗细 = 后验权重，数字标在模式外侧）\n"
               "黑箭头：后验平均 = 边缘速度", fontsize=9, va="bottom")
    frame(ax[1], "t = 0.5 时某一点上的速度")

    traj = integrate(lambda x, time: marginal_velocity(x, time, means, std), eps)
    ax[2].plot(traj[:, :, 0], traj[:, :, 1], color=DATA, lw=0.6, alpha=0.6)
    ax[2].scatter(*eps.T, s=7, color=NOISE, zorder=3)
    ax[2].scatter(*traj[-1].T, s=7, color=DATA, zorder=3)
    frame(ax[2], "同一批噪声沿边缘速度场的 ODE 轨迹")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fm_diffusion(path):
    t = np.linspace(0.002, 0.998, 600)
    u = 1 - t                                    # diffusion time: data -> noise
    schedules = {
        "直线路径（FM / RF）": (t, 1 - t, DATA),
        "VP cosine": (np.sin(np.pi * t / 2), np.cos(np.pi * t / 2), NOISE),
    }
    alpha_ddpm = np.exp(-0.25 * u**2 * (20 - 0.1) - 0.5 * u * 0.1)   # VP SDE, beta 0.1 -> 20
    schedules["VP 线性 β（DDPM）"] = (alpha_ddpm, np.sqrt(1 - alpha_ddpm**2), ACCENT)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for name, (alpha, sigma, color) in schedules.items():
        ax[0].plot(t, alpha, color=color, lw=2, label=name)
        ax[0].plot(t, sigma, color=color, lw=2, ls="--")
        ax[1].plot(t, 2 * np.log(alpha / sigma), color=color, lw=2, label=name)
        ax[2].plot(t, alpha / (alpha + sigma), color=color, lw=2, label=name)
    ax[0].set(title="系数：实线 $\\alpha_t$（数据），虚线 $\\sigma_t$（噪声）",
              xlabel="t（0 = 噪声，1 = 数据）")
    ax[1].set(title="log SNR：$\\lambda_t=\\log(\\alpha_t^2/\\sigma_t^2)$",
              xlabel="t（0 = 噪声，1 = 数据）", ylim=(-12, 12))
    ax[1].legend(fontsize=9, loc="upper left")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[2].set(title="换算到直线路径的时间：$\\alpha_t/(\\alpha_t+\\sigma_t)$",
              xlabel="该日程自己的 t", ylabel="对应的直线路径时间")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    continuity(args.outdir / "book07-continuity.png")
    crossing_1d(args.outdir / "book07-crossing-1d.png")
    paths_2d(args.outdir / "book07-paths-2d.png")
    fm_diffusion(args.outdir / "book07-fm-diffusion.png")


if __name__ == "__main__":
    main()
