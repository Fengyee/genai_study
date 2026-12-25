"""Draw the four analytic figures used by docs/chapters/_archive/00-foundations.md.

Every curve is a closed-form density or schedule except the Monte Carlo panel,
which uses a fixed seed. Run from the repository root:

    .venv/bin/python scripts/plot_ch00_figures.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "#1f5f99"
NOISE = "#da6a18"
MARGINAL = "#222222"
REFERENCE = "#9a9a9a"


def normal_pdf(x, mean=0.0, std=1.0):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def density_scaling(path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")

    grid = np.linspace(-0.05, 0.15, 400)
    density = np.where((grid >= 0) & (grid <= 0.1), 10.0, 0.0)
    ax[0].plot(grid, density, color=DATA, lw=2)
    ax[0].fill_between(grid, density, color=DATA, alpha=0.2)
    ax[0].text(0.05, 5, "area = 10 x 0.1 = 1", ha="center", fontsize=11)
    ax[0].set(title="Uniform(0, 0.1): density 10, probability 1",
              xlabel="x", ylabel="density p(x)", ylim=(0, 12))

    grid = np.linspace(-6, 6, 600)
    px, py = normal_pdf(grid), normal_pdf(grid / 2) / 2
    ax[1].plot(grid, px, color=DATA, lw=2, label="X ~ N(0,1)")
    ax[1].plot(grid, py, color=NOISE, lw=2, label="Y = 2X: p_X(y/2) / 2")
    sx = (grid >= 0.5) & (grid <= 1.0)
    sy = (grid >= 1.0) & (grid <= 2.0)
    ax[1].fill_between(grid[sx], px[sx], color=DATA, alpha=0.3)
    ax[1].fill_between(grid[sy], py[sy], color=NOISE, alpha=0.3)
    ax[1].annotate("P(X in [0.5,1]) = P(Y in [1,2])\nsame area: twice as wide, half as tall",
                   xy=(1.5, 0.12), xytext=(2.2, 0.3), fontsize=10,
                   arrowprops={"arrowstyle": "->", "color": REFERENCE})
    ax[1].set(title="Stretching by 2 halves the density", xlabel="value", ylabel="density")
    ax[1].legend(loc="upper left", frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def monte_carlo(path, seed=0):
    rng = np.random.default_rng(seed)
    sizes = np.array([4, 16, 64, 256, 1024, 4096])
    repeats = 2000
    # f(X) = X^2 with X ~ N(0,1): true mean 1, Var(f) = 2.
    rmse = [np.sqrt(np.mean((np.mean(rng.standard_normal((repeats, m)) ** 2, axis=1) - 1) ** 2))
            for m in sizes]
    fig, ax = plt.subplots(figsize=(5.6, 3.9), layout="constrained")
    ax.loglog(sizes, rmse, "o", color=DATA, label=f"measured RMSE ({repeats} repeats, seed {seed})")
    ax.loglog(sizes, np.sqrt(2 / sizes), color=NOISE, lw=2, label="theory sigma / sqrt(M), sigma^2 = 2")
    ax.set(title="Estimate E[X^2]: 4x samples -> half the error",
           xlabel="number of samples M", ylabel="error of the mean")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def conditional_vs_marginal(path):
    points, weights = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    grid = np.linspace(-3.5, 3.5, 700)
    levels = [0.99, 0.8, 0.4, 0.05]
    fig, ax = plt.subplots(1, len(levels), figsize=(14, 3.6), sharey=True, layout="constrained")
    for axis, abar in zip(ax, levels):
        a, b = np.sqrt(abar), np.sqrt(1 - abar)
        total = np.zeros_like(grid)
        for x0, w in zip(points, weights):
            part = w * normal_pdf(grid, a * x0, b)
            total += part
            axis.plot(grid, part, color=DATA, lw=1.2, ls="--")
            axis.axvline(a * x0, color=DATA, lw=0.8, alpha=0.4)
        axis.plot(grid, total, color=MARGINAL, lw=2.2)
        axis.plot(grid, normal_pdf(grid), color=REFERENCE, lw=1.2, ls=":")
        axis.set(title=f"alpha_bar = {abar}  (a = {a:.2f}, b = {b:.2f})", xlabel="y", ylim=(0, 2.1))
    ax[0].set_ylabel("density")
    ax[0].plot([], [], color=DATA, ls="--", label="0.5 N(y; a x0, b^2), x0 = -1 or +1")
    ax[0].plot([], [], color=MARGINAL, lw=2.2, label="marginal p(y) = sum of the two")
    ax[0].plot([], [], color=REFERENCE, ls=":", label="N(0, 1)")
    fig.legend(frameon=False, fontsize=10, loc="outside lower center", ncols=3)
    fig.suptitle("Y = sqrt(alpha_bar) X + sqrt(1 - alpha_bar) E, data X = +/-1: "
                 "each conditional is Gaussian, the marginal is a mixture", fontsize=11)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ddpm_schedule(path):
    steps = np.arange(1, 1001)
    abar = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
    signal, noise = np.sqrt(abar), np.sqrt(1 - abar)
    cross = steps[np.argmin(np.abs(signal - noise))]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    ax[0].plot(steps, signal, color=DATA, lw=2, label="data coefficient sqrt(alpha_bar_t)")
    ax[0].plot(steps, noise, color=NOISE, lw=2, label="noise coefficient sqrt(1 - alpha_bar_t)")
    ax[0].axvline(cross, color=REFERENCE, ls=":")
    ax[0].text(cross + 15, 0.05, f"equal at t = {cross} (SNR = 1)", fontsize=10)
    ax[0].set(title="DDPM linear schedule: T = 1000, beta 1e-4 -> 0.02", xlabel="step t", ylabel="coefficient")
    fig.legend(frameon=False, loc="outside lower center", ncols=2)
    ax[1].plot(steps, np.log(abar / (1 - abar)), color=MARGINAL, lw=2)
    ax[1].axhline(0, color=REFERENCE, ls=":")
    ax[1].set(title="log SNR = log(alpha_bar / (1 - alpha_bar))", xlabel="step t", ylabel="log SNR")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    density_scaling(args.outdir / "ch00-density-scaling.png")
    monte_carlo(args.outdir / "ch00-monte-carlo-error.png")
    conditional_vs_marginal(args.outdir / "ch00-conditional-vs-marginal.png")
    ddpm_schedule(args.outdir / "ch00-ddpm-schedule.png")


if __name__ == "__main__":
    main()
