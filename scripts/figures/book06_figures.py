"""Figures for docs/book/06-sde-probability-flow.md.

All curves are closed-form except the simulated trajectories, which use fixed
seeds. Run from the repository root:

    .venv/bin/python scripts/figures/book06_figures.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

DATA = "#1f5f99"
NOISE = "#da6a18"
DARK = "#222222"
GREY = "#9a9a9a"
GREEN = "#2a8a4a"

# ---- VP-SDE with the DDPM linear schedule: beta(u) = 0.1 + 19.9 u -------------
B0, B1 = 0.1, 20.0


def beta(u):
    return B0 + (B1 - B0) * u


def alpha(u):  # exp(-0.5 * int_0^u beta)
    return np.exp(-0.5 * (B0 * u + 0.5 * (B1 - B0) * u ** 2))


def sigma(u):
    return np.sqrt(-np.expm1(-(B0 * u + 0.5 * (B1 - B0) * u ** 2)))


# ---- one-dimensional Gaussian mixture data ----------------------------------
W = np.array([0.4, 0.6])
MU = np.array([-1.2, 0.9])
SD = np.array([0.25, 0.35])


def normal_pdf(x, mean, var):
    return np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var)


def density(x, u):
    """p_u(x): every component N(mu, sd^2) becomes N(alpha mu, alpha^2 sd^2 + sigma^2)."""
    x = np.asarray(x, dtype=float)[..., None]
    a, s = alpha(u), sigma(u)
    return np.sum(W * normal_pdf(x, a * MU, a * a * SD ** 2 + s * s), axis=-1)


def score(x, u):
    x = np.asarray(x, dtype=float)[..., None]
    a, s = alpha(u), sigma(u)
    var = a * a * SD ** 2 + s * s
    comp = W * normal_pdf(x, a * MU, var)
    return np.sum(comp * (-(x - a * MU) / var), axis=-1) / np.sum(comp, axis=-1)


def reverse_paths(x1, steps, stochastic, rng):
    """Integrate from u=1 to u=0. stochastic=True: reverse SDE; False: probability-flow ODE."""
    du = 1.0 / steps
    x = x1.copy()
    path = [x.copy()]
    for i in range(steps):
        u = 1.0 - i * du
        f, g2, s = -0.5 * beta(u) * x, beta(u), score(x, u)
        if stochastic:
            x = x - (f - g2 * s) * du + np.sqrt(g2 * du) * rng.standard_normal(x.shape)
        else:
            x = x - (f - 0.5 * g2 * s) * du
        path.append(x.copy())
    return np.array(path)


def brownian_scaling(path, seed=0):
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")

    fine = 1000
    steps = rng.standard_normal(fine) * np.sqrt(1.0 / fine)
    walk = np.concatenate([[0.0], np.cumsum(steps)])
    for n, color, lw in ((1000, GREY, 1.0), (100, DATA, 1.6), (10, NOISE, 2.0)):
        idx = np.arange(0, fine + 1, fine // n)
        ax[0].plot(idx / fine, walk[idx], color=color, lw=lw, marker="o" if n == 10 else None,
                   ms=4, label=f"N = {n} 步")
    ax[0].set(title="同一条路径在三种步长下的样子", xlabel="时间 u", ylabel="W(u)")
    ax[0].legend(frameon=False)

    ns = np.array([10, 30, 100, 300, 1000, 3000])
    repeats = 4000
    laws = (("每步标准差 = Δu（太小）", lambda d: d, GREY),
            ("每步标准差 = √Δu", lambda d: np.sqrt(d), DATA),
            ("每步标准差 = 0.1（与步长无关）", lambda d: 0.1 + 0 * d, NOISE))
    for label, law, color in laws:
        theory = ns * law(1.0 / ns) ** 2
        measured = [np.var(np.sum(rng.standard_normal((repeats, n)) * law(1.0 / n), axis=1)) for n in ns]
        ax[1].plot(ns, theory, color=color, lw=2, label=label)
        ax[1].plot(ns, measured, "o", color=color, ms=5)
    ax[1].set(xscale="log", yscale="log", title="终点 W(1) 的方差随步数 N 的变化",
              xlabel="步数 N（Δu = 1/N）", ylabel="Var[W(1)]")
    ax[1].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def vp_ve_schedules(path):
    u = np.linspace(1e-3, 1.0, 500)
    smin, smax = 0.01, 50.0
    ve_sigma = smin * (smax / smin) ** u
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9), layout="constrained")

    ax[0].plot(u, alpha(u), color=DATA, lw=2, label="数据系数 α(u)")
    ax[0].plot(u, sigma(u), color=NOISE, lw=2, label="噪声系数 σ(u)")
    ax[0].plot(u, np.sqrt(alpha(u) ** 2 + sigma(u) ** 2), color=DARK, lw=2, ls="--",
               label="单位方差数据的总标准差")
    ax[0].set(title="VP：总方差保持为 1", xlabel="时间 u（0 数据，1 噪声）", ylim=(0, 1.25))
    ax[0].legend(frameon=False, fontsize=9, loc="center right")

    ax[1].plot(u, np.ones_like(u), color=DATA, lw=2, label="数据系数 α(u) = 1")
    ax[1].plot(u, ve_sigma, color=NOISE, lw=2, label="噪声系数 σ(u)")
    ax[1].plot(u, np.sqrt(1 + ve_sigma ** 2), color=DARK, lw=2, ls="--", label="单位方差数据的总标准差")
    ax[1].set(title="VE：数据不缩小，方差爆炸", xlabel="时间 u", yscale="log")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")

    ax[2].plot(u, 2 * np.log(alpha(u) / sigma(u)), color=DATA, lw=2, label="VP，β(u) = 0.1 + 19.9u")
    ax[2].plot(u, -2 * np.log(ve_sigma), color=NOISE, lw=2, label="VE，σ 从 0.01 到 50")
    ax[2].axhline(0, color=GREY, lw=1, ls=":")
    ax[2].set(title="两者都是一条下降的 log SNR 曲线", xlabel="时间 u", ylabel="log S(u) = log(α²/σ²)")
    ax[2].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def sde_vs_ode(path, seed=0):
    rng = np.random.default_rng(seed)
    steps = 1000
    us = np.linspace(1.0, 0.0, steps + 1)
    grid = np.linspace(-3.2, 3.2, 400)
    heat = np.array([density(grid, u) for u in np.linspace(0, 1, 300)]).T
    heat = heat / heat.max(axis=0, keepdims=True)  # normalise every time slice for visibility

    start = np.linspace(-1.8, 1.8, 7)
    sde = reverse_paths(start, steps, True, rng)
    ode = reverse_paths(start, steps, False, rng)
    many = rng.standard_normal(20000)
    sde_end = reverse_paths(many, steps, True, rng)[-1]
    ode_end = reverse_paths(many, steps, False, rng)[-1]

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for axis, paths, title in ((ax[0], sde, "反向 SDE：轨迹抖动，可以交叉"),
                               (ax[1], ode, "概率流 ODE：轨迹光滑，互不交叉")):
        axis.imshow(heat, origin="lower", aspect="auto", extent=(0, 1, grid[0], grid[-1]),
                    cmap="Blues", alpha=0.75)
        axis.plot(us, paths, color=NOISE, lw=0.8)
        axis.annotate("", xy=(0.25, 3.55), xytext=(0.75, 3.55),
                      arrowprops={"arrowstyle": "->", "color": DARK})
        axis.text(0.5, 3.65, "生成方向", ha="center", va="bottom", fontsize=10)
        axis.set(title=title, xlabel="时间 u（0 数据，1 噪声）", ylabel="x", ylim=(grid[0], 4.3))
    bins = np.linspace(-2.6, 2.6, 80)
    ax[2].hist(sde_end, bins=bins, density=True, color=NOISE, alpha=0.45, label="反向 SDE 的终点")
    ax[2].hist(ode_end, bins=bins, density=True, histtype="step", color=GREEN, lw=1.8,
               label="概率流 ODE 的终点")
    ax[2].plot(grid, density(grid, 0.0), color=DARK, lw=1.5, label="数据密度 p₀")
    ax[2].set(title="u = 0 处两者的分布相同", xlabel="x", ylabel="密度", xlim=(-2.6, 2.6), ylim=(0, 1.05))
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return sde_end, ode_end


def ode_likelihood(path):
    """Push data points to u=1 along the probability-flow ODE and accumulate the divergence."""
    steps, eps = 4000, 1e-4
    du = 1.0 / steps

    def velocity(x, u):
        return -0.5 * beta(u) * x - 0.5 * beta(u) * score(x, u)

    def divergence(x, u):
        return (velocity(x + eps, u) - velocity(x - eps, u)) / (2 * eps)

    x0 = np.linspace(-2.0, 2.0, 17)
    x, integral = x0.copy(), np.zeros_like(x0)
    trace = [x.copy()]
    for i in range(steps):  # midpoint rule
        u = i * du
        mid = x + 0.5 * du * velocity(x, u)
        integral += du * divergence(mid, u + 0.5 * du)
        x = x + du * velocity(mid, u + 0.5 * du)
        trace.append(x.copy())
    log_p0 = np.log(normal_pdf(x, alpha(1.0) * 0, 1.0)) + integral  # prior N(0,1) at u=1
    exact = np.log(density(x0, 0.0))

    grid = np.linspace(-2.2, 2.2, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    ax[0].plot(np.linspace(0, 1, steps + 1), np.array(trace), color=DATA, lw=0.9)
    ax[0].set(title="概率流 ODE 把数据点送到噪声端", xlabel="时间 u（0 数据，1 噪声）", ylabel="x")
    ax[1].plot(grid, np.log(density(grid, 0.0)), color=DARK, lw=1.5, label="精确 log p₀(x)")
    ax[1].plot(x0, log_p0, "o", color=NOISE, ms=6, label="log N(x₁; 0, 1) + ∫ ∇·v du")
    ax[1].set(title="沿 ODE 累加散度得到对数似然", xlabel="数据点 x₀", ylabel="log p₀(x₀)", ylim=(-14, 1.5))
    ax[1].legend(frameon=False, fontsize=9, loc="lower center")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return float(np.max(np.abs(log_p0 - exact)))


def snr_invariance(path):
    """Three log-SNR shapes with common endpoints; diffusion loss of N(0,1) data with the optimal denoiser."""
    hi, lo = 10.0, -10.0
    u = np.linspace(0.0, 1.0, 20001)

    def rescale(raw):  # affine reparameterisation of time so that the endpoints are (hi, lo)
        dense = np.linspace(1e-6, 1 - 1e-6, 400001)
        values = raw(dense)
        a = dense[np.argmin(np.abs(values - hi))]
        b = dense[np.argmin(np.abs(values - lo))]
        return raw(a + (b - a) * u)

    shapes = (
        ("线性 log SNR", hi + (lo - hi) * u, DARK),
        ("线性 β 的 VP 形状", rescale(lambda t: -np.log(np.expm1(B0 * t + 0.5 * (B1 - B0) * t ** 2))), DATA),
        ("cosine 形状", rescale(lambda t: -2 * np.log(np.tan(0.5 * np.pi * t))), NOISE),
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    areas = []
    for label, log_snr, color in shapes:
        snr = np.exp(log_snr)
        integrand = -0.5 * np.gradient(snr, u) / (1.0 + snr)  # -1/2 S'(u) * mmse(S(u)), mmse = 1/(1+S)
        area = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(u)))
        areas.append(area)
        ax[0].plot(u, log_snr, color=color, lw=2, label=label)
        running = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(u))])
        ax[1].plot(u, running, color=color, lw=2, label=f"{label}：总计 {area:.3f}")
    ax[0].set(title="三条端点相同、形状不同的日程", xlabel="时间 u", ylabel="log S(u)")
    ax[0].legend(frameon=False, fontsize=9)
    ax[1].set(title="扩散损失从 0 累积到 u：途中不同，总量相同", xlabel="时间 u",
              ylabel="累积的扩散损失（nat）")
    ax[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return areas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    brownian_scaling(out / "book06-brownian-scaling.png")
    vp_ve_schedules(out / "book06-vp-ve-schedules.png")
    sde_end, ode_end = sde_vs_ode(out / "book06-sde-vs-ode.png")
    print(f"reverse SDE endpoints: mean {sde_end.mean():.3f}, std {sde_end.std():.3f}")
    print(f"prob-flow ODE endpoints: mean {ode_end.mean():.3f}, std {ode_end.std():.3f}")
    mean = float(np.sum(W * MU))
    std = float(np.sqrt(np.sum(W * (SD ** 2 + MU ** 2)) - mean ** 2))
    print(f"data: mean {mean:.3f}, std {std:.3f}")
    print(f"ODE likelihood: max |error| in log p0 = {ode_likelihood(out / 'book06-ode-likelihood.png'):.2e}")
    areas = snr_invariance(out / "book06-snr-invariance.png")
    print("diffusion loss under three schedules:", ", ".join(f"{a:.4f}" for a in areas),
          f"(closed form {0.5 * np.log((1 + np.exp(10.0)) / (1 + np.exp(-10.0))):.4f})")


if __name__ == "__main__":
    main()
