"""绘制 docs/book/01-probability-tools.md 的全部插图。

除标明“实测”的面板使用固定种子外，其余曲线都是闭式密度或噪声日程。
从仓库根目录运行：

    .venv/bin/python scripts/figures/book01_figures.py
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

DATA = "#1f5f99"
NOISE = "#da6a18"
MARGINAL = "#222222"
REFERENCE = "#9a9a9a"
DPI = 160


def normal_pdf(x, mean=0.0, std=1.0):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def density_scaling(path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")

    grid = np.linspace(-0.05, 0.15, 400)
    density = np.where((grid >= 0) & (grid <= 0.1), 10.0, 0.0)
    ax[0].plot(grid, density, color=DATA, lw=2)
    ax[0].fill_between(grid, density, color=DATA, alpha=0.2)
    ax[0].text(0.05, 5, "面积 = 10 × 0.1 = 1", ha="center", fontsize=12)
    ax[0].set(title="Uniform(0, 0.1)：密度是 10，总概率是 1",
              xlabel="$x$", ylabel="密度 $p(x)$", ylim=(0, 12))

    grid = np.linspace(-6, 6, 600)
    px, py = normal_pdf(grid), normal_pdf(grid / 2) / 2
    ax[1].plot(grid, px, color=DATA, lw=2, label=r"$X\sim\mathcal{N}(0,1)$")
    ax[1].plot(grid, py, color=NOISE, lw=2, label=r"$Y=2X$：$p_X(y/2)/2$")
    sx = (grid >= 0.5) & (grid <= 1.0)
    sy = (grid >= 1.0) & (grid <= 2.0)
    ax[1].fill_between(grid[sx], px[sx], color=DATA, alpha=0.35)
    ax[1].fill_between(grid[sy], py[sy], color=NOISE, alpha=0.35)
    ax[1].annotate("$P(X\\in[0.5,1])=P(Y\\in[1,2])$\n两块阴影面积相同：\n宽一倍，矮一半",
                   xy=(1.5, 0.12), xytext=(1.9, 0.27), fontsize=10.5,
                   arrowprops={"arrowstyle": "->", "color": REFERENCE})
    ax[1].set(title="坐标拉长 2 倍，密度减半", xlabel="取值", ylabel="密度")
    ax[1].legend(loc="upper left", frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def jacobian_2d(path):
    A = np.array([[1.0, 0.5], [0.0, 2.0]])

    def g(p):  # 非线性可逆映射（在单位正方形上）
        x1, x2 = p[..., 0], p[..., 1]
        return np.stack([x1 + 0.3 * x2 ** 2, x2 * np.exp(0.5 * x1)], axis=-1)

    def jac(p):
        x1, x2 = p
        return np.array([[1.0, 0.6 * x2], [0.5 * x2 * np.exp(0.5 * x1), np.exp(0.5 * x1)]])

    lines = []
    s = np.linspace(0, 1, 60)
    for c in np.linspace(0, 1, 6):
        lines.append(np.stack([s, np.full_like(s, c)], axis=-1))
        lines.append(np.stack([np.full_like(s, c), s], axis=-1))
    cell0, h = np.array([0.6, 0.6]), 0.2
    cell = cell0 + h * np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    maps = [lambda p: p, lambda p: p @ A.T, g]
    titles = ["原坐标 $x$：小方块面积 $\\Delta V$",
              "线性映射 $y=Ax$：处处放大 $|\\det A|=2$ 倍",
              "非线性映射 $y=g(x)$：局部放大 $|\\det J_g(x)|$ 倍"]
    for axis, f, title in zip(ax, maps, titles):
        for line in lines:
            q = f(line)
            axis.plot(q[:, 0], q[:, 1], color=REFERENCE, lw=0.9)
        edges = np.concatenate([np.linspace(cell[i], cell[i + 1], 30) for i in range(4)])
        q = f(edges)
        axis.fill(q[:, 0], q[:, 1], color=DATA, alpha=0.45, lw=0)
        axis.set(title=title, aspect="equal")
        axis.title.set_fontsize(11.5)
    ax[0].set(xlabel="$x_1$", ylabel="$x_2$")
    ax[1].set(xlabel="$y_1$", ylabel="$y_2$")
    ax[2].set(xlabel="$y_1$", ylabel="$y_2$")
    ax[0].annotate("面积 0.04", xy=(0.7, 0.7), xytext=(0.12, 0.88), fontsize=10.5,
                   arrowprops={"arrowstyle": "->", "color": MARGINAL})
    ax[1].annotate("面积 0.08", xy=(1.05, 1.4), xytext=(0.0, 1.85), fontsize=10.5,
                   arrowprops={"arrowstyle": "->", "color": MARGINAL})
    # 非线性：蓝色是方块的真实像，橙色虚线是 Jacobian 给出的线性近似
    J = jac(cell0)
    lin = g(cell0) + (cell - cell0) @ J.T
    ax[2].plot(lin[:, 0], lin[:, 1], color=NOISE, lw=1.8, ls="--", label="线性近似 $g(x)+J_g(x)\\,\\delta$")
    ax[2].annotate(f"面积 ≈ {abs(np.linalg.det(J)) * h * h:.3f}", xy=(0.88, 0.9), xytext=(0.72, 0.12),
                   fontsize=10.5, arrowprops={"arrowstyle": "->", "color": MARGINAL})
    ax[2].legend(frameon=False, loc="upper left", fontsize=10)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def latent_marginal(path, seed=0):
    rng = np.random.default_rng(seed)
    s, M = 0.5, 1000
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")

    # 左：一维时，对固定 x，哪些 z 对积分有贡献
    z = np.linspace(-3.5, 3.5, 500)
    x = 1.0
    prior, lik = normal_pdf(z), normal_pdf(x, z, s)
    ax[0].plot(z, prior, color=DATA, lw=2, label="先验 $p(z)$：采样用的分布")
    ax[0].plot(z, lik, color=NOISE, lw=2, label="$p(x\\mid z)$：看成 $z$ 的函数")
    ax[0].fill_between(z, prior * lik, color=MARGINAL, alpha=0.3, label="乘积 $p(z)p(x\\mid z)$，面积即 $p(x)$")
    ax[0].set(title="固定 $x=1$：只有 $x$ 附近的 $z$ 对积分有贡献", xlabel="$z$", ylabel="密度")
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[0].set_ylim(0, 1.15)

    # 右：维数升高后，朴素估计 log p_hat(x) - log p(x)
    dims = np.array([1, 2, 4, 8, 16, 32, 64])
    repeats = 30
    for k, d in enumerate(dims):
        errs = []
        for _ in range(repeats):
            xd = rng.standard_normal(d) + s * rng.standard_normal(d)       # x 来自模型
            zs = rng.standard_normal((M, d))                               # z_m ~ p(z)
            logw = -0.5 * ((xd - zs) ** 2).sum(1) / s ** 2 - d * np.log(s * np.sqrt(2 * np.pi))
            log_hat = np.logaddexp.reduce(logw) - np.log(M)
            log_true = -0.5 * (xd ** 2).sum() / (1 + s ** 2) - 0.5 * d * np.log(2 * np.pi * (1 + s ** 2))
            errs.append(log_hat - log_true)
        ax[1].plot(np.full(repeats, k), errs, "o", color=DATA, alpha=0.35, ms=4,
                   label="每个点：一个 $x$ 上的一次估计" if k == 0 else None)
        ax[1].plot(k, np.median(errs), "_", color=NOISE, ms=22, mew=2.5, label="中位数" if k == 0 else None)
    ax[1].axhline(0, color=REFERENCE, ls=":")
    ax[1].set_xticks(range(len(dims)), dims)
    ax[1].set(title=f"朴素蒙特卡洛（$M={M}$）：维数越高越低估（实测，种子 {seed}）",
              xlabel="潜变量维数 $d$", ylabel="$\\log\\hat p(x)-\\log p(x)$（nat）")
    ax[1].legend(frameon=False, fontsize=10, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def monte_carlo(path, seed=0):
    rng = np.random.default_rng(seed)
    sizes = np.array([4, 16, 64, 256, 1024, 4096])
    repeats = 2000
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")

    # 左：f(X) = X^2，X ~ N(0,1)：真值 1，Var(f) = 2
    rmse = [np.sqrt(np.mean((np.mean(rng.standard_normal((repeats, m)) ** 2, axis=1) - 1) ** 2))
            for m in sizes]
    ax[0].loglog(sizes, rmse, "o", color=DATA, label=f"实测均方根误差（重复 {repeats} 次，种子 {seed}）")
    ax[0].loglog(sizes, np.sqrt(2 / sizes), color=NOISE, lw=2, label="理论 $\\sigma/\\sqrt{M}$，$\\sigma^2=2$")
    ax[0].set(title="独立样本：样本数 ×4，误差减半", xlabel="样本数 $M$", ylabel="均值估计的误差")
    ax[0].legend(frameon=False, fontsize=9.5)

    # 右：两两相关系数 rho 的样本（共享分量 + 独立分量），估计均值 0
    for rho, color in [(0.9, DATA), (0.1, NOISE)]:
        rmse_c = []
        for m in sizes:
            shared = rng.standard_normal((repeats, 1))
            own = rng.standard_normal((repeats, m))
            y = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own
            rmse_c.append(np.sqrt(np.mean(y.mean(1) ** 2)))
        ax[1].loglog(sizes, rmse_c, "o", color=color, label=f"实测，$\\bar\\rho={rho}$")
        ax[1].loglog(sizes, np.sqrt((1 + (sizes - 1) * rho) / sizes), color=color, lw=1.6)
    ax[1].plot([], [], color=MARGINAL, lw=1.6, label="理论 $\\sigma\\sqrt{(1+(M-1)\\bar\\rho)/M}$")
    ax[1].loglog(sizes, 1 / np.sqrt(sizes), color=REFERENCE, ls=":", lw=1.5, label="独立样本的 $\\sigma/\\sqrt{M}$")
    ax[1].set(title="相关样本：误差停在 $\\sigma\\sqrt{\\bar\\rho}$，再多也不降", xlabel="样本数 $M$",
              ylabel="均值估计的误差")
    ax[1].legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def gaussian_combination(path, seed=0):
    rng = np.random.default_rng(seed)
    a, b = 0.8, 0.6
    n = 200_000
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")

    # 左：二维各向同性高斯向任意单位方向投影
    cloud = rng.standard_normal((2500, 2))
    ax[0].scatter(cloud[:, 0], cloud[:, 1], s=3, color=DATA, alpha=0.3, lw=0)
    for r in (1, 2, 3):
        th = np.linspace(0, 2 * np.pi, 200)
        ax[0].plot(r * np.cos(th), r * np.sin(th), color=REFERENCE, lw=0.8)
    ax[0].annotate("", xy=(3.2 * a, 3.2 * b), xytext=(-3.2 * a, -3.2 * b),
                   arrowprops={"arrowstyle": "->", "color": NOISE, "lw": 2})
    ax[0].text(-3.45, 2.65, "方向 $(a,b)$\n$a^2+b^2=1$", color=NOISE, fontsize=11, ha="left")
    ax[0].set(title="$(Z_1,Z_2)$ 的密度只依赖半径：\n往任何方向投影都是 $\\mathcal{N}(0,1)$",
              xlabel="$Z_1$", ylabel="$Z_2$", xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal")

    grid = np.linspace(-3.5, 3.5, 500)
    E = rng.standard_normal(n)
    cases = [(rng.standard_normal(n), "$X\\sim\\mathcal{N}(0,1)$：$Y$ 是高斯"),
             (rng.choice([-1.0, 1.0], n), "$X=\\pm1$（方差同为 1）：$Y$ 不是高斯")]
    for axis, (X, title) in zip(ax[1:], cases):
        Y = a * X + b * E
        axis.hist(Y, bins=120, density=True, color=DATA, alpha=0.35, label="$Y=0.8X+0.6E$ 的直方图")
        axis.plot(grid, normal_pdf(grid), color=NOISE, lw=2, label="$\\mathcal{N}(0,\\ a^2+b^2=1)$")
        axis.set(title=f"{title}\n实测方差 {Y.var():.3f}", xlabel="$y$", ylim=(0, 0.62))
        axis.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[1].set_ylabel("密度")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def conditional_vs_marginal(path):
    points, weights = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    grid = np.linspace(-3.5, 3.5, 700)
    levels = [0.99, 0.8, 0.4, 0.05]
    fig, ax = plt.subplots(1, len(levels), figsize=(14, 3.9), sharey=True, layout="constrained")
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
        axis.set(title=f"$\\bar\\alpha={abar}$（$a={a:.2f}$，$b={b:.2f}$）", xlabel="$y$", ylim=(0, 2.1))
    ax[0].set_ylabel("密度")
    ax[0].plot([], [], color=DATA, ls="--", label="条件团 $\\frac{1}{2}\\mathcal{N}(y;\\,ax_0,\\,b^2)$，$x_0=\\pm1$")
    ax[0].plot([], [], color=MARGINAL, lw=2.2, label="边缘 $p_Y(y)$ = 两个团之和")
    ax[0].plot([], [], color=REFERENCE, ls=":", label="$\\mathcal{N}(0,1)$")
    fig.legend(frameon=False, fontsize=10.5, loc="outside lower center", ncols=3)
    fig.suptitle("$Y=\\sqrt{\\bar\\alpha}\\,X+\\sqrt{1-\\bar\\alpha}\\,E$，数据 $X=\\pm1$："
                 "每个条件分布是高斯，边缘分布是混合", fontsize=12)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def ddpm_alpha_bar():
    beta = np.linspace(1e-4, 0.02, 1000)
    return beta, np.cumprod(1 - beta)


def one_shot_vs_iterative(path, seed=0):
    rng = np.random.default_rng(seed)
    beta, abar = ddpm_alpha_bar()
    n = 40_000
    x0 = rng.choice([-1.0, 1.0], n)
    marks = [100, 300, 1000]
    x, snapshots = x0.copy(), {}
    for t in range(1, 1001):                      # 逐步模拟 t 次
        x = np.sqrt(1 - beta[t - 1]) * x + np.sqrt(beta[t - 1]) * rng.standard_normal(n)
        if t in marks:
            snapshots[t] = x.copy()
    grid = np.linspace(-3.5, 3.5, 500)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True, layout="constrained")
    for axis, t in zip(ax, marks):
        ab = abar[t - 1]
        one = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * rng.standard_normal(n)   # 一步闭式
        bins = np.linspace(-3.5, 3.5, 90)
        axis.hist(snapshots[t], bins=bins, density=True, color=DATA, alpha=0.4, label=f"逐步加噪 {t} 次")
        axis.hist(one, bins=bins, density=True, histtype="step", color=NOISE, lw=1.6, label="闭式一步到位")
        exact = 0.5 * normal_pdf(grid, np.sqrt(ab), np.sqrt(1 - ab)) + 0.5 * normal_pdf(grid, -np.sqrt(ab), np.sqrt(1 - ab))
        axis.plot(grid, exact, color=MARGINAL, lw=1.2, ls="--", label="解析边缘密度")
        axis.set(title=f"$t={t}$，$\\sqrt{{\\bar\\alpha_t}}={np.sqrt(ab):.3f}$", xlabel="$x_t$")
        axis.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[0].set_ylabel("密度")
    ax[0].set_ylim(0, 1.05)
    fig.suptitle(f"数据 $x_0=\\pm1$，DDPM 线性日程：模拟 $t$ 步与一步闭式给出同一个分布（实测，种子 {seed}）", fontsize=12)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def ddpm_schedule(path):
    steps = np.arange(1, 1001)
    _, abar = ddpm_alpha_bar()
    signal, noise = np.sqrt(abar), np.sqrt(1 - abar)
    cross = steps[np.argmin(np.abs(signal - noise))]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    ax[0].plot(steps, signal, color=DATA, lw=2, label="数据系数 $\\sqrt{\\bar\\alpha_t}$")
    ax[0].plot(steps, noise, color=NOISE, lw=2, label="噪声系数 $\\sqrt{1-\\bar\\alpha_t}$")
    ax[0].axvline(cross, color=REFERENCE, ls=":")
    ax[0].text(cross + 15, 0.05, f"$t={cross}$ 处相等（SNR = 1）", fontsize=10.5)
    ax[0].set(title="DDPM 线性日程：$T=1000$，$\\beta_t$ 从 $10^{-4}$ 到 $0.02$", xlabel="步数 $t$", ylabel="系数")
    ax[0].legend(frameon=False, loc="center right")
    ax[1].plot(steps, np.log(abar / (1 - abar)), color=MARGINAL, lw=2)
    ax[1].axhline(0, color=REFERENCE, ls=":")
    ax[1].set(title="$\\log\\mathrm{SNR}=\\log\\,\\bar\\alpha_t/(1-\\bar\\alpha_t)$", xlabel="步数 $t$", ylabel="log SNR")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    density_scaling(args.outdir / "book01-density-scaling.png")
    jacobian_2d(args.outdir / "book01-jacobian-2d.png")
    latent_marginal(args.outdir / "book01-latent-marginal.png")
    monte_carlo(args.outdir / "book01-monte-carlo-error.png")
    gaussian_combination(args.outdir / "book01-gaussian-combination.png")
    conditional_vs_marginal(args.outdir / "book01-conditional-vs-marginal.png")
    one_shot_vs_iterative(args.outdir / "book01-one-shot-vs-iterative.png")
    ddpm_schedule(args.outdir / "book01-ddpm-schedule.png")


if __name__ == "__main__":
    main()
