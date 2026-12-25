"""Draw the figures of docs/book/09-samplers.md from the analytic oracle.

Deterministic (fixed seeds). Run from the repository root:

    .venv/bin/python scripts/figures/book09_figures.py --outdir docs/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book09_oracle as o  # noqa: E402

plt.rcParams["font.family"] = "sans-serif"             # override any local matplotlibrc
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
_NOTO = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _NOTO.exists():                                     # Linux: mathtext needs the CJK font first in the list
    matplotlib.font_manager.fontManager.addfont(str(_NOTO))
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP"] + plt.rcParams["font.sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#7d4fa3", "#8a8a8a"
DPI = 160


def data_density(x, sbar=0.0):
    var = o.C**2 + sbar**2
    return (o.W / np.sqrt(2 * np.pi * var) * np.exp(-0.5 * (x[:, None] - o.MU) ** 2 / var)).sum(axis=1)


def fig_ddim_eta(path):
    """Same marginals, different paths: eta = 0 vs eta = 1 on the VP schedule."""
    n_steps, n = 200, 20000
    grid = o.grid_uniform_t(n_steps)
    t = o.t_of_sbar(grid)
    alpha = o.alpha_of_t(t)
    rng = np.random.default_rng(0)
    x_init = o.sample_data(n, rng) + o.SBAR_MAX * rng.standard_normal(n)
    paths = {}
    for eta in (0.0, 1.0):
        noise = np.random.default_rng(5)
        x, rows = x_init.copy(), [x_init.copy()]
        for i in range(n_steps):
            x, _ = o.ddim_eta(x, grid[i:i + 2], eta, noise)
            rows.append(x.copy())
        paths[eta] = np.array(rows) * alpha[:, None]          # back to x = alpha * xbar
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    for a, eta, color, title in ((ax[0], 0.0, BLUE, r"$\eta=0$（DDIM）：轨迹光滑，由起点唯一决定"),
                                 (ax[1], 1.0, ORANGE, r"$\eta=1$（DDPM 祖先采样）：每步注入新噪声")):
        a.plot(t, paths[eta][:, :14], color=color, lw=1.0, alpha=0.85)
        a.set(xlabel="扩散时间 $u=t/T$（右端是数据）", ylabel="$x_t$", title=title, xlim=(t[-1], t[0]), ylim=(-2.6, 2.6))
        a.invert_xaxis()
    xs = np.linspace(-1.2, 1.2, 1200)
    bins = np.linspace(-1.2, 1.2, 121)
    ax[2].hist(paths[0.0][-1], bins=bins, density=True, histtype="step", color=BLUE, lw=1.4, label=r"$\eta=0$ 的终点")
    ax[2].hist(paths[1.0][-1], bins=bins, density=True, histtype="step", color=ORANGE, lw=1.4, label=r"$\eta=1$ 的终点")
    ax[2].plot(xs, data_density(xs), color="black", lw=1.0, ls="--", label="数据密度")
    ax[2].set(xlabel="$x_0$", ylabel="密度", title="200 步后两者的终点分布几乎相同", ylim=(0, 3.2))
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def trajectories(x_init, steps=3000):
    """Fine reference trajectories on a log-uniform grid (Heun)."""
    grid = o.grid_loglinear(steps)
    x, rows = x_init.copy(), [x_init.copy()]
    for i in range(steps):
        x, _ = o.heun(x, grid[i:i + 2])
        rows.append(x.copy())
    return grid, np.array(rows)


def fig_coordinates(path):
    """The same probability-flow trajectories in (t, x) and in (sbar, xbar)."""
    x_init = o.SBAR_MAX * np.linspace(-2.2, 2.2, 15)
    grid, xbar = trajectories(x_init)
    t = o.t_of_sbar(grid)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax[0].plot(t, xbar * o.alpha_of_t(t)[:, None], color=BLUE, lw=1.0)
    ax[0].set(xlabel="扩散时间 $u$", ylabel=r"$x=\alpha\bar x$", title="VP 坐标 $(u,x)$：弯曲集中在小 $u$ 一侧")
    ax[0].invert_xaxis()
    ax[1].plot(grid, xbar, color=ORANGE, lw=1.0)
    ax[1].set(xlabel=r"$\bar\sigma=\sigma/\alpha$", ylabel=r"$\bar x=x/\alpha$", xlim=(80, 0),
              title=r"DDIM 坐标 $(\bar\sigma,\bar x)$ 全程：近似直线")
    ax[2].plot(grid, xbar, color=ORANGE, lw=1.0)
    ax[2].set(xlabel=r"$\bar\sigma$", ylabel=r"$\bar x$", xlim=(1.5, 0), ylim=(-2.2, 2.2),
              title=r"放大 $\bar\sigma\leq 1.5$：轨迹在这里分流到三个模式")
    for m in o.MU:
        ax[2].axhline(m, color=GRAY, lw=0.6, ls=":")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_local_error(path):
    """One Euler step vs one Heun step, and local error against the step size."""
    x0 = np.array([0.75])
    s0 = 0.6
    fine = np.linspace(s0, 0.1, 2001)
    x, curve = x0.copy(), [x0[0]]
    for i in range(2000):
        x, _ = o.heun(x, fine[i:i + 2])
        curve.append(x[0])
    curve = np.array(curve)
    s1 = 0.1
    d0 = o.eps_star(x0, s0)[0]
    x_euler = x0[0] + (s1 - s0) * d0
    d1 = o.eps_star(np.array([x_euler]), s1)[0]
    x_heun = x0[0] + (s1 - s0) * 0.5 * (d0 + d1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    ax[0].plot(fine, curve, color="black", lw=1.8, label="精确轨迹")
    ax[0].plot([s0, s1], [x0[0], x_euler], color=BLUE, lw=1.4, marker="o", label="Euler：沿起点斜率走到底")
    ax[0].plot([s0, s1], [x0[0], x_heun], color=ORANGE, lw=1.4, marker="s", label="Heun：起点与预测终点斜率的平均")
    seg = np.array([s1 + 0.12, s1])
    ax[0].plot(seg, x_euler + (seg - s1) * d1, color=GRAY, lw=1.2, ls="--", label="预测终点处的斜率")
    ax[0].set(xlabel=r"$\bar\sigma$", ylabel=r"$\bar x$", xlim=(0.63, 0.07), title="一步之内：Euler 与 Heun")
    ax[0].legend(frameon=False, fontsize=9, loc="best")

    x_s = o.initial_noise(2000, seed=3) / o.SBAR_MAX * 0.6 + 0.1      # spread of states at sbar = 0.6
    hs = 0.4 * 2.0 ** -np.arange(0, 8)
    err = {"Euler": [], "Heun": []}
    for h in hs:
        g = np.array([s0, s0 - h])
        sub = np.linspace(s0, s0 - h, 201)
        exact = x_s.copy()
        for i in range(200):
            exact, _ = o.heun(exact, sub[i:i + 2])
        err["Euler"].append(o.mae(o.ddim(x_s.copy(), g)[0], exact))
        err["Heun"].append(o.mae(o.heun(x_s.copy(), g)[0], exact))
    ax[1].loglog(hs, err["Euler"], "o-", color=BLUE, label="Euler 单步误差")
    ax[1].loglog(hs, err["Heun"], "s-", color=ORANGE, label="Heun 单步误差")
    ax[1].loglog(hs, err["Euler"][-1] * (hs / hs[-1]) ** 2, color=BLUE, ls=":", lw=1, label=r"参考线 $h^2$")
    ax[1].loglog(hs, err["Heun"][-1] * (hs / hs[-1]) ** 3, color=ORANGE, ls=":", lw=1, label=r"参考线 $h^3$")
    ax[1].set(xlabel=r"步长 $h$（从 $\bar\sigma=0.6$ 出发）", ylabel="单步平均绝对误差", title="局部截断误差的阶")
    ax[1].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return hs, err


def fig_exponential(path):
    """Which discretisation is exact for which data: Gaussian data N(0, c^2)."""
    cs = np.unique(np.concatenate([np.geomspace(0.01, 1.0, 41), np.geomspace(1.0, 3.0, 13)]))
    rows = np.array(o.gaussian_table(cs, n=16))
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    ax.loglog(rows[:, 0], rows[:, 1], color=BLUE, lw=1.8, label="对 VP 方程在 $u$ 上直接 Euler")
    ax.loglog(rows[:, 0], rows[:, 2], color=ORANGE, lw=1.8, label=r"DDIM（指数积分器一阶）")
    ax.axvline(1.0, color=GRAY, lw=0.8, ls=":")
    ax.text(0.93, 2.2e-4, "$c=1$：VP 轨迹是常数，\n直接 Euler 精确", fontsize=9, va="center", ha="right")
    ax.text(0.011, 4.5e-4, r"$c\to 0$：$\epsilon$ 沿轨迹不变，" + "\nDDIM 误差趋于 0", fontsize=9, va="center")
    ax.set(xlabel="数据标准差 $c$（数据为 $\\mathcal{N}(0,c^2)$）", ylabel="16 步终点平均绝对误差",
           title="两种离散各自在哪种数据上精确", ylim=(1e-4, 0.6))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_grid(path):
    """Trajectory curvature against the noise level, node positions, and error against rho."""
    x_init = o.initial_noise(2000, seed=4)
    grid, xbar = trajectories(x_init, steps=2000)
    d = np.gradient(xbar, grid, axis=0)
    curvature = np.sqrt(np.mean(np.gradient(d, grid, axis=0) ** 2, axis=1))
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0), layout="constrained")
    ax[0].loglog(grid[5:-5], curvature[5:-5], color="black", lw=1.6)
    ax[0].set(xlabel=r"$\bar\sigma$", ylabel=r"$|d^2\bar x/d\bar\sigma^2|$ 的均方根",
              title="轨迹曲率集中在低噪声端")
    for c in o.C:
        ax[0].axvline(c, color=GRAY, lw=0.6, ls=":")
    ax[0].text(0.023, curvature[5:-5].min() * 3, "点线：三个成分的宽度", fontsize=9, color=GRAY)

    n = 16
    rows = [(r"$\rho=1$（$\bar\sigma$ 均匀）", o.grid_rho(n, 1.0), GRAY), (r"$\rho=3$", o.grid_rho(n, 3.0), GREEN),
            (r"$\rho=7$（EDM）", o.grid_rho(n, 7.0), ORANGE), (r"$\lambda$ 均匀（$\rho\to\infty$）", o.grid_loglinear(n), BLUE),
            ("VP 线性日程 $u$ 均匀", o.grid_uniform_t(n), PURPLE)]
    for k, (label, g, color) in enumerate(rows):
        ax[1].plot(g, np.full_like(g, -k), "|", color=color, ms=16, mew=1.6)
    ax[1].set_yticks([-k for k in range(len(rows))], [r[0] for r in rows], fontsize=9)
    ax[1].set(xscale="log", xlabel=r"$\bar\sigma$", title="16 步网格的节点位置", ylim=(-len(rows) + 0.4, 0.6))

    rhos = np.array([1, 1.5, 2, 3, 4, 5, 7, 10, 15, 25, 50])
    x_init = o.initial_noise(4000)
    ref = o.reference(x_init, 2000)
    for name, fun, steps, color, marker in (("DDIM，32 步", o.ddim, 32, BLUE, "o"), ("Heun，16 步", o.heun, 16, ORANGE, "s"),
                                            ("DPM-Solver++(2M)，32 步", o.dpmpp_2m, 32, GREEN, "^")):
        errs = [o.mae(fun(x_init.copy(), o.grid_rho(steps, r))[0], ref) for r in rhos]
        ax[2].loglog(rhos, errs, marker=marker, color=color, label=name)
    ax[2].set(xlabel=r"网格指数 $\rho$", ylabel="终点平均绝对误差", title="同为 32 NFE，误差随 $\\rho$ 的变化")
    ax[2].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_error_vs_nfe(path):
    """Core figure: endpoint error against NFE for every sampler and grid."""
    table = o.error_table()
    style = {"euler_t": ("对 VP 方程在 $u$ 上 Euler", GRAY, "v"), "ddim": ("DDIM = DPM-Solver-1", BLUE, "o"),
             "heun": ("Heun（EDM）", ORANGE, "s"), "dpm_solver_2": ("DPM-Solver-2", RED, "D"),
             "dpmpp_2m": ("DPM-Solver++(2M)", GREEN, "^")}
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4), layout="constrained")
    for name, (label, color, marker) in style.items():
        nfe, err = np.array(table[(name, "loglinear")]).T
        ax[0].loglog(nfe, err, marker=marker, ms=4, color=color, lw=1.4, label=label)
    ref = np.array([16, 256])
    ax[0].loglog(ref, 0.2 * (ref / 16.0) ** -1, color="black", ls=":", lw=1)
    ref2 = np.array([30, 256])
    ax[0].loglog(ref2, 0.004 * (ref2 / 16.0) ** -2, color="black", ls=":", lw=1)
    ax[0].text(120, 0.034, "斜率 $-1$", fontsize=9)
    ax[0].text(31, 2.4e-4, "斜率 $-2$", fontsize=9)
    ax[0].set(xlabel="NFE（网络调用次数）", ylabel="终点平均绝对误差", title=r"各采样器，$\lambda$ 均匀网格")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    grids = {"rho1": (r"$\rho=1$", GRAY), "rho3": (r"$\rho=3$", GREEN), "rho7": (r"$\rho=7$", ORANGE),
             "loglinear": (r"$\lambda$ 均匀", BLUE), "uniform_t": ("$u$ 均匀", PURPLE)}
    for a, name, title in ((ax[1], "ddim", "DDIM 在不同网格上"), (ax[2], "dpmpp_2m", "DPM-Solver++(2M) 在不同网格上")):
        for gname, (label, color) in grids.items():
            nfe, err = np.array(table[(name, gname)]).T
            a.loglog(nfe, err, marker="o", ms=3.5, color=color, lw=1.4, label=label)
        a.set(xlabel="NFE", ylabel="终点平均绝对误差", title=title)
        a.legend(frameon=False, fontsize=8.5, loc="lower left")
    for a in ax:
        a.set_ylim(2e-5, 1.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_stochastic(path):
    """Deterministic vs stochastic samplers with an exact and with a biased score."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    style = {"heun": ("Heun，确定", ORANGE, "s", "-"), "churn": ("Heun + churn（最大）", ORANGE, "s", "--"),
             "ddim": (r"DDIM $\eta=0$，确定", BLUE, "o", "-"), "ddpm": (r"DDIM $\eta=1$，随机", BLUE, "o", "--")}
    for a, eps, title in ((ax[0], o.eps_star, "精确 score：随机性只增加离散误差"),
                          (ax[1], o.scaled_eps(1.05), r"$\epsilon$ 整体偏大 5%：随机采样纠正累积误差")):
        rows, floor = o.stochastic_table(eps)
        for name, (label, color, marker, ls) in style.items():
            nfe, err = np.array(rows[name]).T
            a.loglog(nfe, err, marker=marker, ms=4, ls=ls, color=color, lw=1.4, label=label)
        a.axhline(floor, color=GRAY, lw=0.8, ls=":")
        a.text(17, floor * 1.12, "5 万样本的统计噪声水平", fontsize=8.5, color=GRAY)
        a.set(xlabel="NFE", ylabel="与数据分布的 $W_1$ 距离", title=title, ylim=(1.5e-3, 0.4))
        a.set_xticks([16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"])
        a.minorticks_off()
        a.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    fig_ddim_eta(out / "book09-ddim-eta.png")
    fig_coordinates(out / "book09-coordinates.png")
    hs, err = fig_local_error(out / "book09-local-error.png")
    print("local error  h, Euler, Heun")
    for h, a, b in zip(hs, err["Euler"], err["Heun"]):
        print("  %.5f  %.3e  %.3e" % (h, a, b))
    fig_exponential(out / "book09-exponential-integrator.png")
    fig_grid(out / "book09-grid.png")
    fig_error_vs_nfe(out / "book09-error-vs-nfe.png")
    fig_stochastic(out / "book09-stochastic.png")
