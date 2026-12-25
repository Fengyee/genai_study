"""Analytic figures of docs/book/15-trajectory-distillation.md (no training).

Deterministic.  Run from the repository root (a few minutes on one CPU core, mostly ct-bias):

    .venv/bin/python scripts/figures/book15_figures.py --outdir docs/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book15_toy as T  # noqa: E402

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#7d4fa3", "#8a8a8a"
DPI = 160


def plain_ticks(axis):
    """Label log-axis decades as 0.1, 1, 10: some CJK fonts lack the minus sign used in exponents."""
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def lin_traj(z, us):
    """Exact linear-path trajectories started from noise z at u = 1; shape (len(us), len(z))."""
    return np.stack([T.lin_flow_map(z, 1.0, u) if u < 1 else z for u in us])


def fig_overview(path):
    """One trajectory, four things a network can be trained to output."""
    us = np.linspace(1.0, 0.0, 201)
    bundle = lin_traj(np.linspace(-2.2, 2.2, 23), us)
    z0 = np.array([0.9])
    curve = lin_traj(z0, us)[:, 0]
    at = lambda u: float(np.interp(-u, -us, curve))
    fig, ax = plt.subplots(1, 4, figsize=(14.5, 4.3), layout="constrained", sharey=True)
    for a in ax:
        a.plot(us, bundle, color="#d5d5d5", lw=0.6)
        a.plot(us, curve, color="black", lw=2.0)
        a.set(xlim=(1.02, -0.02), ylim=(0.3, 1.2), xlabel="扩散时间 $u$（左：噪声，右：数据）")
    ax[0].set_ylabel("$x_u$")

    # (a) progressive distillation: two teacher steps -> one student step
    u0, u1, u2 = 0.8, 0.5, 0.2
    w0 = float(T.lin_velocity(np.array([at(u0)]), u0)[0])
    x1 = at(u0) + (u1 - u0) * w0
    x2 = x1 + (u2 - u1) * float(T.lin_velocity(np.array([x1]), u1)[0])
    ax[0].plot([u0, u1, u2], [at(u0), x1, x2], color=BLUE, marker="o", lw=1.6, label="教师：两步")
    ax[0].plot([u0, u2], [at(u0), x2], color=ORANGE, ls="--", marker="s", lw=1.6, label="学生：一步到同一点")
    ax[0].plot([u0, u2], [at(u0), at(u0) + (u2 - u0) * w0], color=GRAY, ls=":", lw=1.4, label="教师自己走一大步")
    ax[0].set_title("渐进蒸馏：两步教一步")

    # (b) consistency model: every point of the trajectory -> its endpoint
    for u in (0.95, 0.7, 0.45, 0.2):
        ax[1].annotate("", xy=(0.0, at(0.0)), xytext=(u, at(u)),
                       arrowprops=dict(arrowstyle="->", color=RED, lw=1.3, connectionstyle="arc3,rad=-0.25"))
        ax[1].plot([u], [at(u)], "o", color=RED, ms=5)
    ax[1].plot([0.0], [at(0.0)], "*", color=RED, ms=13, label=r"端点 $f(x_u,u)$：整条轨迹同一个值")
    ax[1].set_title("一致性模型：任意点到端点")

    # (c) MeanFlow: chord between two arbitrary times = average velocity
    r, u = 0.1, 0.75
    wu = float(T.lin_velocity(np.array([at(u)]), u)[0])
    ax[2].plot([u, r], [at(u), at(r)], color=GREEN, marker="o", lw=1.8, label=r"弦：平均速度 $\bar w(x_u,r,u)$")
    ax[2].plot([u, r], [at(u), at(u) + (r - u) * wu], color=GRAY, ls=":", lw=1.4, label="切线：瞬时速度 $w_u$")
    ax[2].set_title("MeanFlow：任意两个时刻之间的弦")

    # (d) shortcut: step sizes d and 2d
    t0, d = 0.3, 0.3                                   # flow time t = 1 - u
    pts = [1 - t0, 1 - t0 - d, 1 - t0 - 2 * d]
    ax[3].plot(pts, [at(p) for p in pts], color=PURPLE, marker="o", lw=1.6, label="两步，步长 $d$")
    ax[3].plot([pts[0], pts[2]], [at(pts[0]), at(pts[2])], color=ORANGE, ls="--", marker="s", lw=1.6, label="一步，步长 $2d$")
    ax[3].set_title("Shortcut：步长 $d$ 与 $2d$ 自洽")
    for a in ax:
        a.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_consistency_function(path):
    grid = np.exp(np.linspace(np.log(T.SBAR_MAX), np.log(T.SBAR_MIN), 161))
    q = (np.arange(25) + 0.5) / 25
    traj = np.stack([T.quantile(q, s) for s in grid])                  # each column is one trajectory
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0), layout="constrained")
    ax[0].plot(grid, traj, color=GRAY, lw=0.7)
    j = 17
    ax[0].plot(grid, traj[:, j], color=RED, lw=2.0)
    for i in (0, 45, 90, 125):
        ax[0].plot([grid[i]], [traj[i, j]], "o", color=RED, ms=5)
    ax[0].plot([grid[-1]], [traj[-1, j]], "*", color=RED, ms=13)
    ax[0].set(xscale="log", xlim=(T.SBAR_MAX, 0.8 * T.SBAR_MIN), ylim=(-6, 6), xlabel=r"噪声级 $\bar\sigma$（对数轴，右端是数据）",
              ylabel="$x$", title="概率流 ODE 的轨迹：红点共享同一个端点")
    plain_ticks(ax[0].xaxis)

    zs = np.linspace(-2.6, 2.6, 801)
    for s, c in ((0.1, BLUE), (0.3, GREEN), (1.0, ORANGE), (10.0, RED)):
        x = T.MEAN + zs * np.sqrt(T.SIGMA_DATA**2 + s**2)
        ax[1].plot(zs, T.consistency(x, s), color=c, lw=1.5, label=rf"$\bar\sigma={s:g}$")
    for m in T.MU:
        ax[1].axhline(m, color=GRAY, lw=0.6, ls=":")
    ax[1].set(xlabel=r"标准化输入 $(x-m)/\sqrt{\bar\sigma^2+\sigma_{\mathrm{data}}^2}$", ylabel=r"$f^*(x,\bar\sigma)$",
              title="精确一致性函数：噪声越大越像阶梯")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")

    x = T.SBAR_MAX * zs
    ax[2].plot(zs, T.consistency(x, T.SBAR_MAX), color="black", lw=2.0, label=r"端点映射 $f^*(x,\bar\sigma_{\max})$")
    ax[2].plot(zs, T.denoiser(x, T.SBAR_MAX), color=BLUE, lw=1.6, label=r"去噪器 $D(x,\bar\sigma_{\max})=\mathbb{E}[x_0\mid x]$")
    ax[2].set(xlabel=r"$x/\bar\sigma_{\max}$", ylabel="输出", title=r"同一个输入，两种“预测 $x_0$”")
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def ddim_ve(x, s_from, s_to):
    return x + (s_to - s_from) * T.eps_star(x, s_from)


def fig_progressive(path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    # left: geometry of the target in VE coordinates
    s, s1, s2 = 1.2, 0.75, 0.3
    x = np.array([1.75])
    fine = np.linspace(s, 0.0, 400)[:-1]
    ax[0].plot(fine, [T.flow_map(x, s, v)[0] for v in fine], color="black", lw=1.8, label="精确轨迹")
    x1 = ddim_ve(x, s, s1); x2 = ddim_ve(x1, s1, s2)
    d0, d1 = T.denoiser(x, s)[0], T.denoiser(x1, s1)[0]
    target = (x2[0] - s2 / s * x[0]) / (1 - s2 / s)
    ax[0].plot([s, s1, s2], [x[0], x1[0], x2[0]], color=BLUE, marker="o", lw=1.6, label="教师的两步 DDIM")
    ax[0].plot([s, 0], [x[0], d0], color=BLUE, lw=0.8, ls=":")
    ax[0].plot([s1, 0], [x1[0], d1], color=BLUE, lw=0.8, ls=":")
    ax[0].plot([0, 0], [d0, d1], "o", color=BLUE, ms=5, mfc="white", label=r"教师的两个 $\hat x_0$")
    ax[0].plot([s, 0], [x[0], target], color=ORANGE, lw=1.6, ls="--", label="学生的一步：过起点与两步终点的直线")
    ax[0].plot([0], [target], "s", color=ORANGE, ms=8, label=r"学生的目标 $\tilde x$：直线在 $\bar\sigma=0$ 的截距")
    ax[0].set(xlim=(1.28, -0.06), xlabel=r"$\bar\sigma$", ylabel=r"$\bar x$", title=r"DDIM 坐标下，一步就是指向 $\hat x_0$ 的直线")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")

    # right: what an ideal N-step student must output at the highest noise level
    grid = T.karras_grid(64)
    zs = np.linspace(-2.6, 2.6, 601)
    x0 = T.SBAR_MAX * zs
    ax[1].plot(zs, T.consistency(x0, T.SBAR_MAX), color="black", lw=2.2, label="精确端点映射")
    for n, c in ((64, GRAY), (16, BLUE), (4, GREEN), (2, ORANGE), (1, RED)):
        stride = 64 // n
        xx = x0.copy()
        for i in range(64, 64 - stride, -1):                          # the teacher's `stride` fine steps
            xx = ddim_ve(xx, grid[i], grid[i - 1])
        ratio = grid[64 - stride] / grid[64]
        ax[1].plot(zs, (xx - ratio * x0) / (1 - ratio), color=c, lw=1.3,
                   label=f"{n} 步学生" + ("（即 64 步教师的去噪器）" if n == 64 else ""))
    ax[1].set(xlabel=r"$x/\bar\sigma_{\max}$", ylabel=r"第一步的目标 $\tilde x$", ylim=(-1.6, 1.8),
              title="逐轮减半：目标从后验均值变成端点映射")
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()


def ct_fixed_point(n, n_grid=16001):
    """Minimizer of the L2 consistency-training loss on an n-interval grid (no network).

    f(x, s_{k+1}) = E[ f(x0 + s_k eps, s_k) | x0 + s_{k+1} eps = x ],  f(., s_1) = identity.
    Returns the function at the top level as (x_grid, values).
    """
    s = T.karras_grid(n)
    xg = np.linspace(-3, 3, n_grid)
    f = xg.copy()
    for k in range(n):
        lo, hi = s[k], s[k + 1]
        x = T.MEAN + np.linspace(-7, 7, n_grid) * np.sqrt(hi**2 + T.SIGMA_DATA**2)
        var = T.C**2 + hi**2
        r = T._resp(x, T.MU, var)                                     # p(component | x)
        mean = T.MU + T.C**2 / var * (x[:, None] - T.MU)              # posterior of x0 within a component
        std = np.sqrt(T.C**2 * hi**2 / var)
        x0 = mean[:, :, None] + std[None, :, None] * GH_X             # quadrature nodes of x0 | x
        x_lo = lo / hi * x[:, None, None] + (1 - lo / hi) * x0        # the CT partner x0 + lo * eps
        f = (r[:, :, None] * GH_W * np.interp(x_lo, xg, f)).sum(axis=(1, 2))
        xg = x
    return xg, f


def fig_ct_bias(path):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.1), layout="constrained")
    # left: where the partner point lands
    hi, lo = 1.0, 0.6
    x = np.array([0.45])
    fine = np.linspace(hi, 0.02, 300)
    for xb in np.linspace(-1.6, 2.0, 19):
        ax[0].plot(fine, [T.flow_map(np.array([xb]), hi, v)[0] for v in fine], color="#d5d5d5", lw=0.6)
    ax[0].plot(fine, [T.flow_map(x, hi, v)[0] for v in fine], color="black", lw=1.8, label="过 $x$ 的精确轨迹")
    var = T.C**2 + hi**2
    r = T._resp(x, T.MU, var)[0]
    k = rng.choice(3, size=400, p=r)
    x0 = (T.MU + T.C**2 / var * (x[0] - T.MU))[k] + np.sqrt(T.C**2 * hi**2 / var)[k] * rng.standard_normal(400)
    partner = x0 + lo * (x[0] - x0) / hi
    ax[0].plot(np.full(400, lo), partner, ".", color=RED, ms=3, alpha=0.5, label=r"CT 的配对点 $x_0+\bar\sigma_n\epsilon$（400 个）")
    ax[0].plot([hi, lo], [x[0], ddim_ve(x, hi, lo)[0]], color=BLUE, marker="o", lw=1.6, label="CD 的配对点：教师 Euler 一步")
    ax[0].plot([lo], [partner.mean()], "x", color=RED, ms=9, mew=2, label="CT 配对点的均值")
    ax[0].set(xlim=(1.05, 0.0), ylim=(-1.7, 2.1), xlabel=r"$\bar\sigma$", ylabel="$x$", title="同一个起点，CD 与 CT 的配对点")
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower left")

    # middle + right: fixed points and their error
    xT = T.sample_data(20000, rng) + T.SBAR_MAX * rng.standard_normal(20000)
    ref = T.consistency(xT, T.SBAR_MAX)
    zs = np.linspace(-2.6, 2.6, 801)
    ax[1].plot(zs, T.consistency(T.SBAR_MAX * zs, T.SBAR_MAX), color="black", lw=2.2, label="精确 $f^*$")
    ns, err_ct, err_cd = [8, 16, 32, 64, 128, 256, 512, 1024], [], []
    for n in ns:
        xg, f = ct_fixed_point(n)
        err_ct.append(np.abs(np.interp(xT, xg, f) - ref).mean())
        if n in (16, 128, 1024):
            ax[1].plot(zs, np.interp(T.SBAR_MAX * zs, xg, f), lw=1.3, color={16: RED, 128: ORANGE, 1024: GREEN}[n],
                       label=f"CT 最优解，$N={n}$")
        xx, s = xT.copy(), T.karras_grid(n)
        for i in range(n, 0, -1):                                     # CD fixed point = n Euler steps
            xx = ddim_ve(xx, s[i], s[i - 1])
        err_cd.append(np.abs(xx - ref).mean())
        print(f"N={n:5d}  CD fixed-point error={err_cd[-1]:.4f}  CT fixed-point error={err_ct[-1]:.4f}")
    ax[1].set(xlabel=r"$x/\bar\sigma_{\max}$", ylabel=r"$f(x,\bar\sigma_{\max})$", ylim=(-1.6, 1.8), title="CT 损失的最优解：被抹平的端点映射")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    ns = np.array(ns, dtype=float)
    ax[2].loglog(ns, err_cd, "o-", color=BLUE, label="CD（Euler 教师）的最优解")
    ax[2].loglog(ns, err_ct, "s-", color=RED, label="CT 的最优解")
    ax[2].loglog(ns, err_cd[0] * ns[0] / ns, color=BLUE, ls=":", lw=1.0, label=r"参考斜率 $N^{-1}$")
    ax[2].loglog(ns, err_ct[0] * (ns[0] / ns) ** 0.5, color=RED, ls=":", lw=1.0, label=r"参考斜率 $N^{-1/2}$")
    ax[2].set(xlabel="离散级数 $N$", ylabel=r"$\mathbb{E}\,|f_N-f^*|$（在 $\bar\sigma_{\max}$ 处）", title="离散化偏差随 $N$ 的衰减")
    plain_ticks(ax[2].xaxis); plain_ticks(ax[2].yaxis)
    ax[2].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def fig_meanflow(path):
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.0), layout="constrained")
    zs = np.linspace(-2.6, 2.6, 801)
    # left: one-step outputs from u = 1
    ax[0].plot(zs, zs - T.lin_mean_velocity(zs, 0.0, 1.0), color=GREEN, lw=2.0, label=r"$x-\bar w(x,0,1)$：平均速度走一步")
    ax[0].plot(zs, zs - T.lin_velocity(zs, 1.0), color=GRAY, lw=1.6, ls="--", label=r"$x-w_1(x)$：瞬时速度走一步（Euler）")
    ax[0].set(xlabel=r"起点 $x_1=\epsilon$", ylabel="一步到 $u=0$ 的输出", title="从噪声一步到数据")
    ax[0].legend(frameon=False, fontsize=9, loc="upper left")
    # middle: the family in r
    for r, c in ((0.0, GREEN), (0.5, BLUE), (0.8, ORANGE), (0.95, RED)):
        ax[1].plot(zs, T.lin_mean_velocity(zs, r, 1.0), color=c, lw=1.4, label=rf"$\bar w(x,r={r:g},1)$")
    ax[1].plot(zs, T.lin_velocity(zs, 1.0), color="black", lw=1.0, ls="--", label=r"$w_1(x)$（$r\to u$ 的极限）")
    ax[1].set(xlabel="$x$（$u=1$）", ylabel="速度", title=r"平均速度随 $r$ 的变化")
    ax[1].legend(frameon=False, fontsize=9, loc="upper left")
    # right: the identity along one trajectory, r = 0
    z0 = np.array([0.62])
    us = np.linspace(0.04, 1.0, 121)
    xs = np.array([T.lin_flow_map(z0, 1.0, u)[0] if u < 1 else z0[0] for u in us])
    wbar = np.array([T.lin_mean_velocity(np.array([x]), 0.0, u)[0] for x, u in zip(xs, us)])
    w = np.array([T.lin_velocity(np.array([x]), u)[0] for x, u in zip(xs, us)])
    dw = np.gradient(wbar, us)
    ax[2].plot(us, w, color=GRAY, lw=1.6, label=r"瞬时速度 $w_u(x_u)$")
    ax[2].plot(us, wbar, color=GREEN, lw=2.0, label=r"平均速度 $\bar w(x_u,0,u)$")
    ax[2].plot(us, w - us * dw, color=RED, lw=1.2, ls="--", label=r"$w-(u-r)\,\frac{d}{du}\bar w$（数值微分）")
    ax[2].set(xlim=(1.0, 0.0), xlabel="扩散时间 $u$", ylabel="速度", title="沿一条轨迹核对 MeanFlow 恒等式")
    ax[2].legend(frameon=False, fontsize=9, loc="best")
    print("MeanFlow identity residual (finite differences):", float(np.abs(wbar - (w - us * dw))[2:-2].max()))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    out = Path(args.outdir)
    figs = {"overview": fig_overview, "consistency-function": fig_consistency_function,
            "progressive": fig_progressive, "ct-bias": fig_ct_bias, "meanflow": fig_meanflow}
    for name, fn in figs.items():
        if args.only in (None, name):
            fn(out / f"book15-{name}.png")
            print("wrote", out / f"book15-{name}.png")
