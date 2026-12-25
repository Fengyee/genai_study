"""Closed-form figures and hand-checked numbers for docs/book/20-3d-representations.md.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book20_figures.py --outdir docs/assets

Writes book20-overview.png, book20-volume-rendering.png, book20-projection.png,
book20-triplane-gauge.png, book20-sdf.png and book20-target.png, and prints the numbers
quoted in the text. Fixed seeds, a few seconds on CPU.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book07_common import ACCENT, DATA, DPI, GREY, NOISE, plt  # noqa: E402

_CJK = ["WenQuanYi Zen Hei", "PingFang SC", "Heiti SC", "Arial Unicode MS"]
_FOUND = {e.name for e in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in _CJK if f in _FOUND] + ["DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
GREEN = "#3a7d44"


def log_ticks(axis, powers):
    """Decade labels as math text (the CJK font has no U+2212 minus sign)."""
    axis.set_ticks([10.0**k for k in powers], [f"$10^{{{k}}}$" for k in powers])


def sdf2(x, y):
    """Signed distance (up to the blend) of two discs 0.02 apart."""
    return np.minimum(np.hypot(x + 0.35, y) - 0.42, np.hypot(x - 0.38, y - 0.12) - 0.3)


def overview(path):
    fig = plt.figure(figsize=(13.2, 3.9), layout="constrained")
    g = np.linspace(-1, 1, 300)
    X, Y = np.meshgrid(g, g)
    d = sdf2(X, Y)

    ax = fig.add_subplot(1, 4, 1)
    ax.imshow(1 / (1 + np.exp(d / 0.03)), extent=(-1, 1, -1, 1), origin="lower", cmap="Blues",
              vmax=1.6)
    o = np.array([-0.98, -0.75])
    w = np.array([0.88, 0.475])
    s = np.linspace(0.12, 1.98, 13)
    ax.plot(*(o[:, None] + w[:, None] * np.array([0, 2.1])), color=ACCENT, lw=1.2)
    ax.plot(*(o[:, None] + w[:, None] * s), "o", color=ACCENT, ms=4.5)
    ax.set_title("密度场（NeRF）\n沿射线逐点查询网络")

    ax = fig.add_subplot(1, 4, 2, projection="3d")
    n = 60
    h = np.linspace(-1, 1, n)
    P, Q, Z = np.meshgrid(h, h, h, indexing="ij")
    ring = np.sqrt((np.hypot(P, Q) - 0.62) ** 2 + Z**2) - 0.2
    ball = np.sqrt(P**2 + Q**2 + Z**2) - 0.3
    occ = np.minimum(ring, ball) < 0
    A, B = np.meshgrid(h, h, indexing="ij")
    cm = plt.get_cmap("Blues")
    for proj, axis in ((occ.mean(2), 2), (occ.mean(1), 1), (occ.mean(0), 0)):
        face = cm(proj / proj.max() * 0.8 + 0.05)
        flat = np.full_like(A, -1.0)
        xyz = [A, B]
        xyz.insert(axis, flat if axis != 1 else -flat)
        ax.plot_surface(*xyz, facecolors=face, rstride=2, cstride=2, shade=False, linewidth=0)
    q = np.array([0.35, -0.2, 0.3])
    ax.scatter(*q, color=ACCENT, s=30)
    for foot in ((q[0], q[1], -1), (q[0], 1, q[2]), (-1, q[1], q[2])):
        ax.plot(*zip(q, foot), color=ACCENT, lw=1.4, ls="--", zorder=10)
    ax.set(xticks=[], yticks=[], zticks=[])
    ax.set_title("三平面（EG3D）\n投影到三张特征图上取值")

    ax = fig.add_subplot(1, 4, 3)
    rng = np.random.default_rng(3)
    pts = rng.uniform(-1, 1, (4000, 2))
    dist = sdf2(pts[:, 0], pts[:, 1])
    pts = pts[(dist < -0.01) & (dist > -0.14)]
    keep = []
    for p in pts:
        if all(np.hypot(*(p - k)) > 0.115 for k in keep):
            keep.append(p)
    for p in keep:
        e = 1e-3
        gx = sdf2(p[0] + e, p[1]) - sdf2(p[0] - e, p[1])
        gy = sdf2(p[0], p[1] + e) - sdf2(p[0], p[1] - e)
        ang = np.degrees(np.arctan2(gy, gx)) + 90
        ax.add_patch(Ellipse(p, 0.24, 0.09, angle=ang, fc=DATA, alpha=0.35, ec=DATA, lw=1))
    ax.set_title("3D 高斯（3DGS）\n一组无序的椭球")

    ax = fig.add_subplot(1, 4, 4)
    ax.contour(X, Y, d, levels=np.arange(-0.4, 0.9, 0.1), colors=GREY, linewidths=0.7)
    ax.contour(X, Y, d, levels=[0], colors=ACCENT, linewidths=2.4)
    ax.set_title("SDF 与网格\n零等值线就是表面")
    for i in (0, 2, 3):
        fig.axes[i].set(xticks=[], yticks=[], aspect="equal", xlim=(-1, 1), ylim=(-1, 1))
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def volume(path):
    print("== hand ray ==")
    dens, step = np.array([0.5, 2.0, 5.0]), 0.5
    a = 1 - np.exp(-dens * step)
    T = np.concatenate(([1], np.cumprod(1 - a)))
    w = T[:-1] * a
    l = np.array([1.25, 1.75, 2.25])
    print("a", a.round(4), "T", T.round(4), "w", w.round(4), "sum", w.sum().round(4),
          "E[l]", (w * l).sum().round(4), "white-bg colour", (w + T[-1]).round(4))
    print("naive a=dens*step", dens * step)
    # gradient identity dC/ddens_j = step * T_{j+1} (c_j - C_behind)
    c = np.array([0.2, 0.9, 0.4])

    def C(dn):
        al = 1 - np.exp(-dn * step)
        t = np.concatenate(([1], np.cumprod(1 - al)))
        return (t[:-1] * al * c).sum() + t[-1]
    for j in range(3):
        behind = ((w * c)[j + 1:].sum() + T[-1]) / T[j + 1]
        e = np.zeros(3)
        e[j] = 1e-5
        print(j, (C(dens + e) - C(dens - e)) / 2e-5, step * T[j + 1] * (c[j] - behind))

    def density(l):
        return 1.1 * np.exp(-0.5 * ((l - 1.6) / 0.18) ** 2) + 9 * np.exp(-0.5 * ((l - 3.0) / 0.16) ** 2)

    def colour(l):
        return 0.5 + 0.45 * np.sin(3.1 * l)
    fine = np.linspace(0, 5, 200001)
    h = fine[1] - fine[0]
    dn = density(fine)
    depth = np.concatenate(([0], np.cumsum((dn[1:] + dn[:-1]) / 2 * h)))
    T = np.exp(-depth)
    exact = np.trapezoid(T * dn * colour(fine), fine)
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 3.9), layout="constrained")
    ax[0].fill_between(fine, dn / 9, color=GREY, alpha=0.3, label="密度 $\\varsigma(l)$（除以 9）")
    ax[0].plot(fine, T, color=DATA, lw=2, label="透射率 $T(l)$")
    ax[0].plot(fine, T * dn / (T * dn).max(), color=ACCENT, lw=2,
               label="权重 $T\\varsigma$（峰值归一）")
    ax[0].set(xlabel="沿射线的距离 $l$", xlim=(0, 5), title="薄雾后面放一堵墙")
    N = np.array([4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256])
    err = {"exp": [], "lin": []}
    for n in N:
        s = 5 / n
        mid = (np.arange(n) + 0.5) * s
        for key, al in (("exp", 1 - np.exp(-density(mid) * s)), ("lin", density(mid) * s)):
            t = np.concatenate(([1], np.cumprod(1 - al)))[:-1]
            err[key].append(abs((t * al * colour(mid)).sum() - exact))
    ax[1].loglog(N, err["lin"], "s--", color=GREY, label="$a_i=\\varsigma_i\\Delta_i$（一阶近似）")
    ax[1].loglog(N, err["exp"], "o-", color=ACCENT, label="$a_i=1-e^{-\\varsigma_i\\Delta_i}$")
    ax[1].set(xlabel="采样点数 $N$", ylabel="颜色误差", title="同样的点数，指数形式误差小得多")
    log_ticks(ax[1].yaxis, range(-4, 1))
    ax[1].set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
    ax[1].minorticks_off()
    print("quadrature errors", dict(zip(N.tolist(), zip(np.round(err["lin"], 5), np.round(err["exp"], 5)))))
    ax[0].legend(loc="upper right", fontsize=9.5)
    ax[1].legend(fontsize=9.5)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def projection(path):
    rng = np.random.default_rng(0)
    f = 100.0
    cases = [("例题：中心 (1, 0, 4)，深度标准差 0.4", np.array([1, 0, 4.0]), np.diag([.04, .04, .16])),
             ("大而近：中心 (1, 0, 2)，深度标准差 0.45", np.array([1, 0, 2.0]), np.diag([.04, .04, .2025]))]
    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    for x, (name, mu, cov) in zip(ax, cases):
        p = rng.multivariate_normal(mu, cov, 200000)
        p = p[p[:, 2] > 0.3]
        uv = f * p[:, :2] / p[:, 2:]
        J = np.array([[f / mu[2], 0, -f * mu[0] / mu[2] ** 2], [0, f / mu[2], -f * mu[1] / mu[2] ** 2]])
        c2 = J @ cov @ J.T
        m2 = f * mu[:2] / mu[2]
        print(name, "J", J.tolist(), "cov2", c2.tolist(), "MC mean", uv.mean(0).round(2),
              "MC cov", np.cov(uv.T).round(2).tolist())
        x.plot(*uv[:6000].T, ".", ms=1.6, color=DATA, alpha=0.35)
        val, vec = np.linalg.eigh(c2)
        ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
        for k in (1, 2):
            x.add_patch(Ellipse(m2, 2 * k * val[1] ** .5, 2 * k * val[0] ** .5, angle=ang, fill=False,
                                ec=ACCENT, lw=2))
        x.plot(*m2, "+", color=ACCENT, ms=11, mew=2)
        s = 4.2 * max(val) ** .5
        x.set(xlim=(m2[0] - s, m2[0] + s), ylim=(-s * .62, s * .62), aspect="equal", title=name,
              xlabel="像素 $u$", ylabel="像素 $v$")
    fig.legend(handles=[plt.Line2D([], [], marker=".", ls="", color=DATA, label="3D 样本经真实透视投影"),
                        plt.Line2D([], [], color=ACCENT, label="一次近似得到的 1、2 倍标准差椭圆")],
               loc="outside lower center", ncols=2)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def smooth_noise(rng, shape, width):
    x = rng.standard_normal(shape)
    f = [np.fft.fftfreq(n) for n in shape]
    r2 = sum(np.meshgrid(*[v**2 for v in f], indexing="ij"))
    x = np.fft.ifftn(np.fft.fftn(x) * np.exp(-2 * np.pi**2 * width**2 * r2)).real
    return x / x.std()


def triplane(path):
    print("== sum-triplane rank ==")
    for n in (3, 5, 8):
        rows = []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    r = np.zeros(3 * n * n)
                    r[i * n + j] = r[n * n + i * n + k] = r[2 * n * n + j * n + k] = 1
                    rows.append(r)
        print(n, "rank", np.linalg.matrix_rank(np.array(rows)), "3n^2-3n+1", 3 * n * n - 3 * n + 1,
              "null", 3 * n * n - np.linalg.matrix_rank(np.array(rows)), "of", n**3)
    rng = np.random.default_rng(1)
    n = 64
    xy, xz, yz = (smooth_noise(rng, (n, n), 5) for _ in range(3))
    a, b, c = (1.2 * rng.standard_normal(n) for _ in range(3))
    xy2 = xy + a[:, None] - b[None]
    xz2 = xz - a[:, None] + c[None]
    yz2 = yz + b[:, None] - c[None]
    k = 20

    def slice_(p, q, r):
        return p + q[:, k][:, None] + r[:, k][None]
    s1, s2 = slice_(xy, xz, yz), slice_(xy2, xz2, yz2)

    def tv(z):
        return (np.diff(z, axis=0) ** 2).mean() + (np.diff(z, axis=1) ** 2).mean()
    print("slice max diff", abs(s1 - s2).max(), "TV", tv(xy), tv(xy2))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    for x, (img, t) in zip(ax, ((xy, f"平面 $P^{{xy}}$，平滑解\nTV = {tv(xy):.3f}"),
                                (xy2, f"加入规范噪声后的 $P^{{xy}}$\nTV = {tv(xy2):.2f}"),
                                (s1, "平滑解求和后的场（一层切片）"), (s2, "带噪解求和后的场（同一层）"))):
        x.imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-4, vmax=4)
        x.set(xticks=[], yticks=[])
        x.set_title(t, fontsize=11.5)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def sdf(path):
    l = np.linspace(0, 2, 40001)
    h = l[1] - l[0]
    d = 1.0 - l                                            # frontal plane at l = 1

    def lap(s, b):
        return np.where(s <= 0, 0.5 * np.exp(np.minimum(s, 0) / b), 1 - 0.5 * np.exp(-np.maximum(s, 0) / b))

    def weight(dn):
        return np.exp(-np.concatenate(([0], np.cumsum((dn[1:] + dn[:-1]) / 2 * h)))) * dn
    fig, ax = plt.subplots(1, 3, figsize=(13.4, 3.9), layout="constrained")
    for b, ls in ((0.1, "-"), (0.03, "--")):
        w = weight(lap(-d, b) / b)
        print("VolSDF b", b, "peak at", l[w.argmax()], "offset/b", (l[w.argmax()] - 1) / b,
              "mean offset/b", ((w * (l - 1)).sum() * h) / b, "mass", w.sum() * h)
        ax[0].plot(l, w / w.max(), color=NOISE, ls=ls, lw=2, label=f"VolSDF，$b={b}$")
        phi = np.exp(d / b) / (1 + np.exp(d / b)) ** 2 / b
        ax[0].plot(l, phi / phi.max(), color=DATA, ls=ls, lw=2, label=f"NeuS，$b={b}$")
    ax[0].axvline(1, ymax=0.7, color="k", lw=0.8)
    ax[0].set(xlim=(0.6, 1.5), xlabel="沿射线的距离 $l$（表面在 $l=1$）", ylabel="渲染权重（峰值归一）",
              title="权重集中在表面附近")
    ax[0].set_ylim(0, 1.5)
    ax[0].legend(fontsize=9, ncols=2, loc="upper center")

    x = ax[1]
    val = {(0, 0): 0.3, (1, 0): -0.1, (0, 1): 0.5, (1, 1): 0.2}
    x.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color=GREY, lw=1.2)
    for (i, j), v in val.items():
        x.plot(i, j, "o", ms=12, color=DATA if v < 0 else "white", mec=DATA, mew=2, zorder=3)
        x.annotate(f"{v:+.1f}", (i, j), xytext=(12 if i else -12, 0), textcoords="offset points",
                   ha="left" if i else "right", va="center", fontsize=12)
    p, q = 0.3 / 0.4, 0.1 / 0.3
    x.plot([p, 1], [0, q], color=ACCENT, lw=2.6)
    x.plot([p, 1], [0, q], "s", color=ACCENT)
    x.annotate("0.75", (p, 0), xytext=(-6, 9), textcoords="offset points", color=ACCENT, ha="right")
    x.annotate("0.33", (1, q), xytext=(-9, 6), textcoords="offset points", color=ACCENT, ha="right")
    x.set(xlim=(-0.35, 1.4), ylim=(-0.2, 1.2), aspect="equal", xticks=[], yticks=[],
          title="一个格子：在变号的边上线性插值")

    x = ax[2]
    n = 11
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    G = np.linspace(-1, 1, 400)
    XX, YY = np.meshgrid(G, G)
    x.contour(XX, YY, sdf2(XX, YY), levels=[0], colors=GREY, linewidths=4, alpha=0.5)
    x.contour(X, Y, sdf2(X, Y), levels=[0], colors=ACCENT, linewidths=2)
    inside = sdf2(X, Y) < 0
    x.plot(X[inside], Y[inside], "o", color=DATA, ms=4)
    x.plot(X[~inside], Y[~inside], "o", mfc="white", mec=DATA, ms=4)
    x.set(xlim=(-1, 1), ylim=(-0.75, 0.75), aspect="equal", xticks=[], yticks=[],
          title="11×11 网格：红线提取结果，灰线真实轮廓")
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def target(path):
    fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.1), layout="constrained",
                           gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    # unordered pair {-1, +1}: E|m|, where D*(y) = m(y) (-1, 1), m = tanh((y2 - y1)/sigma^2)
    print("D* coefficient at y=(0.2,0.5), sigma=1:", np.tanh(0.3))
    s = np.geomspace(0.15, 6, 60)
    z = np.random.default_rng(0).standard_normal(400000)
    m = [np.tanh((2 + np.sqrt(2) * v * z) / v**2).mean() for v in s]
    e = [(2 * (1 - np.tanh((2 + np.sqrt(2) * v * z) / v**2)) ** 2).mean() for v in s]
    for v in (0.5, 1, 2, 4):
        t = np.tanh((2 + np.sqrt(2) * v * z) / v**2)
        print("sigma", v, "mean m", t.mean().round(3), "MSE", (2 * (1 - t) ** 2).mean().round(3))
    ax[0].semilogx(s, e, color=ACCENT, lw=2.2, label="编号随机：$\\vartheta_0=(-1,1)$ 或 $(1,-1)$")
    ax[0].semilogx(s, 0 * s, color=DATA, lw=2.2, label="编号固定：$\\vartheta_0=(-1,1)$")
    ax[0].axhline(2, color=GREY, ls=":", lw=1)
    ax[0].text(0.16, 2.04, "两点塌到中点的误差", fontsize=9.5, color=GREY)
    ax[0].set(xlabel="噪声级 $\\bar\\sigma$", ylabel="最优去噪器的平方误差", ylim=(-0.1, 2.9),
              title="同一个物体，编号随机带来的误差")
    ax[0].set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax[0].minorticks_off()
    ax[0].legend(fontsize=9, loc="upper left")

    print("== active voxel fraction ==")
    Ns, frac = [16, 32, 64, 128, 256], []
    for n in Ns:
        # a voxel is active when the surface of the sphere / torus+ball crosses it (corner signs differ)
        g = np.linspace(-1, 1, n + 1, dtype=np.float32)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij", sparse=True)
        ring = np.sqrt((np.sqrt(X**2 + Y**2) - 0.62) ** 2 + Z**2) - 0.2
        neg = np.minimum(ring, np.sqrt(X**2 + Y**2 + Z**2) - 0.3) < 0
        cnt = sum(neg[i:n + i, j:n + j, k:n + k].astype(np.int8)
                  for i in (0, 1) for j in (0, 1) for k in (0, 1))
        act = int(((cnt > 0) & (cnt < 8)).sum())
        frac.append(act / n**3)
        print(n, act, f"{act / n**3:.4f}", "act/N^2", round(act / n**2, 3))
    ax[1].loglog(Ns, np.array(frac) * 100, "o-", color=ACCENT, lw=2, label="环加球的表面")
    ax[1].loglog(Ns, frac[0] * 100 * 16 / np.array(Ns), ":", color=GREY, label="$\\propto 1/N$")
    ax[1].set(xlabel="网格分辨率 $N$", ylabel="表面经过的体素占比（%）", title="分辨率越高，体素越空")
    ax[1].set_xticks(Ns, [str(v) for v in Ns])
    ax[1].set_yticks([1, 3, 10], ["1", "3", "10"])
    ax[1].minorticks_off()
    ax[1].legend(fontsize=9.5)

    mlp = 63 * 256 + 256 + 4 * (256 * 256 + 256) + (319 * 256 + 256) + 2 * (256 * 256 + 256) \
        + 257 + (256 * 256 + 256) + (283 * 128 + 128) + (128 * 3 + 3)
    rows = [("稠密体素 $256^3\\times4$", 4 * 256**3), ("哈希网格 $16\\times2^{19}\\times2$（上限）", 16 * 2**19 * 2),
            ("3DGS 场景 $10^6\\times59$", 59 * 10**6), ("三平面 $256^2\\times96$", 96 * 256**2),
            ("SDF 网格 $128^3$", 128**3), ("NeRF 两个 MLP", 2 * mlp), ("3DGS 物体 $65536\\times14$", 65536 * 14),
            ("稀疏体素潜变量 $20000\\times8$", 160000), ("向量集 $512\\times32$", 512 * 32)]
    print("== storage ==", "one NeRF MLP", mlp)
    for name, v in rows:
        print(name, v, f"{v * 4 / 1e6:.3f} MB")
    print("macs per 512x512 NeRF image", 512 * 512 * 256 * mlp)
    from math import lgamma, log
    for K in (256, 65536):
        print("log K!", K, lgamma(K + 1), "nats; per item bits", lgamma(K + 1) / K / log(2))
    rows.sort(key=lambda r: r[1])
    col = [GREEN if v < 2e5 else (NOISE if "3DGS" in n else DATA) for n, v in rows]
    ax[2].barh(range(len(rows)), [v for _, v in rows], color=col, height=0.62)
    ax[2].set_xscale("log")
    ax[2].set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=9.5)
    for i, (_, v) in enumerate(rows):
        ax[2].text(v * 1.25, i, f"{v / 1e6:.3g} M" if v > 1e5 else f"{v}", va="center", fontsize=9.5)
    ax[2].set(xlim=(1e3, 2.5e9), xlabel="每个样本的标量个数", title="“一个样本”有多大")
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    overview(out / "book20-overview.png")
    volume(out / "book20-volume-rendering.png")
    projection(out / "book20-projection.png")
    triplane(out / "book20-triplane-gauge.png")
    sdf(out / "book20-sdf.png")
    target(out / "book20-target.png")


if __name__ == "__main__":
    main()
