"""Draw the figures of docs/book/21-score-distillation.md and print the numbers quoted there.

Run from the repository root (about two minutes on one free CPU core):

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book21_figures.py --outdir docs/assets
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Wedge

sys.path.insert(0, str(Path(__file__).parent))
import book21_janus as J  # noqa: E402
import book21_toy as T  # noqa: E402

_NOTO = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _NOTO.exists():                                           # not always in matplotlib's font cache
    font_manager.fontManager.addfont(str(_NOTO))
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREEN, PURPLE, GREY = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#8a8a8a"
GX, GW = np.polynomial.hermite_e.hermegauss(80)              # E over eps by quadrature
GW = GW / GW.sum()


def below(a, ncols):
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=ncols, fontsize=9, frameon=False)


def save(fig, out, name):
    fig.savefig(out / f"book21-{name}.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- 1. pipeline
def fig_pipeline(out):
    fig, a = plt.subplots(figsize=(11, 3.9), layout="constrained")
    a.set_xlim(0, 11); a.set_ylim(0, 3.9); a.axis("off")

    def box(x, y, w, text, color):
        a.add_patch(FancyBboxPatch((x, y), w, 1.0, boxstyle="round,pad=0.04", fc=color, ec="none", alpha=0.16))
        a.text(x + w / 2, y + 0.5, text, ha="center", va="center", fontsize=10.5)

    def arrow(p, q, color="black", ls="-", rad=0.0):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, ls=ls, lw=1.6,
                                    connectionstyle=f"arc3,rad={rad}"))

    box(0.1, 2.1, 1.7, "3D 参数 $\\vartheta$\n(NeRF / 3DGS)", GREEN)
    box(2.4, 2.1, 1.7, "渲染 $R(\\vartheta,\\xi)$\n随机相机 $\\xi$", GREEN)
    box(4.7, 2.1, 1.3, "图像 $x_0$", BLUE)
    box(6.6, 2.1, 1.9, "加噪\n$x_u=\\alpha_u x_0+\\sigma_u\\epsilon$", BLUE)
    box(9.1, 2.1, 1.8, "冻结的 2D 教师\n$\\epsilon_\\phi(x_u;c,u)$", ORANGE)
    for x0, x1 in ((1.85, 2.35), (4.15, 4.65), (6.05, 6.55), (8.55, 9.05)):
        arrow((x0, 2.6), (x1, 2.6))
    a.text(5.35, 3.45, "前向：渲染一张图，加噪，让教师猜噪声", ha="center", fontsize=11)
    box(6.0, 0.25, 2.6, "残差 $w(u)\\,(\\epsilon_\\phi-\\epsilon)$\n当作图像上的梯度", PURPLE)
    arrow((10.0, 2.05), (8.7, 0.85), ORANGE, rad=-0.25)
    arrow((5.95, 0.75), (0.95, 2.03), PURPLE, rad=-0.22)
    a.text(3.0, 0.5, "只穿过渲染器：$(\\partial x_0/\\partial\\vartheta)^\\top$", ha="center", fontsize=10.5, color=PURPLE)
    a.text(9.95, 0.75, "不穿过教师\n(没有 U-Net Jacobian)", ha="center", va="center", fontsize=10, color=ORANGE)
    save(fig, out, "pipeline")


# ------------------------------------------- 2. diffusion loss vs KL, variance
def eps_mix(x, u, mu, s, pi):
    al, si = 1 - u, u
    v = al**2 * s**2 + si**2
    d = x[..., None] - al * mu
    lr = np.log(pi) - 0.5 * np.log(v) - 0.5 * d**2 / v
    r = np.exp(lr - lr.max(-1, keepdims=True)); r /= r.sum(-1, keepdims=True)
    return si * (r * d / v).sum(-1)


def fig_objective(out):
    mu, s, pi, u = np.array([-1.0, 1.0]), np.array([0.4, 0.1]), np.array([0.7, 0.3]), 0.1
    g = np.linspace(-2.2, 2.2, 881)
    x = (1 - u) * g[:, None] + u * GX
    v = (1 - u) ** 2 * s**2 + u**2
    lp = np.log((pi / np.sqrt(2 * np.pi * v) * np.exp(-0.5 * (x[..., None] - (1 - u) * mu) ** 2 / v)).sum(-1) + 1e-300)
    kl = -(lp * GW).sum(-1) - 0.5 * np.log(2 * np.pi * np.e * u**2)
    ldiff = ((eps_mix(x, u, mu, s, pi) - GX) ** 2 * GW).sum(-1)
    at = lambda f, c: f[np.abs(g - c).argmin()]
    print(f"[objective] KL argmin {g[kl.argmin()]:.2f}, KL(-1)={at(kl,-1):.3f} KL(1)={at(kl,1):.3f}; "
          f"Ldiff argmin {g[ldiff.argmin()]:.2f}, Ldiff(-1)={at(ldiff,-1):.3f} Ldiff(1)={at(ldiff,1):.3f}")
    dens = (pi / np.sqrt(2 * np.pi) / s * np.exp(-0.5 * ((g[:, None] - mu) / s) ** 2)).sum(-1)

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    ax[0].fill_between(g, dens, color=GREY, alpha=0.35)
    ax[0].set_title("教师分布：宽模式占 70%，窄模式占 30%", fontsize=11)
    ax[0].set_xlabel("$x_0$"); ax[0].set_ylabel("密度")
    ax[1].plot(g, kl, color=BLUE, lw=2, label="KL（SDS 下降的量）")
    ax[1].plot(g, ldiff, color=ORANGE, lw=2, label="扩散损失 $\\mathbb{E}(\\epsilon_\\phi-\\epsilon)^2$")
    ax[1].plot(g[kl.argmin()], kl.min(), "o", color=BLUE); ax[1].plot(g[ldiff.argmin()], ldiff.min(), "o", color=ORANGE)
    ax[1].set_ylim(0, 5); ax[1].set_xlabel("$x_0$")
    ax[1].set_title("$u=0.1$：两个目标选中不同的模式", fontsize=11)
    below(ax[1], 1)
    us = np.linspace(0.02, 0.98, 200)
    for sd, col in ((0.5, BLUE), (0.05, PURPLE)):
        V = (1 - us) ** 2 * sd**2 + us**2
        ax[2].semilogy(us, us**4 / V**2, color=col, ls="--", lw=1.6, label=f"只用 $\\epsilon_\\phi$，$s={sd}$")
        ax[2].semilogy(us, ((1 - us) ** 2 * sd**2 / V) ** 2, color=col, lw=2, label=f"减去 $\\epsilon$，$s={sd}$")
    ax[2].set_ylim(1e-7, 3); ax[2].set_xlabel("扩散时间 $u$"); ax[2].set_title("单样本梯度信号的方差", fontsize=11)
    below(ax[2], 2)
    save(fig, out, "objective-variance")


# --------------------------------------------------- 3. averaging and saturation
def fig_modes(out):
    mu, s, pi = np.array([-1.0, 1.0]), np.array([0.2, 0.2]), np.array([0.5, 0.5])
    g = np.linspace(0, 2.0, 2001)
    force = lambda u: ((eps_mix((1 - u) * g[:, None] + u * GX, u, mu, s, pi)) * GW).sum(-1)

    def stable(e):
        i = np.where((e[1:-1] < 0) & (e[2:] >= 0))[0]
        return g[i[-1] + 1] if len(i) else 0.0

    us = np.linspace(0.02, 0.98, 97)
    F = np.stack([force(u) for u in us])
    root = np.array([stable(e) for e in F])
    print("[modes] fixed-u optimum:", {round(u, 2): round(stable(force(u)), 3) for u in (0.1, 0.2, 0.3, 0.4, 0.45, 0.6)},
          "merge at u ~", us[root > 0].max())
    hi = (0.98, 0.7, 0.5, 0.3)
    avg = [stable(F[us <= h + 1e-9].sum(0)) for h in hi]
    print("[modes] optimum when averaging u in [0.02, hi]:", dict(zip(hi, np.round(avg, 3))))

    v0 = lambda u: (1 - u) ** 2 * (1 + 0.2**2) + u**2          # unconditional: one Gaussian, same variance
    guided = lambda f, u, w: w * f - (w - 1) * u * (1 - u) * g / v0(u)
    root_w = np.array([stable(guided(f, u, 7.5)) for f, u in zip(F, us)])
    fine = np.linspace(0.35, 0.75, 401)
    Ff = [force(u) for u in fine]
    for w in (1, 7.5, 30, 100):
        r = np.array([stable(guided(f, u, w)) for f, u in zip(Ff, fine)])
        print(f"[modes] w={w}: modes merge at u = {fine[r > 0.002].max():.3f}")
    ws = np.linspace(1, 100, 200)
    m, c = 1.0, 0.5

    def sat(w, us):
        Vc, V0 = (1 - us) ** 2 * c**2 + us**2, (1 - us) ** 2 + us**2
        k = us * (1 - us)
        return (k * w * m / Vc).sum() / (k * (w / Vc + (1 - w) / V0)).sum()

    for w in (1, 7.5, 30, 100):
        print(f"[sat] w={w}: full {sat(w, us):.3f}, u<=0.5 {sat(w, us[us <= 0.5]):.3f}, "
              f"single u=0.1/0.5/0.9:", [round(sat(w, np.array([q])), 2) for q in (0.1, 0.5, 0.9)])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    for sign in (1, -1):
        ax[0].plot(us, sign * root, color=BLUE, lw=2.2, label="只用一个 $u$ 时的最优 $x_0$" if sign == 1 else None)
        ax[0].plot(us, sign * root_w, color=GREEN, lw=1.8, ls="--",
                   label="同上，引导强度 $w=7.5$" if sign == 1 else None)
        ax[0].axhline(sign, color=GREY, ls=":", lw=1.2, label="真实模式 $\\pm1$" if sign == 1 else None)
        ax[0].plot(hi, sign * np.array(avg), "o", color=ORANGE, label="$u\\sim U(0.02,u_{\\max})$，横轴是 $u_{\\max}$" if sign == 1 else None)
    ax[0].set_xlabel("$u$ 或 $u_{\\max}$"); ax[0].set_ylabel("SDS 收敛到的 $x_0$"); ax[0].set_ylim(-1.8, 1.8)
    ax[0].set_title("高噪声段把两个模式平均成中点", fontsize=11); below(ax[0], 2)
    ax[1].axhspan(m - 2 * c, m + 2 * c, color=GREEN, alpha=0.13, label="$p(x_0|c)$ 的 $\\pm2$ 倍标准差")
    ax[1].axhline(m, color=GREEN, lw=1.2, ls=":", label="条件均值")
    ax[1].semilogx(ws, [sat(w, us) for w in ws], color=ORANGE, lw=2.2, label="$u\\sim U(0.02,0.98)$")
    ax[1].semilogx(ws, [sat(w, us[us <= 0.5]) for w in ws], color=BLUE, lw=2.2, label="$u\\sim U(0.02,0.5)$")
    ax[1].semilogx(ws, [sat(w, np.array([0.9])) for w in ws], color=PURPLE, lw=1.6, ls="--", label="只用 $u=0.9$")
    ax[1].set_ylim(-0.1, 5); ax[1].set_xticks([1, 3, 7.5, 30, 100], ["1", "3", "7.5", "30", "100"])
    ax[1].set_xlabel("引导强度 $w$"); ax[1].set_title("大引导强度把最优点推出数据范围", fontsize=11)
    below(ax[1], 2)
    save(fig, out, "average-saturation")


# --------------------------------------------------------------- 4. SDS vs VSD
def fig_sds_vsd(out):
    torch.set_num_threads(1)
    ref = T.sample_objects(400, torch.Generator().manual_seed(9))
    big = T.sample_objects(200000, torch.Generator().manual_seed(8))
    anneal = lambda k: 0.98 if k < 1000 else 0.5
    runs = [("真实物体分布", ref, GREY),
            ("SDS，$u\\leq0.98$", T.optimise("sds")[1], ORANGE),
            ("SDS，后期 $u\\leq0.5$", T.optimise("sds", u_max=anneal)[1], PURPLE),
            ("VSD，在线学 $\\epsilon_\\psi$", T.optimise("vsd")[1], BLUE)]
    print("[toy] truth frac/std", *(t.numpy().round(3) for t in T.summary(big)))
    fig, ax = plt.subplots(2, 4, figsize=(13, 5.9), layout="constrained", height_ratios=[1.6, 1])
    bins = np.linspace(-2.0, 2.0, 61)
    xi = torch.full((len(big),), np.pi / 8)
    h, e = np.histogram(T.render(big, xi).numpy(), bins=bins, density=True)
    for j, (name, x, col) in enumerate(runs):
        frac, std = T.summary(x)
        print(f"[toy] {name}: frac {frac.numpy().round(3)} std {std.numpy().round(3)} "
              f"overall std {x.std(0).numpy().round(3)} mean {x.mean(0).numpy().round(3)}")
        for k in range(3):
            for r in (1, 2):
                ax[0, j].add_patch(plt.Circle(T.MU[k].tolist(), r * T.STD[k].item(), fc="none", ec=GREY, lw=0.9))
        ax[0, j].scatter(x[:, 0], x[:, 1], s=9, color=col, alpha=0.6, lw=0)
        ax[0, j].set(xlim=(-1.9, 1.9), ylim=(-1.5, 1.7), aspect="equal", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax[0, j].set_title(name, fontsize=11)
        ax[1, j].hist(T.render(x, torch.full((len(x),), np.pi / 8)).numpy(), bins=bins, density=True, color=col, alpha=0.5)
        ax[1, j].plot((e[1:] + e[:-1]) / 2, h, color="black", lw=1.3)
        ax[1, j].set_ylim(0, 2.2); ax[1, j].set_xlabel("相机 22.5° 看到的 $x_0$")
    ax[0, 0].set_ylabel("物体 $\\vartheta\\in\\mathbb{R}^2$"); ax[1, 0].set_ylabel("密度")
    save(fig, out, "sds-vsd")


# ------------------------------------------------------------------- 5. Janus
def fig_janus(out):
    truth = J.true_texture()
    items = [("真实物体", truth), ("教师不看相机，正面偏置强", J.run(False, kappa=3.0, seed=0)),
             ("教师知道相机", J.run(True, seed=0))]
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), layout="constrained", height_ratios=[1.35, 1])
    for j, (name, tex) in enumerate(items):
        a = ax[0, j]
        for i in range(J.N):
            deg = np.rad2deg(J.PHI[i]) + 90
            a.add_patch(Wedge((0, 0), 1.0, deg - 180 / J.N - 0.3, deg + 180 / J.N + 0.3, width=0.3,
                              color=plt.cm.RdBu_r(0.5 + 0.5 * np.clip(tex[i], -1, 1))))
        c = J.face_score(tex)
        peaks = np.where((c > 0.8) & (c >= np.roll(c, 1)) & (c > np.roll(c, -1)))[0]
        for i in peaks:
            t = J.CAMS[i] + np.pi / 2
            a.annotate("脸", (1.02 * np.cos(t), 1.02 * np.sin(t)), (1.32 * np.cos(t), 1.32 * np.sin(t)), ha="center",
                       va="center", fontsize=12, arrowprops=dict(arrowstyle="->"))
        a.set(xlim=(-1.55, 1.55), ylim=(-1.55, 1.55), aspect="equal"); a.axis("off"); a.set_title(name, fontsize=11)
        ax[1, j].plot(np.rad2deg(J.CAMS), c, "o-", ms=4, color=[GREY, ORANGE, BLUE][j])
        ax[1, j].axhline(0.8, color="black", lw=0.8, ls=":")
        ax[1, j].set(ylim=(-1, 1.1), xticks=[0, 90, 180, 270, 360], xlabel="相机方位角（度）")
    ax[1, 0].set_ylabel("渲染图与正面图的相关系数")
    save(fig, out, "janus")
    for kappa in (0.0, 1.5, 3.0):
        faces = [J.count_faces(J.run(False, kappa=kappa, seed=s)) for s in range(8)]
        print(f"[janus] kappa {kappa}, prior mass within 30 deg {J.prior(kappa)[[0, 1, 2, -1, -2]].sum():.2f}, faces {faces}")
    print("[janus] view-conditioned faces", [J.count_faces(J.run(True, seed=s)) for s in range(8)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.outdir)
    for f in (fig_pipeline, fig_objective, fig_modes, fig_janus, fig_sds_vsd):
        if args.only in f.__name__:
            f(out)
