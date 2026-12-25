"""Analytic / one-dimensional figures of docs/book/16-distribution-matching.md.

Deterministic up to fixed seeds.  Run from the repository root (about one minute on one CPU core):

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book16_figures.py --outdir docs/assets
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#7d4fa3", "#8a8a8a"
DPI = 160


def alpha_sigma(u):
    return math.cos(math.pi * u / 2), math.sin(math.pi * u / 2)


class Mix:
    """One-dimensional Gaussian mixture with its noised density and score."""

    def __init__(self, w, mu, std):
        self.w, self.mu, self.std = np.array(w, float), np.array(mu, float), np.array(std, float)

    def _parts(self, x, a, s):
        var = (a * self.std) ** 2 + s**2
        d = np.asarray(x)[..., None] - a * self.mu
        return np.log(self.w) - 0.5 * np.log(2 * np.pi * var) - 0.5 * d**2 / var, -d / var

    def logpdf(self, x, a=1.0, s=0.0):
        logp, _ = self._parts(x, a, s)
        m = logp.max(-1, keepdims=True)
        return (m + np.log(np.exp(logp - m).sum(-1, keepdims=True)))[..., 0]

    def score(self, x, a=1.0, s=0.0):
        logp, sc = self._parts(x, a, s)
        r = np.exp(logp - logp.max(-1, keepdims=True))
        return (r * sc).sum(-1) / r.sum(-1)

    def sample(self, n, rng):
        k = rng.choice(len(self.w), size=n, p=self.w)
        return self.mu[k] + self.std[k] * rng.standard_normal(n)


# ------------------------------------------------------------------ 1. pipeline
def fig_pipeline(path):
    fig, ax = plt.subplots(figsize=(12.5, 4.7), layout="constrained")
    ax.set(xlim=(0, 12.5), ylim=(0, 4.7))
    ax.axis("off")

    def box(x, y, w, h, text, color, fill):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                                           ec=color, fc=fill, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11.5)

    def arrow(p, q, color="black", ls="-", rad=0.0, lw=1.6):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                                        connectionstyle=f"arc3,rad={rad}"))

    box(0.1, 2.0, 1.1, 0.9, "噪声 $z$", GRAY, "#f3f3f3")
    box(1.8, 1.9, 1.9, 1.1, "学生 $G_\\theta$\n（一步，训练中）", ORANGE, "#fdeee2")
    box(4.3, 2.0, 1.3, 0.9, "样本 $x_0$", GRAY, "#f3f3f3")
    box(6.2, 1.9, 1.75, 1.1, "加噪\n$x_u=\\alpha_ux_0+\\sigma_u\\epsilon$", GRAY, "#f3f3f3")
    box(8.7, 3.1, 1.9, 1.1, "教师 $\\epsilon_\\phi$\n（冻结）", BLUE, "#e4eef8")
    box(8.7, 0.7, 1.9, 1.1, "fake 网络 $\\epsilon_\\psi$\n（在线训练）", GREEN, "#e5f4e9")
    box(11.2, 1.9, 1.2, 1.1, "相减\n$s_{\\mathrm{fake}}-s_{\\mathrm{real}}$", RED, "#fbe9e7")
    arrow((1.25, 2.45), (1.75, 2.45)); arrow((3.75, 2.45), (4.25, 2.45)); arrow((5.65, 2.45), (6.15, 2.45))
    arrow((8.0, 2.65), (8.65, 3.5)); arrow((8.0, 2.25), (8.65, 1.4))
    arrow((10.65, 3.5), (11.4, 3.07)); arrow((10.65, 1.4), (11.4, 1.83))
    ax.plot([11.8, 11.8, 2.75], [3.07, 4.5, 4.5], color=RED, lw=1.6, ls="--")
    arrow((2.75, 4.5), (2.75, 3.07), RED, "--")
    ax.text(5.6, 4.27, "生成器更新：把 score 之差乘到 $\\partial G_\\theta/\\partial\\theta$ 上（每 5 次 fake 更新做 1 次）", color=RED,
            ha="center", va="center", fontsize=11)
    ax.plot([4.95, 4.95, 9.65], [1.93, 0.25, 0.25], color=GREEN, lw=1.6, ls="--")
    arrow((9.65, 0.25), (9.65, 0.63), GREEN, "--")
    ax.text(7.0, 0.5, "fake 更新：把学生样本当数据，做普通的去噪回归", color=GREEN, ha="center", va="center", fontsize=11)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------- 2. the difference of scores
def fig_score_difference(path):
    real, fake = Mix([0.5, 0.5], [-1.5, 1.5], [0.35, 0.35]), Mix([1.0], [0.6], [0.45])
    a, s = alpha_sigma(0.3)
    x = np.linspace(-3, 3, 601)
    sr, sf = real.score(x, a, s), fake.score(x, a, s)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    pr, pf = np.exp(real.logpdf(x, a, s)), np.exp(fake.logpdf(x, a, s))
    ax[0].fill_between(x, pr, color=BLUE, alpha=0.18); ax[0].plot(x, pr, color=BLUE, label="$p_{\\mathrm{real},u}$（教师）")
    ax[0].fill_between(x, pf, color=ORANGE, alpha=0.18); ax[0].plot(x, pf, color=ORANGE, label="$p_{\\mathrm{fake},u}$（学生）")
    q = np.array([-0.8, -0.35, 0.2, 0.65, 1.1, 1.55])
    d = real.score(q, a, s) - fake.score(q, a, s)
    ax[0].quiver(q, np.full_like(q, -0.07), 0.15 * d, 0 * d, color=RED, angles="xy", scale_units="xy", scale=1, width=0.006)
    ax[0].axhline(0, color="black", lw=0.6)
    ax[0].text(-2.9, -0.085, "样本受力（红）", color=RED, fontsize=10, va="center")
    ax[0].set(title="加噪后的两个密度，与每个学生样本的移动方向", xlabel="$x_u$", ylabel="密度", ylim=(-0.15, None))
    ax[1].plot(x, sr, color=BLUE, label="$s_{\\mathrm{real}}$"); ax[1].plot(x, sf, color=ORANGE, label="$s_{\\mathrm{fake}}$")
    ax[1].plot(x, sr - sf, color=RED, lw=2.2, label="$s_{\\mathrm{real}}-s_{\\mathrm{fake}}$（样本移动方向）")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set(title="两个 score 与它们的差", xlabel="$x_u$", ylabel="score", ylim=(-13, 9))
    ax[0].legend(loc="upper left", fontsize=10)
    ax[1].legend(loc="lower left", fontsize=10)
    ax[0].set_ylim(-0.15, 1.0)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --------------------------------------------------------------- 3. why noise
def fig_why_noise(path):
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3), layout="constrained")
    # (a) disjoint narrow Gaussians N(0, .05^2) and N(2, .05^2)
    us = np.linspace(0, 0.98, 300)
    a, s = np.cos(np.pi * us / 2), np.sin(np.pi * us / 2)
    var = (0.05 * a) ** 2 + s**2
    ax[0].semilogy(us, (2 * a) ** 2 / (2 * var), color=PURPLE, lw=2, label="$D_{\\mathrm{KL}}(p_{\\mathrm{fake},u}\\Vert p_{\\mathrm{real},u})$")
    ax[0].semilogy(us, 2 * a / var, color=RED, lw=2, label="score 之差的大小")
    ax[0].set(title="两个窄高斯（间距 2，标准差 0.05）", xlabel="扩散时间 $u$")
    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax[0].legend(fontsize=10)
    print("disjoint: KL, |diff| at u=0:", 4 / (2 * 0.0025), 2 / 0.0025)
    for u in (0.1, 0.3, 0.5, 0.8):
        aa, ss = alpha_sigma(u)
        v = (0.05 * aa) ** 2 + ss**2
        print(f"  u={u}: std {math.sqrt(v):.3f} separation/std {2*aa/math.sqrt(v):.2f} KL {(2*aa)**2/2/v:.2f} diff {2*aa/v:.2f}")
    # (b, c) right modes, wrong proportions
    real, fake = Mix([0.5, 0.5], [-1.5, 1.5], [0.2, 0.2]), Mix([0.1, 0.9], [-1.5, 1.5], [0.2, 0.2])
    x0 = np.linspace(-2.2, 2.2, 700)
    ax[1].plot(x0, np.exp(real.logpdf(x0)), color=BLUE, label="教师：各占 0.5")
    ax[1].plot(x0, np.exp(fake.logpdf(x0)), color=ORANGE, label="学生：0.1 与 0.9")
    ax[1].set(title="位置都对、比例错了的学生", xlabel="$x_0$", ylabel="密度", ylim=(0, 2.4))
    ax[1].legend(fontsize=10, loc="upper left")
    for u, c in ((0.05, GRAY), (0.4, ORANGE), (0.6, RED), (0.85, PURPLE)):
        aa, ss = alpha_sigma(u)
        xu = aa * x0
        d = real.score(xu, aa, ss) - fake.score(xu, aa, ss)
        ax[2].plot(x0, d, color=c, lw=2, label=f"$u={u}$")
        at = lambda p: float(real.score(np.array([aa * p]), aa, ss)[0] - fake.score(np.array([aa * p]), aa, ss)[0])
        print(f"  proportions u={u}: s_real - s_fake at alpha*1.5: {at(1.5):.4f}, at 0: {at(0.0):.3f}")
    ax[2].axvspan(1.1, 1.9, color=ORANGE, alpha=0.12)
    ax[2].axhline(0, color="black", lw=0.6)
    ax[2].set(title="$s_{\\mathrm{real}}-s_{\\mathrm{fake}}$（橙带：学生样本多的地方）", xlabel="$x_u/\\alpha_u$", ylim=(-4.5, 0.5))
    ax[2].legend(fontsize=10, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------- 4. two time scales
def two_time_scale(k, n_gen=60, lr_g=0.1, lr_f=0.1, theta=1.0, psi=0.0):
    """Generator mean theta, fake estimate psi; k fake steps per generator step."""
    out = [(theta, psi)]
    for _ in range(n_gen):
        for _ in range(k):
            psi += lr_f * (theta - psi)
        theta -= lr_g * psi
        out.append((theta, psi))
    return np.array(out)


def fig_two_time_scale(path):
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    for b, k, name in zip(ax, (0, 1, 5), ("fake 冻结", "每次生成器更新配 1 次 fake 更新", "配 5 次 fake 更新")):
        if k == 0:
            tr = two_time_scale(0, psi=0.5)
        else:
            tr = two_time_scale(k)
        b.plot(tr[:, 0], color=ORANGE, lw=2.2, label="学生的均值 $\\theta$")
        b.plot(tr[:, 1], color=GREEN, lw=2.0, ls="--", label="fake 网络以为的均值 $\\psi$")
        b.axhline(0, color=BLUE, lw=1.2, label="教师的均值 0")
        b.set(title=name, xlabel="生成器更新次数", ylim=(-1.05, 1.15))
        print(f"two-time-scale k={k}: first theta", np.round(tr[:8, 0], 3), "min", tr[:, 0].min().round(3), "end", tr[-1].round(3))
    ax[0].legend(fontsize=10, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------ 5. reverse vs forward KL
def fig_kl_direction(path):
    x = np.linspace(-9, 9, 6001)
    dx = x[1] - x[0]
    real = Mix([0.5, 0.5], [-1.5, 1.5], [0.4, 0.4])

    def kls(m, sd, u):
        a, s = alpha_sigma(u) if u else (1.0, 0.0)
        lp, lq = real.logpdf(x, a, s), Mix([1.0], [m], [sd]).logpdf(x, a, s)
        p, q = np.exp(lp), np.exp(lq)
        return float((q * (lq - lp)).sum() * dx), float((p * (lp - lq)).sum() * dx)

    print("reverse/forward KL, student N(1.5,.4):", kls(1.5, 0.4, 0), " student N(0,1.552):", kls(0, math.sqrt(1.5**2 + 0.16), 0))
    ms, us = np.linspace(-2.2, 2.2, 89), (0.0, 0.3, 0.5, 0.7)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    ax[0].fill_between(x, np.exp(real.logpdf(x)), color=BLUE, alpha=0.2, label="教师")
    sd_f = math.sqrt(1.5**2 + 0.16)
    ax[0].plot(x, np.exp(Mix([1], [1.5], [0.4]).logpdf(x)), color=RED, lw=2, label="反向 KL 的最优单峰：$\\mathcal{N}(1.5,0.4^2)$")
    ax[0].plot(x, np.exp(Mix([1], [0], [sd_f]).logpdf(x)), color=GREEN, lw=2, ls="--", label="前向 KL 的最优单峰：$\\mathcal{N}(0,1.55^2)$")
    ax[0].set(xlim=(-4, 4), ylim=(0, 1.55), title="只能画一个峰的学生会选哪里", xlabel="$x_0$", ylabel="密度")
    ax[0].legend(fontsize=10, loc="upper left")
    for u, c in zip(us, (RED, ORANGE, GREEN, PURPLE)):
        v = [kls(m, 0.4, u)[0] for m in ms]
        ax[1].plot(ms, v, color=c, lw=2, label=f"$u={u}$")
        print(f"  u={u}: rev KL at m=0 {kls(0,0.4,u)[0]:.3f}, m=1.5 {kls(1.5,0.4,u)[0]:.3f}")
    ax[1].set(title="学生 $\\mathcal{N}(m,0.4^2)$ 的反向 KL 随位置 $m$ 的变化", xlabel="$m$", ylabel="加噪后的反向 KL")
    ax[1].legend(fontsize=10, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    # joint minimiser over (m, sd) of the reverse KL at u = 0
    best = min((kls(m, sd, 0)[0], m, sd) for m in np.linspace(0, 1.8, 37) for sd in np.linspace(0.3, 2.0, 35))
    print("grid minimiser of reverse KL (value, m, sd):", np.round(best, 3))


# ------------------------------- 6. two ways to learn the difference of scores
def fig_logit_vs_score(path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    real, fake = Mix([0.5, 0.5], [-1.5, 1.5], [0.35, 0.35]), Mix([1.0], [0.6], [0.45])
    a, s = alpha_sigma(0.3)
    draw = lambda mix, n: torch.tensor(mix.sample(n, rng), dtype=torch.float32)[:, None]
    net = lambda: nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    h, e_real, e_fake = net(), net(), net()
    opt = torch.optim.Adam([*h.parameters(), *e_real.parameters(), *e_fake.parameters()], lr=2e-3)
    steps = 4000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        xr, xf = draw(real, 1024), draw(fake, 1024)
        nr, nf = torch.randn_like(xr), torch.randn_like(xf)
        ur, uf = a * xr + s * nr, a * xf + s * nf
        loss = nn.functional.softplus(-h(ur)).mean() + nn.functional.softplus(h(uf)).mean()
        loss = loss + ((e_real(ur) - nr) ** 2).mean() + ((e_fake(uf) - nf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    x = np.linspace(-2.6, 2.6, 400)
    xt = torch.tensor(x, dtype=torch.float32)[:, None].requires_grad_(True)
    g = torch.autograd.grad(h(xt).sum(), xt)[0][:, 0].numpy()
    d = (-(e_real(xt) - e_fake(xt)) / s).detach()[:, 0].numpy()
    exact = real.score(x, a, s) - fake.score(x, a, s)
    pf = np.exp(fake.logpdf(x, a, s))
    rms = lambda v: math.sqrt((pf * (v - exact) ** 2).sum() / pf.sum())
    print("rms error under p_fake: logit gradient %.3f, two denoisers %.3f, scale of exact %.3f" % (rms(g), rms(d), rms(0 * x)))
    fig, ax = plt.subplots(figsize=(8.6, 4.4), layout="constrained")
    ax.fill_between(x, 6 * pf, color=ORANGE, alpha=0.18, label="学生样本的密度（示意高度）")
    ax.plot(x, exact, color="black", lw=2.6, label="精确的 $s_{\\mathrm{real}}-s_{\\mathrm{fake}}$")
    ax.plot(x, g, color=RED, lw=1.8, ls="--", label="判别器 logit 的梯度 $\\nabla h$")
    ax.plot(x, d, color=GREEN, lw=1.8, ls=":", label="两个去噪网络之差")
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="$x_u$", ylabel="样本移动方向", ylim=(-9, 9))
    fig.legend(loc="outside right center", fontsize=10)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


FIGS = dict(pipeline=fig_pipeline, **{"score-difference": fig_score_difference, "why-noise": fig_why_noise,
            "two-time-scale": fig_two_time_scale, "kl-direction": fig_kl_direction, "logit-vs-score": fig_logit_vs_score})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--only", choices=FIGS)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for name, f in FIGS.items():
        if args.only in (None, name):
            f(Path(args.outdir) / f"book16-{name}.png")
