"""Figures and numbers for docs/book/03-gans.md.

    .venv/bin/python scripts/figures/book03_figures.py --outdir docs/assets

Writes book03-pushforward.png, book03-optimal-discriminator.png, book03-saturation.png,
book03-js-vs-wasserstein.png, book03-critic.png, book03-mode-collapse.png and
book03-regression-vs-adversarial.png, and prints the numbers quoted in the chapter.
CPU, single thread, fixed seeds, about 5 minutes (mode-collapse alone takes about 4). `--only NAME` runs one figure.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn.functional import softplus

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
torch.set_num_threads(1)

DATA = "#1f5f99"
GEN = "#da6a18"
ACCENT = "#b3261e"
GREEN = "#2e7d32"
GREY = "#8a8a8a"
DPI = 160


def normal_pdf(x, mean, std):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))


def mlp(n_in, n_out, width=128, depth=2):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


# --- §2 generator as a one-step transport map ---------------------------------------------
def pushforward(path):
    grid = np.linspace(-4, 4, 4001)
    p_data = 0.5 * normal_pdf(grid, -1.5, 0.4) + 0.5 * normal_pdf(grid, 1.5, 0.4)
    cdf = np.cumsum(p_data) * (grid[1] - grid[0])
    z = np.linspace(-5, 5, 1001)
    phi = 0.5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in z]))
    g = np.interp(phi, cdf, grid)                      # g = F_data^{-1} o Phi：单调运输映射

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    ax[0].plot(z, g, color=ACCENT, lw=2)
    rng = np.random.default_rng(0)
    for zi in np.linspace(-2.2, 2.2, 12):
        xi = np.interp(zi, z, g)
        ax[0].plot([zi, zi, -3], [-3.6, xi, xi], color=GREY, lw=0.6)
    ax[0].set(title="一维：生成器 $x=g(z)$ 把高斯搬成双峰", xlabel="z（潜变量）", ylabel="x = g(z)",
              xlim=(-3, 3), ylim=(-3.6, 3.6))

    zs = rng.normal(size=200_000)
    ax[1].hist(np.interp(zs, z, g), bins=160, range=(-3.5, 3.5), density=True, color=GEN, alpha=0.5,
               label="$g(z)$ 的直方图，$z\\sim\\mathcal{N}(0,1)$")
    ax[1].plot(grid, p_data, color=DATA, lw=1.8, label="$p_{\\mathrm{data}}$")
    ax[1].hist(zs, bins=160, range=(-3.5, 3.5), density=True, histtype="step", color=GREY,
               label="$z$ 的直方图")
    ax[1].set(title="推前分布 $p_g$：只管采样，不写密度", xlabel="x", xlim=(-3.5, 3.5), ylim=(0, 0.72))
    ax[1].legend(fontsize=8, loc="upper center", ncol=2)

    torch.manual_seed(3)
    net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
    with torch.no_grad():
        for m in net:
            if isinstance(m, nn.Linear):
                m.weight.mul_(2.2)
        curve = net(torch.linspace(-3, 3, 800)[:, None]).numpy() * 1.6
        pts = net(torch.randn(400, 1)).numpy() * 1.6
    ang = np.linspace(0, 2 * np.pi, 400)
    ax[2].plot(2 * np.cos(ang), 2 * np.sin(ang), color=DATA, lw=1.5, label="数据的支撑（一条曲线）")
    ax[2].plot(curve[:, 0], curve[:, 1], color=GEN, lw=1, alpha=0.6)
    ax[2].scatter(pts[:, 0], pts[:, 1], s=5, color=GEN, label="$g(z)$，$z\\in\\mathbb{R}^1$，$x\\in\\mathbb{R}^2$")
    ax[2].set(title="潜变量维数低于数据：$p_g$ 落在一条曲线上", xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax[2].legend(fontsize=8, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §3 optimal discriminator and JS -----------------------------------------------------
def optimal_discriminator(path):
    grid = np.linspace(-5, 5, 2001)
    dx = grid[1] - grid[0]
    p_d = 0.5 * normal_pdf(grid, -1.5, 0.5) + 0.5 * normal_pdf(grid, 1.5, 0.5)
    p_g = normal_pdf(grid, 0.5, 1.0)
    d_star = p_d / (p_d + p_g)
    mix = 0.5 * (p_d + p_g)
    js = 0.5 * np.sum(p_d * np.log(p_d / mix)) * dx + 0.5 * np.sum(p_g * np.log(p_g / mix)) * dx
    value = np.sum(p_d * np.log(d_star) + p_g * np.log(1 - d_star)) * dx
    print(f"[optimal D] V(D*) = {value:.4f}, -log4 + 2 JS = {-math.log(4) + 2 * js:.4f}, JS = {js:.4f}")

    torch.manual_seed(0)
    h = mlp(1, 1, 64)                                   # 判别器 logit h_phi，D = sigmoid(h)
    opt = torch.optim.Adam(h.parameters(), lr=2e-3)
    for step in range(3000):
        comp = torch.randint(2, (512, 1)) * 3.0 - 1.5
        real = comp + 0.5 * torch.randn(512, 1)
        fake = 0.5 + torch.randn(512, 1)
        loss = softplus(-h(real)).mean() + softplus(h(fake)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        d_net = torch.sigmoid(h(torch.tensor(grid, dtype=torch.float32)[:, None]))[:, 0].numpy()
    seen = (p_d + p_g) > 1e-2
    print(f"[optimal D] max |D_net - D*| where p_d + p_g > 0.01: {np.abs(d_net - d_star)[seen].max():.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax[0].fill_between(grid, p_d, color=DATA, alpha=0.3, label="$p_{\\mathrm{data}}$")
    ax[0].fill_between(grid, p_g, color=GEN, alpha=0.3, label="$p_g$")
    ax[0].plot(grid, d_star, color=ACCENT, lw=2, label="$D^*=p_{\\mathrm{data}}/(p_{\\mathrm{data}}+p_g)$")
    ax[0].axhline(0.5, color="k", lw=0.5, ls=":")
    ax[0].set(title="最优判别器是密度比", xlabel="x", xlim=(-4, 4.5), ylim=(0, 1.05))

    a, b = 0.6, 0.3                                     # 某一点上的 p_data(x), p_g(x)
    d = np.linspace(1e-3, 1 - 1e-3, 500)
    ax[1].plot(d, a * np.log(d) + b * np.log(1 - d), color=ACCENT, lw=2)
    ax[1].axvline(a / (a + b), color="k", lw=0.8, ls="--")
    ax[1].text(a / (a + b) - 0.02, -2.6, "$D=\\frac{a}{a+b}=\\frac{2}{3}$", ha="right", fontsize=11)
    ax[1].set(title="逐点最大化 $a\\log D+b\\log(1-D)$（$a=0.6,\\ b=0.3$）", xlabel="D", ylim=(-3, -0.4))

    ax[2].plot(grid[seen], d_star[seen], color=ACCENT, lw=4, alpha=0.4, label="$D^*$（闭式）")
    ax[2].plot(grid, d_net, color="k", lw=1.2, ls="--", label="训练 3000 步的 MLP 判别器")
    ax[2].set(title="网络学到的判别器逼近 $D^*$", xlabel="x", xlim=(-4, 4.5), ylim=(0, 1.05))
    fig.legend(*[sum(v, []) for v in zip(ax[0].get_legend_handles_labels(), ax[2].get_legend_handles_labels())],
               loc="outside lower center", ncol=5, fontsize=9)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §4 saturating vs non-saturating generator loss --------------------------------------
def saturation(path):
    h = np.linspace(-8, 8, 400)
    sig = 1 / (1 + np.exp(-h))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax[0].plot(h, np.log(1 - sig), color=DATA, lw=2, label="饱和：$\\log(1-D)$")
    ax[0].plot(h, -np.log(sig), color=ACCENT, lw=2, label="非饱和：$-\\log D$")
    ax[0].set(title="生成器损失（单个样本）", xlabel="判别器 logit $h$（$D=\\sigma(h)$）", ylim=(-8.5, 8.5))
    ax[0].axvspan(-8, -3, color=GREY, alpha=0.15)
    ax[0].text(-5.5, 6.6, "训练早期\n$D(g(z))\\approx0$", ha="center", fontsize=9)

    ax[1].plot(h, -sig, color=DATA, lw=2)
    ax[1].plot(h, -(1 - sig), color=ACCENT, lw=2)
    ax[1].axvspan(-8, -3, color=GREY, alpha=0.15)
    ax[1].set(title="对 logit 的梯度 $\\partial L_G/\\partial h$", xlabel="判别器 logit $h$")
    ax[1].text(-5.5, -0.12, "$-D\\to0$", color=DATA, ha="center", fontsize=10)
    ax[1].text(-5.5, -0.9, "$-(1-D)\\to-1$", color=ACCENT, ha="center", fontsize=10)

    # p_data = N(0,1), p_g = N(theta,1), D = D*：logit h*(x) = -theta x + theta^2/2
    rng = np.random.default_rng(0)
    eps = rng.normal(size=400_000)
    theta = np.linspace(0, 8, 81)
    d_fake = 1 / (1 + np.exp(theta[:, None] ** 2 / 2 + theta[:, None] * eps[None]))  # D*(theta+eps)
    sat = theta * d_fake.mean(1)                        # d/dtheta E log(1 - D*)
    ns = theta * (1 - d_fake).mean(1)                   # d/dtheta E[-log D*]
    u = np.linspace(-12, 12, 240_001)                   # the table uses quadrature instead of samples
    for t in (1, 2, 4, 6):
        d_mean = np.sum(normal_pdf(u, 0, 1) / (1 + np.exp(t ** 2 / 2 + t * u))) * (u[1] - u[0])
        print(f"[saturation] theta={t}: E D*(g(z))={d_mean:.4f}  sat grad={t * d_mean:.4f}  "
              f"ns grad={t * (1 - d_mean):.3f}  KL grad={t}")
    ax[2].plot(theta, sat, color=DATA, lw=2)
    ax[2].plot(theta, ns, color=ACCENT, lw=2)
    ax[2].plot(theta, theta, color=GREY, lw=1, ls="--", label="$\\nabla_\\theta D_{\\mathrm{KL}}(p_g\\Vert p_{\\mathrm{data}})=\\theta$")
    ax[2].set(title="$p_{\\mathrm{data}}=\\mathcal{N}(0,1)$，$p_g=\\mathcal{N}(\\theta,1)$，$D=D^*$",
              xlabel="两个分布的距离 $\\theta$", ylabel="$\\partial L_G/\\partial\\theta$")
    handles = ax[0].get_legend_handles_labels()
    extra = ax[2].get_legend_handles_labels()
    fig.legend(handles[0] + extra[0], handles[1] + extra[1], loc="outside lower center", ncol=3, fontsize=9)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §5 JS saturates, Wasserstein does not -----------------------------------------------
def log10_js_gap(r):
    """log10(log 2 - JS) for two unit-variance Gaussians r apart, summed in the log domain.

    log 2 - JS = E softplus(-r^2/2 + r z), z ~ N(0,1); log 2 - js is pure rounding error for large r.
    """
    z = np.linspace(-r - 40, r + 40, 1_000_001)
    a = -r * r / 2 + r * z
    log_softplus = np.where(a < -30, a, np.log(np.logaddexp(0, np.maximum(a, -30))))
    log_f = log_softplus - z * z / 2 - 0.5 * math.log(2 * math.pi)
    peak = log_f.max()
    return (peak + math.log(np.exp(log_f - peak).sum() * (z[1] - z[0]))) / math.log(10)


def js_vs_wasserstein(path):
    grid = np.linspace(-6, 10, 160_001)
    dx = grid[1] - grid[0]
    theta = np.linspace(0, 4, 161)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")

    for s, color in zip((0.05, 0.3), (ACCENT, DATA)):
        ax[0].fill_between(grid, normal_pdf(grid, 0, s) * s, color=color, alpha=0.25)
        ax[0].fill_between(grid, normal_pdf(grid, 2, s) * s, color=color, alpha=0.25,
                           label=f"$s={s}$（高度已归一）")
    ax[0].annotate("", xy=(2, 0.44), xytext=(0, 0.44), arrowprops=dict(arrowstyle="<->", color="k"))
    ax[0].text(1, 0.455, "$\\theta$", ha="center")
    ax[0].set(title="$p=\\mathcal{N}(0,s^2)$，$q=\\mathcal{N}(\\theta,s^2)$", xlabel="x", xlim=(-1.5, 3.5), yticks=[],
              ylim=(0, 0.62))
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)

    for s, color in zip((1.0, 0.3, 0.1, 0.02), (GREY, DATA, GEN, ACCENT)):
        p = normal_pdf(grid, 0, s)
        js = []
        for t in theta:
            q = normal_pdf(grid, t, s)
            m = 0.5 * (p + q)
            with np.errstate(divide="ignore", invalid="ignore"):
                a = np.where(p > 0, p * np.log(p / m), 0.0)
                b = np.where(q > 0, q * np.log(q / m), 0.0)
            js.append(0.5 * (a.sum() + b.sum()) * dx)
        js = np.array(js)
        ax[1].plot(theta, js, color=color, lw=2, label=f"$s={s}$")
        if s in (0.3, 0.02):
            i1, i2 = 40, 80                              # theta = 1, 2
            gap1, gap2, r, d = log10_js_gap(1 / s), log10_js_gap(2 / s), 2 / s, 1e-3
            ratio = (10 ** (log10_js_gap(r - d) - gap2) - 10 ** (log10_js_gap(r + d) - gap2)) / (2 * d * s)
            print(f"[JS] s={s}: JS(theta=1)={js[i1]:.4f}  JS(theta=2)={js[i2]:.6f}  "
                  f"log10(log2-JS): theta=1 {gap1:.2f}, theta=2 {gap2:.2f}  "
                  f"log10 dJS/dtheta(2)={gap2 + math.log10(ratio):.2f}")
    ax[1].axhline(math.log(2), color="k", lw=0.6, ls=":")
    ax[1].text(4, math.log(2) + 0.012, "$\\log 2$", ha="right", fontsize=9)
    ax[1].set(title="JS 散度：支撑一分开就贴在 $\\log2$ 上", xlabel="$\\theta$", ylim=(0, 0.78))
    ax[1].legend(fontsize=8, loc="lower right")

    ax[2].plot(theta, theta, color=GREEN, lw=2.5)
    ax[2].set(title="$W_1(p,q)=\\theta$：对任何 $s$ 都一样", xlabel="$\\theta$")
    ax[2].text(2.2, 1.2, "梯度恒为 1", color=GREEN, fontsize=10)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §6 discriminator vs critic on separated 1-D distributions ---------------------------
def critic(path):
    def real(n):
        return -1.5 + 0.3 * torch.randn(n, 1)

    def fake(n):
        return 1.5 + 0.3 * torch.randn(n, 1)

    grid = torch.linspace(-3.5, 3.5, 701)[:, None]
    nets = {}
    for name in ("gan", "gp", "clip"):
        torch.manual_seed(0)
        h = mlp(1, 1, 64)
        opt = (torch.optim.Adam(h.parameters(), lr=1e-3, betas=(0.5, 0.9)) if name != "clip"
               else torch.optim.RMSprop(h.parameters(), lr=5e-4))
        for step in range(4000):
            x, xf = real(256), fake(256)
            if name == "gan":
                loss = softplus(-h(x)).mean() + softplus(h(xf)).mean()
            else:
                loss = h(xf).mean() - h(x).mean()           # 最大化 E_data h - E_g h
            if name == "gp":
                e = torch.rand(256, 1)
                xh = (e * x + (1 - e) * xf).requires_grad_(True)
                grad, = torch.autograd.grad(h(xh).sum(), xh, create_graph=True)
                loss = loss + 10 * ((grad.norm(dim=1) - 1) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if name == "clip":
                with torch.no_grad():
                    for p in h.parameters():
                        p.clamp_(-0.1, 0.1)
        g = grid.clone().requires_grad_(True)
        out = h(g)
        slope, = torch.autograd.grad(out.sum(), g)
        nets[name] = (out.detach()[:, 0].numpy(), slope[:, 0].numpy())
        with torch.no_grad():
            gap = (h(real(20000)).mean() - h(fake(20000)).mean()).item()
        print(f"[critic] {name}: E_data h - E_g h = {gap:.3f}; slope at x=1.5: {slope[500, 0]:.3e}; "
              f"max |slope| = {slope.abs().max():.3f}")
    x = grid[:, 0].numpy()
    h_gan, s_gan = nets["gan"]
    d_gan = 1 / (1 + np.exp(-h_gan))
    i = 500
    print(f"[critic] gan at x=1.5: D = {d_gan[i]:.2e}, dD/dx = {d_gan[i] * (1 - d_gan[i]) * s_gan[i]:.2e}, "
          f"sat grad = {-d_gan[i] * s_gan[i]:.2e}, ns grad = {-(1 - d_gan[i]) * s_gan[i]:.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    dens_r, dens_f = normal_pdf(x, -1.5, 0.3), normal_pdf(x, 1.5, 0.3)
    ax[0].fill_between(x, dens_r / dens_r.max(), color=DATA, alpha=0.25, label="$p_{\\mathrm{data}}$")
    ax[0].fill_between(x, dens_f / dens_f.max(), color=GEN, alpha=0.25, label="$p_g$")
    ax[0].plot(x, d_gan, color=ACCENT, lw=2, label="判别器 $D=\\sigma(h)$")
    ax[0].set(title="GAN 判别器：两端都是平的", xlabel="x", ylim=(-0.03, 1.5))

    ax[1].fill_between(x, 3 * dens_r / dens_r.max() - 3.6, -3.6, color=DATA, alpha=0.25)
    ax[1].fill_between(x, 3 * dens_f / dens_f.max() - 3.6, -3.6, color=GEN, alpha=0.25)
    h_gp, _ = nets["gp"]
    h_clip, s_clip = nets["clip"]
    ax[1].plot(x, h_gp - h_gp[350], color=GREEN, lw=2, label="critic，梯度惩罚")
    ax[1].plot(x, h_clip - h_clip[350], color=GREY, lw=2, ls="--", label="critic，权重裁剪 $c=0.1$")
    ax[1].plot(x, -x, color="k", lw=0.6, ls=":", label="$-x$（最优 critic）")
    ax[1].set(title="WGAN critic：处处有斜率", xlabel="x", ylim=(-3.6, 3.6))

    ax[2].semilogy(x, np.abs(d_gan * s_gan) + 1e-30, color=DATA, lw=2, label="饱和损失 $\\log(1-D)$")
    ax[2].semilogy(x, np.abs((1 - d_gan) * s_gan) + 1e-30, color=ACCENT, lw=2, label="非饱和损失 $-\\log D$")
    ax[2].semilogy(x, np.abs(nets["gp"][1]), color=GREEN, lw=2, label="critic（梯度惩罚）$-h$")
    ax[2].axvspan(0.9, 2.1, color=GEN, alpha=0.15)
    ax[2].text(1.5, 3e-9, "生成样本\n所在位置", ha="center", fontsize=9)
    ax[2].set(title="生成器从每个样本收到的梯度大小 $|\\partial L_G/\\partial x|$", xlabel="x", ylim=(1e-10, 1e2))
    for a in ax:
        a.legend(fontsize=8, loc="upper right" if a is not ax[2] else "lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §7 mode collapse on a ring of eight Gaussians ---------------------------------------
CENTERS = 2 * torch.stack([torch.cos(torch.arange(8) * math.pi / 4), torch.sin(torch.arange(8) * math.pi / 4)], 1)


def ring(n, std=0.05):
    return CENTERS[torch.randint(8, (n,))] + std * torch.randn(n, 2)


def coverage(x):
    """(#modes holding > 2% of samples, fraction of samples within 0.3 of a center)."""
    dist, idx = torch.cdist(x, CENTERS).min(1)
    good = dist < 0.3
    counts = torch.bincount(idx[good], minlength=8)
    return int((counts > 0.02 * len(x)).sum()), good.float().mean().item()


def train_ring(kind, seed, steps=6000, n_gen=1, snapshots=()):
    """kind = 'ns' (non-saturating GAN, n_gen generator steps per D step) or 'wgan-gp' (5 critic steps)."""
    torch.manual_seed(seed)
    g, h = mlp(2, 2), mlp(2, 1)
    lr = 1e-3 if kind == "ns" else 1e-4
    opt_g = torch.optim.Adam(g.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_h = torch.optim.Adam(h.parameters(), lr=lr, betas=(0.5, 0.999))
    curve, shots = [], {}
    for step in range(steps + 1):
        if step % 100 == 0 or step in snapshots:
            with torch.no_grad():
                x = g(torch.randn(4000, 2))
            if step % 100 == 0:
                curve.append(coverage(x))
            if step in snapshots:
                gx, gy = torch.meshgrid(torch.linspace(-3, 3, 120), torch.linspace(-3, 3, 120), indexing="xy")
                with torch.no_grad():
                    d = torch.sigmoid(h(torch.stack([gx.flatten(), gy.flatten()], 1))).reshape(120, 120)
                shots[step] = (x[:1500].numpy(), d.numpy())
        for _ in range(5 if kind == "wgan-gp" else 1):
            x, xf = ring(256), g(torch.randn(256, 2)).detach()
            if kind == "ns":
                loss_h = softplus(-h(x)).mean() + softplus(h(xf)).mean()
            else:
                e = torch.rand(256, 1)
                xh = (e * x + (1 - e) * xf).requires_grad_(True)
                grad, = torch.autograd.grad(h(xh).sum(), xh, create_graph=True)
                loss_h = h(xf).mean() - h(x).mean() + ((grad.norm(dim=1) - 1) ** 2).mean()
            opt_h.zero_grad(); loss_h.backward(); opt_h.step()
        for _ in range(n_gen):
            out = h(g(torch.randn(256, 2)))
            loss_g = softplus(-out).mean() if kind == "ns" else -out.mean()
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()
    return curve, shots


def mode_collapse(path):
    snaps = (1000, 2000, 3000, 4000, 5000)
    runs = {"lead": [], "balanced": [], "wgan-gp": []}
    shots = {}
    for seed in range(3):
        for name, kw in (("lead", dict(kind="ns", n_gen=5)), ("balanced", dict(kind="ns", n_gen=1)),
                         ("wgan-gp", dict(kind="wgan-gp"))):
            curve, s = train_ring(seed=seed, snapshots=snaps if seed == 1 else (), **kw)
            runs[name].append(curve)
            if seed == 1:
                shots[name] = s
            tail = curve[-10:]
            print(f"[ring] {name} seed {seed}: modes over last 1000 steps "
                  f"mean {np.mean([c[0] for c in tail]):.1f}, in-mode fraction {np.mean([c[1] for c in tail]):.3f}, "
                  f"final {curve[-1][0]} modes")

    fig = plt.figure(figsize=(13.5, 5.4), layout="constrained")
    grid = fig.add_gridspec(2, 7)
    rows = (("lead", "生成器每轮走 5 步"), ("balanced", "两边各走 1 步"))
    for r, (name, label) in enumerate(rows):
        for c, step in enumerate(snaps):
            ax = fig.add_subplot(grid[r, c])
            x, d = shots[name][step]
            im = ax.imshow(d, extent=(-3, 3, -3, 3), origin="lower", cmap="Blues", vmin=0, vmax=1, alpha=0.7)
            ax.scatter(CENTERS[:, 0], CENTERS[:, 1], s=40, facecolors="none", edgecolors="k", lw=0.8)
            ax.scatter(x[:, 0], x[:, 1], s=2, color=GEN)
            ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[], aspect="equal")
            ax.set_title(f"第 {step} 步", fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.colorbar(im, ax=fig.axes, location="bottom", shrink=0.25, aspect=30, label="判别器输出 $D(x)$（底色）")
    ax = fig.add_subplot(grid[:, 5:])
    steps = np.arange(0, 6001, 100)
    styles = {"lead": (ACCENT, "非饱和 GAN，生成器每轮 5 步"), "balanced": (DATA, "非饱和 GAN，各 1 步"),
              "wgan-gp": (GREEN, "WGAN-GP，critic 每轮 5 步")}
    for name, (color, label) in styles.items():
        for k, curve in enumerate(runs[name]):
            ax.plot(steps, [c[0] for c in curve], color=color, lw=1.1, alpha=0.8, label=label if k == 0 else None)
    ax.set(title="覆盖的模式数（每种设置 3 个种子）", xlabel="生成器外层迭代步", ylim=(-0.3, 11.2), yticks=range(9))
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §9 regression gives the conditional mean, an adversarial term picks a mode ----------
def regression_vs_adversarial(path):
    def batch(n):
        ang = 2 * math.pi * torch.rand(n)
        x = 2 * torch.stack([ang.cos(), ang.sin()], 1) + 0.03 * torch.randn(n, 2)
        return x[:, :1], x                               # 条件 c = x_1（丢掉了 x_2 的符号），目标 x

    outs = {}
    for name, lam in (("mse", 0.0), ("mse+adv", 0.5)):
        torch.manual_seed(0)
        dec, h = mlp(1, 1, 128, depth=3), mlp(2, 1)
        opt_g = torch.optim.Adam(dec.parameters(), lr=5e-4, betas=(0.5, 0.999))
        opt_h = torch.optim.Adam(h.parameters(), lr=5e-4, betas=(0.5, 0.999))
        for step in range(5000):
            c, x = batch(256)
            x_hat = torch.cat([c, dec(c)], 1)            # 解码器只需补出 x_2
            if lam > 0:
                loss_h = softplus(-h(x)).mean() + softplus(h(x_hat.detach())).mean()
                opt_h.zero_grad(); loss_h.backward(); opt_h.step()
            loss = (x_hat - x).pow(2).sum(1).mean()
            if lam > 0:
                loss = loss + lam * softplus(-h(x_hat)).mean()
            opt_g.zero_grad(); loss.backward(); opt_g.step()
        with torch.no_grad():
            c, x = batch(3000)
            x_hat = torch.cat([c, dec(c)], 1)
        mse = (x_hat - x).pow(2).sum(1).mean().item()
        off = (x_hat.norm(dim=1) - 2).abs().mean().item()
        print(f"[regression] {name}: MSE = {mse:.3f}, mean |radius - 2| = {off:.3f}")
        outs[name] = (x.numpy(), x_hat.numpy(), mse, off)

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    titles = {"mse": "只用 MSE：输出条件均值", "mse+adv": "MSE + 0.5 × 对抗损失：输出落回数据上"}
    for a, (name, (x, x_hat, mse, off)) in zip(ax, outs.items()):
        a.scatter(x[:, 0], x[:, 1], s=2, color=DATA, alpha=0.35, label="数据 $x$")
        a.scatter(x_hat[:, 0], x_hat[:, 1], s=3, color=GEN, label="重建 $\\hat{x}=(c,\\ \\mathrm{dec}(c))$")
        a.set(title=f"{titles[name]}\nMSE = {mse:.2f}，到圆的平均距离 = {off:.2f}", xlabel="$x_1=c$（条件）",
              ylabel="$x_2$", aspect="equal", xlim=(-2.6, 2.6), ylim=(-2.6, 2.6))
    ax[0].legend(fontsize=8, loc="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# --- §2 the training loop printed in the chapter ------------------------------------------
def snippet():
    torch.manual_seed(0)
    g, h = mlp(2, 2), mlp(2, 1)                           # 生成器 g_theta，判别器 logit h_phi
    opt_g = torch.optim.Adam(g.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_h = torch.optim.Adam(h.parameters(), lr=1e-3, betas=(0.5, 0.999))
    for step in range(6000):
        x, z = ring(256), torch.randn(256, 2)
        loss_h = softplus(-h(x)).mean() + softplus(h(g(z).detach())).mean()
        opt_h.zero_grad(); loss_h.backward(); opt_h.step()
        loss_g = softplus(-h(g(torch.randn(256, 2)))).mean()
        opt_g.zero_grad(); loss_g.backward(); opt_g.step()
    with torch.no_grad():
        modes, frac = coverage(g(torch.randn(4000, 2)))
        d_real, d_fake = torch.sigmoid(h(ring(4000))).mean(), torch.sigmoid(h(g(torch.randn(4000, 2)))).mean()
    print(f"[snippet] modes {modes}, in-mode fraction {frac:.3f} (data: {coverage(ring(4000))[1]:.3f}), "
          f"loss_h {loss_h.item():.3f} (2 log 2 = {2 * math.log(2):.3f}), mean D real {d_real:.3f} fake {d_fake:.3f}")


FIGURES = {
    "pushforward": pushforward, "optimal-discriminator": optimal_discriminator, "saturation": saturation,
    "js-vs-wasserstein": js_vs_wasserstein, "critic": critic, "mode-collapse": mode_collapse,
    "regression-vs-adversarial": regression_vs_adversarial,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--only", default=None, choices=[*FIGURES, "snippet"])
    args = parser.parse_args()
    for name, fn in FIGURES.items():
        if args.only in (None, name):
            fn(args.outdir / f"book03-{name}.png")
    if args.only in (None, "snippet"):
        snippet()
