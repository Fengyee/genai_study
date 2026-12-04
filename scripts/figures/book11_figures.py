"""Figures for docs/book/11-latent-tokenizers.md.

    .venv/bin/python scripts/figures/book11_figures.py --outdir docs/assets

Writes book11-rate-distortion.png, book11-latent-scale.png, book11-vq-collapse.png,
book11-vq-commitment.png, book11-posterior-mean-blur.png, book11-channels-tradeoff.png and
book11-repa-posterior.png, and prints the numbers quoted in the chapter. CPU only, fixed seeds,
about one and a half minutes in total (the channel sweep dominates). Use --only NAME to run one.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

DATA, NOISE, ACCENT, GREY, GREEN = "#1f5f99", "#da6a18", "#b3261e", "#8a8a8a", "#2e7d32"
DPI = 160


# ---------------------------------------------------------------- 1. rate-distortion
def power_law_spectrum(n=64):
    """Variances of the DFT coefficients of an n x n 'image' with a 1/f^2 power spectrum, total 1."""
    f = np.fft.fftfreq(n) * n
    radius = np.hypot(*np.meshgrid(f, f))
    var = 1.0 / np.maximum(radius, 1.0) ** 2
    var[0, 0] = 0.0                      # the mean is transmitted separately
    return radius, var / var.sum()


def reverse_water_filling(var, theta):
    """Gaussian R(D): components above the water level theta get 0.5*log2(var/theta) bits."""
    rate = 0.5 * np.log2(np.maximum(var / theta, 1.0)).sum()
    dist = np.minimum(var, theta).sum()
    return rate, dist


def rate_distortion(path):
    radius, var = power_law_spectrum()
    n_pix = var.size
    thetas = np.geomspace(var[var > 0].min() * 1e-3, var.max(), 400)
    rd = np.array([reverse_water_filling(var, th) for th in thetas])
    bpp, snr_db = rd[:, 0] / n_pix, -10 * np.log10(rd[:, 1])

    def bpp_at(db):
        return np.interp(db, snr_db[::-1], bpp[::-1])

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9), layout="constrained")
    order = np.argsort(radius.ravel())
    r_sorted, v_sorted = radius.ravel()[order][1:], var.ravel()[order][1:]
    ax[0].loglog(r_sorted, v_sorted, ".", ms=2, color=DATA, alpha=0.5)
    for db, color in [(20, NOISE), (35, ACCENT)]:
        theta = np.interp(db, snr_db[::-1], thetas[::-1])
        ax[0].axhline(theta, color=color, lw=1.5, ls="--")
        ax[0].text(1.05, theta * 1.25, f"水位 θ（失真 {db} dB）", color=color, fontsize=9)
    ax[0].set(xlabel="spatial frequency |f|", ylabel="coefficient variance",
              title="1/f² 频谱与注水水位")

    ax[1].plot(snr_db, bpp, color=DATA, lw=2)
    for db, color in [(20, NOISE), (35, ACCENT)]:
        ax[1].plot([db], [bpp_at(db)], "o", color=color)
        ax[1].annotate(f"{db} dB: {bpp_at(db):.2f} bit/px", (db, bpp_at(db)), xytext=(-10, 12),
                       textcoords="offset points", ha="right", color=color, fontsize=9)
    ax[1].set(xlim=(0, 45), ylim=(0, bpp_at(45)), xlabel="signal-to-distortion ratio (dB)",
              ylabel="rate (bits per pixel)", title="R(D)：高码率区每 6 dB 多 1 bit/px")

    # where the bits go at 35 dB: cumulative share of bits versus frequency
    theta = np.interp(35, snr_db[::-1], thetas[::-1])
    bits = 0.5 * np.log2(np.maximum(v_sorted / theta, 1.0))
    energy = np.cumsum(v_sorted) / v_sorted.sum()
    ax[2].semilogx(r_sorted, np.cumsum(bits) / bits.sum(), color=ACCENT, lw=2, label="bits (35 dB)")
    ax[2].semilogx(r_sorted, energy, color=DATA, lw=2, label="signal energy")
    ax[2].axvline(4, color=GREY, lw=1, ls=":")
    ax[2].set(xlabel="spatial frequency |f|", ylabel="cumulative share",
              title="能量集中在低频，比特花在高频")
    ax[2].legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    low = r_sorted <= 4
    print(f"[rd] bpp at 20/35 dB: {bpp_at(20):.3f} / {bpp_at(35):.3f}; "
          f"|f|<=4: {low.sum()} of {low.size} coefficients, energy share {energy[low][-1]:.3f}, "
          f"bit share at 35 dB {bits[low].sum() / bits.sum():.3f}")


# ---------------------------------------------------------------- 2. latent scaling factor
def latent_scale(path):
    T = 1000
    betas = np.linspace(0.00085**0.5, 0.012**0.5, T) ** 2      # SD 1.x "scaled_linear" schedule
    abar = np.cumprod(1 - betas)
    t = np.arange(1, T + 1)
    s_raw = 1 / 0.18215
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    for s, color, label in [(1.0, DATA, "缩放后：std = 1"), (s_raw, ACCENT, "未缩放：std = 5.49")]:
        ax[0].plot(t, np.log(s**2 * abar / (1 - abar)), color=color, lw=2, label=label)
        ax[1].plot(t, np.sqrt(abar * s**2 + 1 - abar), color=color, lw=2, label=label)
    ax[0].annotate("", xy=(500, np.log(s_raw**2 * abar[499] / (1 - abar[499]))),
                   xytext=(500, np.log(abar[499] / (1 - abar[499]))),
                   arrowprops=dict(arrowstyle="<->", color=GREY))
    ax[0].text(488, 1.5, "+2 ln 5.49 = 3.41", color=GREY, fontsize=10, ha="right")
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set(xlabel="discrete step t", ylabel="effective log-SNR", title="有效 log-SNR 整体上移")
    ax[0].legend(frameon=False, loc="upper right")
    ax[1].axhline(1, color="k", lw=0.5)
    ax[1].set(xlabel="discrete step t", ylabel="std of $z_t$ (per coordinate)",
              title="网络输入的尺度随 t 变化")
    ax[1].legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"[scale] abar_T={abar[-1]:.5f}, terminal SNR scaled {abar[-1] / (1 - abar[-1]):.5f}, "
          f"unscaled {s_raw**2 * abar[-1] / (1 - abar[-1]):.4f}, shift {2 * np.log(s_raw):.3f} nat; "
          f"steps with SNR<1: scaled {(abar / (1 - abar) < 1).sum()}, "
          f"unscaled {(s_raw**2 * abar / (1 - abar) < 1).sum()}")


# ---------------------------------------------------------------- 3/4. vector quantisation toys
def ring(n, gen, std=0.15):
    k = torch.randint(0, 8, (n,), generator=gen)
    ang = k * (2 * np.pi / 8)
    return torch.stack([2 * torch.cos(ang), 2 * torch.sin(ang)], 1) + std * torch.randn(n, 2, generator=gen)


def perplexity(idx, K):
    p = torch.bincount(idx, minlength=K).float()
    p = p[p > 0] / p.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def kmeans_vq(init, restart, steps=400, K=16, seed=0):
    """Encoder = identity. Each step moves every used code towards the mean of its points."""
    gen = torch.Generator().manual_seed(seed)
    code = ring(K, gen) if init == "data" else torch.tensor([3.5, 3.5]) + 0.2 * torch.randn(K, 2, generator=gen)
    curve, used = [], torch.zeros(K)
    for step in range(steps):
        x = ring(256, gen)
        idx = torch.cdist(x, code).argmin(1)
        for k in idx.unique():
            code[k] += 0.1 * (x[idx == k].mean(0) - code[k])     # codebook-loss gradient step
        used += torch.bincount(idx, minlength=K)
        if restart and step % 20 == 19:                          # dead codes jump onto data points
            dead = used == 0
            code[dead] = ring(int(dead.sum()), gen)
            used.zero_()
        curve.append(perplexity(idx, K))
    return code, np.array(curve)


def vq_collapse(path):
    gen = torch.Generator().manual_seed(100)
    x = ring(1500, gen).numpy()
    runs = [("远处初始化", "far", False), ("用数据点初始化", "data", False), ("远处初始化 + 死码重启", "far", True)]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9), layout="constrained")
    for a, (title, init, restart), color in zip(ax, runs, [ACCENT, DATA, GREEN]):
        code, curve = kmeans_vq(init, restart)
        idx = torch.cdist(torch.tensor(x), code).argmin(1)
        live = torch.bincount(idx, minlength=len(code)) > 0
        a.scatter(*x.T, s=3, color=GREY, alpha=0.35)
        a.scatter(*code[live].T, s=70, color=color, edgecolor="k", zorder=3, label="live codes")
        a.scatter(*code[~live].T, s=70, marker="x", color="k", zorder=3, label="dead codes")
        a.set(title=f"{title}\n在用 {int(live.sum())}/16，perplexity {curve[-1]:.1f}", xlim=(-3, 4.3),
              ylim=(-3, 4.3), aspect="equal", xticks=[], yticks=[])
        a.legend(frameon=False, loc="upper left", fontsize=8)
        ax[3].plot(curve, color=color, lw=2, label=title)
        print(f"[collapse] {init} restart={restart}: live {int(live.sum())}, perplexity {curve[-1]:.2f}")
    ax[3].set(xlabel="training step", ylabel="codebook perplexity", title="码本使用率", ylim=(0, 17))
    ax[3].legend(frameon=False, loc="center right", fontsize=8)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def train_vqvae(beta, K=16, steps=3000, seed=0, lr=2e-3):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
    dec = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
    with torch.no_grad():
        code = nn.Parameter(enc(ring(K, gen)).clone())           # start on encoder outputs
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), code], lr)
    for _ in range(steps):
        x = ring(256, gen)
        z_e = enc(x)
        e = code[torch.cdist(z_e, code).argmin(1)]
        z_q = z_e + (e - z_e).detach()                           # straight-through
        loss = F.mse_loss(dec(z_q), x) + F.mse_loss(e, z_e.detach()) + beta * F.mse_loss(z_e, e.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = ring(4096, gen)
    with torch.no_grad():
        z_e = enc(x)
        idx = torch.cdist(z_e, code).argmin(1)
        e = code[idx]
        stats = dict(rec=F.mse_loss(dec(e), x).item(), gap=((z_e - e) ** 2).sum(1).mean().item(),
                     scale=z_e.std().item(), perplexity=perplexity(idx, K))
    return stats, z_e.numpy(), code.detach().numpy()


def vq_commitment(path):
    betas = [0, 0.05, 0.25, 1, 4, 16]
    rows = []
    for beta in betas:
        runs = [train_vqvae(beta, seed=s)[0] for s in range(3)]
        rows.append({k: float(np.median([r[k] for r in runs])) for k in runs[0]})
        print(f"[commit] beta={beta}: " + ", ".join(f"{k}={v:.4g}" for k, v in rows[-1].items()))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9), layout="constrained")
    for a, beta, color in zip(ax[:2], [0, 4], [ACCENT, DATA]):
        _, z_e, code = train_vqvae(beta, seed=0)
        a.scatter(*z_e[:800].T, s=4, color=GREY, alpha=0.5, label="encoder outputs $z_e$")
        a.scatter(*code.T, s=60, color=color, edgecolor="k", zorder=3, label="codes $e_k$")
        a.set(title=f"β = {beta}：潜空间（注意坐标范围）")
        a.legend(frameon=False, loc="best", fontsize=8)
    pos = np.arange(len(betas))
    rel_gap = [r["gap"] / (2 * r["scale"] ** 2) for r in rows]
    ax[2].semilogy(pos, rel_gap, "o-", color=ACCENT, lw=2, label="relative gap $\\|z_e-e\\|^2/\\mathrm{Var}(z_e)$")
    ax[2].semilogy(pos, [r["rec"] for r in rows], "s-", color=DATA, lw=2, label="reconstruction MSE")
    ax[2].set(xticks=pos, xticklabels=betas, xlabel="commitment weight β", title="量化间隙与重建误差")
    ax[2].legend(frameon=False, loc="upper right", fontsize=8)
    ax[3].plot(pos, [r["perplexity"] for r in rows], "o-", color=GREEN, lw=2)
    ax[3].set(xticks=pos, xticklabels=betas, xlabel="commitment weight β", ylabel="codebook perplexity",
              ylim=(0, 17), title="码本使用率（共 16 个码）")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- 5. posterior mean = blur
def posterior_mean_blur(path, n=96, cutoff=6):
    gen = torch.Generator().manual_seed(3)
    f = torch.fft.fftfreq(n) * n
    radius = torch.hypot(*torch.meshgrid(f, f, indexing="ij"))
    amp = 1.0 / radius.clamp(min=1.0) ** 1.3                     # fixed amplitude spectrum
    amp[0, 0] = 0
    low = radius <= cutoff                                       # what the latent z keeps

    def sample(k):                                               # random-phase images, shape (k, n, n)
        phase = torch.exp(2j * np.pi * torch.rand(k, n, n, generator=gen))
        x = torch.fft.ifft2(amp * phase).real
        return x / amp.square().sum().sqrt() * n**2 * 2**0.5     # unit variance

    def with_low_of(x, z_source):                                # replace low band of x by that of z_source
        X = torch.fft.fft2(x)
        X[..., low] = torch.fft.fft2(z_source)[..., low]
        return torch.fft.ifft2(X).real

    truth = sample(1)[0]
    posterior = with_low_of(sample(256), truth)                  # samples of p(x | z): same low band
    mmse = posterior.mean(0)                                     # Monte Carlo E[x | z]
    lowpass = with_low_of(torch.zeros(n, n), truth)              # closed form E[x | z]

    # decoder output that minimises L2 + a phase-blind feature loss on the amplitude spectrum
    feat = lambda x: torch.fft.fft2(x).abs() / n
    x_hat = lowpass.clone().add_(0.01 * torch.randn(n, n, generator=gen)).requires_grad_()
    opt = torch.optim.Adam([x_hat], 0.02)
    for _ in range(300):
        batch = posterior[torch.randint(0, 256, (32,), generator=gen)]
        loss = (x_hat - batch).square().mean() + 1.0 * (feat(x_hat) - feat(batch)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    x_hat = x_hat.detach()

    def radial(x):
        power = torch.fft.fft2(x).abs().square().ravel() / n**4
        r = radius.round().long().ravel()
        return (torch.bincount(r, power) / torch.bincount(r).clamp(min=1))[1: n // 2]

    held_out = with_low_of(sample(256), truth)
    mse = lambda x: (x - held_out).square().mean().item()
    panels = [("原图 x", truth), ("L2 最优 = 后验均值", mmse), ("L2 + 特征损失的最优", x_hat),
              ("后验样本（对抗损失的目标）", posterior[0])]
    fig, ax = plt.subplots(1, 5, figsize=(16.5, 3.6), layout="constrained")
    for a, (title, img) in zip(ax, panels):
        a.imshow(img, cmap="gray", vmin=-2.5, vmax=2.5)
        a.set(title=f"{title}\nMSE = {mse(img):.3f}" if img is not truth else title, xticks=[], yticks=[])
    ks = np.arange(1, n // 2)
    for (title, img), color, ls in zip(panels, ["k", ACCENT, GREEN, DATA], ["-", "-", "--", ":"]):
        ax[4].loglog(ks, radial(img).clamp(min=1e-12), color=color, ls=ls, lw=2, label=title.split("（")[0])
    ax[4].axvline(cutoff, color=GREY, lw=1, ls=":")
    ax[4].set(xlabel="spatial frequency |f|", ylabel="power", title="径向功率谱", ylim=(1e-8, 1e-1))
    ax[4].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"[blur] MSE: mmse {mse(mmse):.4f} (closed-form low-pass {mse(lowpass):.4f}), "
          f"posterior sample {np.mean([mse(p) for p in posterior[:32]]):.4f}, L2+feature {mse(x_hat):.4f}; "
          f"high-band variance {held_out.var().item() - lowpass.var().item():.4f}")


# ---------------------------------------------------------------- 6. channels vs generability
D_SIG = 64
LAM = (1.0 + torch.arange(D_SIG)) ** -1.0                         # std of principal component i
PATTERN = torch.sign(torch.randn(8, D_SIG, generator=torch.Generator().manual_seed(123)))


def pc_data(n, gen):
    """8 classes; every principal component is bimodal, with std LAM[i] (variance ~ 1/i^2)."""
    k = torch.randint(0, 8, (n,), generator=gen)
    c = PATTERN[k] * 0.9 + 0.45 * torch.randn(n, D_SIG, generator=gen)
    return c / np.sqrt(0.81 + 0.2025) * LAM


def sliced_w2(a, b, gen, n_proj=256):
    th = torch.randn(n_proj, a.shape[1], generator=gen)
    th /= th.norm(dim=1, keepdim=True)
    return ((a @ th.T).sort(0).values - (b @ th.T).sort(0).values).square().mean().item() * a.shape[1]


def latent_flow(d, width, seed, steps=2000):
    """Flow matching on the whitened top-d principal components; returns data-space errors."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(d + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, d))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        z = pc_data(256, gen)[:, :d] / LAM[:d]                    # encoder: PCA + per-channel scaling
        t, eps = torch.rand(256, 1, generator=gen), torch.randn(256, d, generator=gen)
        loss = (net(torch.cat([t * z + (1 - t) * eps, t], 1)) - (z - eps)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    n = 4000
    with torch.no_grad():
        z = torch.randn(n, d, generator=gen)
        for j in range(100):
            z = z + net(torch.cat([z, torch.full((n, 1), j / 100)], 1)) / 100
    real, real2 = pc_data(n, gen), pc_data(n, gen)
    gen_x, rec = torch.zeros(n, D_SIG), real2.clone()
    gen_x[:, :d] = z * LAM[:d]                                    # decoder: undo scaling, zero-fill
    rec[:, d:] = 0
    return np.array([
        (real2 - rec).square().sum(1).mean().item(),              # reconstruction MSE
        sliced_w2(rec, real, gen),                                # distance of reconstructions to data
        sliced_w2(gen_x, real, gen),                              # distance of generations to data
        sliced_w2(z[:, :4], real[:, :4] / LAM[:4], gen)])         # error on the 4 leading components


def channels_tradeoff(path):
    dims, widths = [4, 8, 16, 32, 64], [32, 64, 128]
    res = np.array([[np.mean([latent_flow(d, w, s) for s in range(3)], 0) for d in dims] for w in widths])
    for w, block in zip(widths, res):
        for d, row in zip(dims, block):
            print(f"[channels] width={w} d={d}: rec_mse={row[0]:.4f} rec_swd={row[1]:.4f} "
                  f"gen_swd={row[2]:.4f} top4_swd={row[3]:.4f}")
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.0), layout="constrained")
    colors = [NOISE, DATA, GREEN]
    ax[0].loglog(dims, res[0, :, 1], "k--", lw=2, label="reconstruction (no generator)")
    for w, block, color in zip(widths, res, colors):
        ax[0].loglog(dims, block[:, 2], "o-", color=color, lw=2, label=f"generation, MLP width {w}")
        ax[1].loglog(dims, block[:, 3], "o-", color=color, lw=2, label=f"MLP width {w}")
    ax[0].set(xlabel="latent channels d", ylabel="sliced $W_2^2$ to data (data space)",
              title="toy：重建单调变好，生成先好后坏", xticks=dims, xticklabels=dims)
    ax[1].set(xlabel="latent channels d", ylabel="sliced $W_2^2$ on 4 leading components",
              title="toy：主成分上的生成误差随 d 上升", xticks=dims, xticklabels=dims)
    # VA-VAE (arXiv:2501.01423) Table 2, LDM-style tokenizers without VF loss, ImageNet 256
    d_pub, rfid = [16, 32, 64], [0.49, 0.26, 0.17]
    gfid = {"LightningDiT-B (160 ep)": [16.24, 22.62, 36.83], "LightningDiT-L (80 ep)": [9.49, 12.86, 20.73],
            "LightningDiT-XL (80 ep)": [8.28, 10.92, 17.24]}
    for (name, vals), color in zip(gfid.items(), colors):
        ax[2].plot(range(3), vals, "o-", color=color, lw=2, label=f"gFID, {name}")
    twin = ax[2].twinx()
    twin.plot(range(3), rfid, "k--s", lw=2)
    twin.set_ylabel("rFID (dashed)")
    twin.set_ylim(0, 1.0)
    ax[2].set(xticks=range(3), xticklabels=d_pub, xlabel="latent channels d (f = 16)", ylim=(0, 58),
              ylabel="gFID", title="ImageNet 256（VA-VAE 表 2，2025）")
    ax[2].plot([], [], "k--s", label="rFID (right axis)")
    for a, loc in zip(ax, ["lower left", "upper left", "upper left"]):
        a.legend(frameon=False, fontsize=8, loc=loc)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- 7. REPA: shared posterior
def repa_posterior(path):
    ang = np.arange(8) * 2 * np.pi / 8
    means, std = 2 * np.stack([np.cos(ang), np.sin(ang)], 1), 0.15
    feats = np.eye(8)                                            # "pretrained features": one direction per mode

    def weights(x, t):                                           # p(k | x_t) for x_t = t x + (1-t) eps
        var = t**2 * std**2 + (1 - t) ** 2
        logw = -0.5 * ((x[:, None] - t * means[None]) ** 2).sum(-1) / var
        w = np.exp(logw - logw.max(1, keepdims=True))
        return w / w.sum(1, keepdims=True)

    rng = np.random.default_rng(0)
    k = rng.integers(0, 8, 20000)
    x, eps = means[k] + std * rng.normal(size=(20000, 2)), rng.normal(size=(20000, 2))
    ts = np.linspace(0.02, 0.98, 49)
    entropy, cosine = [], []
    for t in ts:
        w = weights(t * x + (1 - t) * eps, t)
        entropy.append(-(w * np.log(w + 1e-300)).sum(1).mean() / np.log(8))
        target = (w[:, :, None] * feats[None]).sum(1)            # E[f(x) | x_t], the best projection
        cosine.append((target[np.arange(len(k)), k] / np.linalg.norm(target, axis=1)).mean())

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), layout="constrained")
    grid = np.linspace(-2.2, 2.2, 240)
    gx = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    for a, t in zip(ax[:2], [0.3, 0.6]):
        w = weights(gx, t)
        h = -(w * np.log(w + 1e-300)).sum(1).reshape(240, 240) / np.log(8)
        im = a.imshow(h, extent=[-2.2, 2.2, -2.2, 2.2], origin="lower", cmap="viridis", vmin=0, vmax=1)
        a.scatter(*(t * means).T, s=40, color="w", edgecolor="k")
        a.set(title=f"t = {t}：后验 $p(k\\mid x_t)$ 的熵", xticks=[], yticks=[])
    fig.colorbar(im, ax=ax[:2], shrink=0.85, label="entropy / log 8")
    ax[2].plot(ts, entropy, color=ACCENT, lw=2, label="posterior entropy / log 8")
    ax[2].plot(ts, cosine, color=DATA, lw=2, label="best achievable cosine alignment")
    ax[2].set(xlabel="flow time t (0 = noise, 1 = data)", title="对齐目标是特征空间里的去噪", ylim=(0, 1.02))
    fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, loc="outside lower right", ncols=2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    for t in (0.3, 0.6, 0.8):
        i = np.argmin(np.abs(ts - t))
        print(f"[repa] t={ts[i]:.2f}: entropy/log8={entropy[i]:.3f}, best cosine={cosine[i]:.3f}")


FIGURES = {"rate-distortion": rate_distortion, "latent-scale": latent_scale, "vq-collapse": vq_collapse,
           "vq-commitment": vq_commitment, "posterior-mean-blur": posterior_mean_blur,
           "channels-tradeoff": channels_tradeoff, "repa-posterior": repa_posterior}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--only", choices=FIGURES)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name, make in FIGURES.items():
        if args.only in (None, name):
            make(args.outdir / f"book11-{name}.png")
