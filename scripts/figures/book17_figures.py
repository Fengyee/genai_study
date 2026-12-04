"""Closed-form figures for docs/book/17-video-diffusion.md (no training, no sampling).

    .venv/bin/python scripts/figures/book17_figures.py --outdir docs/assets

Writes book17-attention.png (which token pairs each attention type connects, and the pairwise
FLOPs as the number of frames grows) and book17-temporal-redundancy.png (how much of a video
survives 4x temporal compression). CPU only, about a second.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams["mathtext.fontset"] = "cm"
BLUE, ORANGE, GREEN, RED, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#8a8a8a"
DPI = 160


def pair_flops(F, N, d):
    """Pairwise (QK^T and AV) FLOPs of one attention layer over a video of F frames x N tokens."""
    full = 4 * (F * N) ** 2 * d                 # one sequence of length F N
    spatial = F * 4 * N**2 * d                  # F sequences of length N
    temporal = N * 4 * F**2 * d                 # N sequences of length F
    return full, spatial, temporal


def fig_attention(out):
    F, N = 3, 4
    f, p = np.divmod(np.arange(F * N), N)       # token index = f * N + p
    masks = {
        "full 3-D attention": np.ones((F * N, F * N), bool),
        "spatial attention": f[:, None] == f[None],
        "temporal attention": p[:, None] == p[None],
    }
    fig = plt.figure(figsize=(12.4, 3.5), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.75])
    for i, (name, m) in enumerate(masks.items()):
        ax = fig.add_subplot(gs[i])
        ax.imshow(m, cmap=ListedColormap(["#f1f1f1", BLUE]), vmin=0, vmax=1, interpolation="nearest")
        for k in range(1, F):
            ax.axhline(k * N - 0.5, color="w", lw=2.0); ax.axvline(k * N - 0.5, color="w", lw=2.0)
        ax.set_xticks([(k + 0.5) * N - 0.5 for k in range(F)], [f"frame {k}" for k in range(F)], fontsize=8)
        ax.set_yticks([(k + 0.5) * N - 0.5 for k in range(F)], [f"frame {k}" for k in range(F)], fontsize=8,
                      rotation=90, va="center")
        ax.set_title(f"{name}\n{int(m.sum())} of {(F * N) ** 2} pairs", fontsize=9.5)
        ax.tick_params(length=0)
    ax = fig.add_subplot(gs[3])
    Fs, N, d = np.arange(1, 129), 1024, 1152
    full, spatial, temporal = pair_flops(Fs, N, d)
    ax.loglog(Fs, full, color=RED, label=r"full: $4F^2N^2d$")
    ax.loglog(Fs, spatial + temporal, color=BLUE, label=r"factorized: $4FNd\,(N+F)$")
    ax.loglog(Fs, spatial, color=GRAY, ls="--", label=r"image model on $F$ frames: $4FN^2d$")
    ax.set_xlabel("frames $F$  ($N=1024$ tokens per frame, $d=1152$)")
    ax.set_ylabel("pairwise FLOPs per layer")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.25, which="both")
    fig.savefig(out / "book17-attention.png", dpi=DPI)
    plt.close(fig)
    for F in (1, 16, 64):
        a, s, t = pair_flops(F, N, d)
        print(f"F={F:3d} N={N} d={d}: full {a:.3e}  spatial {s:.3e}  temporal {t:.3e}  full/factorized {a / (s + t):.2f}")


def ar1_top_energy(rho, F=16, keep=4):
    """Fraction of the variance of an AR(1) sequence carried by its top `keep` KLT modes."""
    f = np.arange(F)
    lam = np.linalg.eigvalsh(rho ** np.abs(f[:, None] - f[None]))[::-1]
    return lam[:keep].sum() / lam.sum()


def moving_energy(v, std, n=4096, factor=4):
    """x(p, f) = g(p - v f): energy left after keeping temporal frequencies below pi / factor."""
    w = 2 * np.pi * np.fft.fftfreq(n)                       # spatial frequency omega_p
    power = np.exp(-(std * w) ** 2)                         # |g_hat|^2 of a Gaussian bump
    wt = (v * w + np.pi) % (2 * np.pi) - np.pi              # temporal frequency of that component
    return power[np.abs(wt) < np.pi / factor].sum() / power.sum()


def fig_redundancy(out):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    rhos = np.linspace(0.0, 0.999, 300)
    ax = axes[0]
    ax.plot(rhos, [ar1_top_energy(r) for r in rhos], color=BLUE, label="variance kept by 4 of 16 temporal modes")
    ax.axhline(0.25, color=GRAY, ls=":", lw=1)
    ax.set_xlabel(r"correlation of adjacent frames $\rho$")
    ax.set_ylabel("fraction of variance", color=BLUE)
    ax.set_ylim(0, 1.03)
    ax2 = ax.twinx()
    ax2.plot(rhos, -0.5 * np.log2(1 - rhos**2), color=ORANGE, label="bits saved per frame")
    ax2.set_ylabel(r"$-\frac{1}{2}\log_2(1-\rho^2)$  [bits / dim]", color=ORANGE)
    ax2.set_ylim(0, 4.6)
    ax = axes[1]
    vs = np.linspace(0, 4, 200)
    for std, color in [(1.0, RED), (2.0, ORANGE), (4.0, BLUE)]:
        ax.plot(vs, [moving_energy(v, std) for v in vs], color=color, label=f"bump std = {std:g} px")
    ax.set_xlabel("speed $v$  [pixels / frame]")
    ax.set_ylabel(r"energy below temporal frequency $\pi/4$")
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=8.5, frameon=False)
    fig.savefig(out / "book17-temporal-redundancy.png", dpi=DPI)
    plt.close(fig)
    for r in (0.5, 0.9, 0.99):
        print(f"rho={r}: top-4/16 variance {ar1_top_energy(r):.3f}, bits saved {-0.5 * np.log2(1 - r * r):.2f}")
    for v in (0.5, 1, 2):
        print(f"v={v}: energy kept " + ", ".join(f"std {s:g}px {moving_energy(v, s):.3f}" for s in (1.0, 2.0, 4.0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    fig_attention(out)
    fig_redundancy(out)
