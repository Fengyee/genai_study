"""Moving-bump toy of docs/book/17-video-diffusion.md: per-frame vs joint denoising.

    .venv/bin/python scripts/figures/book17_toy.py --outdir docs/assets

A "video" is F frames of P pixels on a ring. Each video is one bump that moves at a constant
integer velocity. The data distribution is a uniform mixture over M = P * |V| videos, so the
exact denoiser E[x_0 | x_u] is a softmax-weighted average (no network, no training):

* joint denoiser     : average over the M videos, weights from the whole noisy video;
* per-frame denoiser : average over the P bumps, weights from one noisy frame (an image model).

Writes book17-spacetime.png and book17-noise-levers.png and prints every number quoted in §2.
CPU only, one to two minutes on one thread, fixed seeds.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["mathtext.fontset"] = "cm"
BLUE, ORANGE, GREEN, RED, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#8a8a8a"
DPI = 160

F_FRAMES, P_PIX = 12, 32
VELOCITIES = (-2, -1, 1, 2)
BUMP_STD, AMP = 1.5, 3.0


def make_bumps(P=P_PIX):
    """BUMPS[k, p]: zero-mean bump centred at pixel k on a ring of P pixels."""
    p = np.arange(P)
    d = (p[None, :] - p[:, None] + P / 2) % P - P / 2                  # signed ring distance
    b = AMP * np.exp(-0.5 * (d / BUMP_STD) ** 2)
    return b - b.mean(axis=1, keepdims=True)


def make_videos(bumps, F=F_FRAMES, velocities=VELOCITIES):
    """VIDEOS[m, f, p]: bump starting at p0 and moving v pixels per frame."""
    P = len(bumps)
    return np.stack([bumps[(p0 + v * np.arange(F)) % P] for v in velocities for p0 in range(P)])


BUMPS = make_bumps()                      # (P, P)       the "image" data set
VIDEOS = make_videos(BUMPS)               # (M, F, P)    the "video" data set


def softmax_mean(x, atoms, al, si):
    """E[x_0 | x_u = x] for a uniform mixture of point masses `atoms` (rows), last axes flattened."""
    d2 = ((x[:, None, :] - al * atoms[None]) ** 2).sum(-1)             # ||x - alpha X_m||^2
    logw = -0.5 * d2 / si**2
    w = np.exp(logw - logw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)                                       # posterior weights
    return np.einsum("bm,md->bd", w, atoms)


def denoise_joint(x, al, si):             # x: (B, F, P); every frame sees every frame
    B = x.shape[0]
    return softmax_mean(x.reshape(B, -1), VIDEOS.reshape(len(VIDEOS), -1), al, si).reshape(x.shape)


def denoise_per_frame(x, al, si):         # frames -> batch, exactly what an image model does
    B = x.shape[0]
    return softmax_mean(x.reshape(B * F_FRAMES, P_PIX), BUMPS, al, si).reshape(x.shape)


def sample(denoiser, eps, steps=50):
    """Deterministic (DDIM / Euler) sampler on the linear path alpha_u = 1-u, sigma_u = u."""
    us = np.linspace(1.0, 0.0, steps + 1)
    x = eps.copy()                                                     # x_1 = eps
    for u, u_next in zip(us[:-1], us[1:]):
        x0 = denoiser(x, 1.0 - u, u)                                   # \hat x_0
        e = (x - (1.0 - u) * x0) / u                                   # \hat eps
        x = (1.0 - u_next) * x0 + u_next * e
    return x


# ------------------------------------------------------------------------------- noise priors
def noise_independent(rng, B):
    return rng.standard_normal((B, F_FRAMES, P_PIX))


def noise_mixed(rng, B, rho):
    """Corr(eps^f, eps^g) = rho for f != g; rho = 1 is one noise image shared by all frames."""
    shared = rng.standard_normal((B, 1, P_PIX))
    return np.sqrt(rho) * shared + np.sqrt(1.0 - rho) * rng.standard_normal((B, F_FRAMES, P_PIX))


def noise_shifted(rng, B, v):
    """eps^f(p) = eps^0(p - v f): the same noise image, translated v pixels per frame."""
    base = rng.standard_normal((B, P_PIX))
    return np.stack([np.roll(base, v * f, axis=1) for f in range(F_FRAMES)], axis=1)


# ------------------------------------------------------------------------------------ metrics
def metrics(x, bumps=BUMPS, velocities=VELOCITIES):
    """x: (B, F, P). Returns per-frame and temporal diagnostics."""
    P_PIX = len(bumps)
    d2 = ((x[:, :, None, :] - bumps[None, None]) ** 2).mean(-1)        # (B, F, P) to every bump
    pos = d2.argmin(-1)                                                # nearest bump per frame
    frame_rmse = np.sqrt(d2.min(-1)).mean()                            # image quality
    step = (np.diff(pos, axis=1) + P_PIX // 2) % P_PIX - P_PIX // 2    # signed displacement
    same = (step == 0).mean()                                          # adjacent frames agree
    const = (step == step[:, :1]).all(1)
    valid = (const & np.isin(step[:, 0], velocities)).mean()           # a video from the data set
    adj_rms = np.sqrt(((x[:, 1:] - x[:, :-1]) ** 2).mean())            # "smoothness"
    return dict(frame_rmse=frame_rmse, same=same, valid=valid, adj_rms=adj_rms)


def gaussian_check(rng):
    """Separable Gaussian data: per-frame linear sampler + noise correlation R gives R (x) K_s."""
    F, P, n = 6, 5, 200_000
    f = np.arange(F)
    R = 0.8 ** np.abs(f[:, None] - f[None])                            # noise correlation in time
    A = rng.standard_normal((P, P))                                    # any per-frame linear map
    eps = np.einsum("fg,bgp->bfp", np.linalg.cholesky(R), rng.standard_normal((n, F, P)))
    x = eps @ A.T                                                      # x^f = A eps^f
    cov = np.einsum("bfp,bgq->fpgq", x, x) / n
    want = np.einsum("fg,pq->fpgq", R, A @ A.T)
    return np.abs(cov - want).max(), np.abs(want).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    rng = np.random.default_rng(0)
    B = 2000

    runs = {
        "data": VIDEOS[rng.integers(len(VIDEOS), size=B)],
        "per-frame, independent noise": sample(denoise_per_frame, noise_independent(rng, B)),
        "per-frame, shared noise": sample(denoise_per_frame, noise_mixed(rng, B, 1.0)),
        "per-frame, shifted noise (v=2)": sample(denoise_per_frame, noise_shifted(rng, B, 2)),
        "joint, independent noise": sample(denoise_joint, noise_independent(rng, B)),
    }
    print(f"F={F_FRAMES} P={P_PIX} M={len(VIDEOS)} samples={B}")
    print(f"{'run':34s} frame_rmse  adj_same  valid_video  adj_rms")
    for name, x in runs.items():
        m = metrics(x)
        print(f"{name:34s} {m['frame_rmse']:9.4f} {m['same']:9.3f} {m['valid']:11.3f} {m['adj_rms']:9.3f}")

    # ---- figure 1: one sample of each run as a space-time image
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.1), layout="constrained", sharey=True)
    for ax, (name, x) in zip(axes, runs.items()):
        ax.imshow(x[3], cmap="magma", aspect="auto", vmin=-0.5, vmax=AMP, interpolation="nearest")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("pixel $p$")
    axes[0].set_ylabel("frame $f$")
    fig.savefig(out / "book17-spacetime.png", dpi=DPI)
    plt.close(fig)

    # ---- figure 2: what correlated noise can and cannot buy for a per-frame model
    rhos = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.995, 1.0])
    same, valid, adj = [], [], []
    for rho in rhos:
        m = metrics(sample(denoise_per_frame, noise_mixed(rng, B, rho)))
        same.append(m["same"]); valid.append(m["valid"]); adj.append(m["adj_rms"])
    print("rho      :", " ".join(f"{r:6.3f}" for r in rhos))
    print("adj_same :", " ".join(f"{s:6.3f}" for s in same))
    print("valid    :", " ".join(f"{s:6.3f}" for s in valid))
    mj, md = metrics(runs["joint, independent noise"]), metrics(runs["data"])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    ax = axes[0]
    ax.plot(rhos, same, "o-", color=BLUE, label="per-frame model: adjacent frames show the same bump")
    ax.plot(rhos, valid, "s-", color=RED, label="per-frame model: sample is a valid moving video")
    ax.axhline(mj["valid"], color=GREEN, ls="--", label="joint model, independent noise: valid video")
    ax.set_xlabel(r"noise correlation between frames $\rho$")
    ax.set_ylabel("fraction")
    ax.set_ylim(-0.04, 1.06)
    ax = axes[1]
    ax.plot(rhos, adj, "o-", color=BLUE, label="per-frame model")
    ax.axhline(md["adj_rms"], color=GRAY, ls=":", label="data")
    ax.axhline(mj["adj_rms"], color=GREEN, ls="--", label="joint model")
    ax.set_xlabel(r"noise correlation between frames $\rho$")
    ax.set_ylabel("RMS difference of adjacent frames")
    ax.set_ylim(bottom=-0.02)
    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="outside lower center", ncol=1, fontsize=8.5, frameon=False)
    axes[1].legend(fontsize=8.5, frameon=False, loc="lower left")
    fig.savefig(out / "book17-noise-levers.png", dpi=DPI)
    plt.close(fig)

    err, scale = gaussian_check(rng)
    print(f"gaussian check: max |Cov - R (x) A A^T| = {err:.4f} (entries up to {scale:.2f})")


if __name__ == "__main__":
    main()
