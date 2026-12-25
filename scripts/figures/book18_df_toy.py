"""Book 18: diffusion forcing on a 1-D Gaussian sequence with an exact (oracle) denoiser.

Data: stationary AR(1) sequence, x^{f+1} = A1 * x^f + sqrt(1 - A1^2) * xi, one scalar per frame.
Path: x_u = (1 - u) x_0 + u eps per frame (diffusion time u, u = 0 is data).
Because everything is Gaussian, the denoiser E[x_0 | x_u] for ANY vector of per-frame noise
levels is a closed-form linear map, so no training is needed.

Part 1 checks that one denoiser family serves three sampling schedules (full-sequence,
autoregressive, pyramid), and that a denoiser that only knows shared noise levels fails
at conditional rollout with the replacement trick.
Part 2 measures how a per-frame bias accumulates in a rollout with clean vs. re-noised context.

Run from the repository root (about 30 seconds on CPU):
    .venv/bin/python scripts/figures/book18_df_toy.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A1 = 0.9
np.seterr(all="ignore")          # Accelerate BLAS on macOS raises spurious matmul warnings
C = ["#1f5f99", "#da6a18", "#2a9d5c", "#b03a2e", "#8a8a8a"]


def cov(n, a=A1):
    idx = np.arange(n)
    return a ** np.abs(idx[:, None] - idx[None, :])


def denoise(x, u, a=A1):
    """Oracle E[x_0 | x_u] for per-frame noise levels u (shape [n]); x has shape [batch, n]."""
    sigma, alpha = u, 1 - u
    s = cov(len(u), a)
    gain = s * alpha[None, :] @ np.linalg.inv(alpha[:, None] * s * alpha[None, :] + np.diag(sigma**2))
    return x @ gain.T


def ddim_step(x, u_now, u_next, x0_hat):
    """Move frame f from u_now[f] to u_next[f]; frames with equal levels are left unchanged."""
    eps_hat = (x - (1 - u_now) * x0_hat) / np.maximum(u_now, 1e-12)
    moved = (1 - u_next) * x0_hat + u_next * eps_hat
    return np.where(u_now > u_next, moved, x)


def run_schedule(K, batch, rng):
    """K: [M + 1, n] matrix of noise levels, K[0] = 1 (noise), K[-1] = 0 (data)."""
    x = rng.standard_normal((batch, K.shape[1]))
    for u_now, u_next in zip(K[:-1], K[1:]):
        x = ddim_step(x, u_now, u_next, denoise(x, u_now))
    return x


def schedules(n, steps):
    """Three schedules with the same number of denoising steps per frame."""
    line = np.linspace(1, 0, steps + 1)
    full = np.repeat(line[:, None], n, 1)
    ar = np.ones((n * steps + 1, n))
    for f in range(n):
        ar[f * steps:(f + 1) * steps + 1, f] = line
        ar[(f + 1) * steps + 1:, f] = 0
    lag = steps // 4                                   # frame f starts `lag` steps after frame f - 1
    m = np.arange((n - 1) * lag + steps + 1)[:, None]
    pyramid = np.clip(1 - (m - lag * np.arange(n)[None, :]) / steps, 0, 1)
    return {"full-sequence": full, "autoregressive": ar, "pyramid": pyramid}


def replacement_rollout(n_ctx, steps, batch, rng):
    """Shared-level denoiser + replacement: context is re-noised to the current level at every step."""
    ctx = rng.standard_normal((batch, n_ctx)) @ np.linalg.cholesky(cov(n_ctx)).T
    line = np.linspace(1, 0, steps + 1)
    x = rng.standard_normal((batch, 1))
    for u_now, u_next in zip(line[:-1], line[1:]):
        noisy_ctx = (1 - u_now) * ctx + u_now * rng.standard_normal(ctx.shape)
        window = np.concatenate([noisy_ctx, x], 1)
        x0_hat = denoise(window, np.full(n_ctx + 1, u_now))[:, -1:]
        x = ddim_step(x, np.array([u_now]), np.array([u_next]), x0_hat)
    return np.concatenate([ctx, x], 1)


def df_rollout(n_ctx, steps, batch, rng):
    """Per-frame-level denoiser: context stays clean (u = 0), the new frame goes from 1 to 0."""
    ctx = rng.standard_normal((batch, n_ctx)) @ np.linalg.cholesky(cov(n_ctx)).T
    K = np.zeros((steps + 1, n_ctx + 1))
    K[:, -1] = np.linspace(1, 0, steps + 1)
    x = np.concatenate([ctx, rng.standard_normal((batch, 1))], 1)
    for u_now, u_next in zip(K[:-1], K[1:]):
        x = ddim_step(x, u_now, u_next, denoise(x, u_now))
    return x


def drift_rollout(a, bias, u_ctx, length, batch, rng):
    """One-frame context re-noised to u_ctx; the ideal conditional sampler plus a constant bias per frame."""
    kappa2 = (u_ctx / (1 - u_ctx)) ** 2
    x = rng.standard_normal(batch)
    means = []
    for _ in range(length):
        c = x + np.sqrt(kappa2) * rng.standard_normal(batch)                 # c_s = x + kappa * xi
        post_mean, post_var = a * c / (1 + kappa2), 1 - a**2 / (1 + kappa2)  # p(x^{f+1} | c_s)
        x = post_mean + np.sqrt(post_var) * rng.standard_normal(batch) + bias
        means.append(x.mean())
    return np.array(means)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="docs/assets")
    out = Path(parser.parse_args().outdir)
    rng = np.random.default_rng(0)
    n, steps, batch = 8, 200, 100_000

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    lags = np.arange(n)
    axes[0].plot(lags, A1**lags, "k-", lw=5, alpha=0.25, label="data: 0.9^lag")
    print("Part 1: variance of frame 8, corr(frame 1, frame 2), corr(frame 1, frame 8)  [data: 1, 0.9, 0.478]")
    for (name, K), c, mk in zip(schedules(n, steps).items(), C, "os^"):
        s = np.cov(run_schedule(K, batch, rng).T)
        r1, r7 = (s[0, k] / np.sqrt(s[0, 0] * s[k, k]) for k in (1, n - 1))
        print(f"  {name:15s} {s[-1, -1]:.3f} {r1:.3f} {r7:.3f}   ({len(K) - 1} network calls)")
        axes[0].plot(lags, s[0] / np.sqrt(s[0, 0] * np.diag(s)), mk, color=c, ms=6, mfc="none", label=name)
    axes[0].set(xlabel="lag (frames)", ylabel="correlation with frame 1", title="One denoiser, three schedules")
    axes[0].legend(fontsize=8.5)

    n_ctx = 4
    good = np.cov(df_rollout(n_ctx, steps, batch, rng).T)
    bad = np.cov(replacement_rollout(n_ctx, steps, batch, rng).T)
    print("  next frame given 4 clean frames: variance, corr with previous frame  [data: 1, 0.9]")
    print(f"    per-frame levels (0,0,0,0,u): {good[-1, -1]:.3f} {good[-1, -2] / np.sqrt(good[-1, -1] * good[-2, -2]):.3f}")
    print(f"    shared level + replacement:   {bad[-1, -1]:.3f} {bad[-1, -2] / np.sqrt(bad[-1, -1] * bad[-2, -2]):.3f}")
    back = np.arange(1, n_ctx + 1)
    axes[1].plot(back, A1**back, "k-", lw=5, alpha=0.25, label="data: 0.9^lag")
    for s, c, mk, name in [(good, C[0], "o", "per-frame levels (0,0,0,0,u)"), (bad, C[3], "x", "shared level + replacement")]:
        corr = s[-1, :-1][::-1] / np.sqrt(s[-1, -1] * np.diag(s)[:-1][::-1])
        axes[1].plot(back, corr, mk, color=c, ms=7, mfc="none", label=name)
    axes[1].set(xlabel="lag (frames back from the new frame)", ylabel="correlation with the new frame",
                title="Conditional rollout of one new frame", ylim=(0, 1), xticks=back)
    axes[1].legend(fontsize=8.5, loc="lower left")

    a, bias, length = 0.98, 0.02, 300
    print(f"Part 2: mean drift, a = {a}, bias per frame = {bias}: simulated frame 300 vs b / (1 - g)")
    frames = np.arange(1, length + 1)
    for u_ctx, c in zip([0.0, 0.1, 0.2, 0.3], C):
        g = a / (1 + (u_ctx / (1 - u_ctx)) ** 2)
        sim = drift_rollout(a, bias, u_ctx, length, 100_000, rng)
        print(f"  u_ctx = {u_ctx:.1f}: gain {g:.3f}, simulated {sim[-1]:.3f}, limit {bias / (1 - g):.3f}, "
              f"context share of variance {g * a:.3f}")
        axes[2].plot(frames, sim, color=c, lw=1.6, label=f"context level u = {u_ctx:.1f} (gain {g:.2f})")
        axes[2].plot(frames, bias * (1 - g**frames) / (1 - g), ":", color="k", lw=0.9)
    axes[2].set(xlabel="rollout frame", ylabel="mean of generated frame (data: 0)", title="Accumulated bias in a rollout")
    axes[2].legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.savefig(out / "book18-df-toy.png", dpi=160)


if __name__ == "__main__":
    main()
