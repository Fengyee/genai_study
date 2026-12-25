"""Coarse-to-fine staged sampling for docs/book/25-efficient-high-resolution.md.

Data are Gaussian images with a 1/f^2 spectrum, so the optimal velocity of every stage is a known
linear map and the sampler's output covariance is computed exactly (no training, no Monte Carlo).
About 60 seconds on one CPU thread. Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book25_pyramid.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C_A, C_B, C_C, C_E, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#b03a2e", "#8a8a8a"
DPI = 160
D = 32                                                  # high-resolution side
S = 0.5                                                 # high-resolution stage starts at flow time S


def covariance(d):
    """Periodic Gaussian field with power 1/(f^2 + 1), unit pixel variance."""
    f = np.fft.fftfreq(d) * d
    power = 1.0 / (f[:, None] ** 2 + f[None] ** 2 + 1.0)
    acf = np.fft.ifft2(power).real
    acf /= acf[0, 0]
    i = np.arange(d * d)
    y, x = i // d, i % d
    return acf[(y[:, None] - y) % d, (x[:, None] - x) % d]


def updown(d):
    """Average pooling matrix (d/2)^2 x d^2 and nearest-neighbour upsampling d^2 x (d/2)^2."""
    h = d // 2
    i = np.arange(d * d)
    cell = (i // d // 2) * h + (i % d) // 2
    up = np.zeros((d * d, h * h))
    up[i, cell] = 1.0
    return up.T / 4, up


def stage(cov_x, b0, b1, n0, n1, m, steps):
    """Integrate the optimal flow of x_tau = [(1-tau) b0 + tau b1] x + [(1-tau) n0 + tau n1] noise.

    m maps the original random inputs to the state; returns the updated map (Heun, `steps` steps).
    """
    eye = np.eye(len(cov_x))

    def vel(tau, state):
        b = (1 - tau) * b0 + tau * b1
        n = (1 - tau) * n0 + tau * n1
        cov = b @ cov_x @ b.T + (n * n + 1e-6) * eye
        cross = (b1 - b0) @ cov_x @ b.T + (n1 - n0) * n * eye
        return cross @ np.linalg.solve(cov, state)      # E[dx/dtau | x_tau] is linear for Gaussians

    h = 1.0 / steps
    for k in range(steps):
        v = vel(k * h, m)
        m = m + 0.5 * h * (v + vel((k + 1) * h, m + h * v))
    return m


def spectrum(cov, d):
    f = np.fft.fftfreq(d) * d
    r = np.sqrt(f[:, None] ** 2 + f[None] ** 2).ravel()
    F = np.kron(np.fft.fft(np.eye(d)), np.fft.fft(np.eye(d))) / d
    p = np.einsum("ij,jk,ik->i", F, cov, F.conj(), optimize=True).real
    bins = np.arange(0.5, d // 2 + 1)
    idx = np.digitize(r, bins)
    return np.arange(1, d // 2 + 1), np.array([p[idx == b].mean() for b in range(1, d // 2 + 1)])


def main(outdir):
    cov = covariance(D)
    down, up = updown(D)
    n_hi, n_lo = D * D, D * D // 4
    e = 2 * S / (1 + S)
    c = S / e
    alpha = np.sqrt(3) / 2 * (1 - S)
    block = up @ down                                   # orthogonal projector onto block means
    print(f"s={S}  e={e:.4f}  rescale c={c:.4f}  alpha={alpha:.4f}")
    noise_up = (c * (1 - e)) ** 2 * (up @ up.T)
    total = noise_up + (1 - S) ** 2 * (np.eye(n_hi) - block)
    print("noise covariance after correction equals (1-s)^2 I:", np.abs(total - (1 - S) ** 2 * np.eye(n_hi)).max())

    # low-resolution stage: flow time 0 -> e
    cov_lo = down @ cov @ down.T
    eye_lo = np.eye(n_lo)
    m_lo = stage(cov_lo, 0 * eye_lo, e * eye_lo, 1.0, 1 - e, eye_lo, 15)
    start = c * up @ m_lo
    extra = {
        "none": np.zeros((n_hi, n_hi)),
        "white": np.sqrt((1 - S) ** 2 - (c * (1 - e)) ** 2) * np.eye(n_hi),
        "corrected": (1 - S) * (np.eye(n_hi) - block),
    }
    rng = np.random.default_rng(3)
    z_lo, z_hi = rng.standard_normal(n_lo), rng.standard_normal(n_hi)
    out, images = {}, {}
    ideal = S * S * block @ cov @ block.T + (1 - S) ** 2 * np.eye(n_hi)
    for name, ex in extra.items():
        m0 = np.concatenate([start, ex], 1)
        print(f"  {name:9s} start-covariance error {np.linalg.norm(m0 @ m0.T - ideal) / np.linalg.norm(ideal):.4f}")
        m = stage(cov, S * block, np.eye(n_hi), 1 - S, 0.0, m0, 15)
        out[name] = m @ m.T
        images[name] = (m @ np.concatenate([z_lo, z_hi])).reshape(D, D)
    single = stage(cov, np.zeros_like(cov), np.eye(n_hi), 1.0, 0.0, np.eye(n_hi), 30)
    out["single"] = single @ single.T
    freq, ref = spectrum(cov, D)
    ratios = {k: spectrum(v, D)[1] / ref for k, v in out.items()}
    for k, v in ratios.items():
        print(f"  {k:9s} power/target: f=2 {v[1]:.3f}  f=8 {v[7]:.3f}  f=12 {v[11]:.3f}  f=16 {v[15]:.3f}")
        print(f"            relative covariance error {np.linalg.norm(out[k] - cov) / np.linalg.norm(cov):.4f}")

    # figure 1: 4x4 covariance blocks
    a = (c * (1 - e)) ** 2 * np.ones((4, 4))
    b = alpha**2 * (np.eye(4) - (np.ones((4, 4)) - np.eye(4)) / 3)
    mats = [(a, "上采样后的旧噪声\n同一块 4 个像素完全相同"), (b, "补上的修正噪声\n块内两两负相关"), (a + b, "两者之和\n正好是独立噪声 (1−s)²I")]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.1), layout="constrained")
    for axis, (mat, title) in zip(ax, mats):
        im = axis.imshow(mat, cmap="RdBu_r", vmin=-0.25, vmax=0.25)
        for i in range(4):
            for j in range(4):
                axis.text(j, i, f"{mat[i, j]:.4f}".replace("-0.0000", "0.0000"), ha="center", va="center", fontsize=10,
                          color="white" if abs(mat[i, j]) > 0.15 else "black")
        axis.set_title(title), axis.set_xticks(range(4)), axis.set_yticks(range(4))
        axis.set_xlabel("块内像素编号")
    fig.colorbar(im, ax=ax, shrink=0.8, label="协方差")
    fig.savefig(outdir / "book25-pyramid-noise.png", dpi=DPI)
    plt.close(fig)

    # figure 2: samples and spectrum
    fig = plt.figure(figsize=(13.2, 4.2), layout="constrained")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.5])
    names = [("none", "不补噪声", C_E), ("white", "补独立白噪声", C_B), ("corrected", "补修正噪声", C_A)]
    lim = np.abs(images["corrected"]).max()
    for i, (key, title, col) in enumerate(names):
        axis = fig.add_subplot(gs[0, i])
        axis.imshow(images[key], cmap="gray", vmin=-lim, vmax=lim)
        axis.set_title(title, color=col), axis.set_xticks([]), axis.set_yticks([])
    axis = fig.add_subplot(gs[0, 3])
    for key, title, col in names:
        axis.semilogy(freq, ratios[key], "-o", ms=3.5, color=col, label=title)
    axis.semilogy(freq, ratios["single"], "--", color=C_REF, label="全程高分辨率")
    axis.set_xlabel("径向频率（每图周期数）"), axis.set_ylabel("输出功率 / 目标功率")
    axis.set_title("换分辨率后的频谱是否正确"), axis.legend(), axis.grid(alpha=0.3)
    fig.savefig(outdir / "book25-pyramid-result.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    main(Path(ap.parse_args().outdir))
