"""Figures and printed numbers for docs/book/14-evaluation.md (NumPy only, no training).

    .venv/bin/python scripts/figures/book14_figures.py --outdir docs/assets

Writes book14-frechet-1d.png, book14-fid-bias.png, book14-knn-manifold.png,
book14-precision-recall.png, book14-gaussian-blind.png, book14-alignment.png and
book14-memorization.png. Every random draw uses a fixed seed; about 10 s on a laptop CPU.
The functions frechet_distance, precision_recall, mmd2 and clip_score are the ones
printed in the chapter; main() checks frechet_distance against the closed forms.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False

# NumPy 2 with Apple Accelerate raises spurious floating-point warnings inside matmul.
warnings.filterwarnings("ignore", message=".*encountered in matmul")

REAL = "#1f5f99"
GEN = "#da6a18"
ACCENT = "#b3261e"
GREY = "#8a8a8a"
GREEN = "#2e7d32"
DPI = 160


# ---------------------------------------------------------------- metrics (as in the chapter)
def sqrtm_psd(S):
    """Square root of a symmetric PSD matrix: S = U diag(lam) U^T  ->  U diag(sqrt(lam)) U^T."""
    lam, U = np.linalg.eigh(S)
    return (U * np.sqrt(np.clip(lam, 0, None))) @ U.T


def frechet_distance(mu1, S1, mu2, S2):
    """||mu1-mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^{1/2})."""
    R = sqrtm_psd(S1)                                  # S1^{1/2}
    M = R @ S2 @ R                                     # symmetric, same eigenvalues as S1 S2
    tr_sqrt = np.sqrt(np.clip(np.linalg.eigvalsh(M), 0, None)).sum()
    return ((mu1 - mu2) ** 2).sum() + np.trace(S1) + np.trace(S2) - 2 * tr_sqrt


def fd_from_samples(a, b):
    return frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False))


def pairwise(a, b):
    """Euclidean distances, shape (len(a), len(b))."""
    d2 = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.clip(d2, 0, None))


def knn_radius(feats, k=3):
    """Distance from each point to its k-th nearest neighbour in the same set (self excluded)."""
    return np.sort(pairwise(feats, feats), axis=1)[:, k]        # column 0 is the point itself


def in_manifold(query, feats, k=3):
    """f(query, feats): is the query inside at least one k-NN ball of feats?"""
    return (pairwise(query, feats) <= knn_radius(feats, k)[None]).any(1)


def precision_recall(real, gen, k=3):
    return in_manifold(gen, real, k).mean(), in_manifold(real, gen, k).mean()


def mmd2(x, y, sigma):
    """Unbiased squared MMD with the Gaussian kernel exp(-||x-y||^2 / (2 sigma^2))."""
    kern = lambda a, b: np.exp(-pairwise(a, b) ** 2 / (2 * sigma**2))
    m, n = len(x), len(y)
    kxx, kyy = kern(x, x), kern(y, y)
    return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
            - 2 * kern(x, y).mean())


def clip_score(img_emb, txt_emb, w=2.5):
    """w * max(cos(image, text), 0), averaged over pairs."""
    img = img_emb / np.linalg.norm(img_emb, axis=1, keepdims=True)
    txt = txt_emb / np.linalg.norm(txt_emb, axis=1, keepdims=True)
    return (w * np.clip((img * txt).sum(1), 0, None)).mean()


# ---------------------------------------------------------------- toy data
def ring_centers(k=8, radius=2.0):
    ang = 2 * np.pi * np.arange(k) / k
    return radius * np.stack([np.cos(ang), np.sin(ang)], 1)


def ring(n, rng, modes=None, std=0.15, return_labels=False):
    centers = ring_centers()
    modes = np.arange(8) if modes is None else np.asarray(modes)
    labels = modes[rng.integers(len(modes), size=n)]
    x = centers[labels] + std * rng.standard_normal((n, 2))
    return (x, labels) if return_labels else x


def check_closed_forms():
    rng = np.random.default_rng(0)
    # 1-D: (m1-m2)^2 + (s1-s2)^2
    got = frechet_distance(np.array([0.3]), np.array([[1.5**2]]), np.array([-1.0]), np.array([[0.4**2]]))
    assert np.isclose(got, 1.3**2 + 1.1**2)
    # commuting: shared eigenbasis -> sum (sqrt(lam) - sqrt(nu))^2
    U = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    lam, nu = rng.uniform(0.2, 3, 6), rng.uniform(0.2, 3, 6)
    got = frechet_distance(np.zeros(6), (U * lam) @ U.T, np.ones(6), (U * nu) @ U.T)
    assert np.isclose(got, 6 + ((np.sqrt(lam) - np.sqrt(nu)) ** 2).sum())
    # general: the linear map A = S1^{-1/2} (S1^{1/2} S2 S1^{1/2})^{1/2} S1^{-1/2} pushes N(0,S1) to N(0,S2)
    B1, B2 = rng.standard_normal((6, 6)), rng.standard_normal((6, 6))
    S1, S2 = B1 @ B1.T + 0.1 * np.eye(6), B2 @ B2.T + 0.1 * np.eye(6)
    R = sqrtm_psd(S1)
    Rinv = np.linalg.inv(R)
    A = Rinv @ sqrtm_psd(R @ S2 @ R) @ Rinv
    assert np.allclose(A @ S1 @ A, S2) and np.allclose(A, A.T)
    cost = np.trace(S1) + np.trace(S2) - 2 * np.trace(S1 @ A)   # E||X - AX||^2
    assert np.isclose(cost, frechet_distance(np.zeros(6), S1, np.zeros(6), S2))
    assert np.isclose(frechet_distance(np.zeros(6), S1, np.zeros(6), S1), 0, atol=1e-9)
    print("closed-form checks passed")


# ---------------------------------------------------------------- figure 1
def frechet_1d(path):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")
    m1, s1, m2, s2 = -1.0, 1.0, 1.5, 0.5
    grid = np.linspace(-4.5, 4.5, 600)
    pdf = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    off = 0.95
    ax[0].plot(grid, pdf(grid, m1, s1) + off, color=REAL, lw=2)
    ax[0].plot(grid, pdf(grid, m2, s2), color=GEN, lw=2)
    ax[0].axhline(off, color=GREY, lw=0.6)
    ax[0].axhline(0, color=GREY, lw=0.6)
    for z in np.linspace(-2, 2, 11):                    # same quantile on both sides
        ax[0].annotate("", xy=(m2 + s2 * z, 0), xytext=(m1 + s1 * z, off),
                       arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    ax[0].text(-4.4, off + 0.3, "$\\mathcal{N}(\\mu_1,\\sigma_1^2)$", color=REAL, fontsize=12)
    ax[0].text(2.6, 0.45, "$\\mathcal{N}(\\mu_2,\\sigma_2^2)$", color=GEN, fontsize=12)
    ax[0].set(title="最优耦合：同分位点配对，$y=\\mu_2+\\frac{\\sigma_2}{\\sigma_1}(x-\\mu_1)$",
              xlabel="x", yticks=[])

    rng = np.random.default_rng(1)
    s2_grid = np.linspace(0.1, 2.5, 60)
    closed = (m1 - m2) ** 2 + (s1 - s2_grid) ** 2
    ax[1].plot(s2_grid, closed, color="k", lw=1.6, label="闭式 $(\\mu_1-\\mu_2)^2+(\\sigma_1-\\sigma_2)^2$")
    x = np.sort(m1 + s1 * rng.standard_normal(20000))
    pick = s2_grid[::6]
    sorted_cost = [np.mean((x - np.sort(m2 + s * rng.standard_normal(20000))) ** 2) for s in pick]
    shuffled = [np.mean((x[rng.permutation(20000)] - (m2 + s * rng.standard_normal(20000))) ** 2) for s in pick]
    ax[1].plot(pick, sorted_cost, "o", color=REAL, label="样本排序后配对的平均代价")
    ax[1].plot(pick, shuffled, "s", color=GEN, mfc="none", label="独立配对的平均代价")
    ax[1].axvline(s1, color=GREY, lw=0.8, ls=":")
    ax[1].set(title="配对代价随 $\\sigma_2$ 的变化（$\\mu_1=-1,\\ \\sigma_1=1,\\ \\mu_2=1.5$）",
              xlabel="$\\sigma_2$", ylabel="$\\mathbb{E}(X-Y)^2$")
    ax[1].legend(frameon=False, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def fid_bias(path):
    """Reference statistics are exact (mu=0, Sigma=I); only the generated side is estimated."""
    d, trials = 32, 200
    Ns = np.array([100, 200, 400, 800, 1600, 3200, 6400])
    models = {"A：偏宽，$s=1.25$": 1.25, "B：偏窄，$s=0.70$": 0.70}
    colors = {"A：偏宽，$s=1.25$": REAL, "B：偏窄，$s=0.70$": GEN}
    rng = np.random.default_rng(2)
    mean_fid, sem = {}, {}
    for name, s in models.items():
        rows = []
        for N in Ns:
            vals = []
            for _ in range(trials if N <= 1600 else 60):
                g = s * rng.standard_normal((N, d))
                vals.append(frechet_distance(np.zeros(d), np.eye(d), g.mean(0), np.cov(g, rowvar=False)))
            rows.append((np.mean(vals), np.std(vals) / np.sqrt(len(vals))))
        mean_fid[name], sem[name] = np.array(rows).T

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    print("FID bias simulation, d=32, reference exact")
    for name, s in models.items():
        true = d * (s - 1) ** 2
        c_theory = s**2 * d + s * d * (d + 1) / 4
        slope, intercept = np.polyfit(1 / Ns[2:], mean_fid[name][2:], 1)
        print(f"  {name}: FID_inf={true:.3f}  c_theory={c_theory:.0f}  fitted slope={slope:.0f} "
              f"extrapolated={intercept:.3f}  E[FID_N]={np.round(mean_fid[name], 3)}")
        ax[0].errorbar(Ns, mean_fid[name], yerr=2 * sem[name], color=colors[name], marker="o", ms=4,
                       lw=1.6, label=name)
        ax[0].axhline(true, color=colors[name], lw=1, ls="--")
        inv = np.linspace(0, 1 / Ns[0], 50)
        ax[1].plot(1 / Ns, mean_fid[name], "o", color=colors[name], ms=5)
        ax[1].plot(inv, true + c_theory * inv, color=colors[name], lw=1.4)
        ax[1].plot(0, intercept, marker="*", ms=14, color=colors[name], mec="k", clip_on=False, zorder=5)
    ax[0].set(xscale="log", title="$\\mathbb{E}[\\mathrm{FID}_N]$ 随样本数 N（虚线：$\\mathrm{FID}_\\infty$）",
              xlabel="N (generated samples)", ylabel="FID")
    ax[1].set(title="对 1/N 是直线：实线为 $\\mathrm{FID}_\\infty+K/N$，星号为拟合截距",
              xlabel="1/N", ylabel="FID", xlim=(-0.0002, 0.0105))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    # 1-D check of the delta-method constant: bias = (s_g^2 + s_r s_g / 2) / N
    rng = np.random.default_rng(3)
    sr, sg, N = 1.0, 1.5, 50
    g = sg * rng.standard_normal((400000, N))
    est = g.mean(1) ** 2 + (sr - g.std(1, ddof=1)) ** 2
    print(f"  1-D: simulated bias*N = {(est.mean() - (sr - sg) ** 2) * N:.3f}, "
          f"predicted {sg**2 + sr * sg / 2:.3f}")


# ---------------------------------------------------------------- figure 3
def knn_manifold(path):
    rng = np.random.default_rng(4)
    t = rng.uniform(0, np.pi, 40)
    real = np.stack([np.cos(t), np.sin(t)], 1) * 2 + 0.12 * rng.standard_normal((40, 2))
    outlier = np.array([[0.2, 0.3]])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9), layout="constrained")
    for a, pts, title in [(ax[0], real, "真实样本的 k-NN 球并集（k=3）"),
                          (ax[1], np.vstack([real, outlier]), "加入一个离群真实样本：流形估计被撑大")]:
        rad = knn_radius(pts, 3)
        for p, r in zip(pts, rad):
            a.add_patch(plt.Circle(p, r, color=REAL, alpha=0.13, lw=0))
        a.scatter(*pts.T, s=14, color=REAL, zorder=3, label="真实样本")
        gen = np.array([[-1.2, 1.55], [1.5, 1.4], [0.0, 2.05], [0.1, 1.0], [-0.7, 0.4], [1.0, 0.2]])
        ok = in_manifold(gen, pts, 3)
        a.scatter(*gen[ok].T, s=70, marker="o", color=GREEN, edgecolor="k", zorder=4, label="生成样本：球内，计入 precision")
        a.scatter(*gen[~ok].T, s=70, marker="X", color=ACCENT, edgecolor="k", zorder=4, label="生成样本：球外")
        a.set(title=title, xlim=(-2.9, 2.9), ylim=(-0.9, 2.9), aspect="equal", xticks=[], yticks=[])
    ax[1].scatter(*outlier.T, s=60, marker="D", color=REAL, edgecolor="k", zorder=5)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def precision_recall_fig(path):
    n = 2000
    rng = np.random.default_rng(5)
    real = ring(n, rng)
    def with_blob(gen, frac):                            # replace a fraction by a blob between the modes
        k = int(frac * len(gen))
        gen[:k] = 0.5 * rng.standard_normal((k, 2))
        return gen

    cases = {
        "拟合良好": ring(n, rng),
        "丢模态：8 个里少 1 个": ring(n, rng, modes=np.arange(7)),
        "离流形：38% 落在模态之间": with_blob(ring(n, rng), 0.38),
        "两者都有": with_blob(ring(n, rng, modes=np.arange(6)), 0.3),
    }
    fig, ax = plt.subplots(1, 4, figsize=(14.5, 4.9), layout="constrained")
    print("precision / recall / FD on the 8-Gaussian ring (n=2000, k=3)")
    for a, (name, gen) in zip(ax, cases.items()):
        p, r = precision_recall(real, gen)
        fd = fd_from_samples(real, gen)
        print(f"  {name}: precision={p:.3f} recall={r:.3f} FD={fd:.3f}")
        a.scatter(*real.T, s=3, color=REAL, alpha=0.35, label="真实样本", rasterized=True)
        a.scatter(*gen.T, s=3, color=GEN, alpha=0.35, label="生成样本", rasterized=True)
        a.set(title=f"{name}\nP={p:.2f}  R={r:.2f}  FD={fd:.2f}", xlim=(-3.2, 3.2), ylim=(-3.2, 3.2),
              aspect="equal", xticks=[], yticks=[])
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, markerscale=5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    # sweep printed in the chapter text: recall tracks the fraction of modes, precision the width
    for m in (8, 6, 4, 2, 1):
        p, r = precision_recall(real, ring(n, rng, modes=np.arange(m)))
        print(f"  modes={m}: precision={p:.3f} recall={r:.3f}")
    for std in (0.15, 0.25, 0.4, 0.6):
        p, r = precision_recall(real, ring(n, rng, std=std))
        print(f"  std={std}: precision={p:.3f} recall={r:.3f}")
    gen = ring(n, rng, modes=[0, 1, 2, 3, 4], std=0.3)
    for k in (1, 3, 10, 30):
        p, r = precision_recall(real, gen, k=k)
        print(f"  k={k}: precision={p:.3f} recall={r:.3f}")


# ---------------------------------------------------------------- figure 5
def four_mixture(n, a, rng):
    """Four Gaussians at (+-a, +-a) with covariance (1-a^2) I: mean 0 and covariance I for every a."""
    signs = rng.choice([-1.0, 1.0], size=(n, 2))
    return a * signs + np.sqrt(1 - a**2) * rng.standard_normal((n, 2))


def gaussian_blind(path):
    n = 3000
    rng = np.random.default_rng(6)
    ref = rng.standard_normal((n, 2))
    a_grid = np.array([0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.97])
    fd, mmd = [], []
    for a in a_grid:
        x = four_mixture(n, a, rng)
        fd.append(fd_from_samples(ref, x))
        mmd.append(mmd2(ref, x, sigma=0.5))
    print("same mean/cov mixture: a, FD, MMD^2*1000")
    for a, f, m in zip(a_grid, fd, mmd):
        print(f"  a={a:.2f} FD={f:.4f} MMD2x1000={1000 * m:.2f}")
    fig, ax = plt.subplots(1, 4, figsize=(14.5, 4.5), layout="constrained")
    for a_, val in zip(ax[:3], (0.0, 0.7, 0.97)):
        x = four_mixture(n, val, rng)
        a_.scatter(*x.T, s=2, color=GEN, alpha=0.4, rasterized=True)
        a_.set(title=f"a={val}：均值 0，协方差 I", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect="equal",
               xticks=[], yticks=[])
    ax[3].plot(a_grid, fd, "o-", color=REAL, label="Fréchet 距离")
    ax[3].set(xlabel="a (mode separation)", ylabel="Fréchet distance", ylim=(-0.02, 0.5),
              title="同一组样本上的两个距离")
    twin = ax[3].twinx()
    twin.plot(a_grid, 1000 * np.array(mmd), "s-", color=ACCENT, label="MMD²×1000（高斯核）")
    twin.set_ylabel("MMD² × 1000")
    handles = ax[3].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 6
def alignment(path):
    """Toy 'embedding': the condition is a mode index, its text embedding is the mode centre."""
    n = 2000
    rng = np.random.default_rng(7)
    centers = ring_centers()
    real, labels = ring(n, rng, return_labels=True)
    txt = centers[labels]
    cases = {
        "对齐且清晰": centers[labels] + 0.15 * rng.standard_normal((n, 2)),
        "方向对，离流形": centers[labels] * rng.uniform(0.35, 2.0, (n, 1)) + 0.1 * rng.standard_normal((n, 2)),
        "清晰，条件错位": centers[(labels + 3) % 8] + 0.15 * rng.standard_normal((n, 2)),
    }
    fig, ax = plt.subplots(1, 4, figsize=(14.5, 4.9), layout="constrained")
    print("toy alignment score (cosine with the condition centre), w=1")
    for a, (name, gen) in zip(ax, cases.items()):
        cs, fd = clip_score(gen, txt, w=1.0), fd_from_samples(real, gen)
        p, r = precision_recall(real, gen)
        print(f"  {name}: cos={cs:.3f} FD={fd:.3f} P={p:.3f} R={r:.3f}")
        a.scatter(*real.T, s=3, color=REAL, alpha=0.25, rasterized=True, label="真实样本")
        sel = labels == 0
        a.scatter(*gen[~sel].T, s=3, color=GEN, alpha=0.25, rasterized=True, label="生成样本")
        a.scatter(*gen[sel].T, s=8, color=ACCENT, rasterized=True, label="条件为模态 0 的生成样本")
        a.plot(*centers[0], marker="*", ms=15, color="w", mec="k", zorder=5)
        a.set(title=f"{name}\ncos={cs:.2f}  FD={fd:.2f}  P={p:.2f}", xlim=(-4.3, 4.3), ylim=(-4.3, 4.3),
              aspect="equal", xticks=[], yticks=[])
    scales = np.linspace(1.0, 3.0, 9)
    cos, fds = [], []
    for s in scales:                                    # push samples outward along the condition direction
        gen = s * centers[labels] + 0.15 / s * rng.standard_normal((n, 2))
        cos.append(clip_score(gen, txt, w=1.0))
        fds.append(fd_from_samples(real, gen))
    print("  push-out sweep: scale, cos, FD", np.round(scales, 2), np.round(cos, 4), np.round(fds, 2))
    ax[3].plot(scales, cos, "o-", color=ACCENT, label="对齐分数 cos")
    ax[3].set(ylim=(0.9, 1.005), xlabel="push-out scale", ylabel="cosine", title="沿条件方向外推：cos 饱和，FD 变差")
    twin = ax[3].twinx()
    twin.plot(scales, fds, "s-", color=REAL, label="FD")
    twin.set_ylabel("Fréchet distance")
    lines = ax[3].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    ax[3].legend(handles=lines, frameon=False, loc="center left")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
               markerscale=3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 7
def flow_sample(noise, means, std, steps=200, t_end=0.999):
    """Euler on dx/dt = E[x1 - eps | x_t] for data sum_k N(means[k], std^2 I), path x_t = t x1 + (1-t) eps.

    std=0 with means = training set gives the exact minimiser of the flow-matching loss on that set.
    """
    x, ts = noise.copy(), np.linspace(0, t_end, steps + 1)
    for t, t_next in zip(ts[:-1], ts[1:]):
        var = t**2 * std**2 + (1 - t) ** 2
        diff = x[:, None, :] - t * means[None]                     # (n, K, 2)
        logw = -0.5 * (diff**2).sum(-1) / var
        w = np.exp(logw - logw.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        x1_hat = means[None] + t * std**2 / var * diff             # E[x1 | x_t, component k]
        x1_hat = (w[..., None] * x1_hat).sum(1)
        x = x + (t_next - t) * (x1_hat - x) / (1 - t)              # v = (E[x1|x_t] - x_t) / (1 - t)
    return x


def memorization(path):
    rng = np.random.default_rng(8)
    train = ring(300, rng)
    noise = rng.standard_normal((1500, 2))
    memorised = flow_sample(noise, train, std=0.0)                 # empirical optimum
    general = flow_sample(noise, ring_centers(), std=0.15)         # population optimum
    heldout = ring(1500, rng)

    nn_dist = lambda x: pairwise(x, train).min(1)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 5.0), layout="constrained")
    for a, gen, title in [(ax[0], memorised, "经验最优速度场：样本落回训练点"),
                          (ax[1], general, "总体最优速度场：样本是新的")]:
        a.scatter(*gen.T, s=5, color=GEN, alpha=0.5, rasterized=True, label="生成样本")
        a.scatter(*train.T, s=9, color=REAL, marker="x", lw=0.7, label="训练样本（300 个）")
        a.set(title=title, xlim=(1.3, 2.7), ylim=(-0.7, 0.7), aspect="equal", xticks=[], yticks=[])
    bins = np.logspace(-4, 0, 50)
    for gen, color, label in [(memorised, ACCENT, "经验最优"), (general, GEN, "总体最优"),
                              (heldout, REAL, "未见过的真实样本")]:
        ax[2].hist(nn_dist(gen), bins=bins, histtype="step", lw=1.8, color=color, label=label)
    ax[2].set(xscale="log", xlabel="distance to nearest training point", ylabel="count",
              title="到最近训练样本的距离")
    ax[2].legend(frameon=False, loc="upper right")
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, markerscale=2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)

    print("memorisation toy (300 train points, 1500 samples)")
    for name, gen in [("empirical", memorised), ("population", general), ("held-out real", heldout)]:
        d = nn_dist(gen)
        p, r = precision_recall(heldout, gen)
        print(f"  {name}: median NN-train dist={np.median(d):.4f}  frac(d<0.01)={(d < 0.01).mean():.3f}  "
              f"FD vs train={fd_from_samples(train, gen):.4f}  FD vs held-out={fd_from_samples(heldout, gen):.4f}  "
              f"P={p:.3f} R={r:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    check_closed_forms()
    frechet_1d(out / "book14-frechet-1d.png")
    fid_bias(out / "book14-fid-bias.png")
    knn_manifold(out / "book14-knn-manifold.png")
    precision_recall_fig(out / "book14-precision-recall.png")
    gaussian_blind(out / "book14-gaussian-blind.png")
    alignment(out / "book14-alignment.png")
    memorization(out / "book14-memorization.png")


if __name__ == "__main__":
    main()
