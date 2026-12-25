"""Draw the reward-tilting figure of docs/book/10-conditioning-guidance.md, section 10.

A 1-D two-mode reference distribution p_ref, a bounded reward r, and the optimum
p* ∝ p_ref exp(r/beta).  Every conditional expectation is a sum over a grid of x_0, so
the scores are exact and nothing is trained.  Two samplers are compared: the exact
guidance (gradient of log E[exp(r/beta) | x_u]) and the naive one (gradient of r at x_u).
Run from the repository root (a few seconds on CPU):

    .venv/bin/python scripts/figures/book10_reward.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK_FONTS = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC", "Noto Sans CJK JP"]
installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in CJK_FONTS if f in installed), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False

C_REF, C_EXACT, C_NAIVE = "#8a8a8a", "#1f5f99", "#da6a18"
BLUES = {1.0: "#8fbbe3", 0.5: "#3f86c6", 0.2: "#123f6b"}         # one hue, darker = smaller beta
BETAS = (1.0, 0.5, 0.2)
G = np.linspace(-4, 4, 801)                                      # grid of x_0
DX = G[1] - G[0]
XG = np.linspace(-7, 7, 561)                                     # grid of x_u


def normal(x, m, s):
    return np.exp(-((x - m) ** 2) / (2 * s**2)) / (s * np.sqrt(2 * np.pi))


P_REF = 0.7 * normal(G, -1.2, 0.35) + 0.3 * normal(G, 1.2, 0.35)


def reward(x):
    return 1 / (1 + np.exp(-2 * x))


def reward_grad(x):
    return 2 * reward(x) * (1 - reward(x))


def tilted(beta):
    p = P_REF * np.exp(reward(G) / beta)
    return p / (p.sum() * DX)


def path(u):
    """VP path with the linear schedule of chapters 06 and 09."""
    a = np.exp(-0.25 * 19.9 * u**2 - 0.05 * u)
    return a, np.sqrt(1 - a**2)


def posterior(density, u):
    """Rows: x_u on XG; columns: weights of x_0 on G given x_u, for data distribution `density`."""
    a, s = path(u)
    logw = np.log(density + 1e-300) - (XG[:, None] - a * G) ** 2 / (2 * s**2)
    w = np.exp(logw - logw.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)


def exact_guidance(beta, u):
    """Gradient of log E_ref[exp(r(x_0)/beta) | x_u] on XG."""
    return np.gradient(np.log(posterior(P_REF, u) @ np.exp(reward(G) / beta)), XG)


def sample(density, naive_beta=None, n=100000, steps=300, seed=0):
    """DDIM with the exact score of `density`; naive_beta adds grad r(x_u) / beta to the score."""
    x = np.random.default_rng(seed).standard_normal(n)
    us = np.linspace(1, 0, steps + 1)
    for u, un in zip(us[:-1], us[1:]):
        (a, s), (an, sn) = path(u), path(un)
        eps = (x - a * np.interp(x, XG, posterior(density, u) @ G)) / s
        if naive_beta is not None:
            eps = eps - s * reward_grad(x) / naive_beta          # eps = -sigma_u * score
        x = an * (x - s * eps) / a + sn * eps
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)

    print("beta | p*: mass right, mean, E[r] | exact | naive")
    runs = {}
    for b in BETAS:
        q = tilted(b)
        stat = [(q[G > 0].sum() * DX, (q * G).sum() * DX, (q * reward(G)).sum() * DX)]
        runs[b] = sample(q), sample(P_REF, naive_beta=b)
        stat += [((x > 0).mean(), x.mean(), reward(x).mean()) for x in runs[b]]
        print(b, *["  ".join(f"{v:.3f}" for v in s) for s in stat], sep=" | ")
        naive = runs[b][1]
        print("    naive: mean of right mode", naive[naive > 0].mean().round(3), " true",
              ((q * G)[G > 0].sum() / q[G > 0].sum()).round(3))

    fig = plt.figure(figsize=(14.5, 4.7), layout="constrained")
    gs = fig.add_gridspec(4, 3)
    top, a = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1:, 0])
    top.plot(G, reward(G), color="#444444", lw=2)
    top.set(xlim=(-3, 3), ylim=(-0.05, 1.1), yticks=[0, 1])
    top.set_xticklabels([])
    top.set_title("奖励 $r(x_0)$（上）与倾斜后的分布（下）", fontsize=11)
    a.fill_between(G, P_REF, color="#dddddd", lw=0)
    a.plot(G, P_REF, color=C_REF, lw=2, label="参考分布 $p_{ref}$")
    for b in BETAS:
        a.plot(G, tilted(b), color=BLUES[b], lw=2, label=f"$p^*$，$\\beta$ = {b:g}")
    a.set(xlim=(-3, 3), ylim=(0, 1.75), xlabel="$x_0$", ylabel="密度")
    a.legend(frameon=False, loc="upper left", fontsize=9.5)

    b = 0.5
    a = fig.add_subplot(gs[:, 1])
    for u, c in ((0.1, "#123f6b"), (0.3, "#3f86c6"), (0.5, "#6aa6db"), (1.0, "#a8cdec")):
        g = exact_guidance(b, u)
        a.plot(XG, g, color=c, lw=2, label=f"正确的引导，u = {u:g}")
        print("exact guidance max at u", u, g[abs(XG) < 3].max().round(3))
    a.plot(XG, reward_grad(XG) / b, color=C_NAIVE, lw=2, ls="--", label="$\\nabla r(x_u)/\\beta$，每个 u 都一样")
    a.set(xlim=(-3, 3), ylim=(-0.1, 4.6), xlabel="$x_u$", ylabel="加到 score 上的梯度")
    a.set_title("每个噪声水平上的引导（$\\beta$ = 0.5）", fontsize=11)
    a.legend(frameon=False, loc="upper right", fontsize=9.5)

    a = fig.add_subplot(gs[:, 2])
    bins = np.linspace(-3, 3.5, 131)
    a.hist(runs[b][0], bins, density=True, color=C_EXACT, alpha=0.35, label="正确引导的样本")
    a.hist(runs[b][1], bins, density=True, histtype="step", color=C_NAIVE, lw=2, label="用 $\\nabla r(x_u)$ 引导的样本")
    a.plot(G, tilted(b), color=C_EXACT, lw=2, label="目标 $p^*$")
    a.set(xlim=(-3, 3.5), ylim=(0, None), xlabel="$x_0$", ylabel="密度")
    a.set_title("采样终点（$\\beta$ = 0.5）", fontsize=11)
    a.legend(frameon=False, loc="upper left", fontsize=9.5)

    for a in fig.axes:
        a.grid(alpha=0.2)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "book10-reward-tilt.png", dpi=160)


if __name__ == "__main__":
    main()
