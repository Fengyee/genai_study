"""Draw the six figures of docs/book/04-score-langevin.md.

All figures are deterministic (fixed seeds, CPU only). Run from the repository root:

    .venv/bin/python scripts/figures/book04_figures.py --outdir docs/assets

Toy distribution used throughout (same as the chapter text):
    p_data = 0.2 N((-3,-3), I) + 0.8 N((3,3), I)
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

DATA = "#1f5f99"
NOISE = "#da6a18"
DARK = "#222222"
GREY = "#9a9a9a"
GREEN = "#2a8a4a"

MU = np.array([[-3.0, -3.0], [3.0, 3.0]])
W = np.array([0.2, 0.8])


def gmm_logp_and_score(x, sigma=0.0, w=W):
    """log p_sigma and its score for the toy mixture perturbed by N(0, sigma^2 I)."""
    var = 1.0 + sigma ** 2
    d = x[..., None, :] - MU                       # (..., 2, 2)
    logc = np.log(w) - (d ** 2).sum(-1) / (2 * var) - np.log(2 * np.pi * var)
    m = logc.max(-1, keepdims=True)
    logp = m[..., 0] + np.log(np.exp(logc - m).sum(-1))
    r = np.exp(logc - logp[..., None])             # responsibilities
    score = -(r[..., None] * d).sum(-2) / var
    return logp, score


def sample_gmm(rng, n):
    k = rng.choice(2, size=n, p=W)
    return MU[k] + rng.standard_normal((n, 2)), k


def frac_near_a(x):
    return float((x.sum(-1) < 0).mean())


def grid(lim=8.0, n=200):
    g = np.linspace(-lim, lim, n)
    xx, yy = np.meshgrid(g, g)
    return g, xx, yy, np.stack([xx, yy], -1)


# ---------------------------------------------------------------- figure 1
def fig_score_field(path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    g, xx, yy, pts = grid(7.0)
    logp, _ = gmm_logp_and_score(pts)
    ax[0].contourf(xx, yy, np.exp(logp), levels=12, cmap="Blues")
    q = np.linspace(-6.5, 6.5, 16)
    qx, qy = np.meshgrid(q, q)
    _, s = gmm_logp_and_score(np.stack([qx, qy], -1))
    ax[0].quiver(qx, qy, s[..., 0], s[..., 1], color=DARK, width=0.004, scale=110)
    ax[0].plot([-7, 7], [-7, 7], color=GREY, ls=":", lw=1)
    ax[0].set(title="score 向量场：每个箭头指向密度升高最快的方向",
              xlabel="$x_1$", ylabel="$x_2$", aspect="equal", xlim=(-7, 7), ylim=(-7, 7))
    box = dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2)
    ax[0].text(-3, -5.6, "权重 0.2", ha="center", color=DATA, fontsize=11, bbox=box)
    ax[0].text(3, 0.4, "权重 0.8", ha="center", color=DATA, fontsize=11, bbox=box)

    y = np.linspace(-7, 7, 600)                    # position along the diagonal (y, y)
    line = np.stack([y, y], -1)
    logp, s = gmm_logp_and_score(line)
    s_diag = s.sum(-1) / np.sqrt(2)                # component along the diagonal
    a2 = ax[1]
    a2.plot(y, s_diag, color=NOISE, lw=2.2, label="沿对角线的 score 分量")
    a2.plot(y, s_diag, color=DARK, lw=1, ls="--", label="把密度乘以 1000 后的 score（重合）")
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set(title="对角线截面：score 在峰和鞍点过零", xlabel="对角线坐标 $y$，点为 $(y,y)$",
           ylabel="score 分量")
    b = a2.twinx()
    b.fill_between(y, np.exp(logp), color=DATA, alpha=0.2)
    b.set_ylabel("密度 $p$", color=DATA)
    b.tick_params(axis="y", colors=DATA)
    i = np.where(np.diff(np.sign(s_diag)) != 0)[0]             # sign changes, refined by linear interpolation
    zeros = y[i] - s_diag[i] * (y[i + 1] - y[i]) / (s_diag[i + 1] - s_diag[i])
    for z in zeros:
        a2.plot(z, 0, "o", color=DARK, ms=5)
    a2.legend(loc="upper right", fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return zeros


# ---------------------------------------------------------------- figure 2
def fig_objectives(path):
    rng = np.random.default_rng(0)
    sigma, n = 0.5, 400_000
    x0 = rng.choice([-1.0, 1.0], size=n)
    eps = rng.standard_normal(n)
    xt = x0 + sigma * eps
    true_score = (np.tanh(xt / sigma ** 2) - xt) / sigma ** 2
    target = -eps / sigma                           # conditional score of N(x0, sigma^2)
    thetas = np.linspace(0.2, 1.4, 61)
    esm = [0.5 * np.mean((-t * xt - true_score) ** 2) for t in thetas]
    ism = [np.mean(-t + 0.5 * t ** 2 * xt ** 2) for t in thetas]
    dsm = [0.5 * np.mean((-t * xt - target) ** 2) for t in thetas]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for vals, name, c in [(dsm, "去噪 $J_{\\mathrm{DSM}}$", NOISE), (esm, "显式 $J_{\\mathrm{ESM}}$", DATA),
                          (ism, "隐式 $J_{\\mathrm{ISM}}$", GREEN)]:
        ax[0].plot(thetas, vals, color=c, lw=2, label=name)
        i = int(np.argmin(vals))
        ax[0].plot(thetas[i], vals[i], "o", color=c)
    ax[0].axvline(1 / (1 + sigma ** 2), color=GREY, ls=":", lw=1)
    ax[0].text(1 / (1 + sigma ** 2) + 0.02, 1.25, "共同的最小点\n$\\theta^*=1/(1+\\sigma^2)=0.8$", fontsize=10)
    ax[0].set(title="三个目标只差常数：模型 $s_\\theta(x)=-\\theta x$，$\\sigma=0.5$",
              xlabel="$\\theta$", ylabel="目标值")
    ax[0].legend(fontsize=10, loc="center left")

    sub = rng.choice(n, 2500, replace=False)
    ax[1].scatter(xt[sub], target[sub], s=3, color=NOISE, alpha=0.25,
                  label="单样本目标 $-\\epsilon/\\sigma$")
    order = np.argsort(xt[sub])
    ax[1].plot(xt[sub][order], true_score[sub][order], color=DARK, lw=2.2,
               label="边缘 score $\\nabla\\log p_\\sigma$")
    bins = np.linspace(-2.2, 2.2, 23)
    idx = np.digitize(xt, bins)
    centers = 0.5 * (bins[1:] + bins[:-1])
    means = [target[idx == i + 1].mean() for i in range(len(centers))]
    ax[1].plot(centers, means, "o", color=DATA, ms=4, label="目标在每个小区间内的平均")
    ax[1].set(title="带噪目标的条件平均就是边缘 score", xlabel="带噪样本 $x_u$",
              ylabel="回归目标", xlim=(-2.3, 2.3), ylim=(-7, 7))
    ax[1].legend(fontsize=10, loc="upper right")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"gap_dsm_ism": float(np.mean(np.array(dsm) - np.array(ism))),
            "gap_esm_ism": float(np.mean(np.array(esm) - np.array(ism))),
            "argmin": [float(thetas[int(np.argmin(v))]) for v in (esm, ism, dsm)]}


# ---------------------------------------------------------------- figure 3
def fig_tweedie(path):
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained", sharey=True)
    for a, sigma in zip(ax, [0.3, 0.7, 1.5]):
        n = 1500
        x0 = rng.choice([-1.0, 1.0], size=n)
        xt = x0 + sigma * rng.standard_normal(n)
        a.scatter(xt, x0 + 0.04 * rng.standard_normal(n), s=3, color=GREY, alpha=0.35,
                  label="样本对 $(x_u,x_0)$")
        u = np.linspace(-4.5, 4.5, 400)
        a.plot(u, np.tanh(u / sigma ** 2), color=NOISE, lw=2.4,
               label="后验均值 $\\mathbb{E}[x_0\\mid x_u]$")
        a.plot(u, u, color=DATA, lw=1, ls="--", label="不去噪：$x_0=x_u$")
        a.set(title=f"$\\sigma={sigma}$", xlabel="带噪样本 $x_u$", xlim=(-4.5, 4.5), ylim=(-1.6, 1.6))
    ax[0].set_ylabel("干净数据 $x_0\\in\\{-1,+1\\}$")
    ax[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("最优去噪器是后验均值：噪声小时贴近数据点，噪声大时在两个数据点之间取平均", fontsize=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def langevin(x, score_fn, delta, steps, rng, noise=True, record=False):
    path = [x.copy()]
    for _ in range(steps):
        x = x + delta * score_fn(x)
        if noise:
            x = x + np.sqrt(2 * delta) * rng.standard_normal(x.shape)
        if record:
            path.append(x.copy())
    return (x, np.stack(path)) if record else x


def fig_langevin(path):
    rng = np.random.default_rng(2)
    score_fn = lambda x: gmm_logp_and_score(x)[1]
    g, xx, yy, pts = grid(8.0)
    dens = np.exp(gmm_logp_and_score(pts)[0])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for a in ax:
        a.contour(xx, yy, dens, levels=6, colors=[DATA], linewidths=0.8, alpha=0.7)
        a.set(xlim=(-8, 8), ylim=(-8, 8), aspect="equal", xlabel="$x_1$")
    ax[0].set_ylabel("$x_2$")

    starts = np.array([[-7.0, 2.0], [6.5, -6.5], [-1.0, 7.0], [1.0, -7.5]])
    _, tr = langevin(starts.copy(), score_fn, 0.02, 600, rng, record=True)
    for i, c in enumerate([NOISE, GREEN, "#8a3fa0", DARK]):
        ax[0].plot(tr[:, i, 0], tr[:, i, 1], color=c, lw=0.6, alpha=0.9)
        ax[0].plot(*starts[i], "s", color=c, ms=7)
        ax[0].plot(*tr[-1, i], "o", color=c, ms=6, mec="white")
    ax[0].set_title("4 条 Langevin 轨迹（方块起点，圆点终点）\n先沿 score 漂移，再在峰附近随机游走")

    x0 = rng.uniform(-8, 8, size=(2000, 2))
    xn = langevin(x0.copy(), score_fn, 0.02, 1000, rng)
    xg = langevin(x0.copy(), score_fn, 0.02, 1000, rng, noise=False)
    ax[1].scatter(xn[:, 0], xn[:, 1], s=3, color=NOISE, alpha=0.5)
    ax[1].set_title("2000 条链的终点，带噪声项\n每个峰内部的形状与数据分布一致")
    ax[2].scatter(xg[:, 0], xg[:, 1], s=40, color=NOISE, alpha=0.5)
    ax[2].set_title("去掉噪声项：梯度上升\n所有点塌缩到两个峰顶")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    near_b = xn[xn.sum(-1) > 0]
    return {"frac_A_langevin": frac_near_a(xn), "std_in_mode_B": float(near_b.std(0).mean()),
            "std_no_noise": float(xg[xg.sum(-1) > 0].std(0).mean())}


# ---------------------------------------------------------------- figure 5
class ScoreNet(torch.nn.Module):
    """s_theta(x, sigma) = net(x, log sigma) / sigma, so net predicts -epsilon."""

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
            torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Linear(128, 2))

    def forward(self, x, sigma):
        return self.net(torch.cat([x / 4.0, torch.log(sigma)], -1)) / sigma


def train_score_net(sigmas, steps=4000, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ScoreNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    sigmas = torch.tensor(sigmas, dtype=torch.float32)
    for _ in range(steps):
        x0 = torch.tensor(sample_gmm(rng, 512)[0], dtype=torch.float32)
        sigma = sigmas[torch.randint(len(sigmas), (512, 1))]
        eps = torch.randn_like(x0)
        xt = x0 + sigma * eps
        loss = 0.5 * ((sigma * model(xt, sigma) + eps) ** 2).sum(-1).mean()   # sigma^2-weighted DSM
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model


def model_score(model, pts, sigma):
    with torch.no_grad():
        x = torch.tensor(pts.reshape(-1, 2), dtype=torch.float32)
        s = model(x, torch.full((len(x), 1), float(sigma)))
    return s.numpy().reshape(pts.shape)


def fig_low_density(path):
    levels = np.geomspace(10.0, 0.1, 10)
    single = train_score_net([0.1], seed=0)
    ncsn = train_score_net(levels, seed=0)
    g, xx, yy, pts = grid(8.0, 160)
    panels = [("只在 $\\sigma=0.1$ 训练的网络", single, 0.1),
              ("多尺度网络，取 $\\sigma=0.1$", ncsn, 0.1),
              ("多尺度网络，取 $\\sigma=1.29$", ncsn, levels[4]),
              ("多尺度网络，取 $\\sigma=10$", ncsn, 10.0)]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.9), layout="constrained")
    stats = {}
    for a, (title, model, sigma) in zip(ax, panels):
        logp, s_true = gmm_logp_and_score(pts, sigma)
        s_hat = model_score(model, pts, sigma)
        # error in units of 1/std of one perturbed component, comparable across sigma
        rel = np.sqrt(1 + sigma ** 2) * np.linalg.norm(s_hat - s_true, axis=-1)
        im = a.pcolormesh(xx, yy, np.clip(rel, 0, 2), cmap="magma_r", vmin=0, vmax=2, shading="auto")
        p = np.exp(logp)
        # contour enclosing 99% of the mass of p_sigma
        order = np.sort(p.ravel())[::-1]
        cum = np.cumsum(order) / order.sum()
        thr = order[np.searchsorted(cum, 0.99)]
        a.contour(xx, yy, p, levels=[thr], colors=["#1fa9c9"], linewidths=2)
        inside = p >= thr
        stats[title] = (float(rel[inside].mean()), float(rel[~inside].mean()))
        a.set(title=title, xlabel="$x_1$", aspect="equal", xlim=(-8, 8), ylim=(-8, 8))
    ax[0].set_ylabel("$x_2$")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    cb.set_label("score 误差 $\\sqrt{1+\\sigma^2}\\,\\Vert s_\\theta-\\nabla\\log p_\\sigma\\Vert$（截断到 2）")
    fig.suptitle("学到的 score 只在训练样本覆盖的区域准确；青色线内是该噪声水平下 99% 的带噪样本所在区域", fontsize=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return stats, ncsn, levels


# ---------------------------------------------------------------- figure 6
def annealed_langevin(x, score_fn, sigmas, delta_last, steps, rng):
    for sigma in sigmas:
        delta = delta_last * sigma ** 2 / sigmas[-1] ** 2   # delta_i = delta_L sigma_i^2 / sigma_L^2
        for _ in range(steps):
            x = x + delta * score_fn(x, sigma) + np.sqrt(2 * delta) * rng.standard_normal(x.shape)
    return x


def fig_annealed(path, ncsn, levels):
    rng = np.random.default_rng(3)
    n = 2000
    exact = sample_gmm(rng, n)[0]
    x0 = rng.uniform(-8, 8, size=(n, 2))
    plain = langevin(x0.copy(), lambda x: gmm_logp_and_score(x)[1], 0.02, 1000, rng)
    ann = annealed_langevin(x0.copy(), lambda x, s: gmm_logp_and_score(x, s)[1], levels, 1e-3, 100, rng)
    learned = annealed_langevin(x0.copy(), lambda x, s: model_score(ncsn, x, s), levels, 1e-3, 100, rng)
    sets = [("直接从分布采样（参照）", exact), ("Langevin，真实 score", plain),
            ("退火 Langevin，真实 score", ann), ("退火 Langevin，学到的 score", learned)]
    fig, ax = plt.subplots(1, 4, figsize=(17, 5.6), layout="constrained")
    out = {}
    for a, (title, x) in zip(ax, sets):
        f = frac_near_a(x)
        out[title] = f
        a.scatter(x[:, 0], x[:, 1], s=3, color=NOISE, alpha=0.5)
        a.set(title=f"{title}\n左下峰占比 {f:.1%}", xlabel="$x_1$", aspect="equal",
              xlim=(-8, 8), ylim=(-8, 8))
    ax[0].set_ylabel("$x_2$")
    fig.suptitle("目标分布左下峰权重 20%：单一噪声水平的 Langevin 把两个峰分成约一半一半，退火 Langevin 恢复正确比例",
                 fontsize=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    print("score zeros on diagonal:", fig_score_field(out / "book04-score-field.png"))
    print("objectives:", fig_objectives(out / "book04-objectives.png"))
    fig_tweedie(out / "book04-tweedie-denoiser.png")
    print("langevin:", fig_langevin(out / "book04-langevin.png"))
    stats, ncsn, levels = fig_low_density(out / "book04-low-density-error.png")
    print("mean score error (inside 99% region, outside):", stats)
    print("annealed:", fig_annealed(out / "book04-annealed-langevin.png", ncsn, levels))


if __name__ == "__main__":
    main()
