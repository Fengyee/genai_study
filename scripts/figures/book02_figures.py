"""Draw the figures used by docs/book/02-likelihood-models.md.

Every panel is either closed form or a fixed-seed CPU computation (the coupling
flow trains for a few seconds). Run from the repository root:

    .venv/bin/python scripts/figures/book02_figures.py --outdir docs/assets
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

DATA = "#1f5f99"
NOISE = "#da6a18"
DARK = "#222222"
GREY = "#9a9a9a"
GREEN = "#2a8a4a"
DPI = 160


# ---------------------------------------------------------------- 1. causal mask
def causal_jacobian(shift, D=6, V=5, d=16):
    """|d logits_i / d (one-hot of x_j)| for a one-layer causal attention model."""
    torch.manual_seed(0)
    emb = torch.nn.Linear(V + 1, d, bias=False)          # one-hot embedding, slot V = BOS
    attn = torch.nn.MultiheadAttention(d, 2, batch_first=True)
    out = torch.nn.Linear(d, V)
    mask = torch.triu(torch.ones(D, D, dtype=torch.bool), 1)
    onehot = torch.nn.functional.one_hot(torch.randint(V, (D,)), V + 1).double()
    for module in (emb, attn, out):
        module.double()

    def logits(tokens):                                   # tokens: [D, V+1]
        if shift:
            bos = torch.nn.functional.one_hot(torch.tensor([V]), V + 1).double()
            tokens = torch.cat([bos, tokens[:-1]], 0)
        h = emb(tokens)[None]
        return out(h + attn(h, h, h, attn_mask=mask)[0])[0]

    jac = torch.autograd.functional.jacobian(logits, onehot)   # [D, V, D, V+1]
    return jac.abs().sum((1, 3)).numpy()


def causal_mask(path):
    D = 6
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.9), layout="constrained")
    allowed = np.tril(np.ones((D, D)))
    panels = [
        (allowed, "因果掩码：第 i 行可以看哪些输入位置", "输入位置 j", "输出位置 i"),
        (causal_jacobian(False) > 1e-12, "只有掩码、输入不移位：\n输出 i 依赖 $x_i$ 本身（标签泄漏）", "被扰动的 token $x_j$", "预测 $x_i$ 的 logits"),
        (causal_jacobian(True) > 1e-12, "掩码 + 输入移位：\n输出 i 只依赖 $x_{<i}$", "被扰动的 token $x_j$", "预测 $x_i$ 的 logits"),
    ]
    ticks = [str(i) for i in range(1, D + 1)]
    for axis, (matrix, title, xlabel, ylabel) in zip(ax, panels):
        matrix = np.asarray(matrix, dtype=float)
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1.4)
        for i in range(D):
            for j in range(D):
                if matrix[i, j]:
                    leak = i == j and axis is ax[1]
                    axis.text(j, i, "漏" if leak else "●", ha="center", va="center",
                              color=NOISE if leak else "white", fontsize=13, fontweight="bold")
        axis.set_xticks(range(D), ticks)
        axis.set_yticks(range(D), ticks)
        axis.set_xticks(np.arange(-0.5, D), minor=True)
        axis.set_yticks(np.arange(-0.5, D), minor=True)
        axis.grid(which="minor", color="white", lw=1.5)
        axis.tick_params(which="minor", length=0)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- 2. ELBO gap and IWAE
X_OBS, VAR = 1.3, 0.49                      # z ~ N(0,1), x|z ~ N(z, VAR), observe x
POST_MEAN, POST_VAR = X_OBS / (1 + VAR), VAR / (1 + VAR)
LOG_PX = -0.5 * (math.log(2 * math.pi * (1 + VAR)) + X_OBS ** 2 / (1 + VAR))


def elbo_closed_form(m, s):
    rec = -0.5 * (math.log(2 * math.pi * VAR) + ((X_OBS - m) ** 2 + s ** 2) / VAR)
    kl = 0.5 * (s ** 2 + m ** 2 - 1 - 2 * np.log(s))
    return rec - kl


def normal_pdf(x, mean, std):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))


def iwae_bound(m, s, ks, reps=40000, seed=0):
    rng = np.random.default_rng(seed)
    z = m + s * rng.standard_normal((reps, max(ks)))
    log_w = (-0.5 * (math.log(2 * math.pi) + z ** 2)
             - 0.5 * (math.log(2 * math.pi * VAR) + (X_OBS - z) ** 2 / VAR)
             + 0.5 * (math.log(2 * math.pi * s ** 2) + ((z - m) / s) ** 2))
    values = []
    for k in ks:
        part = log_w[:, :k]
        peak = part.max(1, keepdims=True)
        values.append(float(np.mean(peak[:, 0] + np.log(np.mean(np.exp(part - peak), 1)))))
    return values


def elbo_gap(path):
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    post_std = math.sqrt(POST_VAR)
    m_q, s_q = 0.0, 1.0                                        # a deliberately poor q: the prior

    grid = np.linspace(-2.6, 3.4, 600)
    ax[0].plot(grid, normal_pdf(grid, 0, 1), color=GREY, lw=1.5, ls=":", label="先验 $p(z)$（也是这里的差 $q$）")
    ax[0].plot(grid, normal_pdf(grid, POST_MEAN, post_std), color=DATA, lw=2.2, label="真实后验 $p(z\\mid x)$")
    ax[0].plot(grid, normal_pdf(grid, 0.45, 0.75), color=NOISE, lw=2, ls="--", label="一个中等的 $q=\\mathcal{N}(0.45,0.75^2)$")
    ax[0].axvline(X_OBS, color=DARK, lw=1, ls="-.")
    ax[0].text(X_OBS + 0.08, 0.6, "观测\nx=1.3", fontsize=10)
    ax[0].set(title="哪些 z 可能生成了 x", xlabel="z", ylabel="密度", ylim=(0, 0.95))
    ax[0].legend(fontsize=9, loc="upper left")

    means = np.linspace(-1.2, 2.6, 400)
    for s, color, label in [(post_std, DATA, f"$s$={post_std:.2f}（后验标准差）"), (1.0, NOISE, "$s$=1.00")]:
        ax[1].plot(means, elbo_closed_form(means, s), color=color, lw=2, label="ELBO，" + label)
    ax[1].axhline(LOG_PX, color=DARK, lw=1.5, label=f"$\\log p(x)$={LOG_PX:.3f}")
    gap_m = 0.0
    low = elbo_closed_form(gap_m, post_std)
    ax[1].annotate("", xy=(gap_m, LOG_PX), xytext=(gap_m, low), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.6))
    ax[1].text(gap_m - 0.08, (LOG_PX + low) / 2, "差距 =\n$D_{KL}(q\\Vert p(z\\mid x))$", color=GREEN, fontsize=10, ha="right", va="center")
    ax[1].plot([POST_MEAN], [LOG_PX], "o", color=DATA, ms=7)
    ax[1].text(POST_MEAN + 0.08, LOG_PX + 0.12, "q = 后验\n差距为 0", fontsize=9.5, color=DATA, va="bottom")
    ax[1].set(title="ELBO 随 $q=\\mathcal{N}(m,s^2)$ 的均值变化", xlabel="q 的均值 m", ylabel="nat", ylim=(-6.5, -0.6))
    ax[1].legend(fontsize=9, loc="lower center")

    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    values = iwae_bound(m_q, s_q, ks)
    ax[2].semilogx(ks, values, "o-", color=NOISE, lw=2, label="$\\mathcal{L}_K$（q 取先验，4 万次重复的均值）")
    ax[2].axhline(LOG_PX, color=DARK, lw=1.5, label="$\\log p(x)$")
    ax[2].axhline(elbo_closed_form(m_q, s_q), color=GREY, lw=1.2, ls="--", label="ELBO = $\\mathcal{L}_1$（闭式）")
    ax[2].set(title="IWAE：同一个 q，多采几个 z 就更紧", xlabel="每个 x 的重要性样本数 K", ylabel="nat")
    ax[2].set_xticks(ks, [str(k) for k in ks])
    ax[2].minorticks_off()
    ax[2].legend(fontsize=9, loc="center right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return dict(log_px=LOG_PX, elbo_prior_q=float(elbo_closed_form(m_q, s_q)), iwae=dict(zip(ks, values)))


# ---------------------------------------------------------------- 3. reparameterization
def reparam_variance(path):
    rng = np.random.default_rng(0)
    mu, sigma, n = 1.0, 1.0, 200000
    eps = rng.standard_normal(n)
    z = mu + sigma * eps
    path_grad = 2 * z                                   # d/dmu f(mu + sigma eps), f = z^2
    score_grad = z ** 2 * (z - mu) / sigma ** 2         # f(z) d/dmu log q(z)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
    bins = np.linspace(-25, 35, 121)
    ax[0].hist(score_grad, bins, density=True, color=GREY, alpha=0.8,
               label=f"score-function 估计：标准差 {score_grad.std():.1f}")
    ax[0].hist(path_grad, bins, density=True, color=DATA, alpha=0.8,
               label=f"重参数化估计：标准差 {path_grad.std():.1f}")
    ax[0].axvline(2 * mu, color=NOISE, lw=2, label="真值 $2\\mu=2$")
    ax[0].set(title="单样本梯度估计的分布（两者均值都是 2）", xlabel="$\\partial/\\partial\\mu$ 的单样本估计", ylabel="密度")
    ax[0].legend(fontsize=9.5)

    dims = np.array([1, 4, 16, 64, 256, 1024])
    path_std, score_std = [], []
    for d in dims:
        e = rng.standard_normal((20000, d))
        zz = mu + sigma * e
        f = (zz ** 2).sum(1)
        path_std.append((2 * zz[:, 0]).std())
        score_std.append((f * e[:, 0] / sigma).std())
    ax[1].loglog(dims, score_std, "o-", color=GREY, lw=2, label="score-function")
    ax[1].loglog(dims, path_std, "o-", color=DATA, lw=2, label="重参数化")
    ax[1].set(title="潜变量维数升高时的估计标准差", xlabel="潜变量维数 d（$f(z)=\\Vert z\\Vert^2$，对 $\\mu_1$ 求导）", ylabel="单样本估计的标准差")
    ax[1].set_xticks(dims, [str(d) for d in dims])
    ax[1].minorticks_off()
    ax[1].legend(fontsize=10)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return dict(path_std=float(path_grad.std()), score_std=float(score_grad.std()),
                score_std_by_dim=dict(zip(dims.tolist(), map(float, score_std))))


# ---------------------------------------------------------------- 4. coupling flow
class Coupling(torch.nn.Module):
    """Affine coupling on 2-D inputs, written in the data -> latent direction."""

    def __init__(self, keep):
        super().__init__()
        self.keep = keep                                   # index of the coordinate left unchanged
        self.net = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 2))

    def st(self, a):
        s, t = self.net(a).chunk(2, 1)
        return torch.tanh(s), t

    def forward(self, x):                                  # returns y and log|det dy/dx|
        a, b = x[:, [self.keep]], x[:, [1 - self.keep]]
        s, t = self.st(a)
        y = torch.cat([a, b * s.exp() + t], 1)
        return (y if self.keep == 0 else y.flip(1)), s[:, 0]

    def inverse(self, y):
        a, b = y[:, [self.keep]], y[:, [1 - self.keep]]
        s, t = self.st(a)
        x = torch.cat([a, (b - t) * (-s).exp()], 1)
        return x if self.keep == 0 else x.flip(1)


def two_moons(n, generator):
    angle = math.pi * torch.rand(n, generator=generator)
    upper = torch.rand(n, generator=generator) < 0.5
    x = torch.where(upper, torch.cos(angle), 1 - torch.cos(angle))
    y = torch.where(upper, torch.sin(angle) - 0.25, 0.25 - torch.sin(angle))
    points = torch.stack([x - 0.5, y], 1) + 0.07 * torch.randn(n, 2, generator=generator)
    return points * 1.5


def train_flow(layers=6, steps=2500):
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    flow = torch.nn.ModuleList([Coupling(k % 2) for k in range(layers)])
    opt = torch.optim.Adam(flow.parameters(), lr=2e-3)
    for _ in range(steps):
        h, logdet = two_moons(512, generator), 0.0
        for layer in flow:                                 # data -> latent
            h, ld = layer(h)
            logdet = logdet + ld
        log_p = -0.5 * (h ** 2).sum(1) - math.log(2 * math.pi) + logdet
        opt.zero_grad()
        (-log_p.mean()).backward()
        opt.step()
    return flow, generator, float(-log_p.mean())


def coupling_flow(path):
    flow, generator, nll = train_flow()
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9), layout="constrained")
    with torch.no_grad():
        z = torch.randn(3000, 2, generator=generator)
        colour = torch.atan2(z[:, 1], z[:, 0]).numpy()
        states = [z]
        for layer in reversed(flow):                       # latent -> data: undo layers last to first
            states.append(layer.inverse(states[-1]))
        titles = ["$z\\sim\\mathcal{N}(0,I)$", "逆向经过 2 层", "逆向经过 4 层", "逆向经过 6 层：样本 x"]
        for axis, index, title in zip(ax, [0, 2, 4, 6], titles):
            points = states[index].numpy()
            axis.scatter(points[:, 0], points[:, 1], c=colour, cmap="twilight", s=3)
            axis.set(title=title, xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), aspect="equal")
        side = np.linspace(-3.4, 3.4, 220)
        grid = torch.tensor(np.stack(np.meshgrid(side, side), -1).reshape(-1, 2), dtype=torch.float32)
        h, logdet = grid, 0.0
        for layer in flow:
            h, ld = layer(h)
            logdet = logdet + ld
        log_p = (-0.5 * (h ** 2).sum(1) - math.log(2 * math.pi) + logdet).reshape(220, 220).numpy()
        ax[4].imshow(np.exp(log_p), extent=(-3.4, 3.4, -3.4, 3.4), origin="lower", cmap="Blues")
        data = two_moons(400, generator).numpy()
        ax[4].scatter(data[:, 0], data[:, 1], s=2, color=NOISE, alpha=0.6)
        ax[4].set(title="精确密度 $p_\\theta(x)$（底色）与数据（橙点）", xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), aspect="equal")
        mass = float(np.exp(log_p).sum() * (side[1] - side[0]) ** 2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return dict(final_nll=nll, density_mass_on_grid=mass)


# ---------------------------------------------------------------- 5. dequantization
def dequantization(path):
    pmf = np.array([0.02, 0.08, 0.2, 0.3, 0.22, 0.1, 0.06, 0.02])
    values = np.arange(8)
    entropy = -np.sum(pmf * np.log(pmf))
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.1), layout="constrained")

    grid = np.linspace(-0.6, 8.6, 4000)
    for width, color in [(0.2, GREY), (0.05, NOISE)]:
        density = sum(p * normal_pdf(grid, v, width) for p, v in zip(pmf, values))
        ax[0].plot(grid, density, color=color, lw=1.6, label=f"尖峰宽度 s={width}")
    ax[0].plot(values, np.zeros(8), "|", color=DARK, ms=14, mew=2, label="数据只落在整数上")
    ax[0].set(title="直接在整数上拟合连续密度：峰越窄似然越高", xlabel="像素值", ylabel="密度")
    ax[0].legend(fontsize=9.5)

    edges = np.arange(9)
    ax[1].stairs(pmf, edges, color=DATA, lw=2, fill=True, alpha=0.25)
    ax[1].stairs(pmf, edges, color=DATA, lw=2, label="去量化数据 $x+u$ 的密度（每格高度 = $P(x)$）")
    smooth = sum(p * normal_pdf(grid, v + 0.5, 0.45) for p, v in zip(pmf, values))
    ax[1].plot(grid, smooth, color=NOISE, lw=2, label="一个连续模型 $p_\\theta$")
    cell = (grid >= 3) & (grid <= 4)
    ax[1].fill_between(grid[cell], smooth[cell], color=NOISE, alpha=0.35)
    ax[1].annotate("阴影面积 = 模型给\n像素值 3 的离散概率", xy=(3.5, 0.12), xytext=(5.2, 0.31), fontsize=10,
                   arrowprops=dict(arrowstyle="->", color=DARK))
    ax[1].set(title="加 $u\\sim U[0,1)$ 后：单位格子里的积分是离散概率", xlabel="像素值", ylabel="密度", ylim=(0, 0.42))
    ax[1].legend(fontsize=9, loc="upper left")

    widths = np.logspace(-2.5, 0, 40)
    raw, deq = [], []
    u = (np.arange(400) + 0.5) / 400
    for s in widths:
        def log_model(y, shift):
            terms = np.stack([np.log(p) - 0.5 * ((y - v - shift) / s) ** 2 for p, v in zip(pmf, values)])
            peak = terms.max(0)
            return peak + np.log(np.exp(terms - peak).sum(0)) - np.log(s * math.sqrt(2 * math.pi))
        raw.append(np.sum(pmf * log_model(values.astype(float), 0.0)))
        deq.append(np.sum(pmf * np.array([log_model(v + u, 0.5).mean() for v in values])))
    ax[2].semilogx(widths, raw, color=NOISE, lw=2, label="原始整数数据：$s\\to0$ 时发散")
    ax[2].semilogx(widths, deq, color=DATA, lw=2, label="去量化数据")
    ax[2].axhline(-entropy, color=DARK, lw=1.2, ls="--", label=f"上限 $-H(P)$={-entropy:.2f} nat")
    ax[2].set(title="平均对数似然随模型峰宽 s 的变化", xlabel="混合高斯模型的峰宽 s", ylabel="平均 log 密度（nat）", ylim=(-4, 3))
    ax[2].legend(fontsize=9.5, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return dict(neg_entropy=float(-entropy), best_dequantized=float(max(deq)))


# ---------------------------------------------------------------- 6. continuous flow
def cnf_divergence(path):
    def v(x):                                              # 1-D field with regions of both signs of divergence
        return np.sin(x)

    def dv(x):
        return np.cos(x)

    steps = 2000
    h = 1.0 / steps
    x0 = np.linspace(-3.0, 3.0, 25)
    xs, logdens = [x0.copy()], [-0.5 * x0 ** 2 - 0.5 * math.log(2 * math.pi)]
    x, lp = x0.copy(), logdens[0].copy()
    for _ in range(steps):                                 # midpoint rule on the augmented state
        mid = x + 0.5 * h * v(x)
        lp = lp - h * dv(mid)
        x = x + h * v(mid)
        xs.append(x.copy())
        logdens.append(lp.copy())
    xs, logdens = np.array(xs), np.array(logdens)
    times = np.linspace(0, 1, steps + 1)

    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    tt, xx = np.meshgrid(np.linspace(0, 1, 50), np.linspace(-3.6, 3.6, 200))
    ax[0].pcolormesh(tt, xx, dv(xx), cmap="RdBu_r", vmin=-1.6, vmax=1.6, alpha=0.55, shading="auto")
    for k in range(len(x0)):
        ax[0].plot(times, xs[:, k], color=DARK, lw=0.9)
    ax[0].text(0.5, 0.0, "散度 > 0：轨迹散开", ha="center", va="center", fontsize=10.5,
               bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax[0].text(0.5, 3.15, "散度 < 0：轨迹收拢", ha="center", va="center", fontsize=10.5,
               bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax[0].set(title="轨迹 $\\dot x=\\sin x$；底色是散度 $\\cos x$", xlabel="t", ylabel="x", ylim=(-3.6, 3.6))

    for k, color in [(12, NOISE), (16, GREEN), (22, DATA)]:
        ax[1].plot(times, logdens[:, k], color=color, lw=2, label=f"$x_0$={x0[k]:.2f}")
    ax[1].set(title="沿轨迹的 $\\log p_t(x_t)$：按 $-\\nabla\\cdot v$ 变化", xlabel="t", ylabel="nat")
    ax[1].legend(fontsize=9.5)

    rng = np.random.default_rng(0)
    particles = rng.standard_normal(400000)
    for _ in range(200):
        mid = particles + 0.5 * 0.005 * v(particles)
        particles = particles + 0.005 * v(mid)
    dense0 = np.linspace(-4.5, 4.5, 1201)
    xd, lpd = dense0.copy(), -0.5 * dense0 ** 2 - 0.5 * math.log(2 * math.pi)
    for _ in range(steps):
        mid = xd + 0.5 * h * v(xd)
        lpd = lpd - h * dv(mid)
        xd = xd + h * v(mid)
    ax[2].hist(particles, bins=160, range=(-3.6, 3.6), density=True, color=GREY, alpha=0.7, label="40 万个粒子在 t=1 的直方图")
    ax[2].plot(xd, np.exp(lpd), color=DATA, lw=2, label="$p_1$：积分 $-\\nabla\\cdot v$ 得到")
    ax[2].plot(dense0, np.exp(-0.5 * dense0 ** 2) / math.sqrt(2 * math.pi), color=NOISE, lw=1.5, ls="--", label="$p_0=\\mathcal{N}(0,1)$")
    ax[2].set(title="终点密度：公式与粒子直方图一致", xlabel="x", ylabel="密度", xlim=(-3.6, 3.6), ylim=(0, 0.6))
    ax[2].legend(fontsize=9.5, loc="upper center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return dict(mass_p1=float(np.trapezoid(np.exp(lpd), xd)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    causal_mask(args.outdir / "book02-causal-mask.png")
    print("elbo", elbo_gap(args.outdir / "book02-elbo-gap.png"))
    print("reparam", reparam_variance(args.outdir / "book02-reparam-variance.png"))
    print("flow", coupling_flow(args.outdir / "book02-coupling-flow.png"))
    print("dequant", dequantization(args.outdir / "book02-dequantization.png"))
    print("cnf", cnf_divergence(args.outdir / "book02-cnf-divergence.png"))


if __name__ == "__main__":
    main()
