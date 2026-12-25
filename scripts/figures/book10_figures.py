"""Draw the figures of docs/book/10-conditioning-guidance.md and print the numbers quoted there.

Everything is closed-form or fixed-seed sampling with exact scores, except the last
figure, which trains a tiny zero-initialized control branch (about 2 seconds on CPU).
Run from the repository root:

    .venv/bin/python scripts/figures/book10_figures.py --outdir docs/assets
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).parent))
import book10_toy as T  # noqa: E402

CJK_FONTS = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC", "Noto Sans CJK JP"]
installed = {f.name for f in font_manager.fontManager.ttflist}
# Name the font itself: labels that mix Chinese and math use only one font, without fallback.
plt.rcParams["font.family"] = next((f for f in CJK_FONTS if f in installed), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False

C_COND = "#1f5f99"
C_OTHER = "#b9b9b9"
C_SHARP = "#8e44ad"
C_ODE = "#da6a18"
C_SDE = "#2a9d5c"
C_REF = "#8a8a8a"
DPI = 160
LIM = (-2.6, 2.6)
N = 20000


def grid(n=261):
    g = np.linspace(LIM[0], LIM[1], n)
    X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    return g, X


def contours(a, mask=T.COND, color=C_COND, lw=1.0):
    g, X = grid()
    p = np.exp(T.log_density(X, mask)).reshape(len(g), len(g))
    a.contour(g, g, p, levels=p.max() * np.array([0.05, 0.3, 0.7]), colors=color, linewidths=lw)


def frame(a, title):
    a.set_xlim(*LIM)
    a.set_ylim(*LIM)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    a.set_title(title, fontsize=11)


def major_stats(x):
    d = ((x[:, None, :] - T.MU[T.COND]) ** 2).sum(-1)
    maj = d.argmin(1) == 0
    return x[maj].mean(0), x[maj].std(0).mean()


def sweep(path):
    """Guided ODE samples for several w on top of the true conditional density."""
    ws = [0, 1, 2, 4, 8]
    fig, ax = plt.subplots(1, 5, figsize=(15.5, 4.1), layout="constrained")
    rng = np.random.default_rng(1)
    other = T.MU[~T.COND][rng.choice(2, 1500, p=T.PRIOR[~T.COND] / T.PRIOR[~T.COND].sum())]
    other = other + rng.standard_normal(other.shape) * np.repeat(
        T.STD[~T.COND][:, None], 1, 1)[((other[:, None, :] - T.MU[~T.COND]) ** 2).sum(-1).argmin(1)]
    print("sweep: w, minor fraction, major mean, major std")
    for a, w in zip(ax, ws):
        x = T.sample(N, w, seed=0)
        a.scatter(*other.T, s=2, color=C_OTHER, alpha=0.5, rasterized=True)
        a.scatter(*x[:2500].T, s=2, color=C_ODE, alpha=0.5, rasterized=True)
        contours(a)
        f = T.minor_fraction(x)
        m, s = major_stats(x)
        print(f"  {w}: {f:.3f}  {m.round(3)}  {s:.3f}")
        frame(a, f"w = {w}\n小模式占比 {f:.2f}" if w else "w = 0（无条件）")
    h = [plt.Line2D([], [], color=C_COND, lw=1.2, label="真实条件密度 $p(x_0|c)$ 等高线"),
         plt.Line2D([], [], marker="o", ls="", color=C_ODE, ms=4, label="引导 ODE 的样本"),
         plt.Line2D([], [], marker="o", ls="", color=C_OTHER, ms=4, label="另一类的数据")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def sharpened(path, w=3):
    """True conditional vs sharpened product vs what guided ODE / SDE actually sample."""
    g, X = grid()
    n = len(g)
    lp = T.log_density(X, T.COND, w) + T.log_density(X, T.ALL, 1 - w)
    ps = np.exp(lp - lp.max())
    ps /= ps.sum()
    rng = np.random.default_rng(0)
    xs = X[rng.choice(len(X), 200000, p=ps)]
    pc = np.exp(T.log_density(X, T.COND))
    xo = T.sample(N, w, seed=0)
    xe = T.sample(N, w, eta=1.0, seed=0)
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 4.4), layout="constrained")
    bins = np.linspace(LIM[0], LIM[1], 131)
    panels = [("真实条件分布 $p(x_0|c)$", pc.reshape(n, n), 0.40, None),
              (f"锐化分布 $p(x_0|c)^{w}p(x_0)^{{{1 - w}}}$", ps.reshape(n, n), T.minor_fraction(xs), xs),
              (f"引导 ODE 的样本（w={w}）", None, T.minor_fraction(xo), xo),
              (f"引导 SDE 的样本（w={w}）", None, T.minor_fraction(xe), xe)]
    print(f"sharpened (w={w}): name, minor fraction, major-mode mean, major-mode std")
    for a, (title, dens, frac, xx) in zip(ax, panels):
        if dens is not None:
            a.imshow(dens, extent=[*LIM, *LIM], origin="lower", cmap="Blues")
        else:
            hh, _, _ = np.histogram2d(xx[:, 1], xx[:, 0], bins=[bins, bins])
            a.imshow(hh, extent=[*LIM, *LIM], origin="lower", cmap="Oranges")
        contours(a, color="#444444", lw=0.7)
        frame(a, f"{title}\n小模式占比 {frac:.2f}")
        if xx is not None:
            m, s = major_stats(xx)
            print(f"  {title}: {frac:.3f} {m.round(3)} {s:.3f}")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def gaussian(path, r=0.5, mu=1.0):
    """1-D Gaussian pair: three different answers in closed form."""
    fig, ax = plt.subplots(1, 3, figsize=(14.0, 4.0), layout="constrained")
    pdf = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    x = np.linspace(-2.5, 2.6, 1500)
    a = ax[0]
    q3 = T.gaussian_three_answers(3, r, mu)
    a.plot(x, pdf(x, 0, 1), color=C_REF, ls="--", label="无条件 $p(x_0)=\\mathcal{N}(0,1)$")
    a.plot(x, pdf(x, *q3["cond"]), color=C_COND, lw=2, label="条件 $p(x_0|c)=\\mathcal{N}(1,0.5^2)$")
    a.plot(x, pdf(x, *q3["sharp"]), color=C_SHARP, lw=2, label="锐化分布 $p(x_0|c)^3p(x_0)^{-2}$")
    a.plot(x, pdf(x, *q3["sde"]), color=C_SDE, lw=2, label="引导 SDE 的输出")
    a.plot(x, pdf(x, *q3["ode"]), color=C_ODE, lw=2, label="引导 ODE 的输出")
    a.set_ylim(0, 3.4)
    a.set_xlabel("$x_0$")
    a.set_title("w = 3 时的五个分布", fontsize=11)
    ws = np.linspace(1, 8, 57)
    res = [T.gaussian_three_answers(w, r, mu, n=20001) for w in ws]
    for a, idx, name in [(ax[1], 1, "标准差"), (ax[2], 0, "均值")]:
        a.plot(ws, [q["cond"][idx] for q in res], color=C_COND, lw=2)
        a.plot(ws, [q["sharp"][idx] for q in res], color=C_SHARP, lw=2)
        a.plot(ws, [q["sde"][idx] for q in res], color=C_SDE, lw=2)
        a.plot(ws, [q["ode"][idx] for q in res], color=C_ODE, lw=2)
        a.set_xlabel("引导强度 w")
        a.set_title(f"终点分布的{name}", fontsize=11)
        a.grid(alpha=0.25)
    ax[1].set_yscale("log")
    ax[1].text(5.2, 0.5 ** 5.2 * 1.6, "$r^{\\,w}$", color=C_ODE, fontsize=12)
    ax[1].text(5.6, 0.29, "$(w/r^2+1-w)^{-1/2}$", color=C_SHARP, fontsize=11)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("gaussian r=0.5 mu=1: w -> cond / sharp / ode / sde (mean, std)")
    for w in (1, 2, 3, 5, 8):
        q = T.gaussian_three_answers(w, r, mu)
        print(f"  {w}: " + "  ".join(f"{k}=({m:.4f},{s:.4f})" for k, (m, s) in q.items()))


def overshoot(path):
    """x_0-prediction leaves the data range early in sampling when w is large."""
    ws = [1, 2, 4, 8]
    colors = ["#1f5f99", "#2a9d5c", "#da6a18", "#b03a2e"]
    rng = np.random.default_rng(0)
    k = rng.choice(4, 200000, p=T.PRIOR)
    data = T.MU[k] + rng.standard_normal((200000, 2)) * T.STD[k][:, None]
    bound = np.quantile(np.abs(data).max(1), 0.999)
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.3), layout="constrained")

    a = ax[0]
    m_c = (T.MU[T.COND] * (T.PRIOR[T.COND] / T.PRIOR[T.COND].sum())[:, None]).sum(0)
    m_u = (T.MU * T.PRIOR[:, None]).sum(0)
    a.scatter(*data[:4000].T, s=2, color=C_OTHER, alpha=0.5, rasterized=True)
    a.add_patch(plt.Rectangle((-bound, -bound), 2 * bound, 2 * bound, fill=False, ls="--", color=C_REF))
    a.plot(*m_u, "o", color="k", ms=7)
    a.annotate("$\\mathbb{E}[x_0]$", m_u, xytext=(m_u[0] + 0.12, m_u[1] - 0.42), fontsize=11)
    for w, col in zip(ws, colors):
        p = m_u + w * (m_c - m_u)
        a.plot(*p, "o", color=col, ms=8)
        a.annotate(f"w={w}", p, xytext=(p[0] - 0.25, p[1] + 0.22), color=col, fontsize=10)
    far = m_u + ws[-1] * (m_c - m_u)
    a.plot([m_u[0], far[0]], [m_u[1], far[1]], color=C_REF, lw=1, zorder=0)
    a.set_xlim(-6.6, 2.8)
    a.set_ylim(-2.6, 2.6)
    a.set_aspect("equal")
    a.set_title("u = 1（纯噪声）处的 $\\hat x_0^{\\,w}=\\mathbb{E}[x_0]+w\\,(\\mathbb{E}[x_0|c]-\\mathbb{E}[x_0])$", fontsize=10.5)

    g, X = grid()
    pc = np.sort(np.exp(T.log_density(X, T.COND)))[::-1]
    hdr = pc[np.searchsorted(np.cumsum(pc) / pc.sum(), 0.999)]
    print(f"overshoot: data bound (99.9% of max-abs coordinate) = {bound:.3f}")
    us = np.linspace(1.0, 0.0, 401)[:-1]
    for w, col in zip(ws, colors):
        out, gap = [], []

        def rec(u, x, x0, xc, xu):
            out.append(np.quantile(np.abs(x0).max(1), 0.95))
            gap.append(np.linalg.norm(xc - xu, axis=1).mean())

        xf = T.sample(5000, w, seed=0, record=rec)
        ax[1].plot(us, out, color=col, lw=2, label=f"w = {w}")
        ax[2].plot(us, gap, color=col, lw=2)
        print(f"  w={w}: q95 max-abs x0hat at u=1,0.9,0.7,0.5: {out[0]:.2f} {out[40]:.2f} {out[120]:.2f} {out[200]:.2f}, "
              f"final outside 99.9% HDR of p(x0|c): {(np.exp(T.log_density(xf, T.COND)) < hdr).mean():.3f}, "
              f"gap at u=1,0.5,0.1: {gap[0]:.3f} {gap[200]:.3f} {gap[360]:.3f}")
    for a in ax[1:]:
        a.set_xlim(1, 0)
        a.set_xlabel("扩散时间 u（采样从左到右）")
        a.grid(alpha=0.25)
    ax[1].axhline(bound, color=C_REF, ls="--", lw=1)
    ax[1].text(0.62, bound + 0.12, "数据范围", color=C_REF, fontsize=10)
    ax[1].set_title("$\\hat x_0^{\\,w}$ 最大坐标绝对值的 95% 分位数", fontsize=11)
    ax[2].set_title("两个预测之差 $\\Vert\\hat x_0^{c}-\\hat x_0^{\\varnothing}\\Vert$ 的均值", fontsize=11)
    ax[1].legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def remedies(path, w=4, blur=0.25, blur_bad=0.6):
    """Imperfect model: plain sampling, CFG, CFG on an interval, autoguidance."""
    runs = [("不引导（w = 1）", dict(w=1)),
            (f"CFG，全程 w = {w}", dict(w=w)),
            (f"CFG，只在 u ≤ 0.5 引导", dict(w=w, interval=(0.0, 0.5))),
            (f"autoguidance，w = {w}", dict(w=w, blur_bad=blur_bad))]
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 4.4), layout="constrained")
    g, X = grid()
    pc = np.exp(T.log_density(X, T.COND))
    level = np.sort(pc)[::-1]
    thr = level[np.searchsorted(np.cumsum(level) / level.sum(), 0.99)]   # 99% highest-density region
    print(f"remedies (model blur {blur}, bad-model blur {blur_bad}): minor fraction, outside-99%-region fraction")
    for a, (title, kw) in zip(ax, runs):
        x = T.sample(N, seed=0, blur=blur, **kw)
        outside = float((np.exp(T.log_density(x, T.COND)) < thr).mean())
        f = T.minor_fraction(x)
        a.scatter(*x[:3000].T, s=2, color=C_ODE, alpha=0.45, rasterized=True)
        contours(a)
        frame(a, f"{title}\n小模式占比 {f:.2f}，离群 {outside:.1%}")
        print(f"  {title}: {f:.3f} {outside:.4f}")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def zero_init(path):
    """Zero-initialized control branch: output unchanged at step 0, gradients still flow."""
    import torch
    from torch import nn

    def run(zero, steps=600, seed=0):
        torch.manual_seed(0)
        F = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 8))       # pretrained block
        for p in F.parameters():
            p.requires_grad_(False)
        torch.manual_seed(seed + 1)
        Fc = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 8))      # trainable copy
        Fc.load_state_dict(F.state_dict())
        z1, z2 = nn.Linear(8, 8), nn.Linear(8, 8)                              # the two connections
        if zero:
            for z in (z1, z2):
                nn.init.zeros_(z.weight)
                nn.init.zeros_(z.bias)
        params = [*Fc.parameters(), *z1.parameters(), *z2.parameters()]
        opt = torch.optim.Adam(params, lr=1e-3)
        G = torch.randn(8, 8, generator=torch.Generator().manual_seed(5)) * 0.06
        hist = []
        gen = torch.Generator().manual_seed(7)
        for _ in range(steps):
            x, c = torch.randn(256, 8, generator=gen), torch.randn(256, 8, generator=gen)
            target = F(x) + torch.tanh(c @ G)              # new task = old output + effect of c
            y = F(x) + z2(Fc(x + z1(c)))
            loss = ((y - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            gn = lambda ps: float(torch.sqrt(sum((p.grad**2).sum() for p in ps)))
            hist.append((loss.item(), gn(z2.parameters()), gn(Fc.parameters()), gn(z1.parameters()),
                         float(((y - F(x)) ** 2).mean())))
            opt.step()
        return np.array(hist)

    hz, hr = run(True), run(False)
    print("zero_init: step, loss, |g z2|, |g copy|, |g z1|, change of output")
    for s in (0, 1, 2, 10):
        print("  zero ", s, hz[s].round(5))
    print("  gauss", 0, hr[0].round(5), " loss at end:", hz[-1, 0].round(5), hr[-1, 0].round(5))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0), layout="constrained")
    a = ax[0]
    a.plot(hz[:150, 0], color=C_COND, lw=2, label="零初始化连接")
    a.plot(hr[:150, 0], color=C_ODE, lw=2, label="默认随机初始化连接")
    a.axhline(hz[0, 0], color=C_REF, ls="--", lw=1)
    a.text(60, hz[0, 0] * 1.06, "预训练模型自身的损失", color=C_REF, fontsize=10)
    a.set_yscale("log")
    a.set_xlabel("训练步")
    a.set_title("新任务上的损失", fontsize=11)
    a.legend(frameon=False)
    a.grid(alpha=0.25)
    a = ax[1]
    k = np.arange(12)
    a.plot(k, hz[:12, 1], "o-", color=C_COND, label="输出侧连接 $\\Theta_{z2}$ 的梯度范数")
    a.plot(k, hz[:12, 2], "s-", color=C_ODE, label="可训练副本 $\\Theta_c$ 的梯度范数")
    a.plot(k, hz[:12, 3], "^-", color=C_SDE, label="输入侧连接 $\\Theta_{z1}$ 的梯度范数")
    a.set_xlabel("训练步")
    a.set_yscale("symlog", linthresh=1e-5)
    a.set_ylim(-2e-6, 0.3)
    a.set_title("零初始化时前 12 步的梯度范数（第 0 步两条线恰为 0）", fontsize=11)
    a.legend(frameon=False, loc="upper right")
    a.grid(alpha=0.25)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    sweep(out / "book10-guidance-sweep.png")
    sharpened(out / "book10-sharpened-vs-sampled.png")
    gaussian(out / "book10-gaussian-closed-form.png")
    overshoot(out / "book10-x0-overshoot.png")
    remedies(out / "book10-interval-autoguidance.png")
    zero_init(out / "book10-zero-init.png")


if __name__ == "__main__":
    main()
