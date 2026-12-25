"""Feed-forward reconstruction toys for docs/book/22-multiview-reconstruction.md.

1. Amortised versus per-scene reconstruction of a random texture on a ring (linear renderer).
2. Regressed versus sampled depth of one Gaussian primitive (pixelSplat's local-minimum argument).
3. Least-squares triangulation: from view inconsistency to 3D error.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book22_recon.py --outdir docs/assets
"""
import argparse

import numpy as np
import torch
from book22_common import BLUE, DPI, GRAY, GREEN, ORANGE, look_at, plt, project

# ---------- 1. amortised reconstruction ----------
H = 12                                              # harmonics; theta has 24 entries
SIG = np.tile(1 / np.arange(1, H + 1) ** 1.5, 2)
SIG = SIG / np.sqrt((SIG**2).sum() / 2)             # prior std of each entry, unit variance texture
NOISE = 0.05


def render(deg):                                    # rows: the linear renderer R(theta, angle)
    a = np.deg2rad(np.atleast_1d(deg))[:, None] * np.arange(1, H + 1)
    return np.concatenate([np.cos(a), np.sin(a)], 1)


def view_angles(n_views):                           # each view: 9 samples across 120 degrees
    return (np.arange(n_views)[:, None] * 360 / n_views + np.linspace(-60, 60, 9)).reshape(-1)


def train_amortised(A, steps=4000, batch=256):
    """Learn a linear reconstructor F by rendering random novel angles. No theta labels in the loss."""
    torch.manual_seed(0)
    At, sig = torch.tensor(A), torch.tensor(SIG)
    F = torch.zeros(2 * H, len(A), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([F], 2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        theta = torch.randn(batch, 2 * H, dtype=torch.float64) * sig
        x_in = theta @ At.T + NOISE * torch.randn(batch, len(A), dtype=torch.float64)
        novel = torch.tensor(render(np.random.default_rng(_).uniform(0, 360, 32)))
        loss = ((x_in @ F.T - theta) @ novel.T).pow(2).mean()        # compare rendered novel views
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
    return F.detach().numpy()


def amortised_figure(path):
    rng = np.random.default_rng(3)
    theta = rng.standard_normal((4000, 2 * H)) * SIG
    grid = np.linspace(-180, 180, 361)
    G = render(grid)
    err = {"逐场景优化（最小范数）": [], "摊销网络（渲染损失训练）": [], "后验均值（闭式）": []}
    for n in (1, 2, 3, 4, 6):
        A = render(view_angles(n))
        y = theta @ A.T + NOISE * rng.standard_normal((len(theta), len(A)))
        S = np.diag(SIG**2)
        bayes = S @ A.T @ np.linalg.inv(A @ S @ A.T + NOISE**2 * np.eye(len(A)))
        # Per-scene fit: gradient descent from zero, stopped by a truncated pseudo-inverse.
        maps = [np.linalg.pinv(A, rcond=0.05), train_amortised(A), bayes]
        for k, M in zip(err, maps):
            err[k].append(np.sqrt((((y @ M.T - theta) @ G.T)**2).mean()))
        if n == 1:
            keep = (y, maps, A, S)
    for k, e in err.items():
        print(k, np.round(e, 3))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
    y, maps, A, S = keep
    i, a = 5, ax[0]
    post = S - maps[2] @ A @ S
    L = np.linalg.cholesky(post + 1e-10 * np.eye(2 * H))
    for j in range(6):
        s = maps[2] @ y[i] + L @ rng.standard_normal(2 * H)
        a.plot(grid, G @ s, color=GRAY, lw=0.8, alpha=0.7, label="后验样本（生成）" if j == 0 else None)
    a.plot(grid, G @ theta[i], color="k", lw=1.6, label="真值")
    a.plot(grid, G @ maps[0] @ y[i], color=ORANGE, lw=1.8, ls="--", label="逐场景优化")
    a.plot(grid, G @ maps[1] @ y[i], color=BLUE, lw=2.4, label="摊销网络")
    a.axvspan(-60, 60, color=GREEN, alpha=0.12, lw=0)
    a.text(0, -2.75, "输入视角看到的弧", color=GREEN, ha="center")
    a.set(xlabel="物体表面角度（度）", ylabel="纹理值", ylim=(-3, 3), title="只给一个视角：背面怎么补")
    a.legend(frameon=False, fontsize=9, ncols=2, loc="upper center")
    for (k, e), c, m, ls in zip(err.items(), [ORANGE, BLUE, "k"], "os^", ["-", "-", ":"]):
        ax[1].plot([1, 2, 3, 4, 6], e, m + ls, color=c, lw=2, label=k)
    for lo, hi in ((0, 60), (90, 120), (150, 180)):
        g = G[(np.abs(grid) >= lo) & (np.abs(grid) <= hi)]
        print(f"one view, |angle| in [{lo}, {hi}]: std of posterior mean {(theta @ A.T @ maps[2].T @ g.T).std():.3f},"
              f" true std {(theta @ g.T).std():.3f}")
    ax[1].set(xlabel="输入视角数", ylabel="整圈渲染的均方根误差", title="误差随输入视角数", ylim=(0, None))
    ax[1].legend(frameon=False)
    fig.savefig(path, dpi=DPI)


# ---------- 2. depth of one primitive ----------
W, TRUE, OTHER = 0.02, 0.70, 0.30                   # footprint in the second view, true position, distractor
AMP2 = 0.6                                          # strength of the similar-looking distractor


def overlap(a, b):                                  # integral of two unit-height Gaussians, / (sqrt(pi) W)
    return np.exp(-(a - b)**2 / (4 * W**2))


def loss_at(z, o=1.0):                              # squared image difference in the second view
    e = overlap(z, TRUE) + AMP2 * overlap(z, OTHER)
    return o**2 - 2 * o * e + 1 + AMP2**2


def regress(z, lr=2e-4, steps=3000):                # gradient descent on the primitive's position
    for _ in range(steps):
        g = sum(w * overlap(z, c) * (z - c) / W**2 for w, c in ((1, TRUE), (AMP2, OTHER)))
        z = z - lr * g
    return z


def sampled(seed, bins=64, lr=1.0, steps=3000, trace=False):
    """Categorical depth. Sample a bucket, render with opacity = its probability, backpropagate."""
    rng, logit, c = np.random.default_rng(seed), np.zeros(bins), (np.arange(bins) + 0.5) / bins
    hist = []
    for i in range(steps):
        p = np.exp(logit - logit.max())
        p /= p.sum()
        if trace and i % 10 == 0:
            hist.append(p.copy())
        b = rng.choice(bins, p=p)
        g_o = 2 * p[b] - 2 * (overlap(c[b], TRUE) + AMP2 * overlap(c[b], OTHER))    # dL / d opacity
        logit -= lr * g_o * p[b] * ((np.arange(bins) == b) - p)                     # chain rule through softmax
    return (c, np.array(hist)) if trace else c[p.argmax()]


def depth_figure(path):
    z0 = np.random.default_rng(0).uniform(0, 1, 1000)
    z = regress(z0.copy())
    hit, lost = np.abs(z - TRUE) < 1.5 * W, np.abs(z - OTHER) < 1.5 * W
    print(f"regression: true {hit.mean():.3f}, distractor {lost.mean():.3f}, stuck {(~hit & ~lost).mean():.3f}")
    res = np.array([sampled(s) for s in range(100)])
    print(f"sampled depth: true {(np.abs(res - TRUE) < 1.5 * W).mean():.3f}", np.unique(res.round(3), return_counts=True))
    print("|gradient| relative to its peak at distance 2W, 6W, 10W:",
          [f"{(k * np.exp(-k * k / 4)) / (np.sqrt(2) * np.exp(-0.5)):.2e}" for k in (2, 6, 10)])
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.1), layout="constrained")
    g = np.linspace(0, 1, 1000)
    ax[0].plot(g, loss_at(g), color=BLUE, lw=2)
    ax[0].annotate("真实深度", (TRUE, loss_at(TRUE)), xytext=(24, -4), textcoords="offset points", color=GREEN)
    ax[0].annotate("相似纹理：局部极小", (OTHER, loss_at(OTHER)), xytext=(-55, -18), textcoords="offset points", color=ORANGE)
    ax[0].annotate("平台：梯度为零", (0.5, 2.36), xytext=(-40, 8), textcoords="offset points", color=GRAY)
    ax[0].set(xlabel="图元在光线上的深度", ylabel="另一视角的图像误差", title="直接回归深度的损失地形", ylim=(0, 2.75))
    ax[1].plot(z0, z, ".", color=BLUE, ms=3)
    ax[1].axhline(TRUE, color=GREEN, lw=1, ls="--")
    ax[1].set(xlabel="初始深度", ylabel="训练后的深度", title=f"回归：{hit.mean() * 100:.0f}% 的初值到达真实深度", ylim=(0, 1))
    runs = [sampled(i, trace=True) for i in range(20)]
    c, hist = runs[0][0], np.stack([h for _, h in runs])
    near_true, near_other = np.abs(c - TRUE) < 0.05, np.abs(c - OTHER) < 0.05
    step = np.arange(hist.shape[1]) * 10
    for m, col, name in ((near_true, GREEN, "真实深度附近"), (near_other, ORANGE, "相似纹理附近"),
                         (~near_true & ~near_other, GRAY, "其余深度")):
        mass = hist[..., m].sum(-1)
        ax[2].plot(step, mass.T, color=col, lw=0.5, alpha=0.35)
        ax[2].plot(step, mass.mean(0), color=col, lw=2.4, label=name)
    ax[2].set(xlabel="训练步", ylabel="落在该处的概率", title="采样深度：20 次训练的概率质量", ylim=(0, 1.02))
    ax[2].legend(frameon=False, loc="center left")
    fig.savefig(path, dpi=DPI)


# ---------- 3. triangulation ----------
def triangulate(o, d):
    """Least-squares point for K lines per problem; o, d: (..., K, 3)."""
    P = np.eye(3) - d[..., :, None] * d[..., None, :]
    A = P.sum(-3)
    b = (P @ o[..., None]).sum(-3)
    return np.linalg.solve(A, b)[..., 0], A


def shifted_rays(X, cams, shift, focal):
    """Rays through the pixels of X after moving each projection by shift (image widths)."""
    o = np.stack([c for _, c in cams])
    d = []
    for (R, c), s in zip(cams, np.moveaxis(shift, -2, 0)):
        p = project(X, R, c, focal) + s
        v = np.concatenate([p / focal, np.ones_like(p[..., :1])], -1) @ R
        d.append(v / np.linalg.norm(v, axis=-1, keepdims=True))
    d = np.stack(d, -2)
    return np.broadcast_to(o, d.shape), d


def triangulation_figure(path):
    rng = np.random.default_rng(0)
    focal, r, n, px = 1.2, 2.0, 20000, 1 / 256
    s = px * r / focal                                             # 1 pixel measured at the object
    print(f"1 px (256 wide) at the object = {s:.5f}")
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
    X = np.zeros((n, 3))
    angles = np.array([5, 10, 20, 30, 45, 60, 90])
    mc = []
    for g in angles:
        cams = [look_at(0, -g / 2, r), look_at(0, g / 2, r)]
        E = triangulate(*shifted_rays(X, cams, rng.standard_normal((n, 2, 2)) * px, focal))[0]
        mc.append(E.std(0) / s)
    mc = np.array(mc)
    g = np.linspace(4, 90, 200)
    ax[0].plot(g, 1 / np.sqrt(1 - np.cos(np.deg2rad(g))), color=ORANGE, lw=2, label="深度方向")
    ax[0].plot(g, 1 / np.sqrt(1 + np.cos(np.deg2rad(g))), color=BLUE, lw=2, label="横向（相机平面内）")
    ax[0].plot(angles, mc[:, 0], "o", color=ORANGE), ax[0].plot(angles, mc[:, 1], "o", color=BLUE)
    ax[0].set(xlabel="两视角夹角 γ（度）", ylabel="3D 误差 / 像素误差", title="两个视角：夹角小，深度误差大", ylim=(0, None))
    ax[0].legend(frameon=False)
    print("two views: angle, depth std, lateral std, vertical std (in units of the pixel error)")
    print(np.column_stack([angles, mc]).round(2))
    V = np.array([2, 3, 4, 6, 8, 12, 16])
    rows = []
    for v in V:
        cams = [look_at(0, 90 * k if v == 2 else 360 * k / v, r) for k in range(v)]
        e = rng.standard_normal((n, v, 2)) * px
        ind, A = triangulate(*shifted_rays(X, cams, e, focal))
        # A shared world displacement b seen by every camera: the views agree with each other.
        b = rng.standard_normal((n, 3)) * s
        cen = np.stack([project(b, R, o, focal) for R, o in cams], -2)
        con, _ = triangulate(*shifted_rays(X, cams, cen, focal))
        out = []
        for Y, sh in ((ind, e), (con, cen)):
            rep = np.stack([project(Y, R, o, focal) for R, o in cams], -2)
            out += [np.sqrt((Y**2).mean()) / s, np.sqrt(((rep - sh)**2).mean()) / px]
        rows.append(out)
    rows = np.array(rows)
    print("V, independent: 3D error, reprojection residual; consistent: 3D error, residual")
    print(np.column_stack([V, rows]).round(3))
    ax[1].plot(V, rows[:, 0], "o-", color=ORANGE, lw=2, label="误差各视角独立")
    ax[1].plot(V, rows[:, 2], "s-", color=GREEN, lw=2, label="误差各视角一致")
    vv = np.linspace(3, 16, 100)
    ax[1].plot(vv, np.sqrt(5 / 3 / vv), "k:", lw=1.5, label="$\\sqrt{5/(3V)}$")
    ax[1].set(xlabel="视角数 V", ylabel="每坐标 3D 误差 / 像素误差", title="3D 误差", ylim=(0, 1.3))
    ax[1].legend(frameon=False, fontsize=9)
    ax[2].plot(V, rows[:, 1], "o-", color=ORANGE, lw=2, label="误差各视角独立")
    ax[2].plot(V, rows[:, 3], "s-", color=GREEN, lw=2, label="误差各视角一致")
    ax[2].plot(vv, np.sqrt(1 - 3 / (2 * vv)), "k:", lw=1.5, label="$\\sqrt{1-3/(2V)}$")
    ax[2].set(xlabel="视角数 V", ylabel="重投影残差（像素）", title="重投影残差", ylim=(0, 1.3))
    ax[2].legend(frameon=False, fontsize=9, loc="center right")
    fig.savefig(path, dpi=DPI)
    for period in (4, 8, 16, 32):
        print(f"texture period {period} px, shift 1 px: amplitude kept {np.exp(-(2 * np.pi / period)**2 / 2):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = ap.parse_args().outdir
    torch.set_num_threads(1)
    depth_figure(f"{out}/book22-depth-minima.png")
    triangulation_figure(f"{out}/book22-triangulation.png")
    amortised_figure(f"{out}/book22-amortised.png")
