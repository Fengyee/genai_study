"""Independent versus joint sampling of views for docs/book/22-multiview-reconstruction.md.

Part 1 is the closed-form two-view Gaussian. Part 2 trains the same tiny transformer twice on a
"ring object" (a random texture on a circle, seen by four cameras), once with attention across
views and once with attention masked to the own view. About two minutes on one CPU thread.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book22_views.py --outdir docs/assets
"""
import argparse
import math

import numpy as np
import torch
from book22_common import BLUE, DPI, GRAY, GREEN, ORANGE, plt
from torch import nn

NU = 0.1                                       # per-view deviation from the shared content


def gaussian_figure(path):
    """x^k = s + nu e_k. Integrate the probability-flow ODE with the exact denoiser."""
    rng = np.random.default_rng(0)
    C = np.ones((2, 2)) + NU**2 * np.eye(2)
    x = rng.standard_normal((4000, 2))
    out = {}
    for name, cov in [("各视角独立采样", np.diag(np.diag(C))), ("联合采样", C)]:
        y, us = x.copy(), np.linspace(1, 0, 401)
        for u, w in zip(us[:-1], us[1:]):
            a, s = 1 - u, u
            K = a * cov @ np.linalg.inv(a**2 * cov + s**2 * np.eye(2))   # E[x0 | x_u] = K x_u
            x0 = y @ K.T
            y = (1 - w) * x0 + w * (y - a * x0) / s                      # DDIM step
        out[name] = y
        print(name, "var of one view", y.var(0).round(3), "E(x1-x2)^2", ((y[:, 0] - y[:, 1])**2).mean().round(4))
    rho = 1 / (1 + NU**2)
    print("rho", rho, "mutual information (nats)", -0.5 * math.log(1 - rho**2))
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4), layout="constrained")
    for a, (name, y), c in zip(ax, out.items(), [ORANGE, BLUE]):
        a.plot(*y[:1500].T, ".", ms=3, color=c, alpha=0.6)
        a.plot([-3.5, 3.5], [-3.5, 3.5], color=GRAY, lw=1, ls="--")
        a.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal", xlabel="视角 1 的背面颜色", ylabel="视角 2 的背面颜色", title=name)
    bins = np.linspace(-4, 4, 60)
    for (name, y), c in zip(out.items(), [ORANGE, BLUE]):
        ax[2].hist(y[:, 0], bins, density=True, histtype="step", lw=2, color=c, label=name)
    ax[2].set(title="只看视角 1：两种采样没有区别", xlabel="视角 1 的背面颜色", ylabel="密度", ylim=(0, 0.55))
    ax[2].legend(frameon=False, loc="upper center", ncols=2, fontsize=9)
    fig.savefig(path, dpi=DPI)


V, STEP = 4, 22.5
OFFSETS = np.arange(-3, 4) * STEP                                  # 7 samples per view, 135 deg wide
AMP = 1 / np.arange(1, 5)                                          # texture spectrum, harmonics 1..4
AMP = AMP / math.sqrt((AMP**2).sum())                              # unit variance at every angle
# index of each view's samples among the 16 distinct angles 0, 22.5, ..., 337.5
IDX = torch.tensor(np.round((np.arange(V)[:, None] * 90 + OFFSETS) / STEP).astype(int) % 16)
ANG = np.arange(16) * STEP
BASIS = torch.tensor(np.concatenate([AMP[:, None] * np.cos(np.deg2rad(np.outer(np.arange(1, 5), ANG))),
                                     AMP[:, None] * np.sin(np.deg2rad(np.outer(np.arange(1, 5), ANG)))]),
                     dtype=torch.float32)


def ring_views(n, gen):
    """n random ring objects, each seen by V cameras: (n, V, 7)."""
    return (torch.randn(n, 8, generator=gen) @ BASIS)[:, IDX]


class ViewTransformer(nn.Module):
    """One token per view; `joint` decides whether attention may cross views."""

    def __init__(self, joint, d=96, depth=2):
        super().__init__()
        self.inp, self.out = nn.Linear(7, d), nn.Linear(d, 7)
        self.cam, self.time = nn.Embedding(V, d), nn.Sequential(nn.Linear(16, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, "gelu", batch_first=True,
                                                               norm_first=True) for _ in range(depth))
        self.mask = None if joint else ~torch.eye(V, dtype=torch.bool)

    def forward(self, x, t):
        f = t[:, None] * 2.0 ** torch.arange(8) * math.pi / 8
        h = self.inp(x) + self.cam.weight + self.time(torch.cat([f.sin(), f.cos()], -1))[:, None]
        for b in self.blocks:
            h = b(h, src_mask=self.mask)
        return self.out(h)


def train(joint, steps=2000, batch=128):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    net = ViewTransformer(joint)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    log = []
    for _ in range(steps):
        x = ring_views(batch, gen)
        eps, t = torch.randn(x.shape, generator=gen), torch.rand(batch, generator=gen)
        xt = t[:, None, None] * x + (1 - t[:, None, None]) * eps
        loss = ((net(xt, t) - (x - eps))**2).mean()
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        log.append(loss.item())
    print("joint" if joint else "separate", "final loss", np.mean(log[-200:]).round(3))
    return net


@torch.no_grad()
def sample(net, n=2000, steps=50):
    x = torch.randn(n, V, 7, generator=torch.Generator().manual_seed(5))
    ts = torch.linspace(0, 1, steps + 1)
    for a, b in zip(ts[:-1], ts[1:]):                              # Heun
        v = net(x, a.expand(n))
        x = x + (b - a) * (v + net(x + (b - a) * v, b.expand(n))) / 2
    return x


def ring_metrics(x):
    """RMS disagreement at angles seen twice, and residual after a least-squares 'reconstruction'."""
    A = BASIS.T[IDX.reshape(-1)]                                   # 28 x 8 linear renderer
    theta = torch.linalg.lstsq(A, x.reshape(len(x), -1).T).solution
    rec = (A @ theta).T.reshape(x.shape)
    twice = [(k, i, (k + 1) % V, j) for k in range(V) for i in range(7) for j in range(7)
             if IDX[k, i] == IDX[(k + 1) % V, j]]
    diff = torch.stack([x[:, k, i] - x[:, l, j] for k, i, l, j in twice], -1)
    return dict(overlap=diff.pow(2).mean().sqrt().item(), residual=(x - rec).pow(2).mean().sqrt().item(),
                std=x.std().item(), n=len(twice),
                adj=(x[:, :, 1:] - x[:, :, :-1]).pow(2).mean().sqrt().item(), theta=theta)


def ring_figure(path):
    xs = {"数据": ring_views(2000, torch.Generator().manual_seed(9)),
          "视角内注意力": sample(train(False)), "联合注意力": sample(train(True))}
    ms = {k: ring_metrics(x) for k, x in xs.items()}
    for k, m in ms.items():
        print(k, {a: round(b, 3) for a, b in m.items() if isinstance(b, (int, float))})
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.1), layout="constrained")
    cols = [BLUE, ORANGE, GREEN, "#8e44ad"]
    grid = np.linspace(-67.5, 337.5, 400)
    full = np.concatenate([AMP * np.cos(np.deg2rad(np.outer(grid, np.arange(1, 5)))),
                           AMP * np.sin(np.deg2rad(np.outer(grid, np.arange(1, 5))))], 1)
    for a, k in zip(ax, ["视角内注意力", "联合注意力"]):
        i = 3
        a.plot(grid, full @ ms[k]["theta"][:, i].numpy(), color=GRAY, lw=1.5, ls="--", label="最小二乘重建")
        for v in range(V):
            a.plot(v * 90 + OFFSETS, xs[k][i, v], "o-", color=cols[v], ms=4, label=f"视角 {v + 1}")
        a.set(title=f"{k}：一个样本的 4 个视角", xlabel="物体表面角度（度）", ylabel="纹理值", ylim=(-3.2, 3.2))
    h, l = ax[0].get_legend_handles_labels()
    ax[1].legend(h, l, frameon=False, fontsize=9, ncols=3, loc="upper center")
    pos, w = np.arange(3), 0.26
    for j, (key, name, c) in enumerate([("adj", "视角内相邻点差", GRAY), ("overlap", "重叠处两视角之差", ORANGE),
                                        ("residual", "重建残差", BLUE)]):
        vals = [ms[k][key] for k in xs]
        b = ax[2].bar(pos + (j - 1) * w, vals, w * 0.92, color=c, label=name)
        ax[2].bar_label(b, fmt="%.2f", fontsize=9)
    ax[2].set_xticks(pos, list(xs))
    ax[2].set(title="2000 个样本的均方根", ylim=(0, 1.75), ylabel="纹理单位")
    ax[2].legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(path, dpi=DPI)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = ap.parse_args().outdir
    torch.set_num_threads(1)
    gaussian_figure(f"{out}/book22-joint-gaussian.png")
    ring_figure(f"{out}/book22-joint-attention.png")
