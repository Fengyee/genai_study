"""Flow matching on small 2-D point sets (docs/book/23-native-3d-4d.md, section 1).

Data: K = 16 points on a random ring (centre ~ N(0, 0.3^2 I), radius ~ U[0.5, 1.2], jitter 0.02).
Three velocity networks with about 1e5 parameters each, same loss, same optimiser:
  attention  self-attention without positional encoding (equivariant, points communicate)
  pointwise  the same MLP applied to every point (equivariant, points do not communicate)
  flat       MLP on the concatenated 32-vector (points communicate, not equivariant)

Run from the repository root (a few minutes, CPU, one thread):
    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book23_pointset.py --outdir docs/assets
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
K, JITTER = 16, 0.02
BLUE, ORANGE, GREEN, GREY = "#1f5f99", "#da6a18", "#2e7d32", "#8a8a8a"


def rings(batch, k=K):
    c = 0.3 * torch.randn(batch, 1, 2)
    r = 0.5 + 0.7 * torch.rand(batch, 1, 1)
    a = 2 * np.pi * torch.rand(batch, k)
    return c + r * torch.stack([a.cos(), a.sin()], -1) + JITTER * torch.randn(batch, k, 2)


def time_features(t):
    f = 2.0 ** torch.arange(6) * np.pi / 2
    return torch.cat([(t * f).sin(), (t * f).cos()], -1)          # [batch, 12]


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h):
        b, k, d = h.shape
        q, key, v = self.qkv(self.n1(h)).view(b, k, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, key, v)
        h = h + self.out(a.transpose(1, 2).reshape(b, k, d))
        return h + self.ff(self.n2(h))


class SetAttention(nn.Module):
    def __init__(self, d=64, depth=3, heads=4):
        super().__init__()
        self.inp, self.time = nn.Linear(2, d), nn.Linear(12, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def forward(self, x, t):
        h = self.inp(x) + self.time(time_features(t))[:, None]     # no index embedding anywhere
        for block in self.blocks:
            h = block(h)
        return self.head(h)


class Pointwise(nn.Module):
    def __init__(self, d=220):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(),
                                 nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, time_features(t)[:, None].expand(-1, x.shape[1], -1)], -1))


class Flat(nn.Module):
    def __init__(self, d=200):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * K + 12, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(),
                                 nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2 * K))

    def forward(self, x, t):
        return self.net(torch.cat([x.flatten(1), time_features(t)], -1)).view_as(x)


def train(net, steps, batch=128):
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
    log = []
    for _ in range(steps):
        x = rings(batch)
        eps, t = torch.randn_like(x), torch.rand(batch, 1)
        xt = t[..., None] * x + (1 - t[..., None]) * eps
        loss = ((net(xt, t) - (x - eps)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append(loss.item())
    return np.mean(log[-300:])


@torch.no_grad()
def sample(net, batch, k=K, steps=50):
    x = torch.randn(batch, k, 2)
    for i in range(steps):                                         # Heun
        t, dt = torch.full((batch, 1), i / steps), 1 / steps
        v = net(x, t)
        x = x + dt / 2 * (v + net(x + dt * v, t + dt))
    return x


def ring_fit(x):
    """Kasa least-squares circle per set; returns radius and RMS radial residual."""
    A = torch.cat([2 * x, torch.ones_like(x[..., :1])], -1)
    s = torch.linalg.lstsq(A, (x**2).sum(-1, keepdim=True)).solution[..., 0]
    r = (s[:, 2] + (s[:, :2] ** 2).sum(-1)).clamp_min(0).sqrt()
    res = ((x - s[:, None, :2]).norm(dim=-1) - r[:, None]).pow(2).mean(-1).sqrt()
    return r.numpy(), res.numpy()


@torch.no_grad()
def equivariance_error(net):
    x, t, p = torch.randn(64, K, 2), torch.rand(64, 1), torch.randperm(K)
    v = net(x, t)
    return ((net(x[:, p], t) - v[:, p]).norm() / v.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    nets, out = {}, {}
    n_eval = 1000
    torch.manual_seed(1)
    data = rings(n_eval)
    out["data"] = data
    r, res = ring_fit(data)
    print(f"data       residual median {np.median(res):.4f}  radius mean/std {r.mean():.3f}/{r.std():.3f}")
    for name, cls in (("attention", SetAttention), ("pointwise", Pointwise), ("flat", Flat)):
        torch.manual_seed(0)
        net, t0 = cls(), time.process_time()
        loss = train(net, args.steps)
        nets[name] = net.eval()
        torch.manual_seed(2)
        out[name] = sample(net, n_eval)
        r, res = ring_fit(out[name])
        print(f"{name:10s} params {sum(p.numel() for p in net.parameters()):6d} loss {loss:.4f} "
              f"residual median {np.median(res):.4f}  radius mean/std {r.mean():.3f}/{r.std():.3f} "
              f"equiv err {equivariance_error(net):.1e}  {time.process_time() - t0:.0f}s cpu", flush=True)
    ks, med, ref = [8, 16, 32, 64, 128], [], []
    big = {}
    for k in ks:
        torch.manual_seed(3)
        big[k] = sample(nets["attention"], 500, k)
        med.append(np.median(ring_fit(big[k])[1])); ref.append(np.median(ring_fit(rings(500, k))[1]))
        print(f"  attention sampled with k={k:3d}: residual median {med[-1]:.4f} (data {ref[-1]:.4f})")

    fig = plt.figure(figsize=(12, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.1])
    cols = [("data", "data", GREY), ("attention", "attention, no index", BLUE),
            ("pointwise", "pointwise MLP", ORANGE), ("flat", "flattened MLP", GREEN)]
    for j, (name, title, c) in enumerate(cols):
        for i in range(2):
            ax = fig.add_subplot(gs[i, j])
            ax.scatter(*out[name][i].T, s=12, color=c)
            ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal", xticks=[], yticks=[])
            if i == 0:
                ax.set_title(title, fontsize=10)
    ax = fig.add_subplot(gs[0, 4])
    ax.scatter(*big[128][0].T, s=5, color=BLUE)
    ax.set(xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal", xticks=[], yticks=[])
    ax.set_title("attention, 128 points", fontsize=10)
    ax = fig.add_subplot(gs[1, 4])
    ax.loglog(ks, med, "o-", color=BLUE, label="attention"); ax.loglog(ks, ref, "s--", color=GREY, label="data")
    ax.axvline(K, color="k", lw=0.8, ls=":"); ax.set_ylim(0.008, 0.6)
    ax.set_xticks(ks, [str(k) for k in ks]); ax.minorticks_off()
    ax.set_xlabel("points at sampling time"); ax.set_ylabel("ring residual (median)"); ax.legend(fontsize=8)
    fig.savefig(Path(args.outdir) / "book23-pointset-flow.png", dpi=160)


if __name__ == "__main__":
    main()
