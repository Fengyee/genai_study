"""Feature-caching experiment for docs/book/25-efficient-high-resolution.md.

Trains a small residual flow-matching network on a 2D checkerboard, then samples it with 48 Euler
steps while holding (or extrapolating) the deep feature between refreshes. About 90
seconds of CPU time on one thread. Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book25_cache.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C_A, C_B, C_C, C_D, C_E, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#b03a2e", "#8a8a8a"
DPI = 160
W, DEEP = 128, 6


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, 2 * W), nn.SiLU(), nn.Linear(2 * W, W))
        self.t = nn.Linear(W, W)

    def forward(self, h, e):
        return h + self.net(h + self.t(e))


class Net(nn.Module):
    """shallow_in -> deep (cacheable) -> shallow_out, with a skip around the deep part."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(2, W)
        self.freq = nn.Parameter(torch.randn(W // 2) * 3, requires_grad=False)
        self.first, self.last = Block(), Block()
        self.deep = nn.ModuleList(Block() for _ in range(DEEP))
        self.out = nn.Linear(W, 2)

    def emb(self, t):
        a = t[:, None] * self.freq
        return torch.cat([a.sin(), a.cos()], 1)

    def shallow_in(self, x, t):
        return self.first(self.inp(x), self.emb(t))

    def deep_part(self, h, t):
        e, z = self.emb(t), h
        for b in self.deep:
            z = b(z, e)
        return z - h                                    # residual added by the deep blocks

    def shallow_out(self, h, deep, t):
        return self.out(self.last(h + deep, self.emb(t)))

    def forward(self, x, t):
        h = self.shallow_in(x, t)
        return self.shallow_out(h, self.deep_part(h, t), t)


def data(n, g):
    cell = torch.randint(0, 8, (n,), generator=g)
    x = cell % 4
    y = 2 * (cell // 4) + x % 2
    return (torch.stack([x, y], 1) + torch.rand(n, 2, generator=g) - 2.0)


@torch.no_grad()
def sample(net, z, steps, refresh, mode="deep", order=0, log=None):
    """refresh: set of step indices at which the deep feature is recomputed. t=0 noise, t=1 data."""
    x, h_step, hist = z.clone(), 1.0 / steps, []
    v = None
    for n in range(steps):
        t = torch.full((len(x),), n * h_step)
        if mode == "output":                            # hold the whole network output
            if n in refresh:
                v = net(x, t)
        else:
            h = net.shallow_in(x, t)
            if n in refresh:
                hist = [(n, net.deep_part(h, t))] + hist[:1]
            deep = hist[0][1]
            if order == 1 and len(hist) == 2 and n not in refresh:
                (n1, d1), (n0, d0) = hist
                deep = d1 + (n - n1) / (n1 - n0) * (d1 - d0)
            v = net.shallow_out(h, deep, t)
            if log is not None:
                log.append((deep.clone(), v.clone(), h.clone()))
        x = x + h_step * v
    return x


def main(outdir):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    net = Net()
    iters = 3000
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    run = 0.0
    for i in range(iters):
        x, eps = data(256, g), torch.randn(256, 2, generator=g)
        t = torch.rand(256, generator=g)
        xt = t[:, None] * x + (1 - t[:, None]) * eps
        loss = ((net(xt, t) - (x - eps)) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step(), sched.step()
        run = 0.99 * run + 0.01 * loss.item()
    net.eval()
    print(f"train loss {run:.3f}")
    count = lambda m: sum(p.numel() for p in m.parameters())
    shallow = 2 / (DEEP + 2)
    print(f"shallow cost fraction {shallow:.2f} (deep params {count(net.deep)})")

    N = 48
    z = torch.randn(1024, 2, generator=g)
    log = []
    ref = sample(net, z, N, set(range(N)), log=log)
    fine = sample(net, z, 480, set(range(480)))
    rms = lambda a: a.pow(2).sum(1).mean().sqrt().item()
    print(f"48-step Euler vs 480-step: rms {rms(ref - fine):.4f}")
    rel = lambda k: np.array([rms(log[n + 1][k] - log[n][k]) / rms(log[n][k]) for n in range(N - 1)])
    d_deep, d_out = rel(0), rel(1)
    print(f"adjacent-step relative change: deep median {np.median(d_deep):.3f} max {d_deep.max():.3f} (step {d_deep.argmax()}); output median {np.median(d_out):.3f} max {d_out.max():.3f}")
    gap = lambda j: np.mean([rms(log[n + j][0] - log[n][0]) / rms(log[n][0]) for n in range(N - j)])
    print("deep-feature relative change vs gap", {j: round(gap(j), 3) for j in (1, 2, 4, 8)})

    Ks = [2, 3, 4, 6, 8]
    res = {k: [] for k in ("deep", "taylor", "output", "adaptive")}
    for K in Ks:
        ref_set = set(range(0, N, K))
        cost = (len(ref_set) + (N - len(ref_set)) * shallow) / N
        a = sample(net, z, N, ref_set)
        b = sample(net, z, N, ref_set, order=1)
        o = sample(net, z, N, ref_set, mode="output")
        e = sample(net, z, N // K, set(range(N // K)))
        assert torch.allclose(o, e, atol=1e-3)          # holding the output IS a larger Euler step
        # Adaptive: spread the accumulated change of the deep feature evenly over the same number of refreshes.
        acc = np.concatenate([[0], np.cumsum(d_deep)])
        marks = np.linspace(0, acc[-1], len(ref_set) + 1)[:-1]
        ad_set = {0} | {int(np.searchsorted(acc, m)) for m in marks}
        extra = [i for i in range(N) if i not in ad_set]
        while len(ad_set) < len(ref_set):
            ad_set.add(extra.pop(0))
        ad = sample(net, z, N, ad_set)
        res["deep"].append((cost, rms(a - ref)))
        res["taylor"].append((cost, rms(b - ref)))
        res["adaptive"].append((cost, rms(ad - ref)))
        res["output"].append((len(ref_set) / N, rms(o - ref)))
        print(f"K={K} cost {cost:.3f} speedup {1 / cost:.2f} | deep {rms(a - ref):.4f} taylor {rms(b - ref):.4f} adaptive {rms(ad - ref):.4f} | output hold cost {len(ref_set) / N:.3f} err {rms(o - ref):.4f}")
    res = {k: np.array(v) for k, v in res.items()}
    for k in res:
        slope = np.polyfit(np.log(np.array(Ks) - 1), np.log(res[k][:, 1]), 1)[0]
        print(f"  slope vs (K-1): {k} {slope:.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    t = (np.arange(N - 1) + 0.5) / N
    ax[0].plot(t, d_deep * 100, "-o", ms=3, color=C_A, label="深层特征")
    ax[0].plot(t, d_out * 100, "-s", ms=3, color=C_B, label="网络输出（速度）")
    ax[0].set_xlabel("流时间 t（0 = 噪声，1 = 数据）"), ax[0].set_ylabel("相邻两步的相对变化（%）")
    ax[0].set_title("48 步采样：相邻步有多像"), ax[0].legend(), ax[0].grid(alpha=0.3), ax[0].set_ylim(0)
    sets = [("output", "缓存整个输出 = 减少步数", C_REF, "^"), ("deep", "只缓存深层，等间隔刷新", C_A, "o"), ("adaptive", "只缓存深层，按累计变化刷新", C_C, "D"), ("taylor", "深层特征一阶外推", C_E, "s")]
    for key, lab, col, mk in sets:
        ax[1].semilogy(res[key][:, 0] * 100, res[key][:, 1], "-" + mk, color=col, label=lab)
        ax[2].loglog(np.array(Ks) - 1, res[key][:, 1], "-" + mk, color=col, label=lab)
    ax[1].set_xlabel("计算量（48 步完整采样 = 100%）"), ax[1].set_ylabel("终点 RMS 误差")
    ax[1].set_title("同样的计算量，误差差多少"), ax[1].grid(alpha=0.3)
    r = np.array([1, 7.0])
    ax[2].loglog(r, res["deep"][0, 1] * 0.7 * r, "k:", label="斜率 1")
    ax[2].set_xlabel("K−1（最长保持步数）"), ax[2].set_ylabel("终点 RMS 误差")
    ax[2].set_title("误差随刷新间隔的增长"), ax[2].grid(alpha=0.3, which="both")
    h, l = ax[2].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=5)
    fig.savefig(outdir / "book25-cache.png", dpi=DPI)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    main(Path(ap.parse_args().outdir))
