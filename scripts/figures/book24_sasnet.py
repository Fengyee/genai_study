"""Toy comparison for docs/book/24-signal-frequency.md, section 9: a SIREN-style network with a frozen
frequency embedding, with and without spatial masks.

This is a simplified re-implementation for teaching: the masks come from a small dense multi-resolution
feature grid instead of the hash grid used by SASNet (arXiv:2503.09750, code: github.com/Fengyee/SASNet_inr).
One synthetic 128 x 128 image, three seeds, CPU only. Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book24_sasnet.py --outdir docs/assets
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
D = 128
EDGES = (0, 8, 24, 56)                                   # |f|_inf band limits, cycles per image


def target():
    """Left: smooth ramp. Right: a windowed texture at 24-50 cycles per image. Returns image and flat region."""
    c = (np.arange(D) + 0.5) / D
    y, x = np.meshgrid(c, c, indexing="ij")
    rng = np.random.default_rng(0)
    f = np.fft.fftfreq(D) * D
    r = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    t = np.fft.ifft2(np.fft.fft2(rng.standard_normal((D, D))) * ((r > 24) & (r < 50))).real
    w = np.exp(-(((x - 0.7) ** 2 + (y - 0.5) ** 2) / (2 * 0.13**2)) ** 3)
    img = 0.4 * np.sin(2 * np.pi * (0.6 * x + 0.5 * y)) + 0.35 * w * t / t.std()
    return img.astype(np.float32), (x < 0.38)


class Net(nn.Module):
    def __init__(self, masked, width=96, per_band=32, groups=4, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        freqs = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):        # frozen integer frequencies, grouped by band
            c = torch.randint(-hi, hi + 1, (4000, 2), generator=g)
            m = c.abs().amax(1)
            freqs.append(c[(m > lo) & (m <= hi)][:per_band])
        self.register_buffer("omega", 2 * math.pi * torch.cat(freqs).float())
        self.phase = nn.Parameter(2 * math.pi * torch.rand(len(self.omega), generator=g))
        n1 = len(self.omega)
        self.l2, self.l3, self.out = nn.Linear(n1, width), nn.Linear(width, width), nn.Linear(width, 1)
        for lin, n in ((self.l2, n1), (self.l3, width), (self.out, width)):
            nn.init.uniform_(lin.weight, -math.sqrt(6 / n) / 30, math.sqrt(6 / n) / 30, generator=g)
        self.masked, self.per_band, self.groups = masked, per_band, groups
        if masked:
            self.grids = nn.ParameterList([nn.Parameter(0.01 * torch.randn(1, 4, s, s, generator=g)) for s in (8, 16, 32)])
            self.dec = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, len(EDGES) - 1 + 2 * groups))

    def masks(self, x):
        q = (2 * x - 1).view(1, 1, -1, 2)
        feat = torch.cat([F.grid_sample(p, q, align_corners=False, padding_mode="border")[0, :, 0].T for p in self.grids], 1)
        return torch.sigmoid(self.dec(feat))

    def forward(self, x):
        h = torch.sin(x @ self.omega.T + self.phase)
        if self.masked:
            m = self.masks(x)
            b, g, w = len(EDGES) - 1, self.groups, self.l2.out_features // self.groups
            h = h * m[:, :b].repeat_interleave(self.per_band, 1)
        h = torch.sin(30 * self.l2(h))
        if self.masked:
            h = h * m[:, b : b + g].repeat_interleave(w, 1)
        h = torch.sin(30 * self.l3(h))
        if self.masked:
            h = h * m[:, b + g :].repeat_interleave(w, 1)
        return self.out(h)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    img, flat = target()
    c = (torch.arange(D) + 0.5) / D
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    pts = torch.stack([xx, yy], -1).view(-1, 2)          # (x, y), matches grid_sample order
    y = torch.from_numpy(img).view(-1)
    # Leakage is measured where the target is a known smooth function (the flat region), at half-pixel shifts.
    fx, fy = pts[:, 0] + 0.5 / D, pts[:, 1] + 0.5 / D
    truth = 0.4 * torch.sin(2 * math.pi * (0.6 * fx + 0.5 * fy))
    flat_t = torch.from_numpy(flat).view(-1) & (fy < 1)
    res = {}
    configs = {"no mask": (False, 116), "mask": (True, 96)}     # about 25k parameters each
    for name, (masked, width) in configs.items():
        rows = []
        for seed in range(a.seeds):
            net = Net(masked, width, seed=seed)
            fast = [q for n, q in net.named_parameters() if n.startswith(("grids", "dec"))]
            slow = [q for n, q in net.named_parameters() if not n.startswith(("grids", "dec"))]
            opt = torch.optim.Adam([{"params": slow, "lr": 1e-3}] + ([{"params": fast, "lr": 5e-3}] if masked else []))
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 1e-5)
            g = torch.Generator().manual_seed(seed)
            for _ in range(a.steps):
                i = torch.randint(0, D * D, (4096,), generator=g)
                loss = F.mse_loss(net(pts[i]), y[i])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            with torch.no_grad():
                p = net(pts)
                off = net(torch.stack([fx, fy], -1))
                psnr = -10 * torch.log10(((p - y) ** 2).mean() / y.var()).item()
                leak = ((off - truth)[flat_t] ** 2).mean().sqrt().item()
                leak_on = ((p - y)[flat_t] ** 2).mean().sqrt().item()
            rows.append((psnr, leak, leak_on))
        n = sum(q.numel() for q in net.parameters())
        r = np.array(rows)
        print(f"{name:15s} params={n} SNR dB {r[:,0].mean():.2f} ± {r[:,0].std():.2f}  flat-region rmse: off-grid {r[:,1].mean():.4f} ± {r[:,1].std():.4f}, on-grid {r[:,2].mean():.4f}", flush=True)
        with torch.no_grad():
            cc = (torch.arange(256) + 0.5) / 256 * 0.25 + 0.05   # a flat patch rendered at 8x density
            gy, gx = torch.meshgrid(cc, cc, indexing="ij")
            zoom = net(torch.stack([gx, gy], -1).view(-1, 2)) - 0.4 * torch.sin(2 * math.pi * (0.6 * gx + 0.5 * gy)).view(-1)
            res[name] = (zoom.view(256, 256).numpy(), r, net.masks(pts).numpy() if masked else None)
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.1), layout="constrained")
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("目标图（方框：平坦区）", fontsize=10)
    ax[0].add_patch(plt.Rectangle((0.05 * D, 0.05 * D), 0.25 * D, 0.25 * D, fill=False, color=(0.85, 0.4, 0.1), lw=1.5))
    for q, name, t in ((ax[1], "no mask", "无掩码：平坦区 8 倍加密"), (ax[2], "mask", "有掩码：平坦区 8 倍加密")):
        im = q.imshow(res[name][0], cmap="RdBu_r", vmin=-0.2, vmax=0.2)
        q.set_title(t, fontsize=10)
    fig.colorbar(im, ax=ax[1:3], shrink=0.7)
    m = res["mask"][2]
    for k in range(3):
        im = ax[3 + k].imshow(m[:, k].reshape(D, D), cmap="viridis", vmin=0, vmax=1)
        ax[3 + k].set_title(f"掩码：{EDGES[k]}–{EDGES[k+1]} 周期/图", fontsize=10)
        fl = flat
        print("mask band", k, "mean flat", m[:, k].reshape(D, D)[fl].mean().round(3), " textured", m[:, k].reshape(D, D)[52:76, 78:102].mean().round(3))
    fig.colorbar(im, ax=ax[3:], shrink=0.7)
    for q in ax:
        q.set(xticks=[], yticks=[])
    fig.savefig(Path(a.outdir) / "book24-sasnet-toy.png", dpi=160)


if __name__ == "__main__":
    main()
