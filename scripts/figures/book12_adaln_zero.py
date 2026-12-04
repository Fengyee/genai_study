"""adaLN-Zero illustration for docs/book/12-architectures.md §3.3 (tiny DiT, CPU, about 1.5 minutes).

    .venv/bin/python scripts/figures/book12_adaln_zero.py --outdir docs/assets

Writes book12-adaln-zero.png and prints the numbers quoted in the chapter. Toy setting: 16x16
one-channel images of a random disk or square, patch 4 (16 tokens), width 48, 12 blocks,
rectified-flow velocity loss, AdamW lr 1e-3, batch 64, 300 steps, 3 seeds per variant.
"adaLN" keeps the scale/shift modulation but fixes alpha = 1 (default PyTorch init);
"adaLN-Zero" regresses alpha and zero-initialises the modulation layer.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"
BLUE, ORANGE, GREEN, RED, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#c0392b", "#8a8a8a"
SIDE, PATCH, WIDTH, DEPTH, HEADS, STEPS, BATCH, LR = 16, 4, 48, 12, 4, 300, 64, 1e-3


class Block(nn.Module):
    def __init__(self, d, zero):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, HEADS, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Linear(d, 6 * d)
        self.zero = zero
        if zero:
            nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)

    def forward(self, h, e):
        g1, b1, a1, g2, b2, a2 = self.mod(e)[:, None].chunk(6, dim=-1)
        if not self.zero:
            a1 = a2 = 1.0
        y = (1 + g1) * self.norm1(h) + b1
        h = h + a1 * self.attn(y, y, y, need_weights=False)[0]
        return h + a2 * self.mlp((1 + g2) * self.norm2(h) + b2)


class TinyDiT(nn.Module):
    def __init__(self, zero):
        super().__init__()
        self.embed = nn.Linear(PATCH * PATCH, WIDTH)
        self.pos = nn.Parameter(0.02 * torch.randn(1, (SIDE // PATCH) ** 2, WIDTH))
        self.time = nn.Sequential(nn.Linear(64, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.blocks = nn.ModuleList(Block(WIDTH, zero) for _ in range(DEPTH))
        self.out = nn.Linear(WIDTH, PATCH * PATCH)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, return_hidden=False):
        tok = F.unfold(x, PATCH, stride=PATCH).transpose(1, 2)
        angle = 1000 * t[:, None] * torch.exp(-math.log(1e4) * torch.arange(32) / 32)
        e = self.time(torch.cat([angle.cos(), angle.sin()], dim=-1))
        hidden = [self.embed(tok) + self.pos]
        for block in self.blocks:
            hidden.append(block(hidden[-1], e))
        out = self.out(F.layer_norm(hidden[-1], (WIDTH,))).transpose(1, 2)
        out = F.fold(out, (SIDE, SIDE), PATCH, stride=PATCH)
        return (out, hidden) if return_hidden else out


def shapes(n, gen):
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, SIDE), torch.linspace(-1, 1, SIDE), indexing="ij")
    centre = torch.rand(n, 2, generator=gen) * 1.2 - 0.6
    radius = (0.2 + 0.3 * torch.rand(n, generator=gen))[:, None, None]
    square = (torch.rand(n, generator=gen) < 0.5)[:, None, None]
    dx, dy = (xx[None] - centre[:, 0, None, None]).abs(), (yy[None] - centre[:, 1, None, None]).abs()
    inside = torch.where(square, torch.maximum(dx, dy) < radius, (dx**2 + dy**2).sqrt() < radius)
    return (inside.float() * 2 - 1)[:, None]


def batch(gen):
    x, eps, t = shapes(BATCH, gen), torch.randn(BATCH, 1, SIDE, SIDE, generator=gen), torch.rand(BATCH, generator=gen)
    tt = t.view(-1, 1, 1, 1)
    return tt * x + (1 - tt) * eps, t, x - eps              # x_t, t, velocity target


GROUPS = {"输出层": ("out.",), "调制层 mod": (".mod.",), "注意力": (".attn.",), "MLP": (".mlp.",)}


def group_grad(model):
    norms = {}
    for label, keys in GROUPS.items():
        sq = sum(p.grad.pow(2).sum().item() for n, p in model.named_parameters()
                 if p.grad is not None and any(k in "." + n for k in keys))
        norms[label] = math.sqrt(sq)
    return norms


def train(zero, seed, record_grads=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = TinyDiT(zero)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    losses, grads = [], []
    for step in range(STEPS):
        xt, t, target = batch(gen)
        loss = F.mse_loss(model(xt, t), target)
        opt.zero_grad()
        loss.backward()
        if step < record_grads:
            grads.append(group_grad(model))
        opt.step()
        losses.append(loss.item())
    return np.array(losses), grads


def drift_at_init(zero, seed=0):
    torch.manual_seed(seed)
    model = TinyDiT(zero)
    xt, t, _ = batch(torch.Generator().manual_seed(7))
    with torch.no_grad():
        _, hidden = model(xt, t, return_hidden=True)
    return [((h - hidden[0]).norm() / hidden[0].norm()).item() for h in hidden]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    torch.set_num_threads(4)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), layout="constrained")
    for zero, col, name in ((False, ORANGE, "adaLN（$\\alpha\\equiv1$，默认初始化）"), (True, BLUE, "adaLN-Zero")):
        drift = drift_at_init(zero)
        ax[0].plot(range(DEPTH + 1), drift, "o-", color=col, lw=2, label=name)
        print(f"drift at init, zero={zero}: after block 1 {drift[1]:.3f}, after block {DEPTH} {drift[-1]:.3f}")
    ax[0].set(xlabel="block index $n$", ylabel=r"$\Vert h_n-h_0\Vert\,/\,\Vert h_0\Vert$",
              title="初始化时：残差流被每个块改动多少")
    ax[0].legend(frameon=False, loc="upper left")

    curves = {}
    for zero in (True, False):
        runs = [train(zero, seed, record_grads=4 if (zero and seed == 0) else 0) for seed in range(3)]
        curves[zero] = np.stack([r[0] for r in runs])
        if zero:
            grads = runs[0][1]
    width = 0.2
    for i, (label, col) in enumerate(zip(GROUPS, (RED, GREEN, BLUE, ORANGE))):
        vals = [max(g[label], 1e-12) for g in grads]
        ax[1].bar(np.arange(4) + (i - 1.5) * width, vals, width, color=col, label=label)
        print(f"grad norm {label}: " + ", ".join(f"{g[label]:.2e}" for g in grads))
    ax[1].set(yscale="log", ylim=(1e-6, 30), xlabel="optimizer step", ylabel="gradient norm",
              title="adaLN-Zero：梯度逐层“解锁”（缺的柱子 = 0）")
    ax[1].set_xticks(range(4), ["0", "1", "2", "3"])
    ax[1].legend(frameon=False, ncol=2, fontsize=9, loc="upper left")

    kernel = np.ones(10) / 10
    for zero, col, name in ((False, ORANGE, "adaLN"), (True, BLUE, "adaLN-Zero")):
        for run in curves[zero]:
            ax[2].plot(np.arange(9, STEPS), np.convolve(run, kernel, mode="valid"), color=col, lw=1, alpha=0.45)
        mean = np.convolve(curves[zero].mean(0), kernel, mode="valid")
        ax[2].plot(np.arange(9, STEPS), mean, color=col, lw=2.2, label=name)
        tail = curves[zero]
        print(f"loss zero={zero}: steps 90-110 {tail[:, 90:110].mean():.3f}, steps 280-300 {tail[:, 280:].mean():.3f}")
    ax[2].set(xlabel="training step", ylabel="velocity MSE (10-step mean)",
              title="玩具任务上的训练损失（各 3 个种子）")
    ax[2].legend(frameon=False)
    fig.savefig(out / "book12-adaln-zero.png", dpi=160)


if __name__ == "__main__":
    main()
