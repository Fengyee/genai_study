"""Figures and printed numbers for docs/book/00-introduction.md.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book00_figures.py --outdir docs/assets

Writes book00-map.png and book00-one-pixel.png, and prints the numbers quoted in the
chapter: the hand-worked point, the step-count table and the small regression check.
Flow time: t=0 is noise, t=1 is data, x_t = (1-t) eps + t x. Fixed seeds, about 15 s on CPU.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

for _font in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJK-*.ttc"):   # Linux: not always in the font cache
    if _font.stem.split("-")[1] in ("Regular", "Bold"):
        font_manager.fontManager.addfont(str(_font))
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "Heiti SC",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
DATA, NOISE, ACCENT, GREY, GREEN = "#1f5f99", "#da6a18", "#b3261e", "#8a8a8a", "#2e7d32"
DPI = 160
P_BRIGHT = 0.7                                     # data: +1 with prob 0.7, -1 with prob 0.3


# ---- the functions printed in the chapter
def denoise(y, t):                                 # E[x | x_t = y]
    logit = 2 * t * y / (1 - t) ** 2 + np.log(P_BRIGHT / (1 - P_BRIGHT))
    return np.tanh(logit / 2)                      # P(+1) - P(-1)


def velocity(y, t):                                # E[x - eps | x_t = y]
    return (denoise(y, t) - y) / (1 - t)


def sample(n, K, seed=0):
    y = np.random.default_rng(seed).standard_normal(n)
    for k in range(K):
        y = y + velocity(y, k / K) / K
    return y


def density(y, t):
    g = lambda m: np.exp(-0.5 * ((y - t * m) / (1 - t)) ** 2) / ((1 - t) * np.sqrt(2 * np.pi))  # noqa: E731
    return P_BRIGHT * g(1.0) + (1 - P_BRIGHT) * g(-1.0)


def train_net(steps=6000, seed=0):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x = torch.where(torch.rand(512, 1) < P_BRIGHT, 1.0, -1.0)
        eps, t = torch.randn(512, 1), torch.rand(512, 1)
        x_t = (1 - t) * eps + t * x
        loss = ((net(torch.cat([x_t, t], 1)) - (x - eps)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net


def one_pixel(path, net):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    ts = np.linspace(0, 0.97, 300)
    ys = np.linspace(-2.6, 2.6, 400)
    p = np.stack([density(ys, t) for t in ts], 1)
    ax[0].pcolormesh(ts, ys, p / p.max(0), cmap="Blues", shading="auto", vmin=0, vmax=1.5, rasterized=True)
    starts = np.linspace(-1.9, 1.9, 13)
    K = 200
    y = starts.copy()
    traj = [y]
    for k in range(K):
        y = y + velocity(y, k / K) / K
        traj.append(y)
    traj = np.array(traj)
    for j in range(len(starts)):
        ax[0].plot(np.linspace(0, 1, K + 1), traj[:, j], lw=1.3, color=DATA if traj[-1, j] > 0 else NOISE)
    ax[0].set(title="沿速度场走：噪声分成两股", xlabel="流时间 t（0 是噪声，1 是数据）", ylabel="像素亮度 y",
              xlim=(0, 1), ylim=(-2.6, 2.6))

    t = 0.5
    rng = np.random.default_rng(1)
    x = np.where(rng.random(700) < P_BRIGHT, 1.0, -1.0)
    eps = rng.standard_normal(700)
    y_s = (1 - t) * eps + t * x
    for sign, c, name in ((1, DATA, "标签，来自亮像素"), (-1, NOISE, "标签，来自暗像素")):
        m = x == sign
        ax[1].scatter(y_s[m], (x - eps)[m], s=9, alpha=0.4, color=c, label=name, linewidths=0)
    yy = np.linspace(-1.9, 1.9, 200)
    ax[1].plot(yy, velocity(yy, t), color="k", lw=2.4, label="真实速度（标签的平均）")
    with torch.no_grad():
        inp = torch.tensor(np.stack([yy, np.full_like(yy, t)], 1), dtype=torch.float32)
        ax[1].plot(yy, net(inp)[:, 0].numpy(), color=ACCENT, lw=1.8, ls="--", label="小网络学到的速度")
    ax[1].set(title="t = 0.5：标签互相矛盾，回归学到平均", xlabel="位置 y", ylabel="速度", ylim=(-3.6, 5.9), xlim=(-2, 2))
    ax[1].legend(fontsize=9, loc="upper right", ncol=2)

    bins = np.linspace(-1.625, 1.625, 66)
    for row, (K, c) in enumerate(((1, ACCENT), (4, NOISE), (64, DATA))):
        h, _ = np.histogram(sample(20000, K), bins=bins)
        ax[2].bar((bins[:-1] + bins[1:]) / 2, 0.82 * h / h.max(), width=bins[1] - bins[0], bottom=2 - row, color=c)
        ax[2].text(-1.55, 2 - row + 0.6, f"{K} 步", color=c, fontsize=12)
    for m in (-1, 1):
        ax[2].axvline(m, color=GREY, ls=":", lw=1)
    ax[2].set(title="1 步全挤到平均值 0.4，64 步回到 ±1", xlabel="生成的像素亮度", yticks=[], ylim=(0, 3))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color, fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=color + "18",
                                ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=fs + 1.5, color=color, weight="bold")
    ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top", fontsize=fs, linespacing=1.4)


def book_map(path):
    fig, ax = plt.subplots(figsize=(13, 5.9), layout="constrained")
    ax.set(xlim=(0, 13), ylim=(0.45, 6.5))
    ax.axis("off")
    box(ax, 0.15, 4.4, 2.3, 1.65, "简单分布", "高斯噪声\n全掩码序列\n01", NOISE)
    box(ax, 10.55, 4.45, 2.3, 1.6, "数据分布", "图像、视频、3D\n走到了吗？\n14", DATA)
    box(ax, 4.1, 4.45, 4.8, 1.6, "概率路径", "中间那一串逐渐变清晰的分布\n一步到位：02、03　逐步走：04–07\n频域里看：24", "#444444")
    for x0, x1 in ((2.5, 4.05), (8.95, 10.5)):
        ax.annotate("", xy=(x1, 5.25), xytext=(x0, 5.25), arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#444444"))
    cells = [("由谁刻画", "score：04、06\n速度场：07\n条件与引导：10", GREEN),
             ("怎么学", "去噪回归：04、05\n速度回归：07\n目标与权重：08\n网络：12", GREEN),
             ("怎么走", "SDE、ODE：06\n求解器与网格：09\n揭示顺序：19", GREEN),
             ("走在哪里", "潜空间、token：11、19\n高分辨率：13\n视频：17、18\n3D：20–23", ACCENT),
             ("走多少步、多贵", "沿轨迹蒸馏：15\n对齐分布：16\n省算力：13、25", ACCENT)]
    for i, (title, body, c) in enumerate(cells):
        x = 0.15 + i * 2.58
        box(ax, x, 1.35, 2.36, 2.25, title, body, c)
        ax.plot([x + 1.18, x + 1.18], [3.62, 3.98], color=GREY, lw=1.2)
    ax.plot([1.33, 0.15 + 4 * 2.58 + 1.18], [3.98, 3.98], color=GREY, lw=1.2)
    ax.plot([6.5, 6.5], [3.98, 4.38], color=GREY, lw=1.2)
    ax.text(6.5, 0.75, "26 世界模型：给路径加上动作条件并实时滚动　　27 进入研究：用这张图读论文、做实验",
            ha="center", fontsize=11, color="#444444")
    ax.text(6.5, 6.3, "数字是章号。绿色：框架本身　　红色：换空间、换步数", ha="center", va="center", fontsize=11, color="#444444")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    torch.set_num_threads(1)
    y, t = 0.2, 0.5
    print("hand point: x_hat", denoise(y, t), "v", velocity(y, t), "score", (t * denoise(y, t) - y) / (1 - t) ** 2,
          "eps_hat", (y - t * denoise(y, t)) / (1 - t))
    for K in (1, 2, 4, 8, 16, 64):
        s = sample(200_000, K)
        print(f"K={K:3d} mean {s.mean():+.3f} std {s.std():.3f} P(y>0) {(s > 0).mean():.3f} "
              f"within 0.1 of +-1: {(np.abs(np.abs(s) - 1) < 0.1).mean():.3f}")
    net = train_net()
    grid = np.linspace(-1.5, 1.5, 61)
    with torch.no_grad():
        for t in (0.2, 0.5, 0.8):
            inp = torch.tensor(np.stack([grid, np.full_like(grid, t)], 1), dtype=torch.float32)
            print(f"t={t}: max |net - v| = {np.abs(net(inp)[:, 0].numpy() - velocity(grid, t)).max():.3f}")
        y = torch.randn(20000, 1, generator=torch.Generator().manual_seed(5))
        for k in range(64):
            y = y + net(torch.cat([y, torch.full_like(y, k / 64)], 1)) / 64
        print("network, 64 steps: P(y>0) =", (y > 0).float().mean().item())
    one_pixel(out / "book00-one-pixel.png", net)
    book_map(out / "book00-map.png")


if __name__ == "__main__":
    main()
