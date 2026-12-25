"""Roofline, quantization and decision-flow figures for docs/book/25-efficient-high-resolution.md.

The left roofline panel is measured on the machine that runs the script (one thread); the middle
panel uses published peak numbers of an example GPU. About 60 seconds of CPU time.
Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book25_hardware.py --outdir docs/assets
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C_A, C_B, C_C, C_D, C_E, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#b03a2e", "#8a8a8a"
DPI = 160


def layer_time(fn, items, repeat):
    """Mean CPU time per item; each item keeps its fastest repeat, which filters out other processes."""
    fastest = np.full(len(items), np.inf)
    for _ in range(repeat):
        for i, item in enumerate(items):               # cycling evicts the previous weights from cache
            t = time.process_time()
            fn(item)
            fastest[i] = min(fastest[i], time.process_time() - t)
    return fastest.mean()


def measured_roofline():
    """Matmul X W with W cycling through 1 GiB of weights, so every layer reads its weights from DRAM."""
    torch.set_num_threads(1)
    d = 2048
    weights = [torch.randn(d, d) for _ in range(64)]
    band = 4 * d * d / layer_time(lambda w: torch.dot(w.view(-1), w.view(-1)), weights, 12)
    a = torch.randn(d, d)
    peak = 2 * d**3 / layer_time(lambda w: a @ w, weights[:3], 5)
    pts = []
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        x, y = torch.randn(n, d), torch.empty(n, d)
        use = weights if n <= 64 else weights[:16]
        dt = layer_time(lambda w: torch.mm(x, w, out=y), use, 6)
        pts.append((n, 2 * n * d * d / (4 * (d * d + 2 * n * d)), 2 * n * d * d / dt))
    peak = max([peak] + [p[2] for p in pts])           # the roof is the best rate seen anywhere
    print(f"measured peak {peak / 1e9:.1f} GFLOP/s, read bandwidth {band / 1e9:.1f} GB/s, balance {peak / band:.1f} FLOP/B")
    for n, i, f in pts:
        print(f"  N={n:5d}  I={i:8.2f} FLOP/B  {f / 1e9:7.2f} GFLOP/s  roof {min(peak, band * i) / 1e9:7.2f}")
    return peak, band, np.array(pts)


def roofline(path):
    peak, band, pts = measured_roofline()
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.7), layout="constrained")
    x = np.logspace(-1.5, 3.5, 200)
    ax[0].loglog(x, np.minimum(peak, band * x) / 1e9, color=C_REF, lw=2.5, label="屋顶线（实测峰值与读带宽）")
    ax[0].loglog(pts[:, 1], pts[:, 2] / 1e9, "o", color=C_A, label="实测：N 个 token 乘 2048×2048 权重")
    for n, i, f in pts[::2]:
        ax[0].annotate(f"N={int(n)}", (i, f / 1e9), xytext=(5, -13), textcoords="offset points", fontsize=8)
    ax[0].axvline(peak / band, color=C_E, ls=":", lw=1.2)
    ax[0].set_title("本机 CPU 单线程"), ax[0].set_ylabel("GFLOP/s")
    pi, beta = 312e12, 2.0e12
    ax[1].loglog(x, np.minimum(pi, beta * x) / 1e12, color=C_REF, lw=2.5, label="屋顶线：312 TFLOP/s，2.0 TB/s")
    d, N = 3072, 4096
    ops = [("逐元素相加\nI=0.17", 1 / 6, C_B, (8, -4)),
           ("自回归解码的线性层\nN=1，I=1.0", d / (d + 2), C_D, (8, -14)),
           ("一层 N=64\nI=61", 64 * d / (d + 128), C_C, (-60, 4)),
           ("扩散 DiT 线性层\nN=4096，I=1117", N * d / (d + 2 * N), C_A, (-48, -34))]
    for name, i, col, off in ops:
        y = min(pi, beta * i) / 1e12
        ax[1].plot([i], [y], "o", ms=8, color=col)
        ax[1].annotate(name, (i, y), xytext=off, textcoords="offset points", fontsize=8.5, color=col)
    ax[1].axvline(pi / beta, color=C_E, ls=":", lw=1.2)
    ax[1].text(pi / beta * 1.1, 0.08, "平衡点\n156 FLOP/B", color=C_E, fontsize=9)
    ax[1].text(0.05, 150, "带宽瓶颈区", fontsize=11), ax[1].text(330, 1.5, "算力瓶颈区", fontsize=11)
    ax[1].set_title("示例 GPU（A100 级公开规格）的理论上限"), ax[1].set_ylabel("TFLOP/s")
    for a in ax:
        a.set_xlabel("运算强度 I（FLOP / 内存读写字节）"), a.grid(alpha=0.3)
    ax[0].legend(loc="lower right"), ax[1].legend(loc="upper left")
    ax[1].set_ylim(0.04, 1200)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- quantization
def quantize(x, bits, limit):
    q = 2 ** (bits - 1) - 1
    delta = limit / q
    return np.clip(np.round(x / delta), -q, q) * delta


def sqnr(x, y):
    return 10 * np.log10((x**2).sum() / ((x - y) ** 2).sum())


def quantization(path):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200_000)
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    bits = np.arange(3, 9)
    print("bits, SQNR(max scaling), Delta^2/12 prediction, with one 20-sigma outlier")
    out_x = np.append(x, 20.0)
    clean, pred, dirty = [], [], []
    for b in bits:
        m = np.abs(x).max()
        delta = m / (2 ** (b - 1) - 1)
        clean.append(sqnr(x, quantize(x, b, m)))
        pred.append(-10 * np.log10(delta**2 / 12))
        dirty.append(sqnr(out_x, quantize(out_x, b, 20.0)))
        print(f"  {b}  {clean[-1]:.2f}  {pred[-1]:.2f}  {dirty[-1]:.2f}")
    ax[0].plot(bits, pred, "-", color=C_REF, lw=2, label="公式：噪声 Δ²/12")
    ax[0].plot(bits, clean, "o", color=C_A, label="实测：标准高斯")
    ax[0].plot(bits, dirty, "s", color=C_B, label="实测：混入 1 个 20σ 离群值")
    ax[0].set_xlabel("位宽 b"), ax[0].set_ylabel("信号 / 量化噪声（dB）")
    ax[0].set_title("每多 1 位约 +6 dB；离群值吃掉位数"), ax[0].legend(), ax[0].grid(alpha=0.3)

    # Activation scale drifting over the denoising trajectory: one global step size or one per timestep.
    u = np.linspace(0, 1, 25)
    scale = 0.5 + 3.5 * u**2                            # illustrative drift of the activation std
    acts = scale[:, None] * rng.standard_normal((len(u), 20_000))
    glob = np.abs(acts).max()
    for lab, col, lim in (("一个全局步长", C_B, lambda a: glob), ("每个时间步各自校准", C_A, lambda a: np.abs(a).max())):
        val = np.array([sqnr(a, quantize(a, 4, lim(a))) for a in acts])
        ax[1].plot(u, val, "-o", ms=3, color=col, label=lab)
        print(f"4-bit activations, {lab}: SQNR at u=0 {val[0]:.2f}, at u=1 {val[-1]:.2f}")
    ax[1].set_xlabel("扩散时间 u（1 = 噪声端）"), ax[1].set_ylabel("4 位激活的 SQNR（dB）")
    ax[1].set_title("激活幅度随时间变 8 倍（构造的例子）"), ax[1].legend(), ax[1].grid(alpha=0.3)

    # Low-rank absorption: a weight whose outlier channels sit in a few columns.
    n = 512
    w = rng.standard_normal((n, n))
    w[:, rng.choice(n, 8, replace=False)] *= 15
    uu, s, vt = np.linalg.svd(w, full_matrices=False)
    ranks = [0, 2, 4, 6, 8, 12, 16, 32, 64]
    errs = []
    for r in ranks:
        low = (uu[:, :r] * s[:r]) @ vt[:r]
        res = w - low
        q = quantize(res, 4, np.abs(res).max())
        errs.append(np.linalg.norm(res - q) / np.linalg.norm(w))
        print(f"  rank {r:2d}  max|R| {np.abs(res).max():6.2f}  relative weight error {errs[-1]:.4f}")
    ax[2].plot(ranks, np.array(errs) * 100, "-o", color=C_A)
    ax[2].axvline(8, color=C_E, ls=":")
    ax[2].text(9.5, max(errs) * 92, "离群列数 = 8", color=C_E)
    ax[2].set_xlabel("16 位低秩分支的秩 r"), ax[2].set_ylabel("权重相对误差（%）")
    ax[2].set_title("低秩分支先吸走离群方向，再量化残差"), ax[2].grid(alpha=0.3), ax[2].set_ylim(0)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- decision flow
def flowchart(path):
    fig, ax = plt.subplots(figsize=(12.6, 8.4), layout="constrained")
    ax.set_xlim(0, 12.6), ax.set_ylim(0, 8.7), ax.axis("off")

    def box(x, y, w, h, text, col, size=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=col + "18", ec=col, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)

    def arrow(p, q, text=None, dx=0.0, dy=0.12):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.4))
        if text:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2 + dy, text, fontsize=10, ha="center", color="#444444")

    qs = [
        ("① 量端到端时间：\n文本编码、去噪循环、VAE 解码各占多少？", "解码器或编码器占大头", "分块解码 / 换小解码器 / 先卸载文本编码器"),
        ("② 量步数：\n少走几步，质量掉多少？", "步数还多（≥20）", "高阶求解器（09 章）→ 蒸馏（15、16 章）\n→ 不能重训就跨步缓存（§6）"),
        ("③ 量每步：\n注意力 / 线性层 = N/(6d)，超过 1 吗？", "N ≳ 6d，注意力主导", "稀疏 / 窗口 / K、V 下采样（§2、§3）"),
        ("④ 量 token：\n低分辨率先走，细节集中不集中？", "N 本身太大", "高压缩潜空间（13 章）/ 分阶段采样（§4）\n/ 区域自适应（§5）"),
        ("⑤ 量瓶颈：\n算子的运算强度在平衡点哪边？", "带宽瓶颈", "算子融合、减少读写、权重量化（§7）"),
        ("⑥ 量数值范围：\n激活随时间步漂移吗？有离群值吗？", "算力瓶颈且硬件有低精度单元", "权重与激活一起量化（§8）"),
    ]
    h, gap = 1.02, 0.36
    for i, (q, cond, act) in enumerate(qs):
        y = 8.7 - 0.1 - (i + 1) * h - i * gap
        box(0.15, y, 4.5, h, q, C_A)
        box(8.0, y, 4.45, h, act, C_C)
        arrow((4.72, y + h / 2), (7.94, y + h / 2), cond)
        if i < len(qs) - 1:
            arrow((2.4, y - 0.05), (2.4, y - gap + 0.05))
            ax.text(2.55, y - gap / 2, "否则 / 做完后继续", fontsize=9, va="center", color="#444444")
    ax.text(0.15, 0.16, "每做一项就回到 ① 重新计时：瓶颈会转移，省下的 FLOPs 要用墙钟时间验收。", fontsize=11, color=C_E)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    flowchart(out / "book25-decision.png")
    quantization(out / "book25-quantization.png")
    roofline(out / "book25-roofline.png")
