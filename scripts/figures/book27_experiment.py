"""A paired multi-seed toy experiment for docs/book/27-research.md.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book27_experiment.py --outdir docs/assets

Question: with everything else fixed, does logit-normal(0,1) time sampling beat uniform time
sampling for flow matching on a 2-D checkerboard? One variable, SEEDS training seeds; the two arms
of a seed share the initial weights, the data, the noise and the uniform numbers behind the
training times. Prints the numbers quoted in the chapter and writes book27-paired-seeds.png. About 1 min of CPU time.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book27_common import ACCENT, DATA, DPI, GREY, NOISE, T975, plt  # noqa: E402

SEEDS, WIDTH, STEPS, BATCH = 10, 64, 4000, 256
NFES = (4, 16, 64)


def checkerboard(shape, gen):
    """Uniform on the 8 dark squares of a 4x4 board on [-2, 2]^2."""
    col = torch.randint(0, 4, shape, generator=gen)
    row = 2 * torch.randint(0, 2, shape, generator=gen) + col % 2
    return torch.stack([col, row], -1) - 2 + torch.rand(*shape, 2, generator=gen)


def init(gen):
    sizes = [2 + 4, WIDTH, WIDTH, WIDTH, 2]
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        w = torch.randn(SEEDS, a, b, generator=gen) / a**0.5
        params += [torch.cat([w, w]), torch.zeros(2 * SEEDS, 1, b)]     # both arms start identical
    return [p.requires_grad_() for p in params]


def net(params, x, t):                              # x: [2 SEEDS, batch, 2], t: [2 SEEDS, batch, 1]
    h = torch.cat([x, t, torch.sin(np.pi * t), torch.cos(np.pi * t), torch.sin(2 * np.pi * t)], -1)
    for i in range(0, len(params), 2):
        h = torch.baddbmm(params[i + 1], h, params[i])
        if i + 2 < len(params):
            h = torch.nn.functional.silu(h)
    return h


def train(gen):
    params = init(gen)
    opt = torch.optim.Adam(params, 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x = checkerboard((SEEDS, BATCH), gen).repeat(2, 1, 1)
        eps = torch.randn(SEEDS, BATCH, 2, generator=gen).repeat(2, 1, 1)
        q = torch.rand(SEEDS, BATCH, 1, generator=gen).clamp(1e-5, 1 - 1e-5)
        t = torch.cat([q, torch.sigmoid(torch.special.ndtri(q))])       # arm A uniform, arm B logit-normal(0, 1)
        loss = ((net(params, (1 - t) * eps + t * x, t) - (x - eps)) ** 2).mean((1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return [p.detach() for p in params]


@torch.no_grad()
def sliced_w2(params, nfe, gen, n=10000, proj=64):
    y = torch.randn(1, n, 2, generator=gen).repeat(2 * SEEDS, 1, 1)     # the same starting noise for every model
    for k in range(nfe):
        y = y + net(params, y, torch.full((2 * SEEDS, n, 1), k / nfe)) / nfe
    ref = checkerboard((n,), gen)
    angle = torch.arange(proj) * np.pi / proj
    d = torch.stack([angle.cos(), angle.sin()])
    gap = (y @ d).sort(1).values - (ref @ d).sort(0).values
    floor = ((checkerboard((n,), gen) @ d).sort(0).values - (ref @ d).sort(0).values).pow(2).mean().sqrt()
    return gap.pow(2).mean((1, 2)).sqrt().view(2, SEEDS).numpy(), floor.item(), y


def summary(d):
    n = len(d)
    half = T975[n - 1] * d.std(ddof=1) / n**0.5
    return d.mean(), half


def report(res):
    for nfe, (a, b) in res.items():
        diff = b - a
        m, h = summary(diff)
        unpaired = T975[2 * SEEDS - 2] * np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / SEEDS)
        m3, h3 = summary(diff[:3])
        print(f"NFE {nfe}: A {a.mean():.2f} (sd {a.std(ddof=1):.2f})  B {b.mean():.2f} (sd {b.std(ddof=1):.2f})  "
              f"B-A {m:+.2f} +- {h:.2f} (paired)  +- {unpaired:.2f} (unpaired)  sd(diff) {diff.std(ddof=1):.2f}  "
              f"corr {np.corrcoef(a, b)[0, 1]:.2f}  first 3 seeds {m3:+.2f} +- {h3:.2f}")
        print("   diff", np.round(diff, 2))


def plot(res, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    a, b = res[64]
    for u, v in zip(a, b):
        ax[0].plot([0, 1], [u, v], color=ACCENT if v > u else DATA, lw=1.3, alpha=0.75, marker="o", ms=5)
    ax[0].set(xticks=[0, 1], xticklabels=["A：均匀", "B：logit-normal"], xlim=(-0.35, 1.35), ylabel="100 × sliced W2（越低越好）",
              title="64 步：10 个种子，每条线是一对")
    diff = b - a
    unpaired = T975[2 * SEEDS - 2] * np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / SEEDS)
    rows = [("3 个种子，配对", *summary(diff[:3]), GREY), ("10 个种子，不配对", diff.mean(), unpaired, NOISE),
            ("10 个种子，配对", *summary(diff), DATA)]
    for i, (name, m, h, c) in enumerate(rows):
        ax[1].errorbar(m, i, xerr=h, color=c, fmt="o", capsize=5, lw=2.4, ms=7)
        ax[1].text(0.06, i + 0.16, f"{name}：{m:+.2f} ± {h:.2f}", ha="left", color=c, fontsize=10.5)
    ax[1].axvline(0, color="k", lw=1, ls=":")
    ax[1].set(yticks=[], ylim=(-0.5, 2.6), xlabel="B − A 的 95% 置信区间", title="同一批数据，三种算法")
    n = np.array([2, 3, 4, 5, 6, 8, 10])
    ax[2].plot(n, [T975[k - 1] / k**0.5 for k in n], "o-", color=DATA)
    for k in (2, 3, 5, 10):
        w = T975[k - 1] / k**0.5
        ax[2].annotate(f"{w:.2f}", (k, w), textcoords="offset points", xytext=(9, 6), fontsize=10)
    ax[2].set(xlabel="种子数 n", ylabel="区间半宽 ÷ 差值的标准差", ylim=(0, 10), xlim=(1.5, 11), title="从 3 个加到 5 个种子最划算")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--cache", type=Path, help="npz file: read results if it exists, else train and write it")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cache and args.cache.exists():
        stored = np.load(args.cache)
        res = {nfe: tuple(stored[str(nfe)]) for nfe in NFES}
    else:
        params = train(torch.Generator().manual_seed(0))
        res = {}
        for nfe in NFES:
            sw, floor, _ = sliced_w2(params, nfe, torch.Generator().manual_seed(100 + nfe))
            res[nfe] = tuple(100 * sw)
            print(f"NFE {nfe}: data-vs-data floor {100 * floor:.2f}")
        if args.cache:
            np.savez(args.cache, **{str(k): np.stack(v) for k, v in res.items()})
    report(res)
    plot(res, args.outdir / "book27-paired-seeds.png")


if __name__ == "__main__":
    main()
