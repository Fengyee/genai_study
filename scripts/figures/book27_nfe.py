"""Fair step-count comparison for docs/book/27-research.md: steps versus network evaluations.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book27_nfe.py --outdir docs/assets

One-dimensional flow (t=0 noise, t=1 data) with the exact velocity of the two-mode mixture
0.7 N(1, 0.2^2) + 0.3 N(-1, 0.2^2). Euler uses one evaluation per step, Heun two. The error is the
mean distance to a 4000-step Heun reference started from the same noise. Writes book27-nfe.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book27_common import ACCENT, DATA, DPI, plt  # noqa: E402

MEANS, WEIGHTS, STD = np.array([1.0, -1.0]), np.array([0.7, 0.3]), 0.2


def velocity(y, t):
    var = t**2 * STD**2 + (1 - t) ** 2
    d = y[:, None] - t * MEANS
    w = WEIGHTS * np.exp(-0.5 * d**2 / var + 0.5 * (d**2).min(1, keepdims=True) / var)
    w /= w.sum(1, keepdims=True)
    slope = (t * STD**2 - (1 - t)) / var            # Cov(x - eps, x_t) / Var(x_t) within a component
    return (w * (MEANS + slope * d)).sum(1)


def integrate(y, steps, heun):
    h = 1 / steps
    for k in range(steps):
        v = velocity(y, k * h)
        y = y + h * v if not heun else y + h / 2 * (v + velocity(y + h * v, (k + 1) * h))
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    out = parser.parse_args().outdir
    y0 = np.random.default_rng(0).standard_normal(20000)
    ref = integrate(y0, 4000, True)
    steps = np.array([2, 3, 4, 6, 8, 12, 16, 32, 64])
    err = {heun: np.array([np.abs(integrate(y0, s, heun) - ref).mean() for s in steps]) for heun in (False, True)}
    for i, s in enumerate(steps):
        print(f"steps {s:3d}: Euler {err[False][i]:.4f} (NFE {s})   Heun {err[True][i]:.4f} (NFE {2 * s})")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained", sharey=True)
    for a, cost, label, title in ((ax[0], 1, "步数", "按步数画：Heun 看起来全面领先"),
                                  (ax[1], 2, "NFE（网络调用次数）", "按 NFE 画：4 次调用时 Euler 更准")):
        a.loglog(steps, err[False], "o-", color=DATA, label="Euler，每步 1 次调用")
        a.loglog(steps * cost, err[True], "s-", color=ACCENT, label="Heun，每步 2 次调用")
        ticks = [2, 4, 8, 16, 32, 64, 128]
        a.set_xticks(ticks, [str(v) for v in ticks])
        a.minorticks_off()
        a.set(xlabel=label, title=title)
        a.legend(fontsize=10)
        a.grid(alpha=0.25)
    ax[0].set_ylabel("到精确轨迹终点的平均误差")
    fig.savefig(out / "book27-nfe.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
