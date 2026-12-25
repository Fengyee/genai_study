"""View-time grid and attention cost for 4-D generation (docs/book/23-native-3d-4d.md, section 6).

    .venv/bin/python scripts/figures/book23_viewtime.py --outdir docs/assets      # seconds
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BLUE, ORANGE, GREEN, GREY = "#1f5f99", "#da6a18", "#2e7d32", "#d5d5d5"


def grid(ax, colour, title, V=6, F=8):
    for v in range(V):
        for f in range(F):
            ax.add_patch(Rectangle((f + 0.06, v + 0.06), 0.88, 0.88, color=colour(v, f)))
    ax.set(xlim=(0, F), ylim=(V, 0), aspect="equal", xticks=[], yticks=[], xlabel="time", ylabel="view")
    ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    args = ap.parse_args()
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.1), layout="constrained", width_ratios=[1, 1, 1, 1.2])
    grid(ax[0], lambda v, f: BLUE if v == 1 else ORANGE if f == 5 else GREY,
         "real data: fixed-camera video (row)\nor static multi-view (column)")
    grid(ax[1], lambda v, f: BLUE if v == round(f * 5 / 7) else GREY, "input: one moving camera")
    grid(ax[2], lambda v, f: GREEN if (v == 3 or f == 2) else GREY, "factorised attention\nof token at (view 3, time 2)")
    n = 256
    k = np.array([2, 4, 8, 16, 32])
    joint, fac = (k * k * n) ** 2.0, k * k * n * (k * n + k * n)
    ax[3].loglog(k, joint, "o-", color=ORANGE, label="joint over all views and times")
    ax[3].loglog(k, fac, "s-", color=GREEN, label="view attention + time attention")
    ax[3].set_xticks(k, [str(i) for i in k]); ax[3].minorticks_off()
    ax[3].set_xlabel("views = frames"); ax[3].set_ylabel("attention pairs"); ax[3].legend(fontsize=8)
    for a, b, c in zip(k, joint, fac):
        print(f"V=F={a:2d}: joint {b:.3e} factorised {c:.3e} ratio {b / c:.1f}")
    fig.savefig(Path(args.outdir) / "book23-view-time.png", dpi=160)


if __name__ == "__main__":
    main()
