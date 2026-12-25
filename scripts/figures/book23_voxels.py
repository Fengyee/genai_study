"""Active-voxel counts of surfaces (docs/book/23-native-3d-4d.md, section 4).

A voxel of the N^3 grid on [0,1]^3 is active when the surface passes through it.
Smooth shapes: sign change of the implicit function over the 8 corners.
Thin wire frame: dense samples on the cylinder surfaces, unique voxel ids.

Run from the repository root (under one minute, CPU):
    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book23_voxels.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NS = [16, 32, 64, 128, 256]


def sphere(x, y, z, r=0.4):
    return np.sqrt(x**2 + y**2 + z**2) - r


def torus(x, y, z, R=0.3, r=0.1):
    return np.sqrt((np.sqrt(x**2 + y**2) - R) ** 2 + z**2) - r


def gyroid(x, y, z, k=2 * np.pi * 3):                    # three periods inside a ball of radius 0.45
    g = np.sin(k * x) * np.cos(k * y) + np.sin(k * y) * np.cos(k * z) + np.sin(k * z) * np.cos(k * x)
    return np.maximum(g / k, np.sqrt(x**2 + y**2 + z**2) - 0.45)


def active(f, n):
    """Boolean [n,n,n]: does the sign of f change over the corners of the voxel?"""
    g = np.linspace(-0.5, 0.5, n + 1, dtype=np.float32) + 1e-5
    inside = f(g[:, None, None], g[None, :, None], g[None, None, :]) < 0
    lo, hi = inside.copy(), inside.copy()
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        lo, hi = lo[tuple(a)] & lo[tuple(b)], hi[tuple(a)] | hi[tuple(b)]
    return hi & ~lo


def wire_points(m=400_000, side=0.5, r=0.006, seed=0):
    """Twelve cube edges as thin cylinders, rotated to a generic orientation."""
    rng, pts = np.random.default_rng(seed), []
    for ax in range(3):
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                p = np.empty((m, 3)); a = rng.uniform(0, 2 * np.pi, m)
                p[:, ax] = rng.uniform(-side / 2, side / 2, m)
                p[:, (ax + 1) % 3] = s1 * side / 2 + r * np.cos(a)
                p[:, (ax + 2) % 3] = s2 * side / 2 + r * np.sin(a)
                pts.append(p)
    rot, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    return np.concatenate(pts) @ rot.T


def count_points(p, n):
    i = np.floor((p + 0.5) * n).astype(np.int64)
    return len(np.unique(i[:, 0] * n * n + i[:, 1] * n + i[:, 2]))


def pooled(a):                                             # 2^3 packing: a token is kept if any child is active
    n = a.shape[0] // 2
    return a.reshape(n, 2, n, 2, n, 2).any((1, 3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    args = ap.parse_args()
    counts = {}
    for name, f in (("sphere", sphere), ("torus", torus), ("gyroid", gyroid)):
        counts[name] = [int(active(f, n).sum()) for n in NS]
    wire = wire_points()
    counts["wire frame"] = [count_points(wire, n) for n in NS]
    area = {"sphere": 4 * np.pi * 0.4**2, "torus": 4 * np.pi**2 * 0.3 * 0.1}
    print("N          ", NS)
    for name, c in counts.items():
        slopes = np.diff(np.log2(c))
        print(f"{name:11s}", c, "slopes", np.round(slopes, 2), "fraction at 64: %.2f%%" % (100 * c[2] / 64**3))
        if name in area:
            print("   prediction 1.5 A N^2:", [round(1.5 * area[name] * n * n) for n in NS], "A=%.3f" % area[name])
    for name, f in (("sphere", sphere), ("torus", torus), ("gyroid", gyroid)):
        a = active(f, 64); p = pooled(a).sum()
        print(f"{name}: N=64 active {a.sum()}, after 2^3 packing {p} tokens, ratio {a.sum() / p:.2f}, "
              f"dense 32^3/{p} = {32**3 / p:.1f}, attention pairs ratio {(32**3 / p) ** 2:.0f}")
    r = np.random.default_rng(0).normal(size=(2_000_000, 3)); r /= np.linalg.norm(r, axis=1, keepdims=True)
    print("E|n|_1 = %.4f" % np.abs(r).sum(1).mean())
    side = np.maximum(np.abs(r[:, 0]), np.abs(r[:, 1]))
    for th in (0.3, 0.5, 0.7):
        print(f"texture coverage of a sphere, cos >= {th}: 4 side views {np.mean(side >= th):.3f}, "
              f"6 axis views {np.mean(np.abs(r).max(1) >= th):.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained", width_ratios=[1.25, 1, 1])
    n = np.array(NS)
    ax[0].loglog(n, n**3.0, "k-", lw=1); ax[0].text(70, 1.0e6, "dense $N^3$", ha="right", fontsize=9)
    for (name, c), col, m in zip(counts.items(), ("#1f5f99", "#da6a18", "#2e7d32", "#8a8a8a"), "osD^"):
        ax[0].loglog(n, c, m + "-", color=col, label=name, ms=5)
    ax[0].loglog(n, 1.5 * area["sphere"] * n**2, ":", color="k", label=r"$\frac{3}{2}AN^2$ (sphere)")
    ax[0].set_xticks(NS, [str(v) for v in NS]); ax[0].minorticks_off()
    ax[0].set_xlabel("grid resolution N"); ax[0].set_ylabel("active voxels L"); ax[0].legend(fontsize=8)
    ax[0].set_title("surface voxels grow like $N^2$", fontsize=10)
    for a, res in zip(ax[1:], (32, 64)):
        s = active(gyroid, res)[:, :, int(0.52 * res)]          # same height z = 0.02 in both panels
        a.imshow(s.T, cmap="Blues", vmin=0, vmax=1.4, origin="lower", interpolation="nearest")
        a.set(xticks=[], yticks=[]); a.set_title(f"gyroid, one slice, N={res}: {100 * s.mean():.0f}% active", fontsize=10)
    fig.savefig(Path(args.outdir) / "book23-voxel-count.png", dpi=160)


if __name__ == "__main__":
    main()
