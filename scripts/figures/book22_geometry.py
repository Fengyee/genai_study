"""Pluecker rays and epipolar attention masks for docs/book/22-multiview-reconstruction.md.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book22_geometry.py --outdir docs/assets
"""
import argparse

import numpy as np
from book22_common import BLUE, DPI, GRAY, GREEN, ORANGE, line_distance, look_at, pixel_rays, pluecker, plt, project

FOCAL, RADIUS = 1.2, 2.0      # focal length in image widths; camera distance


def pluecker_figure(path):
    fig = plt.figure(figsize=(13.5, 4.4), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.75])
    a = left.subplots()
    # Everything lies in the plane x = 0; the moment points along x (out of the page).
    o, d = np.array([0.0, 2.0]), np.array([0.6, -0.8])
    foot = o - (o @ d) * d
    t = np.array([-0.7, 3.6])
    a.plot(*(o[:, None] + d[:, None] * t), color=BLUE, lw=2)
    for s, name in [(0.0, "$o$"), (1.0, "$o+1\\cdot d$"), (3.0, "$o+3\\cdot d$")]:
        p = o + s * d
        a.plot(*p, "o", color=ORANGE, ms=7)
        a.annotate(name, p, xytext=(8, 5), textcoords="offset points", fontsize=11)
        a.plot([0, p[0]], [0, p[1]], color=GRAY, lw=0.9, ls=":")
    a.plot([0, foot[0]], [0, foot[1]], color=GREEN, lw=2.4)
    a.annotate("垂足距离 = |m| = 1.2", foot, xytext=(10, 2), textcoords="offset points",
               color=GREEN, fontsize=11)
    a.plot(0, 0, "k+", ms=12, mew=2)
    a.annotate("原点", (0, 0), xytext=(-30, -14), textcoords="offset points", fontsize=11)
    a.set(xlim=(-0.7, 2.9), ylim=(-0.75, 2.75), xlabel="y", ylabel="z", aspect="equal")
    a.set_title("同一条光线，三个取点，同一个 m = o × d")
    R, c = look_at(20, 0, RADIUS)
    P = pluecker(*pixel_rays(R, c, 32, FOCAL))
    ax = right.subplots(2, 3)
    names = ["$d_x$", "$d_y$", "$d_z$", "$m_x$", "$m_y$", "$m_z$"]
    for i, b in enumerate(ax.flat):
        im = b.imshow(P[..., i], cmap="RdBu_r", vmin=-1, vmax=1)
        b.set_title(names[i]), b.set_xticks([]), b.set_yticks([])
    right.colorbar(im, ax=ax, shrink=0.8)
    right.suptitle("一个 32×32 视角的 Plücker 光线图：6 个通道")
    fig.savefig(path, dpi=DPI)
    print("|d.m| max", np.abs((P[..., :3] * P[..., 3:]).sum(-1)).max())


def epipolar_figure(path):
    n = 32
    R1, o1 = look_at(20, 0, RADIUS)
    X = np.array([0.35, -0.25, 0.20])                       # a surface point seen by view 1
    uv = project(X, R1, o1, FOCAL)
    ij = np.floor((uv + 0.5) * n).astype(int)               # (column, row) of its token
    ray1 = pluecker(*pixel_rays(R1, o1, n, FOCAL))
    q = ray1[ij[1], ij[0]]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), layout="constrained")
    ax[0].imshow(np.zeros((n, n)), cmap="Greys", vmin=0, vmax=1)
    ax[0].plot(*ij, "s", color=ORANGE, ms=8)
    ax[0].set_title("视角 1：一个查询 token")
    for a, (el, az) in zip(ax[1:3], [(20, 45), (20, 90)]):
        R2, o2 = look_at(el, az, RADIUS)
        ray2 = pluecker(*pixel_rays(R2, o2, n, FOCAL))
        dist = line_distance(q[None, None], ray2)
        a.imshow(dist, cmap="Blues_r", vmin=0, vmax=0.6)
        hit = (project(X, R2, o2, FOCAL) + 0.5) * n - 0.5
        a.plot(*hit, "*", color=ORANGE, ms=15, mec="k")
        a.set_title(f"视角 2（方位差 {az}°）：两光线距离")
    # Fraction of tokens kept, averaged over all queries, as a function of the band half width.
    R2, o2 = look_at(20, 90, RADIUS)
    ray2 = pluecker(*pixel_rays(R2, o2, n, FOCAL)).reshape(-1, 6)
    D = line_distance(ray1.reshape(-1, 1, 6), ray2[None])
    token = RADIUS / FOCAL / n                              # width of one token at the object
    widths = np.linspace(0.25, 6, 24)
    frac = [(D < w * token).mean() for w in widths]
    ax[3].plot(widths, np.array(frac) * 100, color=BLUE, lw=2)
    f1 = (D < token).mean()
    ax[3].plot(1, f1 * 100, "o", color=ORANGE)
    ax[3].annotate(f"半宽 1 个 token：{f1 * 100:.1f}%", (1, f1 * 100), xytext=(12, -6),
                   textcoords="offset points", fontsize=11)
    ax[3].set(xlabel="掩码带的半宽（token）", ylabel="保留的键（%）", title="掩码保留的比例（90°）", ylim=(0, None))
    for a in ax[:3]:
        a.set_xticks([]), a.set_yticks([])
        a.spines[:].set_visible(True)
    fig.savefig(path, dpi=DPI)
    print(f"token width at object {token:.4f}; kept with half width 1: {f1:.4f} = {f1 * n * n:.1f} keys")
    # True correspondences always survive the mask: random points, distance in token widths.
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.4, 0.4, (2000, 3))
    a1 = np.floor((project(pts, R1, o1, FOCAL) + 0.5) * n).astype(int)
    a2 = np.floor((project(pts, R2, o2, FOCAL) + 0.5) * n).astype(int)
    ok = ((a1 >= 0) & (a1 < n) & (a2 >= 0) & (a2 < n)).all(-1)
    r2 = ray2.reshape(n, n, 6)
    dd = line_distance(ray1[a1[ok, 1], a1[ok, 0]], r2[a2[ok, 1], a2[ok, 0]]) / token
    print(f"true matches: max distance {dd.max():.2f} tokens, inside half width 1: {(dd < 1).mean():.3f}")


def numbers():
    o, d = np.array([0, 0, 2.0]), np.array([0, 0.6, -0.8])
    print("m at o, o+1d, o+3d:", [np.cross(o + s * d, d).round(6).tolist() for s in (0, 1, 3)])
    q = pluecker(np.array([0, 0, 2.0]), np.array([0, 0.0, -1.0]))
    p = pluecker(np.array([1.0, 0.5, 0.0]), np.array([-1.0, 0.0, 0.0]))
    print("line distance example:", line_distance(p, q))
    for el in (0, 30, 60):
        R1, _ = look_at(el, 0, 1)
        R2, _ = look_at(el, 90, 1)
        print(f"elevation {el}: angle between view directions "
              f"{np.degrees(np.arccos(R1[2] @ R2[2])):.1f} deg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = ap.parse_args().outdir
    numbers()
    pluecker_figure(f"{out}/book22-plucker.png")
    epipolar_figure(f"{out}/book22-epipolar.png")
