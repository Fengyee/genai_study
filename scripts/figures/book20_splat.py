"""A tiny CPU Gaussian splatting renderer and the fitting experiments of chapter 20.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book20_splat.py --outdir docs/assets

Targets are rendered by ray quadrature from an analytic density field; the 3D
Gaussians are then fitted to those images. Writes book20-splat-demo.png and
book20-average.png. All draws use fixed seeds. Under 2 minutes on one idle CPU thread.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import font_manager
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book07_common import ACCENT, DATA, DPI, assignment, plt  # noqa: E402

_CJK = ["WenQuanYi Zen Hei", "PingFang SC", "Heiti SC", "Arial Unicode MS"]
_FOUND = {e.name for e in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in _CJK if f in _FOUND] + ["DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
H = 48            # image side in pixels
F = 62.0          # focal length in pixels
RADIUS = 3.2      # camera distance


def camera(azimuth, elevation):
    """World-to-camera rotation W and translation t (camera looks at the origin along +Z)."""
    ca, sa, ce, se = np.cos(azimuth), np.sin(azimuth), np.cos(elevation), np.sin(elevation)
    centre = RADIUS * np.array([ca * ce, sa * ce, se])
    z = -centre / RADIUS
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    W = np.stack((x, np.cross(z, x), z))
    return torch.tensor(W, dtype=torch.float32), torch.tensor(-W @ centre, dtype=torch.float32)


def pixels():
    v, u = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(H) + 0.5, indexing="ij")
    return torch.stack((u, v), -1).reshape(-1, 2) - H / 2


# ---------- target: analytic field rendered by quadrature ----------
def field(p):
    """Density and colour of a torus with a ball in the middle."""
    x, y, z = p.unbind(-1)
    ring = ((x**2 + y**2).sqrt() - 0.72) ** 2 + z**2
    d_ring, d_ball = ring.sqrt() - 0.2, (p**2).sum(-1).sqrt() - 0.36
    density = 40 * torch.sigmoid(-torch.minimum(d_ring, d_ball) / 0.02)
    ang = torch.atan2(y, x)
    ring_c = torch.stack((0.5 + 0.45 * torch.cos(ang), 0.5 + 0.45 * torch.cos(ang - 2.1),
                          0.5 + 0.45 * torch.cos(ang + 2.1)), -1)
    ball_c = torch.stack((0.95 + 0 * z, 0.75 + 0.5 * z, 0.2 + 0 * z), -1)
    return density, torch.where((d_ball < d_ring)[..., None], ball_c, ring_c)


def render_field(W, t, n=128, near=2.0, far=4.4):
    dirs = torch.cat((pixels() / F, torch.ones(H * H, 1)), -1)
    norm = dirs.norm(dim=-1, keepdim=True)
    dirs = (dirs / norm) @ W
    origin = -t @ W
    step = (far - near) / n
    l = near + (torch.arange(n) + 0.5) * step
    density, colour = field(origin + dirs[:, None] * l[None, :, None])
    a = 1 - torch.exp(-density * step)
    T = torch.cumprod(torch.cat((torch.ones(H * H, 1), 1 - a), 1), 1)
    return ((T[:, :-1] * a)[..., None] * colour).sum(1) + T[:, -1:]


# ---------- the splatting renderer ----------
def rotation(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
                        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
                        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), -1).view(-1, 3, 3)


def splat(theta, W, t):
    """theta: (K, 14) = centre 3, log-scale 3, quaternion 4, opacity logit 1, colour logit 3."""
    mu, logs, q, o, c = theta.split((3, 3, 4, 1, 3), -1)
    m = mu @ W.T + t                                       # centres in the camera frame
    X, Y, Z = m.unbind(-1)
    M = W @ (rotation(q) * logs.exp()[:, None])            # W Q S
    zero = torch.zeros_like(Z)
    J = torch.stack((F / Z, zero, -F * X / Z**2, zero, F / Z, -F * Y / Z**2), -1).view(-1, 2, 3)
    A = J @ M
    cov = A @ A.transpose(1, 2) + 0.1 * torch.eye(2)       # J W Sigma W^T J^T + a pixel blur
    order = torch.argsort(Z)
    grid, S = pixels(), cov[order]
    du = grid[:, :1] - F * (X / Z)[order]
    dv = grid[:, 1:] - F * (Y / Z)[order]
    det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] ** 2        # closed-form 2x2 inverse
    maha = (S[:, 1, 1] * du**2 - 2 * S[:, 0, 1] * du * dv + S[:, 0, 0] * dv**2) / det
    a = torch.sigmoid(o[order, 0]) * torch.exp(-0.5 * maha)
    T = torch.cumprod(torch.cat((torch.ones(H * H, 1), 1 - a), 1), 1)
    return (T[:, :-1] * a) @ torch.sigmoid(c[order]) + T[:, -1:]


def init(K, seed):
    g = torch.Generator().manual_seed(seed)
    mu = torch.rand(K, 3, generator=g) * torch.tensor([1.9, 1.9, 0.8]) - torch.tensor([.95, .95, .4])
    return torch.cat((mu, torch.full((K, 3), np.log(0.09)), torch.randn(K, 4, generator=g),
                      torch.full((K, 1), -1.0), torch.zeros(K, 3)), -1)


def fit(views, targets, K, seed, steps):
    theta = init(K, seed).requires_grad_()
    lr = torch.tensor([4e-3] * 3 + [1.5e-2] * 3 + [1.5e-2] * 4 + [4e-2] + [4e-2] * 3)
    opt = torch.optim.Adam([theta], lr=1.0, eps=1e-10)
    g = torch.Generator().manual_seed(100 + seed)
    for k in range(steps):
        i = int(torch.randint(len(views), (1,), generator=g))
        loss = (splat(theta, *views[i]) - targets[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.param_groups[0]["lr"] = 1.0
        before = theta.detach().clone()
        opt.step()
        with torch.no_grad():                               # per-attribute step sizes
            theta.copy_(before + (theta - before) * lr * (0.1 ** (k / steps)))
    return theta.detach()


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--K", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)

    views = [camera(2 * np.pi * i / 12 + 0.1 * (i % 3), e) for i, e in
             enumerate([0.35, 0.8, 1.2, 0.5, 0.95, 0.25] * 2)]
    held = [camera(2 * np.pi * (i + 0.5) / 8, e) for i, e in enumerate([0.45, 0.7, 1.0, 0.6] * 2)]
    targets = [render_field(*v) for v in views]
    truth = [render_field(*v) for v in held]

    def score(theta, reference=truth):
        return float(np.mean([psnr(splat(theta, *v), r) for v, r in zip(held, reference)]))

    fits = [fit(views, targets, args.K, s, args.steps) for s in (0, 1)]
    A, B = fits
    imgs_A = [splat(A, *v) for v in held]
    print(f"train/held-out PSNR: A {np.mean([psnr(splat(A,*v),t) for v,t in zip(views,targets)]):.1f}"
          f" / {score(A):.1f} dB, B held-out {score(B):.1f} dB, A vs B images {score(B, imgs_A):.1f} dB")
    print(f"white image PSNR: {np.mean([psnr(torch.ones_like(r), r) for r in truth]):.1f} dB")

    cost = torch.cdist(A[:, :3], B[:, :3]) ** 2
    match = assignment(cost.numpy().astype(np.float64))
    B_ot = B[torch.as_tensor(match)]
    perm = A[torch.randperm(args.K, generator=torch.Generator().manual_seed(5))]
    print(f"A shuffled vs A: image PSNR {score(perm, imgs_A):.1f} dB, "
          f"rms centre distance {float(((perm-A)[:, :3]**2).sum(-1).mean().sqrt()):.3f}")
    print(f"rms centre distance A-B: by index {float(((A-B)[:, :3]**2).sum(-1).mean().sqrt()):.3f},"
          f" after matching {float(((A-B_ot)[:, :3]**2).sum(-1).mean().sqrt()):.3f}")

    def mean_theta(P, Q):
        Q = Q.clone()
        flip = ((P[:, 6:10] * Q[:, 6:10]).sum(-1) < 0)      # q and -q are the same rotation
        Q[flip, 6:10] *= -1
        return (P + Q) / 2

    avg, avg_ot, avg_perm = mean_theta(A, B), mean_theta(A, B_ot), mean_theta(A, perm)
    for name, th in (("average A+shuffled A", avg_perm), ("average A+B by index", avg),
                     ("average A+B matched", avg_ot)):
        print(f"{name}: held-out PSNR {score(th):.1f} dB")

    with torch.no_grad():
        start = init(args.K, 0)
        fig, ax = plt.subplots(2, 4, figsize=(11.4, 5.9), layout="constrained")
        show = held[0], held[2]
        for r, v in enumerate(show):
            tgt = render_field(*v)
            for c, (name, img) in enumerate((("目标：密度场按射线求积", tgt),
                                             ("初始化：随机高斯", splat(start, *v)),
                                             (f"拟合后（K={args.K}）", splat(A, *v)))):
                ax[r, c].imshow(img.view(H, H, 3).clamp(0, 1), interpolation="nearest")
                ax[r, c].set_title(name if r == 0 else f"留出视角 PSNR {psnr(img, tgt):.1f} dB"
                                   if c else "另一留出视角", fontsize=11)
            # one-sigma ellipses of the most opaque Gaussians
            mu, logs, q, o, col = A.split((3, 3, 4, 1, 3), -1)
            W, t = v
            m = mu @ W.T + t
            M = W @ (rotation(q) * logs.exp()[:, None])
            X, Y, Z = m.unbind(-1)
            J = torch.stack((F/Z, 0*Z, -F*X/Z**2, 0*Z, F/Z, -F*Y/Z**2), -1).view(-1, 2, 3)
            cov = (J @ M @ M.transpose(1, 2) @ J.transpose(1, 2)).numpy()
            uv = (F * m[:, :2] / Z[:, None]).numpy() + H / 2 - 0.5
            phi = np.linspace(0, 2 * np.pi, 40)
            for k in torch.argsort(Z, descending=True).tolist():
                if torch.sigmoid(o[k, 0]) < 0.3:
                    continue
                L = np.linalg.cholesky(cov[k] + 1e-6 * np.eye(2))
                e = uv[k][:, None] + L @ np.stack((np.cos(phi), np.sin(phi)))
                ax[r, 3].plot(e[0], e[1], lw=0.8, color=torch.sigmoid(col[k]).numpy() * 0.9)
            ax[r, 3].set(xlim=(-0.5, H - 0.5), ylim=(H - 0.5, -0.5), aspect="equal")
            ax[r, 3].set_title("投影后的一倍标准差椭圆" if r == 0 else "同一组高斯，另一视角", fontsize=11)
        for x in ax.flat:
            x.set(xticks=[], yticks=[])
        fig.savefig(args.outdir / "book20-splat-demo.png", dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)

        fig, ax = plt.subplots(1, 6, figsize=(13.6, 2.9), layout="constrained")
        v, tgt = held[2], truth[2]
        for x, (name, th) in zip(ax, (("拟合 A", A), ("拟合 B（换随机种子）", B), ("A 打乱编号", perm),
                                      ("A 与打乱的 A 取平均", avg_perm), ("A、B 按编号平均", avg),
                                      ("A、B 最优匹配后平均", avg_ot))):
            img = splat(th, *v)
            x.imshow(img.view(H, H, 3).clamp(0, 1), interpolation="nearest")
            x.set_title(f"{name}\n{score(th):.1f} dB", fontsize=11,
                        color=ACCENT if "平均" in name else DATA)
            x.set(xticks=[], yticks=[])
        fig.savefig(args.outdir / "book20-average.png", dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)


if __name__ == "__main__":
    main()
