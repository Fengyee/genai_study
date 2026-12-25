"""Attention as learned kernel interpolation (docs/book/23-native-3d-4d.md, section 3).

One 2-D shape (disc plus thin bar), target = signed distance clipped to +-0.15 on [-1,1]^2.
Decoder f(x) = sum_i softmax_i(q(x) . k_i) m_i with q(x) = (x, y, |x|^2, 1).
  grid     keys frozen to a Gaussian kernel on a regular grid, one shared bandwidth and the values are fitted
  learned  keys (4 numbers) and value (1 number) of every latent are fitted

Run from the repository root (about one minute, CPU, one thread):
    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book23_kernel.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(1)
CLIP = 0.15


def sdf(p):
    disc = (p - torch.tensor([-0.4, 0.1])).norm(dim=-1) - 0.35
    q = (p - torch.tensor([0.35, 0.1])).abs() - torch.tensor([0.45, 0.05])
    bar = q.clamp_min(0).norm(dim=-1) + q.max(-1).values.clamp_max(0)
    return torch.minimum(disc, bar).clamp(-CLIP, CLIP)


def query(p):
    return torch.cat([p, (p**2).sum(-1, keepdim=True), torch.ones_like(p[:, :1])], -1)


def gaussian_keys(c, log_h):
    """-|x-c|^2/(2h^2) = q(x) . k   with   k = (c/h^2, -1/(2h^2), -|c|^2/(2h^2))."""
    w = torch.exp(-2 * log_h).expand(len(c), 1)
    return torch.cat([c * w, -w / 2, -(c**2).sum(-1, keepdim=True) * w / 2], -1)


def grid_centres(m):
    g = (torch.arange(m) + 0.5) / m * 2 - 1
    return torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)


def fit(m, learned, steps=1500, seed=0):
    torch.manual_seed(seed)
    c = grid_centres(m)
    log_h = torch.full((1, 1), float(np.log(1.0 / m)))
    values = sdf(c)[:, None].clone().requires_grad_()
    if learned:                                      # same start as the grid model, then free
        cen, lh = c.clone().requires_grad_(), log_h.expand(len(c), 1).clone().requires_grad_()
        bias = torch.zeros(len(c), 1).requires_grad_()
        params = [values, cen, lh, bias]
        pad = torch.tensor([[0.0, 0, 0, 1]])
        keys = lambda: gaussian_keys(cen, lh) + bias * pad
    else:
        log_h = log_h.clone().requires_grad_()
        params, cen, keys = [values, log_h], c, lambda: gaussian_keys(c, log_h)
    opt = torch.optim.Adam(params, lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-4)
    f = lambda p: (torch.softmax(query(p) @ keys().T, -1) @ values)[:, 0]
    for _ in range(steps):
        p = 2 * torch.rand(1024, 2) - 1
        loss = ((f(p) - sdf(p)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return f, cen.detach()


@torch.no_grad()
def evaluate(f, n=200):
    g = (torch.arange(n) + 0.5) / n * 2 - 1
    p = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    y, t = f(p), sdf(p)
    iou = ((y < 0) & (t < 0)).sum() / ((y < 0) | (t < 0)).sum()
    return (y - t).pow(2).mean().sqrt().item(), iou.item(), y.view(n, n), t.view(n, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    args = ap.parse_args()
    # identity check: Gaussian Nadaraya-Watson weights equal softmax attention weights
    c, p = grid_centres(4).double(), torch.rand(5, 2).double()
    nw = torch.exp(-torch.cdist(p, c) ** 2 / (2 * 0.3**2)); nw /= nw.sum(1, keepdim=True)
    att = torch.softmax(query(p) @ gaussian_keys(c, torch.tensor([[np.log(0.3)]])).T, -1)
    print("max |NW - attention| = %.1e" % (nw - att).abs().max())
    ms = {"grid": [3, 4, 6, 8, 12, 16, 24], "learned": [2, 3, 4, 6, 8]}
    curves, keep = {}, {}
    for kind, sizes in ms.items():
        curves[kind] = []
        for m in sizes:
            f, cen = fit(m, kind == "learned")
            rmse, iou, y, t = evaluate(f)
            scal = m * m * (5 if kind == "learned" else 1)
            curves[kind].append((m * m, scal, rmse, iou)); keep[kind, m] = (y, cen, iou)
            print(f"{kind:8s} M={m * m:4d} scalars={scal:4d} RMSE={rmse:.4f} IoU={iou:.3f}", flush=True)
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.7), layout="constrained", width_ratios=[1, 1, 1, 1.25])
    fig.get_layout_engine().set(h_pad=0.12)
    ext = [-1, 1, -1, 1]
    panels = [("target (clipped SDF)", t, None), ("16 fixed anchors, IoU %.2f" % keep["grid", 4][2], *keep["grid", 4][:2]),
              ("16 learned latents, IoU %.2f" % keep["learned", 4][2], *keep["learned", 4][:2])]
    for a, (title, y, cen) in zip(ax, panels):
        a.imshow(y.T, origin="lower", extent=ext, cmap="RdBu", vmin=-CLIP, vmax=CLIP)
        a.contour(y.T, levels=[0], extent=ext, colors="k", linewidths=1.2)
        if cen is not None:
            a.plot(*cen.T, ".", color="#111111", ms=4)
        a.set(xticks=[], yticks=[], xlim=(-1, 1), ylim=(-1, 1)); a.set_title(title, fontsize=10, pad=6)
    for kind, col, mk in (("grid", "#da6a18", "s--"), ("learned", "#1f5f99", "o-")):
        d = np.array(curves[kind])
        ax[3].loglog(d[:, 1], d[:, 2], mk, color=col, label="fixed anchors" if kind == "grid" else "learned latents")
    ax[3].set_yticks([0.003, 0.01, 0.03], ["0.003", "0.01", "0.03"]); ax[3].set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
    ax[3].minorticks_off(); ax[3].set_xlabel("stored scalars"); ax[3].set_ylabel("RMSE"); ax[3].legend(fontsize=9)
    fig.savefig(Path(args.outdir) / "book23-kernel-attention.png", dpi=160)


if __name__ == "__main__":
    main()
