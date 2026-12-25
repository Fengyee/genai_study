"""Inflating an image model with a zero-initialised temporal module (§4 of chapter 17).

    .venv/bin/python scripts/figures/book17_inflate.py --outdir docs/assets

Data: the moving-bump videos of book17_toy.py at a smaller size (F=8, P=16, v = +-1).
The frozen "image model" is the exact per-frame denoiser. A small Transformer that attends
along the frame axis is added on a residual branch:

    x0_hat = image_model(x_u) + W_out * temporal(x_u, image_model(x_u), u)

Two runs differ only in the initialisation of W_out (zero vs PyTorch default).
The loss curves are measured on one fixed held-out batch, so step 0 of the zero-initialised run
equals the image model's loss exactly.
Writes book17-inflate.png and prints the numbers quoted in §4. CPU only, about two minutes on one thread.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import book17_toy as toy

plt.rcParams["mathtext.fontset"] = "cm"
BLUE, ORANGE, GREEN, GRAY = "#1f5f99", "#da6a18", "#2a8a4a", "#8a8a8a"
DPI = 160
F, P, VEL = 8, 16, (-1, 1)
BUMPS_NP = toy.make_bumps(P)
BUMPS = torch.tensor(BUMPS_NP, dtype=torch.float32)                    # (P, P)
VIDEOS = torch.tensor(toy.make_videos(BUMPS_NP, F, VEL), dtype=torch.float32)   # (M, F, P)


def image_model(x, u):
    """Frozen per-frame denoiser. x: (B, F, P), u: (B,). Each frame only sees itself."""
    al, si = (1 - u)[:, None, None, None], u[:, None, None]
    d2 = ((x[:, :, None, :] - al * BUMPS[None, None]) ** 2).sum(-1)    # (B, F, P)
    return torch.softmax(-0.5 * d2 / si**2, dim=-1) @ BUMPS


def joint_oracle(x, u):
    B, flat = x.shape[0], VIDEOS.reshape(len(VIDEOS), -1)
    d2 = ((x.reshape(B, 1, -1) - (1 - u)[:, None, None] * flat[None]) ** 2).sum(-1)
    return (torch.softmax(-0.5 * d2 / u[:, None] ** 2, dim=1) @ flat).reshape(B, F, P)


class TemporalModule(nn.Module):
    """Attention along the frame axis; W_out decides what the branch adds at initialisation."""

    def __init__(self, d=96, zero_init=True):
        super().__init__()
        self.inp = nn.Linear(2 * P + 1, d)
        self.pos = nn.Parameter(0.02 * torch.randn(F, d))              # frame position embedding
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, P)                                     # W_out
        if zero_init:
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, x_img, u):
        tok = torch.cat([x, x_img, u[:, None, None].expand(-1, F, 1)], dim=-1)
        return self.out(self.blocks(self.inp(tok) + self.pos))         # (B, F, P)


def batch(gen, B):
    x0 = VIDEOS[torch.randint(len(VIDEOS), (B,), generator=gen)]
    u = 0.02 + 0.98 * torch.rand(B, generator=gen)
    eps = torch.randn(B, F, P, generator=gen)
    return x0, u, (1 - u)[:, None, None] * x0 + u[:, None, None] * eps


@torch.no_grad()
def sample(model, eps, steps=50):
    x, us = eps.clone(), torch.linspace(1.0, 0.0, steps + 1)
    for u, u_next in zip(us[:-1], us[1:]):
        uu = torch.full((x.shape[0],), float(u))
        x_img = image_model(x, uu)
        x0 = x_img + (model(x, x_img, uu) if model is not None else 0.0)
        e = (x - (1 - u) * x0) / u
        x = (1 - u_next) * x0 + u_next * e
    return x


EVAL_STEPS = {0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40, 55, 75, 100, 140, 200, 280, 400, 550,
              700, 850, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000}


@torch.no_grad()
def held_out_loss(model, x0, u, x, x_img):
    return ((x_img + model(x, x_img, u) - x0) ** 2).mean().item()


def train(model, steps, held_out):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)
    curve, first_grad = [], None                                       # curve: (step, held-out loss)
    for step in range(steps):
        if step in EVAL_STEPS:
            curve.append((step, held_out_loss(model, *held_out)))
        x0, u, x = batch(gen, 256)
        x_img = image_model(x, u)
        loss = ((x_img + model(x, x_img, u) - x0) ** 2).mean()
        opt.zero_grad(); loss.backward()
        if step == 0:
            first_grad = (model.out.weight.grad.norm().item(), model.inp.weight.grad.norm().item())
        opt.step()
    curve.append((steps, held_out_loss(model, *held_out)))
    return np.array(curve), first_grad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    met = lambda x: toy.metrics(x.numpy(), BUMPS_NP, VEL)

    x0, u, x = batch(torch.Generator().manual_seed(123), 4000)
    with torch.no_grad():
        held_out = (x0, u, x, image_model(x, u))
        l_img = ((held_out[3] - x0) ** 2).mean().item()
        l_joint = ((joint_oracle(x, u) - x0) ** 2).mean().item()
    print(f"F={F} P={P} M={len(VIDEOS)}; per-frame optimum {l_img:.4f}, joint optimum {l_joint:.4f}")

    eps = torch.randn(1000, F, P, generator=torch.Generator().manual_seed(7))
    s = met(sample(None, eps))
    print(f"image model alone: frame_rmse={s['frame_rmse']:.3f} valid={s['valid']:.3f}")
    runs = {}
    for name, zero in [("zero", True), ("random", False)]:
        torch.manual_seed(0)
        model = TemporalModule(zero_init=zero)
        with torch.no_grad():
            branch0 = model(x[:2000], image_model(x[:2000], u[:2000]), u[:2000]).abs().max().item()
        init_samples = sample(model, eps)
        s0 = met(init_samples)
        curve, g = train(model, args.steps, held_out)
        trained_samples = sample(model, eps)
        s1 = met(trained_samples)
        back = int(curve[np.argmax(curve[:, 1] < l_img), 0])
        print(f"{name:6s} init: max|branch|={branch0:.3f} loss[0]={curve[0, 1]:.4f} "
              f"|dL/dW_out|={g[0]:.3f} |dL/dW_in|={g[1]:.4f} final={curve[-1, 1]:.4f} "
              f"below image-model loss from evaluated step {back}")
        print(f"       step 0 samples: frame_rmse={s0['frame_rmse']:.3f} valid={s0['valid']:.3f} | "
              f"trained: frame_rmse={s1['frame_rmse']:.3f} valid={s1['valid']:.3f}")
        runs[name] = (curve, init_samples[0].numpy(), trained_samples[0].numpy())

    fig = plt.figure(figsize=(12.0, 3.5), layout="constrained")
    gs = fig.add_gridspec(1, 5, width_ratios=[2.4, 1, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    for name, color in [("zero", BLUE), ("random", ORANGE)]:
        ax.plot(runs[name][0][:, 0], runs[name][0][:, 1], "o-", ms=3, color=color, label=f"{name} init of $W_{{out}}$")
    ax.axhline(l_img, color=GRAY, ls="--", label="frozen image model alone")
    ax.axhline(l_joint, color=GREEN, ls=":", label="exact joint denoiser")
    ax.set_xscale("symlog", linthresh=1); ax.set_xlim(-0.05, args.steps * 1.2); ax.set_ylim(0.1, 0.6)
    ax.set_xlabel("training step"); ax.set_ylabel(r"held-out video denoising loss (MSE on $x_0$)")
    titles = ["zero init, step 0", "random init, step 0", "zero init, trained", "random init, trained"]
    imgs = [runs["zero"][1], runs["random"][1], runs["zero"][2], runs["random"][2]]
    for i, (t, im) in enumerate(zip(titles, imgs)):
        a = fig.add_subplot(gs[i + 1])
        a.imshow(im, cmap="magma", aspect="auto", vmin=-0.5, vmax=toy.AMP, interpolation="nearest")
        a.set_title(t, fontsize=9.5); a.set_xlabel("pixel $p$")
        a.set_ylabel("frame $f$") if i == 0 else a.set_yticks([])
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncol=4, fontsize=8.5, frameon=False)
    fig.savefig(Path(args.outdir) / "book17-inflate.png", dpi=DPI)


if __name__ == "__main__":
    main()
