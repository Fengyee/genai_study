"""Shared pieces of the 2-D distillation toy of docs/book/16-distribution-matching.md.

Data: eight equal Gaussian blobs (std 0.1) on a circle of radius 2.
Path: x_u = cos(pi u / 2) x_0 + sin(pi u / 2) eps, diffusion time u in [0, 1].
The teacher is a small trained noise-prediction MLP; the student is a one-step MLP.
"""
import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

CENTERS = 2.0 * torch.stack([torch.tensor([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)]) for k in range(8)])
STD = 0.1


def sample_data(n):
    return CENTERS[torch.randint(8, (n,))] + STD * torch.randn(n, 2)


def alpha_sigma(u):
    return torch.cos(math.pi * u / 2), torch.sin(math.pi * u / 2)


def mlp(d_in, d_out, width=64):
    return nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, d_out))


class NoiseNet(nn.Module):
    """eps(x_u, u) with a few Fourier features of u."""

    def __init__(self):
        super().__init__()
        self.net = mlp(2 + 8, 2)

    def forward(self, x, u):
        k = math.pi * torch.tensor([0.5, 1.0, 2.0, 4.0])
        return self.net(torch.cat([x, torch.cos(k * u), torch.sin(k * u)], dim=1))


class Generator(nn.Module):
    """x_0 = G(z); at initialisation a small blob centred at `start`."""

    def __init__(self, start=(0.0, 0.0), scale=0.3):
        super().__init__()
        self.net, self.start, self.scale = mlp(2, 2, width=128), torch.tensor(start), scale
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.start + self.scale * z + self.net(z)


def denoise_loss(net, x0, u_range=(0.02, 0.98)):
    u = u_range[0] + (u_range[1] - u_range[0]) * torch.rand(len(x0), 1)
    a, s = alpha_sigma(u)
    eps = torch.randn_like(x0)
    return F.mse_loss(net(a * x0 + s * eps, u), eps)


def train_teacher(steps=8000, batch=512):
    net = NoiseNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        loss = denoise_loss(net, sample_data(batch))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.requires_grad_(False)


@torch.no_grad()
def ode_sample(net, z, n=100):
    """Deterministic DDIM from pure noise z to data; returns the paired endpoint."""
    x, us = z, torch.linspace(0.995, 0.0, n + 1)
    for u, u_next in zip(us[:-1], us[1:]):
        a, s = alpha_sigma(u)
        an, sn = alpha_sigma(u_next)
        eps = net(x, u.expand(len(x), 1))
        x = an * (x - s * eps) / a + sn * eps
    return x


def dm_grad(teacher, fake, x0, u_range, use_fake=True, normalize=True):
    """(xhat_fake - xhat_real) / mean|x_0 - xhat_real|: the DMD direction with its per-sample weight."""
    with torch.no_grad():
        u = u_range[0] + (u_range[1] - u_range[0]) * torch.rand(len(x0), 1)
        a, s = alpha_sigma(u)
        eps = torch.randn_like(x0)
        xu = a * x0 + s * eps
        eps_fake = fake(xu, u) if use_fake else eps          # eps itself: the SDS choice
        eps_real = teacher(xu, u)
        grad = s / a * (eps_real - eps_fake)                 # xhat = (x_u - s * eps) / a
        if normalize:
            grad = grad / (s / a * (eps_real - eps)).abs().mean(dim=1, keepdim=True).clamp_min(0.02)
        return grad


def distill(teacher, steps, start=(0.0, 0.0), scale=0.3, dm=1.0, reg=0.0, use_fake=True, u_range=(0.02, 0.95),
            fake_steps=5, normalize=True, pairs=None, batch=256, lr_g=2e-4, lr_f=1e-3, on_step=None):
    gen, fake = Generator(start, scale), copy.deepcopy(teacher).requires_grad_(True)
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.0, 0.99))
    opt_f = torch.optim.Adam(fake.parameters(), lr=lr_f, betas=(0.0, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, steps, eta_min=0.02 * lr_g)
    for step in range(steps):
        if on_step is not None:
            on_step(step, gen, fake)
        if dm and use_fake:
            for _ in range(fake_steps):                      # inner loop: fake tracks the student
                with torch.no_grad():
                    x0 = gen(torch.randn(batch, 2))
                loss_f = denoise_loss(fake, x0)
                opt_f.zero_grad(); loss_f.backward(); opt_f.step()
        loss = 0.0
        if dm:
            x0 = gen(torch.randn(batch, 2))
            loss = loss + dm * (dm_grad(teacher, fake, x0, u_range, use_fake, normalize) * x0).sum(1).mean()
        if reg:
            idx = torch.randint(len(pairs[0]), (batch,))
            loss = loss + reg * ((gen(pairs[0][idx]) - pairs[1][idx]) ** 2).sum(1).mean()
        opt_g.zero_grad(); loss.backward(); opt_g.step(); sched.step()
    return gen, fake


@torch.no_grad()
def metrics(x):
    """share of samples within 3 std of a blob, blobs holding >= 1% of samples, KL(student blob shares || uniform)."""
    d, k = torch.cdist(x, CENTERS).min(dim=1)
    share = torch.bincount(k, minlength=8).double() / len(x)
    kl = (share * torch.log((share * 8).clamp_min(1e-12))).sum().item()
    return dict(good=(d < 3 * STD).double().mean().item(), modes=int((share >= 0.01).sum()), kl=kl,
                share=[round(v, 3) for v in share.tolist()])
