"""Code blocks of docs/book/15-trajectory-distillation.md and the numbers quoted next to them.

    .venv/bin/python scripts/figures/book15_snippets.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book15_toy as T  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

# ---- section 2: progressive-distillation target on a VP (cosine) schedule ------------------
alpha = lambda u: np.cos(0.5 * np.pi * u)
sigma = lambda u: np.sin(0.5 * np.pi * u)
x_hat = lambda z, u: T.denoiser(z / alpha(u), sigma(u) / alpha(u))      # exact teacher E[x0 | z_u]


def ddim(z, u, s, x0):                                   # z_s = alpha_s x0 + sigma_s (z - alpha_u x0) / sigma_u
    return alpha(s) * x0 + sigma(s) / sigma(u) * (z - alpha(u) * x0)


u, u1, u2 = 0.8, 0.7, 0.6                                # u -> u' -> u''
z = alpha(u) * T.sample_data(5, np.random.default_rng(0)) + sigma(u) * np.random.default_rng(1).standard_normal(5)
z1 = ddim(z, u, u1, x_hat(z, u))                         # teacher step 1
z2 = ddim(z1, u1, u2, x_hat(z1, u1))                     # teacher step 2
k = sigma(u2) / sigma(u)
x_tilde = (z2 - k * z) / (alpha(u2) - k * alpha(u))      # student target
print("PD: |student one step - teacher two steps| =", np.abs(ddim(z, u, u2, x_tilde) - z2).max())
print("PD: target vs teacher denoiser at u:", x_tilde[:3].round(4), x_hat(z, u)[:3].round(4))

# ---- section 5: the tangent of the exact consistency function vanishes (Gaussian data) -----
m, c2, smin = 1.5, 0.7**2, 0.02
f = lambda x, s: m + torch.sqrt((c2 + smin**2) / (c2 + s**2)) * (x - m)   # exact f* for N(m, c2) data
eps_star = lambda x, s: s * (x - m) / (c2 + s**2)                          # exact dx/dsbar
n = 200_000
s = torch.exp(torch.empty(n).uniform_(np.log(smin), np.log(10.0)))
x0, eps = m + c2**0.5 * torch.randn(n), torch.randn(n)
x = x0 + s * eps
_, tan = torch.func.jvp(f, (x, s), (eps_star(x, s), torch.ones(n)))        # marginal velocity
_, tan_c = torch.func.jvp(f, (x, s), (eps, torch.ones(n)))                 # conditional velocity (x - x0) / s
print("tangent with the marginal velocity, max |.|     =", tan.abs().max().item())
print("tangent with the conditional velocity, mean |.| =", tan_c.abs().mean().item())
print("its correlation with x (zero: conditional mean vanishes) =", torch.corrcoef(torch.stack([tan_c, x]))[0, 1].item())

# ---- section 7: MeanFlow identity by JVP (Gaussian data, linear path) ----------------------
a = lambda u: (1 - u) * m
q = lambda u: (1 - u) ** 2 * c2 + u**2
w = lambda x, u: -m + ((1 + c2) * u - c2) / q(u) * (x - a(u))             # dx/du
flow = lambda x, r, u: a(r) + torch.sqrt(q(r) / q(u)) * (x - a(u))        # exact map u -> r
wbar = lambda x, r, u: (x - flow(x, r, u)) / (u - r)                      # average velocity
u = torch.empty(1000).uniform_(0.3, 1.0)
r = u * torch.rand(1000) * 0.9
x = a(u) + torch.sqrt(q(u)) * torch.randn(1000)
out, dwbar = torch.func.jvp(wbar, (x, r, u), (w(x, u), torch.zeros(1000), torch.ones(1000)))
print("MeanFlow identity residual =", (out - (w(x, u) - (u - r) * dwbar)).abs().max().item())
_, wrong = torch.func.jvp(lambda x, u, h: wbar(x, u - h, u), (x, u, u - r), (w(x, u), torch.ones(1000), torch.zeros(1000)))
print("holding the interval (not r) fixed changes d/du wbar by up to", (wrong - dwbar).abs().max().item())
