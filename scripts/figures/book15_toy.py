"""Analytic 1-D toy shared by the figures of docs/book/15-trajectory-distillation.md.

Data: a three-component Gaussian mixture.  Everything a perfect diffusion model
would output is available in closed form, and because the state is one-dimensional
the probability-flow ODE map is the monotone (quantile) map between marginals, so
the exact consistency function / flow map needs no ODE solver.

Two coordinate systems are provided:
  VE      x = x0 + sbar * eps                 (sections on PD and consistency models)
  linear  x_u = (1 - u) * x0 + u * eps        (sections on MeanFlow / shortcut models)
"""
import math

import numpy as np
import torch

W = np.array([0.45, 0.30, 0.25])
MU = np.array([-1.0, 0.2, 1.1])
C = np.array([0.15, 0.10, 0.20])
MEAN = float((W * MU).sum())
SIGMA_DATA = float(np.sqrt((W * (C**2 + MU**2)).sum() - MEAN**2))
SBAR_MIN, SBAR_MAX = 0.02, 10.0


def sample_data(n, rng):
    k = rng.choice(3, size=n, p=W)
    return MU[k] + C[k] * rng.standard_normal(n)


def _phi(a):
    return 0.5 * (1.0 + torch.special.erf(torch.from_numpy(np.asarray(a, dtype=np.float64)) / math.sqrt(2.0)).numpy())


def _resp(x, mean, var):
    """Posterior probability of each mixture component given the noisy state."""
    logr = np.log(W) - 0.5 * np.log(var) - 0.5 * (x[..., None] - mean) ** 2 / var
    r = np.exp(logr - logr.max(axis=-1, keepdims=True))
    return r / r.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- VE coordinates
def density(x, sbar=0.0):
    var = C**2 + sbar**2
    return (W / np.sqrt(2 * np.pi * var) * np.exp(-0.5 * (x[..., None] - MU) ** 2 / var)).sum(axis=-1)


def cdf(x, sbar):
    return (W * _phi((x[..., None] - MU) / np.sqrt(C**2 + sbar**2))).sum(axis=-1)


def denoiser(x, sbar):
    """D(x, sbar) = E[x0 | x]."""
    var = C**2 + sbar**2
    r = _resp(x, MU, var)
    return (r * (MU + C**2 / var * (x[..., None] - MU))).sum(axis=-1)


def eps_star(x, sbar):
    """Exact noise prediction; the PF-ODE is dx/dsbar = eps_star."""
    return (x - denoiser(x, sbar)) / sbar


def quantile(q, sbar, iters=70):
    """Inverse CDF of the sbar-marginal by bisection."""
    q = np.asarray(q, dtype=np.float64)
    lo = np.full(q.shape, MU.min() - 12 * np.sqrt(C.max() ** 2 + sbar**2))
    hi = np.full(q.shape, MU.max() + 12 * np.sqrt(C.max() ** 2 + sbar**2))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = cdf(mid, sbar) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def flow_map(x, sbar_from, sbar_to):
    """Exact PF-ODE map (x, sbar_from) -> state at sbar_to (1-D: quantile matching)."""
    return quantile(np.clip(cdf(x, sbar_from), 1e-15, 1 - 1e-15), sbar_to)


def consistency(x, sbar):
    """Exact consistency function f*(x, sbar): the trajectory's point at SBAR_MIN."""
    return flow_map(x, sbar, SBAR_MIN)


def karras_grid(n_intervals, rho=7.0, lo=SBAR_MIN, hi=SBAR_MAX):
    """Increasing noise levels sbar_1 = lo < ... < sbar_{n+1} = hi (EDM rho-grid)."""
    i = np.arange(n_intervals + 1) / n_intervals
    return (lo ** (1 / rho) + i * (hi ** (1 / rho) - lo ** (1 / rho))) ** rho


# ------------------------------------------------------------ linear (flow) path
def lin_cdf(x, u):
    return (W * _phi((x[..., None] - (1 - u) * MU) / np.sqrt((1 - u) ** 2 * C**2 + u**2))).sum(axis=-1)


def lin_velocity(x, u):
    """w_u(x) = dx_u/du = E[eps - x0 | x_u = x]  (the book's flow velocity is v = -w)."""
    mean, var = (1 - u) * MU, (1 - u) ** 2 * C**2 + u**2
    r = _resp(x, mean, var)
    d = x[..., None] - mean
    e_eps, e_x0 = u / var * d, MU + (1 - u) * C**2 / var * d
    return (r * (e_eps - e_x0)).sum(axis=-1)


def lin_quantile(q, u, iters=70):
    q = np.asarray(q, dtype=np.float64)
    lo, hi = np.full(q.shape, -14.0), np.full(q.shape, 14.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = lin_cdf(mid, u) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def lin_flow_map(x, u_from, u_to):
    return lin_quantile(np.clip(lin_cdf(x, u_from), 1e-15, 1 - 1e-15), u_to)


def lin_mean_velocity(x, r, u):
    """Exact average velocity over [r, u] of the trajectory through (x, u)."""
    return (x - lin_flow_map(x, u, r)) / (u - r)


def w1_to_data(samples, sbar=0.0):
    """Wasserstein-1 distance between a sample set and the exact sbar-marginal."""
    s = np.sort(np.asarray(samples, dtype=np.float64))
    q = (np.arange(len(s)) + 0.5) / len(s)
    return float(np.abs(s - quantile(q, sbar)).mean())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print(f"mean={MEAN:.4f} sigma_data={SIGMA_DATA:.4f}")
    # quantile map vs. a fine RK4 solve of dx/dsbar = eps_star
    x = SBAR_MAX * np.linspace(-2, 2, 9)
    grid = np.exp(np.linspace(np.log(SBAR_MAX), np.log(SBAR_MIN), 4001))
    y = x.copy()
    for a, b in zip(grid[:-1], grid[1:]):
        h = b - a
        k1 = eps_star(y, a); k2 = eps_star(y + 0.5 * h * k1, a + 0.5 * h)
        k3 = eps_star(y + 0.5 * h * k2, a + 0.5 * h); k4 = eps_star(y + h * k3, b)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    print("max |RK4 - quantile map| =", np.abs(y - consistency(x, SBAR_MAX)).max())
    # linear path: d/du of the quantile map equals lin_velocity
    z = np.linspace(-2, 2, 9)
    u, h = 0.6, 1e-5
    xu = lin_flow_map(z, 1.0, u)
    fd = (lin_flow_map(z, 1.0, u + h) - lin_flow_map(z, 1.0, u - h)) / (2 * h)
    print("max |d/du quantile map - w| =", np.abs(fd - lin_velocity(xu, u)).max())
    print("W1 of 200k exact samples:", w1_to_data(sample_data(200_000, rng)))
