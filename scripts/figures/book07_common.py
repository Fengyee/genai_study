"""Shared helpers for the chapter 07 (flow matching) figures.

Time convention of the book: t=0 is noise, t=1 is data, x_t = alpha_t * x + sigma_t * eps.
Everything here is NumPy and closed form: no training, no randomness.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

DATA = "#1f5f99"
NOISE = "#da6a18"
ACCENT = "#b3261e"
GREY = "#8a8a8a"
DPI = 160


def linear_path(t):
    """alpha_t, sigma_t and their time derivatives for x_t = t x + (1-t) eps."""
    return t, 1 - t, 1.0, -1.0


def posterior(x, t, means, std, weights=None, path=linear_path):
    """Posterior over mixture components and per-component E[x1|x_t], E[eps|x_t].

    Data: sum_k weights[k] N(means[k], std^2 I). Noise: N(0, I), independent of data.
    x has shape (n, d), means has shape (K, d). Returns (w, x1_hat, eps_hat) with
    shapes (n, K), (n, K, d), (n, K, d).
    """
    alpha, sigma, _, _ = path(t)
    weights = np.full(len(means), 1 / len(means)) if weights is None else weights
    var = alpha**2 * std**2 + sigma**2          # variance of x_t given component k
    diff = x[:, None, :] - alpha * means[None]  # x_t - alpha m_k
    logw = np.log(weights)[None] - 0.5 * (diff**2).sum(-1) / var
    w = np.exp(logw - logw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    x1_hat = means[None] + alpha * std**2 / var * diff
    eps_hat = sigma / var * diff
    return w, x1_hat, eps_hat


def marginal_velocity(x, t, means, std, weights=None, path=linear_path):
    """v(x,t) = E[alpha' x1 + sigma' eps | x_t = x]: posterior average of conditional velocities."""
    _, _, dalpha, dsigma = path(t)
    w, x1_hat, eps_hat = posterior(x, t, means, std, weights, path)
    return (w[..., None] * (dalpha * x1_hat + dsigma * eps_hat)).sum(1)


def integrate(velocity, x0, steps=400):
    """Heun integration from t=0 to t=1; returns the whole trajectory, shape (steps+1, n, d)."""
    xs = [x0]
    x = x0
    for k in range(steps):
        t0, t1 = k / steps, (k + 1) / steps
        v0 = velocity(x, t0)
        v1 = velocity(x + (t1 - t0) * v0, t1)
        x = x + (t1 - t0) * 0.5 * (v0 + v1)
        xs.append(x)
    return np.stack(xs)


def eight_gaussians():
    angles = np.arange(8) * (2 * np.pi / 8)
    return 2 * np.stack((np.cos(angles), np.sin(angles)), axis=1), 0.08


def assignment(cost):
    """Hungarian algorithm: permutation s minimizing sum_i cost[i, s[i]] (square cost)."""
    n = len(cost)
    u, v = np.zeros(n + 1), np.zeros(n + 1)
    p, way = np.zeros(n + 1, dtype=int), np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            better = ~used[1:] & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            j1 = int(np.argmin(np.where(used[1:], np.inf, minv[1:]))) + 1
            delta = minv[j1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    sigma = np.zeros(n, dtype=int)
    sigma[p[1:] - 1] = np.arange(n)
    return sigma
