"""Analytic oracle and samplers for docs/book/09-samplers.md.

Data: a 1D Gaussian mixture, so the noise prediction eps*(xbar, sbar) of the
perturbed marginal is closed form. All samplers run in the DDIM/EDM coordinate

    xbar = x / alpha,   sbar = sigma / alpha,   d xbar / d sbar = eps*(xbar, sbar),

and report the endpoint error against a high-accuracy reference solution that
starts from the same initial noise. Run from the repository root:

    .venv/bin/python scripts/figures/book09_oracle.py

prints the numbers quoted in the chapter (deterministic, fixed seeds).
"""
import numpy as np

W = np.array([0.40, 0.35, 0.25])      # mixture weights
MU = np.array([-0.6, 0.2, 0.7])       # component means
C = np.array([0.15, 0.02, 0.06])      # component standard deviations
SBAR_MIN, SBAR_MAX = 0.002, 80.0      # EDM default range of sigma/alpha
BETA0, BETA1 = 0.1, 20.0              # VP linear schedule (continuous DDPM)


def eps_star(xbar, sbar):
    """eps*(xbar, sbar) = -sbar * score of sum_k W_k N(MU_k, C_k^2 + sbar^2)."""
    var = C**2 + sbar**2                                   # (K,)
    diff = xbar[:, None] - MU                              # (n, K)
    logr = np.log(W) - 0.5 * np.log(var) - 0.5 * diff**2 / var
    r = np.exp(logr - logr.max(axis=1, keepdims=True))
    r /= r.sum(axis=1, keepdims=True)                      # responsibilities
    return sbar * (r * diff / var).sum(axis=1)


def x_star(xbar, sbar):
    """Posterior mean E[x0 | xbar] = xbar - sbar * eps* (Tweedie)."""
    return xbar - sbar * eps_star(xbar, sbar)


# ---------- VP linear schedule: alpha(t), and t as a function of sbar ----------
def alpha_of_t(t):
    return np.exp(-0.25 * (BETA1 - BETA0) * t**2 - 0.5 * BETA0 * t)


def sbar_of_t(t):
    a = alpha_of_t(t)
    return np.sqrt(1 - a**2) / a


def t_of_sbar(sbar):
    log_alpha = -0.5 * np.log1p(np.asarray(sbar, dtype=float) ** 2)
    d = BETA1 - BETA0
    return (-0.5 * BETA0 + np.sqrt(0.25 * BETA0**2 - d * log_alpha)) / (0.5 * d)


# ---------- grids: N steps, N+1 nodes, from SBAR_MAX down to SBAR_MIN ----------
def grid_rho(n, rho=7.0):
    i = np.arange(n + 1) / n
    return (SBAR_MAX ** (1 / rho) + i * (SBAR_MIN ** (1 / rho) - SBAR_MAX ** (1 / rho))) ** rho


def grid_loglinear(n):                 # uniform in lambda = -log sbar
    return np.exp(np.linspace(np.log(SBAR_MAX), np.log(SBAR_MIN), n + 1))


def grid_uniform_t(n):                 # uniform in the VP time t
    return sbar_of_t(np.linspace(t_of_sbar(SBAR_MAX), t_of_sbar(SBAR_MIN), n + 1))


# ---------- deterministic samplers; each returns (endpoint, NFE) ----------
def ddim(x, grid, eps=eps_star):
    """DDIM eta=0 = Euler in sbar = DPM-Solver-1."""
    for s, s_next in zip(grid[:-1], grid[1:]):
        x = x + (s_next - s) * eps(x, s)
    return x, len(grid) - 1


def euler_t(x, grid, eps=eps_star):
    """Explicit Euler in VP time on dx/dt = f x + g^2/(2 sigma) eps (x = alpha * xbar)."""
    t = t_of_sbar(grid)
    x = x * alpha_of_t(t[0])
    for t_cur, t_next in zip(t[:-1], t[1:]):
        a = alpha_of_t(t_cur)
        sigma = np.sqrt(1 - a**2)
        beta = BETA0 + (BETA1 - BETA0) * t_cur
        drift = -0.5 * beta * x + 0.5 * beta / sigma * eps(x / a, sigma / a)
        x = x + (t_next - t_cur) * drift
    return x / alpha_of_t(t[-1]), len(grid) - 1


def heun(x, grid, eps=eps_star):
    """EDM Algorithm 1 (deterministic part): Euler predictor + trapezoid corrector."""
    for s, s_next in zip(grid[:-1], grid[1:]):
        d = eps(x, s)
        x_pred = x + (s_next - s) * d
        x = x + (s_next - s) * 0.5 * (d + eps(x_pred, s_next))
    return x, 2 * (len(grid) - 1)


def dpm_solver_2(x, grid, eps=eps_star):
    """DPM-Solver-2: midpoint in lambda, i.e. geometric midpoint in sbar."""
    for s, s_next in zip(grid[:-1], grid[1:]):
        s_mid = np.sqrt(s * s_next)
        u = x + (s_mid - s) * eps(x, s)
        x = x + (s_next - s) * eps(u, s_mid)
    return x, 2 * (len(grid) - 1)


def dpmpp_2m(x, grid, eps=eps_star):
    """DPM-Solver++(2M): data prediction, one evaluation per step, reuses the last one."""
    lam = -np.log(grid)
    prev = None
    for i, (s, s_next) in enumerate(zip(grid[:-1], grid[1:])):
        x0 = x - s * eps(x, s)                       # data prediction x_theta
        if prev is None:
            d = x0
        else:
            r = (lam[i] - lam[i - 1]) / (lam[i + 1] - lam[i])
            d = (1 + 0.5 / r) * x0 - 0.5 / r * prev
        x = d + (s_next / s) * (x - d)
        prev = x0
    return x, len(grid) - 1


# ---------- stochastic samplers ----------
def ddim_eta(x, grid, eta, rng, eps=eps_star):
    """DDIM with variance parameter eta on a VP schedule, written for xbar."""
    for s, s_next in zip(grid[:-1], grid[1:]):
        a, a_next = 1 / np.sqrt(1 + s**2), 1 / np.sqrt(1 + s_next**2)
        sig, sig_next = s * a, s_next * a_next
        std = eta * (sig_next / sig) * np.sqrt(1 - a**2 / a_next**2)   # s_t(eta)
        e = eps(x, s)
        x0 = x - s * e
        x = x0 + (np.sqrt(sig_next**2 - std**2) * e + std * rng.standard_normal(x.shape)) / a_next
    return x, len(grid) - 1


def edm_stochastic(x, grid, s_churn, rng, eps=eps_star, s_tmin=0.0, s_tmax=np.inf):
    """EDM Algorithm 2 with S_noise = 1: raise the noise level, then one Heun step."""
    n = len(grid) - 1
    gamma = min(s_churn / n, np.sqrt(2) - 1)
    for s, s_next in zip(grid[:-1], grid[1:]):
        s_hat = s * (1 + gamma) if s_tmin <= s <= s_tmax else s
        x = x + np.sqrt(s_hat**2 - s**2) * rng.standard_normal(x.shape)
        d = eps(x, s_hat)
        x_pred = x + (s_next - s_hat) * d
        x = x + (s_next - s_hat) * 0.5 * (d + eps(x_pred, s_next))
    return x, 2 * n


# ---------- reference solution and metrics ----------
def reference(x, steps=4000):
    """Classical RK4 on d xbar / d lambda = -exp(-lambda) eps, uniform in lambda."""
    lam = np.linspace(-np.log(SBAR_MAX), -np.log(SBAR_MIN), steps + 1)
    h = lam[1] - lam[0]
    f = lambda y, l: -np.exp(-l) * eps_star(y, np.exp(-l))
    for l in lam[:-1]:
        k1 = f(x, l)
        k2 = f(x + 0.5 * h * k1, l + 0.5 * h)
        k3 = f(x + 0.5 * h * k2, l + 0.5 * h)
        k4 = f(x + h * k3, l + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def initial_noise(n, seed=0):
    return SBAR_MAX * np.random.default_rng(seed).standard_normal(n)


def mae(a, b):
    """Mean absolute endpoint error. A few samples near the boundary between two
    modes land in the wrong mode with an O(1) error; the mean absolute error stays
    proportional to the trajectory error, while RMS would scale like its square root."""
    return float(np.mean(np.abs(a - b)))


def sample_data(n, rng):
    k = rng.choice(len(W), size=n, p=W)
    return MU[k] + C[k] * rng.standard_normal(n)


def eps_gaussian(c):
    """Oracle for data N(0, c^2): eps* = sbar * xbar / (c^2 + sbar^2)."""
    return lambda xbar, sbar: sbar * xbar / (c**2 + sbar**2)


def gaussian_endpoint(x_init, c):
    """Exact ODE solution for data N(0, c^2): xbar is proportional to sqrt(c^2 + sbar^2)."""
    return x_init * np.sqrt((c**2 + SBAR_MIN**2) / (c**2 + SBAR_MAX**2))


def data_quantiles(n, sbar=SBAR_MIN):
    """Quantiles (i+0.5)/n of the mixture smoothed by sbar, by inverting the CDF."""
    from math import erf
    grid = np.linspace(-4, 4, 200001)
    cdf = np.zeros_like(grid)
    verf = np.vectorize(erf)
    for w, m, c in zip(W, MU, C):
        cdf += w * 0.5 * (1 + verf((grid - m) / np.sqrt(2 * (c**2 + sbar**2))))
    return np.interp((np.arange(n) + 0.5) / n, cdf, grid)


def w1(samples, quantiles):
    """1D Wasserstein-1 distance between samples and the exact distribution."""
    return float(np.mean(np.abs(np.sort(samples) - quantiles)))


SAMPLERS = {"euler_t": euler_t, "ddim": ddim, "heun": heun,
            "dpm_solver_2": dpm_solver_2, "dpmpp_2m": dpmpp_2m}
GRIDS = {"rho1": lambda n: grid_rho(n, 1.0), "rho3": lambda n: grid_rho(n, 3.0),
         "rho7": grid_rho, "loglinear": grid_loglinear, "uniform_t": grid_uniform_t}
STEPS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def error_table(n_samples=4000, steps=STEPS):
    """Mean absolute endpoint error vs the reference, same initial noise for all."""
    x_init = initial_noise(n_samples)
    ref = reference(x_init, 2000)
    table = {}
    for gname, gfun in GRIDS.items():
        for sname, sfun in SAMPLERS.items():
            rows = []
            for n in steps:
                out, nfe = sfun(x_init.copy(), gfun(n))
                rows.append((nfe, mae(out, ref)))
            table[(sname, gname)] = rows
    return table


def gaussian_table(cs, n=16, n_samples=2000):
    """Euler-in-t vs DDIM on data N(0, c^2), log-uniform grid with n steps."""
    x_init = initial_noise(n_samples)
    rows = []
    for c in cs:
        exact = gaussian_endpoint(x_init, c)
        rows.append((c, mae(euler_t(x_init.copy(), grid_loglinear(n), eps_gaussian(c))[0], exact),
                     mae(ddim(x_init.copy(), grid_loglinear(n), eps_gaussian(c))[0], exact)))
    return rows


def scaled_mixture_table(ks=(0.05, 0.2, 0.5, 1.0, 1.85, 3.0), n=16, n_samples=4000):
    """Euler in VP time vs DDIM when the mixture is rescaled by k; errors divided by the data std."""
    global MU, C
    mu0, c0 = MU.copy(), C.copy()
    x_init = initial_noise(n_samples)
    rows = []
    for k in ks:
        MU, C = mu0 * k, c0 * k
        std = float(np.sqrt((W * (C**2 + MU**2)).sum() - (W * MU).sum() ** 2))
        ref = reference(x_init, 2000)
        grid = grid_loglinear(n)
        rows.append((k, std, mae(euler_t(x_init.copy(), grid)[0], ref) / std, mae(ddim(x_init.copy(), grid)[0], ref) / std))
    MU, C = mu0, c0
    return rows


def scaled_eps(factor):
    return lambda xbar, sbar: factor * eps_star(xbar, sbar)


def stochastic_table(eps=eps_star, n_samples=50000, steps=(8, 16, 32, 64, 128)):
    """W1 distance to the exact data distribution at equal NFE (2 * steps)."""
    rng = np.random.default_rng(1)
    x_init = sample_data(n_samples, rng) + SBAR_MAX * rng.standard_normal(n_samples)
    q = data_quantiles(n_samples)
    floor = float(np.mean([w1(sample_data(n_samples, rng), q) for _ in range(8)]))
    rows = {"heun": [], "churn": [], "ddim": [], "ddpm": []}
    for n in steps:
        g, g2 = grid_rho(n), grid_rho(2 * n)
        rows["heun"].append((2 * n, w1(heun(x_init.copy(), g, eps)[0], q)))
        rows["churn"].append((2 * n, w1(edm_stochastic(x_init.copy(), g, np.inf, np.random.default_rng(2), eps)[0], q)))
        rows["ddim"].append((2 * n, w1(ddim_eta(x_init.copy(), g2, 0.0, np.random.default_rng(3), eps)[0], q)))
        rows["ddpm"].append((2 * n, w1(ddim_eta(x_init.copy(), g2, 1.0, np.random.default_rng(3), eps)[0], q)))
    return rows, floor


if __name__ == "__main__":
    x_init = initial_noise(4000)
    print("reference self-check, RK4 2000 vs 4000 steps: %.2e" % mae(reference(x_init, 2000), reference(x_init, 4000)))
    table = error_table()
    for gname in GRIDS:
        print(f"\ngrid = {gname}: mean absolute endpoint error (4000 samples)")
        print("steps  " + "  ".join(f"{s:>12s}" for s in SAMPLERS))
        for j, n in enumerate(STEPS):
            print(f"{n:5d}  " + "  ".join(f"{table[(s, gname)][j][1]:12.3e}" for s in SAMPLERS))
    print("\ndata N(0, c^2), 16 steps, log-uniform grid:  c, Euler in u, DDIM")
    for row in gaussian_table((0.0, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0)):
        print("  %.2f  %.3e  %.3e" % row)
    print("\nmixture rescaled by k, 16 steps, log-uniform grid:  k, data std, Euler in u / std, DDIM / std")
    for row in scaled_mixture_table():
        print("  %.2f  %.3f  %.4f  %.4f" % row)
    for name, eps in (("exact score", eps_star), ("eps scaled by 1.05", scaled_eps(1.05))):
        rows, floor = stochastic_table(eps)
        print(f"\nW1 to data, {name} (sampling floor {floor:.4f}):  NFE, " + ", ".join(rows))
        for j in range(len(rows["heun"])):
            print("  %4d  " % rows["heun"][j][0] + "  ".join("%.4f" % rows[k][j][1] for k in rows))
    print("\nDDIM on the log-uniform grid: steps, mean absolute error, RMS error, share with error > 0.3")
    ref = reference(x_init, 2000)
    for n in (16, 64, 256):
        out, _ = ddim(x_init.copy(), grid_loglinear(n))
        print("  %4d  %.3e  %.3e  %.4f" % (n, mae(out, ref), float(np.sqrt(np.mean((out - ref) ** 2))),
                                        float(np.mean(np.abs(out - ref) > 0.3))))
