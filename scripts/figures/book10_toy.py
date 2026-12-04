"""Closed-form toys shared by the figures of docs/book/10-conditioning-guidance.md.

Two toys, both with exact scores (no network, no training):

* a 2-D two-class Gaussian mixture on the linear path x_u = (1-u) x_0 + u eps;
* a 1-D Gaussian pair (unconditional N(0,1), conditional N(mu, c^2)) in the
  (sigma_bar, x_bar) coordinates of chapter 09, where guided sampling has a closed form.
"""
import numpy as np

# ---------------------------------------------------------------- 2-D mixture
# class 0 is the class we ask for; class 1 is "everything else".
MU = np.array([[-1.2, 0.0], [0.55, 0.75], [1.3, 0.55], [0.1, -1.1]])
STD = np.array([0.30, 0.30, 0.45, 0.30])
PRIOR = np.array([0.30, 0.20, 0.35, 0.15])      # joint weights pi_k, sum to 1
CLS = np.array([0, 0, 1, 1])
COND = CLS == 0                                  # components of p(x_0 | c)
ALL = np.ones(4, bool)                           # components of p(x_0)


def path(u):
    """Linear path in diffusion time: alpha_u = 1-u, sigma_u = u."""
    return 1.0 - u, u


def x0_hat(x, al, si, mask, blur=0.0):
    """Exact E[x_0 | x_u = x] for the mixture restricted to `mask`.

    blur > 0 replaces every component std c_k by sqrt(c_k^2 + blur^2): the exact
    denoiser of a blurred data distribution, used as a stand-in for an imperfect model.
    """
    mu, c2, pi = MU[mask], STD[mask] ** 2 + blur**2, PRIOR[mask]
    var = al**2 * c2 + si**2                              # per-component noisy variance
    diff = x[:, None, :] - al * mu                        # x - alpha mu_k
    logr = np.log(pi) - np.log(var) - 0.5 * (diff**2).sum(-1) / var
    r = np.exp(logr - logr.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)                          # responsibilities r_k(x)
    post = mu + (al * c2 / var)[None, :, None] * diff     # E[x_0 | x, k]
    return (r[:, :, None] * post).sum(1)


def guided_x0(x, al, si, w, blur=0.0, blur_bad=None):
    """CFG in x_0 space; with blur_bad set, autoguidance (bad conditional model)."""
    xc = x0_hat(x, al, si, COND, blur)
    if blur_bad is None:
        xu = x0_hat(x, al, si, ALL, blur)
    else:
        xu = x0_hat(x, al, si, COND, blur_bad)
    return xu + w * (xc - xu), xc, xu


def sample(n, w, steps=400, eta=0.0, seed=0, blur=0.0, blur_bad=None, interval=None,
           record=None):
    """DDIM sampler on the linear path. interval=(lo, hi): guide only for u in (lo, hi]."""
    rng = np.random.default_rng(seed)
    us = np.linspace(1.0, 0.0, steps + 1)
    x = rng.standard_normal((n, 2))
    for u, un in zip(us[:-1], us[1:]):
        al, si = path(u)
        aln, sin = path(un)
        wu = w if interval is None or (interval[0] < u <= interval[1]) else 1.0
        x0, xc, xu = guided_x0(x, al, si, wu, blur, blur_bad)
        if record is not None:
            record(u, x, x0, xc, xu)
        eps = (x - al * x0) / si
        s = 0.0
        if eta > 0 and sin > 0:
            ratio = 0.0 if aln == 0 else (al * sin / (aln * si)) ** 2
            s = eta * sin * np.sqrt(max(1.0 - ratio, 0.0))
        x = aln * x0 + np.sqrt(max(sin**2 - s**2, 0.0)) * eps + s * rng.standard_normal(x.shape)
    return x


def log_density(x, mask, power=1.0):
    mu, c2, pi = MU[mask], STD[mask] ** 2, PRIOR[mask] / PRIOR[mask].sum()
    d2 = ((x[:, None, :] - mu) ** 2).sum(-1)
    comp = np.log(pi) - np.log(2 * np.pi * c2) - 0.5 * d2 / c2
    m = comp.max(1, keepdims=True)
    return power * (m[:, 0] + np.log(np.exp(comp - m).sum(1)))


def minor_fraction(x):
    """Fraction of samples closer to the minor mode of class 0 than to its major mode."""
    d = ((x[:, None, :] - MU[COND]) ** 2).sum(-1)
    return float((d.argmin(1) == 1).mean())


# ---------------------------------------------------------------- 1-D Gaussian pair
def gaussian_three_answers(w, c, mu=1.0, n=200001, tmax=1e9):
    """Return (mean, std) of: true conditional, sharpened product, guided ODE, guided SDE.

    Unconditional N(0,1), conditional N(mu, c^2). t = sigma_bar^2.
    """
    prec = w / c**2 + (1 - w)
    sharp = (w * mu / c**2 / prec, prec**-0.5)
    # integrals over t in [0, inf) on a log grid (trapezoid)
    t = np.concatenate([[0.0], np.logspace(-9, np.log10(tmax), n)])
    trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))
    ode_mean = 0.5 * w * mu * c**w * trap((c**2 + t) ** (-w / 2 - 1) * (1 + t) ** ((w - 1) / 2))
    ode = (ode_mean, c**w)
    sde_var = c ** (4 * w) * trap((c**2 + t) ** (-2 * w) * (1 + t) ** (2 * (w - 1)))
    sde_mean = 2 * w * mu * c ** (2 * w) * trap((c**2 + t) ** (-w - 1) * (1 + t) ** (w - 1)) / 2
    return {"cond": (mu, c), "sharp": sharp, "ode": ode, "sde": (sde_mean, sde_var**0.5)}


def gaussian_numeric(w, c, mu=1.0, smax=1e4, steps=40000, sde=False):
    """Integrate the moment equations of the guided sampler directly (check of the above)."""
    P = lambda s: w / (c**2 + s**2) + (1 - w) / (1 + s**2)
    Pm = lambda s: w * mu / (c**2 + s**2)
    k = 2.0 if sde else 1.0

    def rhs(s, m, v):                       # d/d sigma, integrating toward sigma = 0
        return k * s * (P(s) * m - Pm(s)), 2 * k * s * P(s) * v - (2 * s if sde else 0.0)

    ss = np.concatenate([np.logspace(np.log10(smax), -6, steps), [0.0]])
    m, v = 0.0, smax**2
    for a, b in zip(ss[:-1], ss[1:]):
        h = b - a
        k1 = rhs(a, m, v)
        k2 = rhs(a + h / 2, m + h / 2 * k1[0], v + h / 2 * k1[1])
        k3 = rhs(a + h / 2, m + h / 2 * k2[0], v + h / 2 * k2[1])
        k4 = rhs(b, m + h * k3[0], v + h * k3[1])
        m += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return m, v**0.5


if __name__ == "__main__":
    for w in (1, 2, 3, 5):
        a = gaussian_three_answers(w, 0.5)
        print(w, {k: (round(m, 4), round(s, 4)) for k, (m, s) in a.items()},
              "ode-num", np.round(gaussian_numeric(w, 0.5), 4),
              "sde-num", np.round(gaussian_numeric(w, 0.5, sde=True), 4))
