"""Janus toy: a ring-shaped "object" whose texture is optimised with SDS.

The object is a 1D texture on a ring (N cells); a camera at azimuth xi sees the 160-degree
arc in front of it through an orthographic projection.  The teacher is an exact Gaussian
mixture over canonical images, either ignoring the camera (frontal-biased prior) or
conditioned on it.  Imported by book21_figures.py.
"""
import numpy as np

N, H = 72, 21                                              # ring cells, pixels per image
PHI = np.arange(N) * 2 * np.pi / N
CAMS = np.arange(24) * 2 * np.pi / 24                      # 24 azimuths
PIX = np.linspace(-np.sin(np.deg2rad(80)), np.sin(np.deg2rad(80)), H)
S = 0.20                                                   # within-mode image std


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def true_texture():
    bump = lambda c, w: np.exp(-0.5 * (wrap(PHI - c) / w) ** 2)
    face = bump(0.42, 0.2) + bump(-0.42, 0.2) - 0.6 * bump(0, 0.15)      # two eyes and a nose
    return face - 0.5 * bump(np.pi, 0.7)                                 # dark back of the head


def camera_matrix(xi):
    """Linear renderer A_xi: pixel y looks at the ring angle xi + arcsin(y)."""
    pos = ((xi + np.arcsin(PIX)) % (2 * np.pi)) / (2 * np.pi) * N
    lo = np.floor(pos).astype(int)
    A = np.zeros((H, N))
    A[np.arange(H), lo % N] += 1 - (pos - lo)
    A[np.arange(H), (lo + 1) % N] += pos - lo
    return A


A = np.stack([camera_matrix(x) for x in CAMS])             # (cams, H, N)
VIEWS = A @ true_texture()                                 # canonical images, one per azimuth


def prior(kappa):
    p = np.exp(kappa * np.cos(CAMS))
    return p / p.sum()


def eps_hat(x, u, pi):
    """Exact eps prediction for the mixture sum_j pi_j N(VIEWS_j, S^2 I); pi is (B, cams)."""
    al, si = 1 - u, u
    var = al**2 * S**2 + si**2
    diff = x[:, None] - al[:, None, None] * VIEWS          # (B, cams, H)
    logr = np.log(pi + 1e-300) - 0.5 * (diff**2).sum(-1) / var[:, None]
    r = np.exp(logr - logr.max(1, keepdims=True))
    r /= r.sum(1, keepdims=True)
    return (si / var)[:, None] * (r[..., None] * diff).sum(1)


def run(view_cond, kappa=3.0, iters=2000, seed=0, lr=0.02, batch=8):
    rng = np.random.default_rng(seed)
    tex = 0.3 * rng.standard_normal(N)
    m, v = np.zeros(N), np.zeros(N)
    for k in range(iters):
        cam = rng.integers(len(CAMS), size=batch)
        u = rng.uniform(0.02, 0.98 - 0.48 * min(1, 1.5 * k / iters), batch)   # annealed upper end
        eps = rng.standard_normal((batch, H))
        x0 = A[cam] @ tex
        xu = (1 - u)[:, None] * x0 + u[:, None] * eps
        pi = np.eye(len(CAMS))[cam] if view_cond else np.repeat(prior(kappa)[None], batch, 0)
        g = np.einsum("bhn,bh->n", A[cam], eps_hat(xu, u, pi) - eps) / batch  # SDS, w(u) = 1
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        step = lr * min(1, 2 * (1 - k / iters))
        tex -= step * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.99 ** (k + 1))) + 1e-8)
    return tex


def face_score(tex):
    """Correlation of every camera's render with the front image."""
    x = A @ tex
    f = VIEWS[0] - VIEWS[0].mean()
    y = x - x.mean(1, keepdims=True)
    return (y @ f) / (np.linalg.norm(y, axis=1) * np.linalg.norm(f) + 1e-9)


def count_faces(tex, thr=0.8):
    c = face_score(tex)
    peak = (c > thr) & (c >= np.roll(c, 1)) & (c > np.roll(c, -1))
    return int(peak.sum())


if __name__ == "__main__":
    for kappa in (0.0, 1.5, 3.0):
        faces = [count_faces(run(False, kappa=kappa, seed=s)) for s in range(8)]
        print("kappa", kappa, "prior mass within 30 deg", prior(kappa)[[0, 1, 2, -1, -2]].sum().round(2), faces)
    print("view-conditioned", [count_faces(run(True, seed=s)) for s in range(8)])
