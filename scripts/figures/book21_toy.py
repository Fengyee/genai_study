"""Toy "2D prior -> 3D object" problems for docs/book/21-score-distillation.md.

Tomography toy: the object is a point theta in R^2, a camera is an angle xi, the
"image" is the scalar x_0 = R(theta, xi) = cos(xi) theta_1 + sin(xi) theta_2.  The
teacher knows, for every camera, the exact distribution of images of a 2D Gaussian
mixture, so its noise prediction is closed form.  Linear path: alpha_u = 1-u, sigma_u = u.
"""
import math

import torch

MU = torch.tensor([[-1.0, -0.6], [1.0, -0.4], [0.1, 1.0]])   # object modes
STD = torch.tensor([0.25, 0.15, 0.20])
PI = torch.tensor([0.5, 0.3, 0.2])
CAMS = torch.arange(8) * math.pi / 8                         # 8 cameras over half a turn


def render(theta, xi):
    """R(theta, xi): (n,2), (n,) -> (n,)."""
    return theta[:, 0] * torch.cos(xi) + theta[:, 1] * torch.sin(xi)


def sample_objects(n, gen):
    k = torch.multinomial(PI, n, replacement=True, generator=gen)
    return MU[k] + STD[k, None] * torch.randn(n, 2, generator=gen)


def mixture_eps(x, u, mean, var0, pi):
    """Exact E[eps | x_u = x] of a 1D mixture; mean is (n,K), var0 and pi are (K,)."""
    al, si = 1 - u, u
    var = al[:, None] ** 2 * var0 + si[:, None] ** 2
    diff = x[:, None] - al[:, None] * mean
    r = torch.softmax(pi.log() - 0.5 * var.log() - 0.5 * diff**2 / var, 1)
    return si * (r * diff / var).sum(1)                      # eps = -sigma * score


def teacher_eps(x, u, xi):
    mean = MU[:, 0] * torch.cos(xi)[:, None] + MU[:, 1] * torch.sin(xi)[:, None]
    return mixture_eps(x, u, mean, STD**2, PI)


class SecondNet(torch.nn.Module):
    """eps_psi(x_u; xi, u): the online score model of the particles' renderings."""

    def __init__(self, width=96):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(7, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, width), torch.nn.SiLU(),
            torch.nn.Linear(width, 1))

    def forward(self, x, u, xi):
        c, s = torch.cos(xi), torch.sin(xi)
        h = torch.stack([x, u, torch.log(u), c, s, x * c, x * s], 1)
        return self.net(h)[:, 0]


def optimise(mode, n=400, iters=3000, u_max=lambda k: 0.98, seed=0, lr=0.01, psi_steps=2,
             batch_cams=3):
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    theta = 0.8 * torch.randn(n, 2, generator=gen)
    init = theta.clone()
    theta.requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, 2 * (1 - k / iters)) + 0.02)
    if mode == "vsd":
        psi = SecondNet()
        opt_psi = torch.optim.Adam(psi.parameters(), lr=2e-3, betas=(0.5, 0.99))
        sch_psi = torch.optim.lr_scheduler.LambdaLR(
            opt_psi, lambda k: min(1.0, 2 * (1 - k / (iters * psi_steps))) + 0.02)

    def noisy(k, m):
        xi = CAMS[torch.randint(len(CAMS), (n * m,), generator=gen)]
        u = 0.02 + (u_max(k) - 0.02) * torch.rand(n * m, generator=gen)
        return xi, u, torch.randn(n * m, generator=gen)

    for k in range(iters):
        if mode == "vsd":
            for _ in range(psi_steps):                       # fit eps_psi on current renderings
                xi, u, eps = noisy(k, batch_cams)
                x0 = render(theta.detach().repeat(batch_cams, 1), xi)
                xu = (1 - u) * x0 + u * eps
                loss = ((psi(xu, u, xi) - eps) ** 2).mean()
                opt_psi.zero_grad(); loss.backward(); opt_psi.step(); sch_psi.step()
        xi, u, eps = noisy(k, batch_cams)
        x0 = render(theta.repeat(batch_cams, 1), xi)
        with torch.no_grad():
            xu = (1 - u) * x0 + u * eps
            base = eps if mode == "sds" else psi(xu, u, xi)
            grad = teacher_eps(xu, u, xi) - base             # w(u) = 1
        opt.zero_grad(); (grad * x0).sum().backward(); opt.step(); sched.step()
    return init, theta.detach()


def summary(x):
    lab = ((x[:, None] - MU) ** 2).sum(-1).argmin(1)
    frac = torch.stack([(lab == k).float().mean() for k in range(3)])
    std = torch.stack([(x[lab == k] - x[lab == k].mean(0)).pow(2).mean().sqrt()
                       if (lab == k).any() else torch.tensor(float("nan")) for k in range(3)])
    return frac, std


if __name__ == "__main__":
    import time
    torch.set_num_threads(1)
    ref = sample_objects(20000, torch.Generator().manual_seed(9))
    print("ref", *summary(ref))
    anneal = lambda k: 0.98 if k < 1000 else 0.5
    for name, m, f in [("sds", "sds", lambda k: 0.98), ("sds-anneal", "sds", anneal),
                       ("vsd", "vsd", lambda k: 0.98), ("vsd-anneal", "vsd", anneal)]:
        t = time.time(); _, x = optimise(m, u_max=f)
        print(name, *summary(x), "cov", x.T.cov().flatten(), "mean", x.mean(0), f"{time.time()-t:.0f}s")
        print("   distinct", torch.unique((x * 10).round(), dim=0).shape[0], x[:4].tolist())
    print(ref.mean(0), ref.T.cov().flatten())
