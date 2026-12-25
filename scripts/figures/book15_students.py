"""Train the small 1-D students compared in docs/book/15-trajectory-distillation.md.

Progressive distillation, consistency distillation (CD), consistency training (CT),
MeanFlow, a shortcut model and reflow + distillation, all on the mixture of book15_toy.py with an exact
teacher.  Single-threaded CPU, fixed seeds, 4 to 20 minutes depending on CPU load:

    .venv/bin/python scripts/figures/book15_students.py --outdir docs/assets
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book15_toy as T  # noqa: E402

torch.set_num_threads(1)
DT = torch.float32
W_, MU_, C_ = (torch.tensor(a, dtype=DT) for a in (T.W, T.MU, T.C))
SD, SMIN, SMAX = T.SIGMA_DATA, T.SBAR_MIN, T.SBAR_MAX


def sample_data(n):
    k = torch.multinomial(W_, n, replacement=True)
    return MU_[k] + C_[k] * torch.randn(n)


def denoiser(x, s):
    """Exact D(x, sbar) = E[x0 | x]; x, s are 1-D tensors of the same length."""
    var = C_**2 + s[:, None] ** 2
    d = x[:, None] - MU_
    r = torch.softmax(torch.log(W_) - 0.5 * torch.log(var) - 0.5 * d**2 / var, dim=1)
    return (r * (MU_ + C_**2 / var * d)).sum(1)


class MLP(nn.Module):
    def __init__(self, n_in, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, *cols):
        return self.net(torch.stack(cols, dim=1)).squeeze(1)


def karras(n):
    return torch.tensor(T.karras_grid(n), dtype=DT)


def precond(F, x, s, boundary):
    """EDM-style wrapper.  boundary=True shifts the coefficients so that f(x, SMIN) = x."""
    off = SMIN if boundary else 0.0
    c_skip = SD**2 / ((s - off) ** 2 + SD**2)
    c_out = SD * (s - off) / torch.sqrt(SD**2 + s**2)
    return c_skip * x + c_out * F(x / torch.sqrt(SD**2 + s**2), 0.25 * torch.log(s))


def adam(model, lr):
    return torch.optim.Adam(model.parameters(), lr=lr)


def cosine(opt, steps):
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)


# ------------------------------------------------------------------ progressive distillation
def ddim(x, s_from, s_to, x0hat):                    # VE: alpha = 1, sigma = sbar
    return x0hat + s_to / s_from * (x - x0hat)


def train_pd(steps, batch, log):
    """Teacher: exact denoiser on a 64-interval grid.  Returns {N: student} for N = 32 ... 1."""
    grid, students = karras(64), {}
    teacher = lambda x, s: denoiser(x, s)
    model = MLP(2)
    n = 32
    while n >= 1:
        stride = 64 // n                              # one student step = `stride` grid intervals
        opt = adam(model, 2e-3); sched = cosine(opt, steps)
        for _ in range(steps):
            i = torch.randint(1, n + 1, (batch,)) * stride
            s, s1, s2 = grid[i], grid[i - stride // 2], grid[i - stride]
            x = sample_data(batch) + s * torch.randn(batch)
            with torch.no_grad():
                x1 = ddim(x, s, s1, teacher(x, s))                # two teacher DDIM steps
                x2 = ddim(x1, s1, s2, teacher(x1, s1))
                target = (x2 - s2 / s * x) / (1 - s2 / s)         # x-space target
            pred = precond(model, x, s, boundary=False)
            c_out = SD * s / torch.sqrt(SD**2 + s**2)
            loss = (((pred - target) / c_out) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        students[n] = copy.deepcopy(model)
        log(f"PD  N={n:2d}  loss={loss.item():.2e}")
        frozen = copy.deepcopy(model)
        teacher = lambda x, s, m=frozen: precond(m, x, s, boundary=False)
        n //= 2
    return students


def sample_pd(students, z, n):
    grid, x = karras(64), SMAX * z
    with torch.no_grad():
        for i in range(n, 0, -1):
            s, s2 = grid[i * 64 // n].expand_as(x), grid[(i - 1) * 64 // n].expand_as(x)
            x = ddim(x, s, s2, precond(students[n], x, s, boundary=False))
    return x


# ------------------------------------------------------------------ consistency models
def train_cm(mode, steps, batch, log, n_levels=(8, 16, 32, 64, 128)):
    """mode='cd': Euler step of the exact PF-ODE.  mode='ct': same (x0, eps) at both levels.

    Target network = stop-gradient copy of the online network (iCT); the number of
    levels doubles during training; weight 1 / (s_{n+1} - s_n).
    """
    model = MLP(2)
    opt = adam(model, 2e-3); sched = cosine(opt, steps)
    for k in range(steps):
        n = n_levels[min(k * len(n_levels) // steps, len(n_levels) - 1)]
        grid = karras(n)
        i = torch.randint(0, n, (batch,))
        lo, hi = grid[i], grid[i + 1]
        x0, eps = sample_data(batch), torch.randn(batch)
        x_hi = x0 + hi * eps
        with torch.no_grad():
            if mode == "cd":
                x_lo = x_hi + (lo - hi) * (x_hi - denoiser(x_hi, hi)) / hi
            else:
                x_lo = x0 + lo * eps
            target = precond(model, x_lo, lo, boundary=True)
        loss = ((precond(model, x_hi, hi, boundary=True) - target) ** 2 / (hi - lo)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    log(f"{mode.upper()}  loss={loss.item():.2e}")
    return model


def sample_cm(model, z, taus=()):
    """Multistep consistency sampling: denoise, re-noise to tau, denoise again."""
    with torch.no_grad():
        x = precond(model, SMAX * z, torch.full_like(z, SMAX), boundary=True)
        for tau in taus:
            x = x + (tau**2 - SMIN**2) ** 0.5 * torch.randn_like(x)
            x = precond(model, x, torch.full_like(z, tau), boundary=True)
    return x


# ------------------------------------------------------------------ MeanFlow (diffusion time u, r <= u)
def train_meanflow(steps, batch, log):
    model = MLP(3)
    wbar = lambda x, r, u: model(x, u, u - r)        # network sees (x, u, u - r)
    opt = adam(model, 2e-3); sched = cosine(opt, steps)
    for _ in range(steps):
        a, b = torch.rand(batch), torch.rand(batch)
        u, r = torch.maximum(a, b), torch.minimum(a, b)
        r = torch.where(torch.rand(batch) < 0.25, u, r)          # a quarter of the batch: plain FM
        x0, eps = sample_data(batch), torch.randn(batch)
        x, w = (1 - u) * x0 + u * eps, eps - x0                  # conditional velocity dx/du
        out, dwdu = torch.func.jvp(wbar, (x, r, u), (w, torch.zeros_like(r), torch.ones_like(u)))
        target = (w - (u - r) * dwdu).detach()
        loss = ((out - target) ** 2).mean()                      # plain L2 (no adaptive weight)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    log(f"MF  loss={loss.item():.2e}")
    return model


def sample_meanflow(model, z, n):
    x = z.clone()
    with torch.no_grad():
        for i in range(n, 0, -1):
            u, r = torch.full_like(z, i / n), torch.full_like(z, (i - 1) / n)
            x = x - (u - r) * model(x, u, u - r)
    return x


# ------------------------------------------------------------------ shortcut model (flow time t, step d)
def train_shortcut(steps, batch, log, m=64):
    model = MLP(3)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0); sched = cosine(opt, steps)
    n_fm = 3 * batch // 4
    for _ in range(steps):
        x, eps = sample_data(batch), torch.randn(batch)
        # flow-matching part: d = 0, target x - eps
        t = torch.rand(n_fm)
        xt = t * x[:n_fm] + (1 - t) * eps[:n_fm]
        loss_fm = ((model(xt, t, torch.zeros(n_fm)) - (x[:n_fm] - eps[:n_fm])) ** 2).mean()
        # self-consistency part: two steps of size d teach one step of size 2d
        k = batch - n_fm
        d = 2.0 ** -torch.randint(1, int(np.log2(m)) + 1, (k,))              # d in {1/2, ..., 1/m}
        t = torch.floor(torch.rand(k) / (2 * d)) * 2 * d                     # multiples of 2d
        xt = t * x[n_fm:] + (1 - t) * eps[n_fm:]
        with torch.no_grad():
            d_in = torch.where(d <= 1 / m, torch.zeros_like(d), d)           # smallest step: query d = 0
            s1 = ema(xt, t, d_in)
            s2 = ema(xt + d * s1, t + d, d_in)
            target = 0.5 * (s1 + s2)
        loss_sc = ((model(xt, t, 2 * d) - target) ** 2).mean()
        loss = loss_fm + loss_sc
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for p, q in zip(ema.parameters(), model.parameters()):
                p.lerp_(q, 0.01)
    log(f"SC  loss_fm={loss_fm.item():.2e} loss_sc={loss_sc.item():.2e}")
    return ema


def sample_shortcut(model, z, n):
    x, d = z.clone(), torch.full_like(z, 1.0 / n)
    with torch.no_grad():
        for i in range(n):
            x = x + d * model(x, torch.full_like(z, i / n), d)
    return x


# ------------------------------------------------------------------ reflow, then distillation (flow time t)
def fit_velocity(model, pairs, steps, batch, only_t0=False):
    """Regress x - z on the straight line between the two ends of a pair (only at t = 0: distillation)."""
    opt = adam(model, 2e-3); sched = cosine(opt, steps)
    for _ in range(steps):
        z, x = pairs(batch)
        t = torch.zeros(batch) if only_t0 else torch.rand(batch)
        loss = ((model((1 - t) * z + t * x, t) - (x - z)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


def euler(model, z, n):
    x = z.clone()
    with torch.no_grad():
        for k in range(n):
            x = x + model(x, torch.full_like(z, k / n)) / n
    return x


def ode_pairs(model, n_pairs=100_000, n=100):
    z0 = torch.randn(n_pairs)
    z1 = euler(model, z0, n)

    def draw(batch):
        i = torch.randint(0, n_pairs, (batch,))
        return z0[i], z1[i]
    return draw


def straightness(model, z, n=100):
    """Str = int E |(z1 - z0) - v_t(z_t)|^2 dt along the model's own Euler trajectories."""
    x, vs = z.clone(), []
    with torch.no_grad():
        for k in range(n):
            vs.append(model(x, torch.full_like(z, k / n))); x = x + vs[-1] / n
    return float(((torch.stack(vs) - (x - z)) ** 2).mean())


def run_reflow(steps, batch, z, exact, log):
    err = lambda x: float(np.abs(x.double().numpy() - exact).mean())
    w1 = lambda x: T.w1_to_data(x.double().numpy(), 0.0)
    rf1 = fit_velocity(MLP(2), lambda b: (torch.randn(b), sample_data(b)), steps, batch)
    pairs1 = ode_pairs(rf1)
    rf2 = fit_velocity(copy.deepcopy(rf1), pairs1, steps, batch)
    for name, m, pairs in (("1-RF", rf1, pairs1), ("2-RF", rf2, ode_pairs(rf2))):
        log(f"{name}: Str={straightness(m, z):.4f}  " + "  ".join(
            f"{n}-step err={err(euler(m, z, n)):.4f} W1={w1(euler(m, z, n)):.4f}" for n in (1, 2, 4, 100)))
        for k in (100, 1000, steps):
            torch.manual_seed(50)
            d = fit_velocity(copy.deepcopy(m), pairs, k, batch, only_t0=True)
            log(f"  distilled from {name}, {k:5d} updates: 1-step err={err(euler(d, z, 1)):.4f} W1={w1(euler(d, z, 1)):.4f}")


# ------------------------------------------------------------------ evaluation
def evaluate(args):
    log = lambda s: print(f"[{time.time() - t0:6.1f}s] {s}", flush=True)
    t0 = time.time()
    torch.manual_seed(0)
    pd = train_pd(args.steps // 2, args.batch, log)
    torch.manual_seed(1); cd = train_cm("cd", args.steps * 2, args.batch, log)
    torch.manual_seed(2); ct = train_cm("ct", args.steps * 2, args.batch, log)
    torch.manual_seed(3); mf = train_meanflow(args.steps * 2, args.batch, log)
    torch.manual_seed(4); sc = train_shortcut(args.steps * 2, args.batch, log)

    torch.manual_seed(123)
    z = torch.randn(20000)
    zn = z.double().numpy()
    exact_ve = T.consistency(SMAX * zn, SMAX)        # exact map of the VE PF-ODE started at SMAX * z
    exact_lin = T.lin_flow_map(zn, 1.0, 0.0)         # exact map of the linear-path ODE started at z
    grid64 = karras(64)

    def ddim_oracle(n):
        x = SMAX * z
        for i in range(n, 0, -1):
            s, s2 = grid64[i * 64 // n].expand_as(x), grid64[(i - 1) * 64 // n].expand_as(x)
            x = ddim(x, s, s2, denoiser(x, s))
        return x

    taus = {1: (), 2: (0.8,), 4: (3.0, 0.8, 0.25)}
    rows, maps = [], {}
    for n in (1, 2, 4):
        outs = {
            "DDIM, exact teacher": (ddim_oracle(n), exact_ve, SMIN),
            "PD student": (sample_pd(pd, z, n), exact_ve, SMIN),
            "CD student": (sample_cm(cd, z, taus[n]), exact_ve if n == 1 else None, SMIN),
            "CT student": (sample_cm(ct, z, taus[n]), exact_ve if n == 1 else None, SMIN),
            "MeanFlow": (sample_meanflow(mf, z, n), exact_lin, 0.0),
            "Shortcut": (sample_shortcut(sc, z, n), exact_lin, 0.0),
        }
        for name, (x, ref, s_end) in outs.items():
            x = x.double().numpy()
            row = {"method": name, "steps": n, "w1": T.w1_to_data(x, s_end),
                   "map_err": None if ref is None else float(np.abs(x - ref).mean())}
            rows.append(row)
            if n == 1:
                maps[name] = x
            log(f"{name:22s} steps={n}  W1={row['w1']:.4f}  map_err={row['map_err']}")
    for n in (64, 32, 16, 8, 4, 2, 1):
        e_ddim = float(np.abs(ddim_oracle(n).double().numpy() - exact_ve).mean())
        e_pd = float(np.abs(sample_pd(pd, z, n).double().numpy() - exact_ve).mean()) if n < 64 else float("nan")
        log(f"steps={n:2d}  map error: DDIM with exact teacher={e_ddim:.4f}  PD student={e_pd:.4f}")
        rows.append({"method": "PD table", "steps": n, "ddim": e_ddim, "pd": e_pd})
    torch.manual_seed(5)
    run_reflow(args.steps, args.batch, z, exact_lin, log)
    log(f"64-step DDIM teacher: W1={T.w1_to_data(ddim_oracle(64).double().numpy(), SMIN):.4f} "
        f"map_err={float(np.abs(ddim_oracle(64).double().numpy() - exact_ve).mean()):.4f}")
    return rows, maps, zn, exact_ve, exact_lin


def figure(rows, maps, zn, exact_ve, exact_lin, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "cm"
    colors = {"DDIM, exact teacher": "#8a8a8a", "PD student": "#1f5f99", "CD student": "#da6a18",
              "CT student": "#c0392b", "MeanFlow": "#2a8a4a", "Shortcut": "#7d4fa3"}
    labels = {"DDIM, exact teacher": "DDIM（精确教师）", "PD student": "渐进蒸馏", "CD student": "CD",
              "CT student": "CT", "MeanFlow": "MeanFlow", "Shortcut": "Shortcut"}
    order = np.argsort(zn)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    ax[0].plot(zn[order], exact_ve[order], color="black", lw=2.2, label="精确端点映射")
    for name in ("DDIM, exact teacher", "PD student", "CD student", "CT student"):
        ax[0].plot(zn[order], maps[name][order], color=colors[name], lw=1.2, label=labels[name])
    ax[0].set(xlabel=r"起始噪声 $z$（$x=\bar\sigma_{\max}z$）", ylabel="一步输出", xlim=(-2.6, 2.6), ylim=(-1.6, 1.8),
              title="VE 坐标：一步学生的噪声→数据映射")
    ax[1].plot(zn[order], exact_lin[order], color="black", lw=2.2, label="精确端点映射")
    ax[1].plot(zn[order], zn[order] - (zn[order] - T.MEAN), color=colors["DDIM, exact teacher"], lw=1.2, label="Euler 一步（精确速度）")
    for name in ("MeanFlow", "Shortcut"):
        ax[1].plot(zn[order], maps[name][order], color=colors[name], lw=1.2, label=labels[name])
    ax[1].set(xlabel=r"起始噪声 $\epsilon$", ylabel="一步输出", xlim=(-2.6, 2.6), ylim=(-1.6, 1.8),
              title="直线路径：一步学生的噪声→数据映射")
    for a in ax[:2]:
        a.legend(frameon=False, fontsize=9, loc="upper left")
    for name in colors:
        ys = [r["w1"] for r in rows if r["method"] == name and "w1" in r]
        ax[2].plot([1, 2, 4], ys, marker="o", color=colors[name], lw=1.4, label=labels[name])
    ax[2].set(xscale="log", yscale="log", xticks=[1, 2, 4], xticklabels=["1", "2", "4"], xlabel="采样步数（网络调用次数）",
              ylabel=r"$W_1$（生成分布到数据分布）", title="分布误差随步数的变化")
    ax[2].minorticks_off()
    ax[2].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    fig.legend(*ax[2].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside right center")
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--json", default=None, help="optional path for the numbers behind the table")
    args = ap.parse_args()
    rows, maps, zn, exact_ve, exact_lin = evaluate(args)
    figure(rows, maps, zn, exact_ve, exact_lin, Path(args.outdir) / "book15-students.png")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
