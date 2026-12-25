"""Figures for docs/book/19-discrete-autoregressive.md.

    .venv/bin/python scripts/figures/book19_figures.py --outdir docs/assets

Writes book19-orders.png, book19-schedule.png, book19-two-token.png, book19-parallel-error.png,
book19-var-residual.png, book19-mar-head.png and book19-absorbing.png, and prints the numbers
quoted in the chapter. CPU only, fixed seeds, one to two minutes in total. Use --only NAME to run one.
The step count is N in the chapter and in the figure labels, S in the code below.
"""
import argparse
import itertools
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

DATA, NOISE, ACCENT, GREY, GREEN = "#1f5f99", "#da6a18", "#b3261e", "#8a8a8a", "#2e7d32"
DPI = 160

SCHEDULES = {
    "cosine": lambda r: np.cos(np.pi * r / 2),
    "linear": lambda r: 1 - r,
    "square": lambda r: 1 - r**2,
    "sqrt": lambda r: 1 - np.sqrt(r),
}


def masked_counts(L, S, gamma):
    """n_s = ceil(gamma(s/S) L): tokens still masked after decoding step s (n_0 = L, n_S = 0)."""
    n = [L] + [int(math.ceil(gamma(s / S) * L - 1e-9)) for s in range(1, S)] + [0]
    for s in range(1, S + 1):                      # at least one token per step
        n[s] = min(n[s], n[s - 1] - 1) if s < S else 0
    return n


# ---------------------------------------------------------------- exact toy: Ising grid of binary tokens
class Grid:
    """p(x) ∝ exp(J Σ_<ij> s_i s_j + Σ h_i s_i), s = ±1 on an n×m grid; every quantity by enumeration."""

    def __init__(self, n, m, J=0.5, h_scale=0.15, seed=0):
        self.L = n * m
        states = np.array(list(itertools.product([0, 1], repeat=self.L)))
        s = 2.0 * states - 1
        g = s.reshape(-1, n, m)
        e = J * ((g[:, 1:] * g[:, :-1]).sum((1, 2)) + (g[:, :, 1:] * g[:, :, :-1]).sum((1, 2)))
        h = np.random.default_rng(seed).normal(size=self.L) * h_scale
        w = np.exp(e + (s * h).sum(1))
        self.states, self.p = states, w / w.sum()
        self.table = self.p.reshape((2,) * self.L)
        self._H = {}

    def H(self, A):
        """Entropy (nats) of the marginal on the token set A."""
        A = frozenset(A)
        if A not in self._H:
            drop = tuple(i for i in range(self.L) if i not in A)
            q = self.table.sum(axis=drop).ravel() if drop else self.p
            q = q[q > 0]
            self._H[A] = float(-(q * np.log(q)).sum())
        return self._H[A]

    def kl_partition(self, groups):
        """KL(p || q) for q = Π_k Π_{i in S_k} p(x_i | x_{S_<k}): the sum of conditional total correlations."""
        seen, total = set(), 0.0
        for S in groups:
            hA = self.H(seen)
            total += sum(self.H(seen | {i}) - hA for i in S)
            seen |= set(S)
        return total - self.H(range(self.L))


def fig_orders(out):
    n = 8
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
    raster = np.arange(n * n).reshape(n, n) + 1
    axes[0].imshow(raster, cmap="viridis")
    axes[0].set_title(f"raster AR: {n*n} tokens, {n*n} steps")
    S = 6
    counts = masked_counts(n * n, S, SCHEDULES["cosine"])
    order = rng.permutation(n * n)
    step = np.zeros(n * n, int)
    for s in range(1, S + 1):
        step[order[n * n - counts[s - 1]: n * n - counts[s]]] = s
    im = axes[1].imshow(step.reshape(n, n), cmap="viridis", vmin=1, vmax=S)
    for (i, j), v in np.ndenumerate(step.reshape(n, n)):
        axes[1].text(j, i, v, ha="center", va="center", fontsize=7, color="w" if v < 5 else "k")
    axes[1].set_title(f"masked (cosine): {n*n} tokens, {S} steps")
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="decoding step")
    ax = axes[2]
    scales, x0 = [1, 2, 4, 8], 0.0
    cmap = plt.get_cmap("viridis")
    for k, hk in enumerate(scales):
        size = 0.6 + 0.45 * k
        for i in range(hk):
            for j in range(hk):
                ax.add_patch(plt.Rectangle((x0 + j * size / hk, i * size / hk), size / hk, size / hk,
                                           fc=cmap(k / 3), ec="w", lw=0.6))
        ax.text(x0 + size / 2, -0.18, f"step {k+1}\n{hk}×{hk}", ha="center", va="top", fontsize=8)
        x0 += size + 0.2
    ax.set_xlim(-0.1, x0); ax.set_ylim(-0.8, 2.2); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"next-scale: {sum(h*h for h in scales)} tokens, {len(scales)} steps")
    for a in axes[:2]:
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(out / "book19-orders.png", dpi=DPI); plt.close(fig)


def fig_schedule(out):
    L, S = 256, 8
    r = np.linspace(0, 1, 200)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    colors = dict(cosine=DATA, linear=NOISE, square=GREEN, sqrt=GREY)
    for name, g in SCHEDULES.items():
        axes[0].plot(r, g(r), color=colors[name], label=name)
    axes[0].set_xlabel("decoding progress ρ = s/N"); axes[0].set_ylabel("mask ratio γ(ρ)")
    axes[0].set_title("mask schedules")
    width = 0.2
    for k, (name, g) in enumerate(SCHEDULES.items()):
        n = masked_counts(L, S, g)
        fixed = -np.diff(n)
        axes[1].bar(np.arange(1, S + 1) + (k - 1.5) * width, fixed, width, color=colors[name])
        print(f"schedule {name:7s} masked after each step {n}  fixed per step {fixed.tolist()}")
    axes[1].set_xlabel("decoding step s"); axes[1].set_ylabel("tokens fixed in step s")
    axes[1].set_title(f"L = {L} tokens, N = {S} steps")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.savefig(out / "book19-schedule.png", dpi=DPI); plt.close(fig)


def fig_two_token(out):
    p = np.array([[0.45, 0.05], [0.05, 0.45]])            # joint over (x1, x2)
    m1, m2 = p.sum(1), p.sum(0)
    prod = np.outer(m1, m2)
    mi = (p * np.log(p / prod)).sum()
    two_step = m1[:, None] * (p / m1[:, None])            # x1 ~ p(x1), then x2 ~ p(x2 | x1)
    print(f"two-token: marginals {m1}, product {prod.ravel()}, I(x1;x2) = {mi:.4f} nat = {mi/np.log(2):.4f} bit,"
          f" off-diagonal mass joint {p[0,1]+p[1,0]:.2f} vs parallel {prod[0,1]+prod[1,0]:.2f}")
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), layout="constrained")
    for ax, q, title in zip(axes, [p, prod, two_step],
                            ["true joint p(x1, x2)", "one parallel step:\np(x1) p(x2)", "two steps:\np(x1) p(x2 | x1)"]):
        ax.imshow(q, cmap="Blues", vmin=0, vmax=0.5)
        for (i, j), v in np.ndenumerate(q):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=13, color="w" if v > 0.3 else "k")
        ax.set_xticks([0, 1], ["x2 = 1", "x2 = 2"]); ax.set_yticks([0, 1], ["x1 = 1", "x1 = 2"])
        ax.set_title(title, fontsize=10)
    fig.savefig(out / "book19-two-token.png", dpi=DPI); plt.close(fig)


# ---------------------------------------------------------------- exact sampler distributions on a 3x3 grid
def sampler_distribution(grid, counts, select="random", tau=1.0):
    """Exact output distribution of iterative parallel decoding with oracle conditionals.

    counts[s] = number of tokens still masked after step s. A step samples every masked token from its
    conditional, then commits counts[s-1]-counts[s] of them and re-masks the rest. select:
      'random'     commit a uniformly random subset;
      'confidence' commit the tokens whose sampled value has the highest probability (MaskGIT);
      'certainty'  commit the positions with the most peaked conditional, whatever was drawn;
      'gumbel'     rank by log-confidence + tau * Gumbel noise (Plackett-Luce with weights conf^(1/tau)).
    State = tuple of length L with -1 for [M].
    """
    L = grid.L
    states, p = grid.states, grid.p
    frontier = {tuple([-1] * L): 1.0}
    for s in range(1, len(counts)):
        keep = counts[s - 1] - counts[s]
        nxt = {}

        def add(st_a, pos, vals, mass):
            new = st_a.copy(); new[pos] = vals
            key = tuple(new)
            nxt[key] = nxt.get(key, 0.0) + mass

        for st, pi in frontier.items():
            st_a = np.array(st)
            masked = np.flatnonzero(st_a < 0)
            obs = np.flatnonzero(st_a >= 0)
            w = p * np.all(states[:, obs] == st_a[obs], axis=1)
            w = w / w.sum()
            c1 = np.array([w[states[:, i] == 1].sum() for i in masked])   # p(x_i = 1 | observed)
            m = len(masked)
            Y = np.array(list(itertools.product([0, 1], repeat=m)))        # every joint draw of the masked tokens
            conf = np.where(Y == 1, c1, 1 - c1)                            # confidence = prob of the sampled value
            pY = conf.prod(1)                                              # independent draws
            if keep == m:
                for y, pr in zip(Y, pY):
                    add(st_a, masked, y, pi * pr)
            elif select in ("confidence", "certainty"):
                score = conf if select == "confidence" else np.maximum(c1, 1 - c1)[None].repeat(len(Y), 0)
                for y, pr, sc in zip(Y, pY, score):
                    sub = np.argsort(-sc, kind="stable")[:keep]
                    add(st_a, masked[sub], y[sub], pi * pr)
            else:
                W = np.ones_like(conf) if select == "random" else conf ** (1.0 / tau)
                bits = 2 ** np.arange(keep)
                for o in itertools.permutations(range(m), keep):
                    o = list(o)
                    pr, rest = pY.copy(), W.sum(1)
                    for j in o:                                            # Plackett-Luce: pick without replacement
                        pr = pr * W[:, j] / rest
                        rest = rest - W[:, j]
                    code = Y[:, o] @ bits
                    mass = np.bincount(code, weights=pr, minlength=2 ** keep)
                    for c in range(2 ** keep):
                        add(st_a, masked[o], (c >> np.arange(keep)) & 1, pi * mass[c])
        frontier = nxt
    index = {tuple(row): k for k, row in enumerate(states)}
    q = np.zeros(len(p))
    for st, pi in frontier.items():
        q[index[st]] += pi
    return q


def fig_parallel_error(out):
    big = Grid(4, 4)
    L = big.L
    rng = np.random.default_rng(0)
    orders = [rng.permutation(L) for _ in range(300)]
    Hp = big.H(range(L))
    steps = [1, 2, 3, 4, 6, 8, 12, 16]
    curves = {}
    for name, g in SCHEDULES.items():
        vals = []
        for S in steps:
            n = masked_counts(L, S, g)
            kls = []
            for o in orders:
                groups = [o[L - n[s - 1]: L - n[s]] for s in range(1, S + 1)]
                kls.append(big.kl_partition(groups))
            vals.append(np.mean(kls))
        curves[name] = vals
        print(f"4x4 grid, H(p) = {Hp:.3f} nat; schedule {name:7s} mean KL(p||q) by S={steps}: "
              + " ".join(f"{v:.3f}" for v in vals))
    # where does the error come from: total correlation of a random group of size 4 given m random observed tokens
    tc_by_context = []
    for m in range(0, L - 3):
        tcs = []
        for o in orders[:200]:
            A, S4 = set(o[:m].tolist()), o[m:m + 4].tolist()
            hA = big.H(A)
            tcs.append(sum(big.H(A | {i}) - hA for i in S4) - (big.H(A | set(S4)) - hA))
        tc_by_context.append(np.mean(tcs))
    print("TC of 4 random masked tokens given m observed, m=0..12:", " ".join(f"{v:.3f}" for v in tc_by_context))

    small = Grid(3, 3)
    Hs = small.H(range(9))
    top = np.argsort(-small.p)[:2]

    def stats(q):
        ok = q > 0
        return (float((small.p * np.log(small.p / q)).sum()), float((q[ok] * np.log(q[ok] / small.p[ok])).sum()),
                float(-(q[ok] * np.log(q[ok])).sum()), float(q[top].sum()))

    rows = []
    for S in [1, 2, 3, 4]:
        n = masked_counts(9, S, SCHEDULES["cosine"])
        for sel in ["random", "confidence", "certainty"]:
            st = stats(sampler_distribution(small, n, sel))
            rows.append((S, sel) + st)
            print(f"3x3 grid S={S} counts={n} {sel:10s} KL(p||q)={st[0]:.4f} KL(q||p)={st[1]:.4f} H(q)={st[2]:.3f}"
                  f" (H(p)={Hs:.3f}) mass on two modes q={st[3]:.3f} p={small.p[top].sum():.3f}")
    taus = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    n3 = masked_counts(9, 3, SCHEDULES["cosine"])
    tau_rows = [stats(sampler_distribution(small, n3, "gumbel", tau)) for tau in taus]
    for tau, st in zip(taus, tau_rows):
        print(f"3x3 grid S=3 gumbel tau={tau}: KL(p||q)={st[0]:.4f} KL(q||p)={st[1]:.4f} H(q)={st[2]:.3f} modes={st[3]:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), layout="constrained")
    axes = axes.ravel()
    colors = dict(cosine=DATA, linear=NOISE, square=GREEN, sqrt=GREY)
    for name, vals in curves.items():
        axes[0].plot(steps[:-1], vals[:-1], "o-", color=colors[name], label=name, ms=4)
    axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
    axes[0].set_xticks(steps[:-1], [str(s) for s in steps[:-1]])
    axes[0].set_xlabel("decoding steps N"); axes[0].set_ylabel("KL(p || q)  [nat]")
    axes[0].set_title("(a) 4×4 binary tokens, random selection")
    axes[0].legend(fontsize=8)
    axes[1].plot(range(len(tc_by_context)), tc_by_context, "o-", color=ACCENT, ms=4)
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("tokens already observed"); axes[1].set_ylabel("total correlation of 4 new tokens [nat]")
    axes[1].set_title("(b) error of one parallel step of 4 tokens")
    S_list = [1, 2, 3, 4]
    style = [("random", GREY, "s"), ("confidence", ACCENT, "o"), ("certainty", DATA, "^")]
    for sel, c, mk in style:
        axes[2].plot(S_list, [r[2] for r in rows if r[1] == sel], mk + "-", color=c, label=sel)
    axes[2].set_yscale("log"); axes[2].set_xticks(S_list)
    axes[2].set_xlabel("decoding steps N"); axes[2].set_ylabel("KL(p || q)  [nat]")
    axes[2].set_title("(c) 3×3 binary tokens: error by selection rule"); axes[2].legend(fontsize=8)
    axes[3].plot(taus, [r[2] for r in tau_rows], "o-", color=DATA, label="H(q): entropy of samples")
    axes[3].plot(taus, [r[0] for r in tau_rows], "s--", color=ACCENT, label="KL(p || q)")
    axes[3].axhline(Hs, color="k", lw=0.8, ls=":"); axes[3].text(taus[0], Hs + 0.1, "H(p)", fontsize=9)
    axes[3].set_xscale("log", base=2); axes[3].set_xticks(taus, [str(t) for t in taus])
    axes[3].set_xlabel("choice temperature τ  (0: pure confidence, ∞: random)"); axes[3].set_ylabel("nat")
    axes[3].set_title("(d) 3×3, N = 3: Gumbel noise on the confidence"); axes[3].legend(fontsize=8)
    fig.savefig(out / "book19-parallel-error.png", dpi=DPI); plt.close(fig)


# ---------------------------------------------------------------- VAR: 1-D multi-scale residual quantization
def down(f, h):                                         # area average to length h
    return f.reshape(h, -1).mean(1)


def up(z, n):                                           # linear interpolation back to length n
    centers = (np.arange(len(z)) + 0.5) * n / len(z)
    return np.interp(np.arange(n) + 0.5, centers, z)


def multiscale_quantize(f, scales, codebook):
    res, f_hat, tokens, recs = f.copy(), np.zeros_like(f), [], []
    for h in scales:
        r = np.abs(down(res, h)[:, None] - codebook[None]).argmin(1)   # r_m = Q(down(residual, h_m))
        z = up(codebook[r], len(f))                                    # look up, upsample to full length
        res, f_hat = res - z, f_hat + z                                # residual shrinks, reconstruction grows
        tokens.append(r); recs.append(f_hat.copy())
    return tokens, recs


def block_causal_mask(scales):
    scale_id = np.concatenate([np.full(h, m) for m, h in enumerate(scales)])
    return scale_id[:, None] >= scale_id[None, :]                      # True = visible: scale(j) <= scale(i)


def fig_var(out):
    n, scales = 16, [1, 2, 4, 8, 16]
    xs = (np.arange(n) + 0.5) / n
    f = 0.9 * np.sin(2 * np.pi * xs) + 0.5 * (xs > 0.55) + 0.25 * np.sin(2 * np.pi * 5 * xs) - 0.1
    codebook = np.array([-0.9, -0.3, -0.1, 0.0, 0.1, 0.3, 0.9])
    tokens, recs = multiscale_quantize(f, scales, codebook)
    rms = [np.sqrt(np.mean((f - r) ** 2)) for r in recs]
    single = codebook[np.abs(f[:, None] - codebook[None]).argmin(1)]
    print("VAR toy tokens (1-based):", [(t + 1).tolist() for t in tokens])
    print("VAR toy RMS after each scale:", " ".join(f"{v:.3f}" for v in rms),
          f"| single-scale 16 tokens: {np.sqrt(np.mean((f - single) ** 2)):.3f}",
          f"| RMS of f: {np.sqrt(np.mean(f**2)):.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), layout="constrained")
    axes[0].step(np.arange(n + 1), np.r_[f, f[-1]], where="post", color="k", lw=2, label="f")
    cm = plt.get_cmap("viridis")
    for m, rec in enumerate(recs):
        axes[0].step(np.arange(n + 1), np.r_[rec, rec[-1]], where="post", color=cm(m / 4), lw=1.2,
                     label=f"after scale {m+1} (h={scales[m]})")
    axes[0].set_xlabel("position"); axes[0].set_title("cumulative reconstruction")
    axes[0].legend(fontsize=7)
    axes[1].bar(np.arange(1, 6), rms, color=[cm(m / 4) for m in range(5)])
    axes[1].set_yscale("log"); axes[1].set_xlabel("scales used"); axes[1].set_ylabel("RMS residual")
    axes[1].set_title("residual shrinks scale by scale")
    mask = block_causal_mask(scales)
    axes[2].imshow(mask, cmap="Blues", vmin=0, vmax=1.3)
    edges = np.cumsum([0] + scales) - 0.5
    for e in edges[1:-1]:
        axes[2].axhline(e, color="w", lw=1); axes[2].axvline(e, color="w", lw=1)
    axes[2].set_xlabel("key: token j"); axes[2].set_ylabel("query: token i")
    axes[2].set_title(f"block-causal mask, {sum(scales)} tokens, {len(scales)} scales")
    fig.savefig(out / "book19-var-residual.png", dpi=DPI); plt.close(fig)


# ---------------------------------------------------------------- MAR: a diffusion head for p(x | z)
def sample_token(z, gen):
    """z = 0: x is bimodal at ±1; z = 1: x is unimodal at 0.4. Stand-in for 'the context decides the conditional'."""
    sign = torch.where(torch.rand(z.shape, generator=gen) < 0.5, -1.0, 1.0)
    mean = torch.where(z == 0, sign, torch.full_like(sign, 0.4))
    return mean + 0.15 * torch.randn(z.shape, generator=gen)


class Head(nn.Module):
    def __init__(self, T, width=96):
        super().__init__()
        self.T = T
        self.net = nn.Sequential(nn.Linear(1 + 16 + 1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x_t, t, z):
        freq = torch.exp(torch.linspace(0, math.log(50), 8))
        ang = (t.float() / self.T)[:, None] * freq[None] * math.pi
        return self.net(torch.cat([x_t[:, None], ang.sin(), ang.cos(), z.float()[:, None]], 1))[:, 0]


def fig_mar(out):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    T = 100
    beta = torch.linspace(1e-3, 0.2, T)
    alpha = 1 - beta
    abar = torch.cumprod(alpha, 0)
    head = Head(T)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    mse_mean = nn.Embedding(2, 1)                           # an L2 "head": one number per context
    opt2 = torch.optim.Adam(mse_mean.parameters(), lr=2e-2)
    for it in range(4000):
        z = torch.randint(2, (512,), generator=gen)
        x = sample_token(z, gen)
        t = torch.randint(T, (512,), generator=gen)
        eps = torch.randn(512, generator=gen)
        x_t = abar[t].sqrt() * x + (1 - abar[t]).sqrt() * eps
        loss = ((eps - head(x_t, t, z)) ** 2).mean()        # diffusion loss L(z, x)
        opt.zero_grad(); loss.backward(); opt.step()
        loss2 = ((x - mse_mean(z)[:, 0]) ** 2).mean()
        opt2.zero_grad(); loss2.backward(); opt2.step()
    print(f"MAR toy: final diffusion loss {loss.item():.3f}; L2 head outputs {mse_mean.weight[:, 0].tolist()}")

    @torch.no_grad()
    def sample(z, temp=1.0):
        x = torch.randn(z.shape, generator=gen)
        for t in reversed(range(T)):
            tt = torch.full(z.shape, t)
            mean = (x - beta[t] / (1 - abar[t]).sqrt() * head(x, tt, z)) / alpha[t].sqrt()
            x = mean + (temp * beta[t].sqrt() * torch.randn(z.shape, generator=gen) if t > 0 else 0)
        return x

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    bins = np.linspace(-1.8, 1.8, 73)
    for ax, zval, title in [(axes[0], 0, "context z = 0 (bimodal)"), (axes[1], 1, "context z = 1 (unimodal)")]:
        z = torch.full((20000,), zval)
        truth, gen_x = sample_token(z, gen).numpy(), sample(z).numpy()
        ax.hist(truth, bins, density=True, color=GREY, alpha=0.5, label="data p(x | z)")
        ax.hist(gen_x, bins, density=True, histtype="step", color=DATA, lw=1.5, label="diffusion head samples")
        ax.axvline(mse_mean.weight[zval, 0].item(), color=ACCENT, ls="--", label="L2 head output")
        ax.set_title(title); ax.set_xlabel("token value x")
        print(f"MAR toy z={zval}: data mean/std {truth.mean():.3f}/{truth.std():.3f}, "
              f"head samples {gen_x.mean():.3f}/{gen_x.std():.3f}, frac |x|<0.5: data {np.mean(np.abs(truth)<0.5):.3f}"
              f" head {np.mean(np.abs(gen_x)<0.5):.3f}")
    z = torch.zeros(20000, dtype=torch.long)
    for temp, c in [(1.0, DATA), (0.7, GREEN), (0.4, NOISE)]:
        g = sample(z, temp).numpy()
        axes[2].hist(g, bins, density=True, histtype="step", color=c, lw=1.4, label=f"temperature {temp}")
        print(f"MAR toy temperature {temp}: std around the modes {np.std(np.abs(g)[np.abs(g) > 0.5]):.3f}")
    axes[2].set_title("z = 0, noise scaled by temperature"); axes[2].set_xlabel("token value x")
    axes[2].legend(fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(out / "book19-mar-head.png", dpi=DPI); plt.close(fig)


# ---------------------------------------------------------------- absorbing-state diffusion
def fig_absorbing(out):
    grid = Grid(4, 4)
    L = grid.L
    Hp = grid.H(range(L))
    rng = np.random.default_rng(0)

    def elbo(T, n_mc=3000):
        """T-step absorbing ELBO with the oracle denoiser, linear mask probability mu_u = u (prior term is 0)."""
        total = 0.0
        for _ in range(n_mc):
            step = rng.integers(T, size=L)             # the step in which each token is unmasked: uniform
            seen = set()
            for k in range(T):
                S = np.flatnonzero(step == k).tolist()
                hA = grid.H(seen)
                total += sum(grid.H(seen | {i}) - hA for i in S)
                seen |= set(S)
        return total / n_mc

    Ts = [1, 2, 4, 8, 16, 32, 64]
    vals = [elbo(T) for T in Ts]
    indep = sum(grid.H({i}) for i in range(L))
    print(f"absorbing ELBO on 4x4 grid: H(p) = {Hp:.3f}, sum of marginal entropies = {indep:.3f}")
    print("T-step ELBO (oracle denoiser):", " ".join(f"T={T}: {v:.3f}" for T, v in zip(Ts, vals)))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), layout="constrained")
    u = np.linspace(0, 1, 400)[1:-1]
    seq = np.ones((9, 24), int)
    reveal = np.random.default_rng(3).random(24)
    for row, uu in enumerate(np.linspace(0, 1, 9)):
        seq[row] = (reveal < uu).astype(int)           # 1 = masked
    axes[0].imshow(seq, cmap="Greys", vmin=0, vmax=1.6, aspect="auto")
    axes[0].set_yticks(range(9), [f"{v:.2f}" for v in np.linspace(0, 1, 9)], fontsize=7)
    axes[0].set_xlabel("token position"); axes[0].set_ylabel("diffusion time u")
    axes[0].set_title("forward process: dark = [M]")
    for name, mu, dmu, c in [("linear: μ = u", u, np.ones_like(u), DATA),
                           ("cosine: μ = sin(πu/2)", np.sin(np.pi * u / 2),
                            np.pi / 2 * np.cos(np.pi * u / 2), NOISE)]:
        axes[1].plot(u, dmu / mu, color=c, label="ELBO weight, " + name)
        axes[1].plot(u, dmu, color=c, ls="--", label="× mask prob. (per token)")
    axes[1].set_ylim(0, 6); axes[1].set_xlabel("diffusion time u")
    axes[1].set_title("weight μ′/μ on the masked-token CE")
    axes[1].legend(fontsize=7)
    axes[2].plot(Ts, vals, "o-", color=DATA, label="T-step ELBO, oracle denoiser")
    axes[2].axhline(Hp, color="k", ls=":", label="H(p): exact NLL")
    axes[2].axhline(indep, color=GREY, ls=":", label="Σ H(x_i): all tokens independent")
    axes[2].set_xscale("log", base=2); axes[2].set_xticks(Ts, [str(t) for t in Ts])
    axes[2].set_xlabel("diffusion steps T"); axes[2].set_ylabel("nat"); axes[2].legend(fontsize=7)
    axes[2].set_title("4×4 binary tokens")
    fig.savefig(out / "book19-absorbing.png", dpi=DPI); plt.close(fig)


FIGS = dict(orders=fig_orders, schedule=fig_schedule, two_token=fig_two_token, parallel=fig_parallel_error,
            var=fig_var, mar=fig_mar, absorbing=fig_absorbing)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    ap.add_argument("--only", choices=list(FIGS))
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        if args.only in (None, name):
            fn(args.outdir)
