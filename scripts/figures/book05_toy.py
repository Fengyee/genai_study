"""Train the 2D eight-Gaussian DDPM used in docs/book/05-ddpm.md and draw two figures.

Run from the repository root (CPU, single thread, about 6 s):

    .venv/bin/python scripts/figures/book05_toy.py

Writes docs/assets/book05-samples.png and docs/assets/book05-elbo-terms.png and prints
the numbers quoted in the chapter. Deterministic for a fixed PyTorch build (seed 0).
"""
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from genai_study.toy import TimeMLP, centers, diagnostics, sample_data

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("docs/assets")
DATA, NOISE, POST, REF = "#1f5f99", "#da6a18", "#222222", "#9a9a9a"

torch.set_num_threads(1)
torch.manual_seed(0)
g = torch.Generator().manual_seed(0)

# ---- schedule: array index k = t - 1 -------------------------------------------------
T = 100
beta = torch.linspace(1e-4, 0.1, T)
alpha, abar = 1 - beta, (1 - beta).cumprod(0)
abar_prev = torch.cat((torch.ones(1), abar[:-1]))
beta_tilde = beta * (1 - abar_prev) / (1 - abar)

# ---- Algorithm 1: training -----------------------------------------------------------
eps_theta = TimeMLP()
opt = torch.optim.Adam(eps_theta.parameters(), lr=1e-3)
start = time.perf_counter()
for step in range(5000):
    x0 = sample_data(256, g)
    k = torch.randint(T, (256,), generator=g)
    eps = torch.randn(256, 2, generator=g)
    xt = abar[k, None].sqrt() * x0 + (1 - abar[k, None]).sqrt() * eps
    loss = (eps - eps_theta(xt, (k + 1) / T)).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
train_seconds = time.perf_counter() - start

# ---- Algorithm 2: ancestral sampling, keeping snapshots ------------------------------
n = 2048
keep = {100: None, 30: None, 15: None, 5: None, 0: None}
x = torch.randn(n, 2, generator=g)
keep[100] = x.clone()
start = time.perf_counter()
with torch.no_grad():
    for k in reversed(range(T)):
        e = eps_theta(x, torch.full((n,), (k + 1) / T))
        mu = (x - beta[k] / (1 - abar[k]).sqrt() * e) / alpha[k].sqrt()
        x = mu + beta_tilde[k].sqrt() * torch.randn(x.shape, generator=g) if k > 0 else mu
        if k in keep:
            keep[k] = x.clone()
sample_seconds = time.perf_counter() - start
reference = sample_data(n, g)
report = diagnostics(x, reference)
print(f"train {train_seconds:.1f}s  sample {sample_seconds:.2f}s  final batch loss {float(loss):.3f}")
print("diagnostics:", report)

fig, axes = plt.subplots(1, 6, figsize=(17, 3.3), layout="constrained")
axes[0].scatter(reference[:, 0], reference[:, 1], s=2, color=DATA, alpha=0.5, linewidths=0)
axes[0].set_title("训练数据 $q(x_0)$", fontsize=11)
for ax, t in zip(axes[1:], (100, 30, 15, 5, 0)):
    pts = keep[t]
    ax.scatter(pts[:, 0], pts[:, 1], s=2, color=NOISE, alpha=0.5, linewidths=0)
    ax.set_title({100: "采样起点 $x_T\\sim N(0,I)$", 0: "生成结果 $x_0$"}.get(t, f"反向走到 t = {t}"), fontsize=11)
for ax in axes:
    ax.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
fig.savefig(OUT / "book05-samples.png", dpi=160)
plt.close(fig)

# ---- ELBO terms with sigma_t^2 = beta_t, d = 2, in nats ------------------------------
d, m = 2, 20000
with torch.no_grad():
    x0 = sample_data(m, g)
    L_T = 0.5 * (abar[-1] * x0.square().sum(1) - d * abar[-1] - d * torch.log(1 - abar[-1]))
    terms, mse, floor, terms_small = [], [], [], []
    for k in range(T):
        eps = torch.randn(m, d, generator=g)
        xt = abar[k].sqrt() * x0 + (1 - abar[k]).sqrt() * eps
        err = (eps - eps_theta(xt, torch.full((m,), (k + 1) / T))).square().sum(1)
        mse.append(float(err.mean()))
        # Optimal predictor E[eps | x_t] of the eight-Gaussian mixture (closed form).
        mean_j, r = abar[k].sqrt() * centers(), abar[k] * 0.08 ** 2 + 1 - abar[k]
        w = torch.softmax(-torch.cdist(xt, mean_j).square() / (2 * r), dim=1)
        eps_star = (1 - abar[k]).sqrt() * (xt - w @ mean_j) / r
        floor.append(float((eps - eps_star).square().sum(1).mean()))
        if k == 0:      # L_0 = -log N(x_0; mu_theta(x_1, 1), beta_1 I)
            terms.append(float((0.5 * d * math.log(2 * math.pi * beta[0]) + err / (2 * alpha[0])).mean()))
        else:           # KL(N(mu_tilde, beta_tilde I) || N(mu_theta, beta I))
            ratio = beta_tilde[k] / beta[k]
            const = 0.5 * d * (ratio - 1 - torch.log(ratio))
            terms.append(float((beta[k] / (2 * alpha[k] * (1 - abar[k])) * err + const).mean()))
            # same KL with sigma_t^2 = beta_tilde_t: no constant, larger weight
            terms_small.append(float((beta[k] / (2 * alpha[k] * (1 - abar_prev[k])) * err).mean()))
entropy = math.log(8) + 0.5 * d * (1 + math.log(2 * math.pi * 0.08 ** 2))
bound = float(L_T.mean()) + sum(terms)
print(f"L_T {float(L_T.mean()):.4f}  sum L_(t-1), t=2..T {sum(terms[1:]):.4f}  L_0 {terms[0]:.4f}")
print(f"bound {bound:.4f} nats   data entropy {entropy:.4f} nats   gap {bound - entropy:.4f}")
print(f"sum L_(t-1), t=2..T with sigma_t^2 = beta_tilde_t: {sum(terms_small):.4f}")
print("L_(t-1) at t=2,5,15,30,100:", [round(terms[t - 1], 4) for t in (2, 5, 15, 30, 100)])
print("eps MSE (sum over 2 dims) at t=1,5,15,30,100:", [round(mse[t - 1], 3) for t in (1, 5, 15, 30, 100)])
print(f"mean over t, per dimension: network {sum(mse) / (2 * T):.3f}  optimal {sum(floor) / (2 * T):.3f}")
print("optimal eps MSE at the same t:", [round(floor[t - 1], 3) for t in (1, 5, 15, 30, 100)])

ts = torch.arange(1, T + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
axes[0].bar(ts[1:], terms[1:], color=DATA, width=0.9)
axes[0].set(xlabel="t", ylabel="$L_{t-1}$（nat）")
axes[0].set_title(f"逐步 KL：$\\sum_{{t\\geq 2}} L_{{t-1}}$ = {sum(terms[1:]):.2f} nat，集中在小 t", fontsize=11)
axes[1].plot(ts, mse, color=NOISE, lw=2, label="训练出的 $\\epsilon_\\theta$")
axes[1].plot(ts, floor, color=POST, lw=1.5, ls="--", label="最优预测 $E[\\epsilon|x_t]$ 的误差（下限）")
axes[1].axhline(2, color=REF, lw=0.8, ls=":")
axes[1].text(38, 2.04, "恒输出 0 时的误差 = 2", color=REF, fontsize=10)
axes[1].set(xlabel="t", ylabel="$\\|\\epsilon-\\epsilon_\\theta\\|^2$（两维求和）", ylim=(0, 2.3))
axes[1].set_title("未加权的噪声 MSE：下限本身不为零", fontsize=11)
axes[1].legend(loc="center right", frameon=False, fontsize=10)
fig.savefig(OUT / "book05-elbo-terms.png", dpi=160)
plt.close(fig)
