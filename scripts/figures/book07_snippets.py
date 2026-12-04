"""Run the code blocks printed in docs/book/07-flow-matching.md and print their numbers.

    .venv/bin/python scripts/figures/book07_snippets.py

CPU, fixed seeds, about 15 seconds. NumPy and PyTorch only.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book07_common import assignment, marginal_velocity, posterior  # noqa: E402
from genai_study.toy import TimeMLP, diagnostics, sample_data  # noqa: E402

torch.set_num_threads(1)

# --- §3.4 posterior average: Monte Carlo against the closed form -------------------------
rng = np.random.default_rng(0)
m = np.array([-1.5, 1.5])                          # 数据：等概率取两个点
x = rng.choice(m, size=2_000_000)
eps = rng.normal(size=x.size)                      # 噪声，与数据独立
t, x_query = 0.45, 0.35
x_t = (1 - t) * eps + t * x
near = np.abs(x_t - x_query) < 0.01                # 经过 (x_query, t) 附近的条件路径
print("MC 平均条件速度:", (x - eps)[near].mean())

logw = -0.5 * (x_query - t * m) ** 2 / (1 - t) ** 2   # 后验 ∝ N(x_query; t m_k, (1-t)^2)
w = np.exp(logw - logw.max())
w /= w.sum()
v_cond = (m - x_query) / (1 - t)                   # v_t(y|x = m_k)
print("后验权重:", w, "条件速度:", v_cond, "后验平均:", w @ v_cond)
print("条件速度的条件方差（损失下限的被积项）:", (x - eps)[near].var())

# --- §4 CFM training loop and Euler sampler ----------------------------------------------
torch.manual_seed(0)
v_theta = TimeMLP()
opt = torch.optim.Adam(v_theta.parameters(), lr=1e-3)
for step in range(4000):
    x = sample_data(256, torch.default_generator)        # 数据 x ~ p_data
    eps = torch.randn_like(x)                            # 噪声 ε ~ N(0, I)，与 x 独立
    t = torch.rand(256)                                  # t ~ U[0, 1]
    x_t = (1 - t[:, None]) * eps + t[:, None] * x        # x_t = (1 - t) ε + t x
    loss = (v_theta(x_t, t) - (x - eps)).pow(2).mean()   # 回归条件速度 x - ε
    opt.zero_grad()
    loss.backward()
    opt.step()

x = torch.randn(2048, 2)                                 # 从 p_0 = N(0, I) 出发
with torch.no_grad():
    for k in range(100):                                 # Euler：x ← x + v Δt，Δt = 1/100
        x = x + v_theta(x, torch.full((2048,), k / 100)) / 100
d = diagnostics(x, sample_data(2048, torch.default_generator))
print(f"CFM 4000 步: loss {loss.item():.3f}, 3σ 内比例 {d['fraction_within_3sigma']:.3f}, "
      f"覆盖模式 {d['covered_modes_at_1pct']}")


# --- §6 conversions between velocity, denoiser, noise and score --------------------------
def from_velocity(x_t, v, t):          # 直线路径 x_t = t x + (1 - t) ε
    x_hat = x_t + (1 - t) * v          # E[x | x_t]
    eps_hat = x_t - t * v              # E[ε | x_t]
    score = -eps_hat / (1 - t)         # ∇ log p_t(x_t)
    return x_hat, eps_hat, score


def velocity_from_vp_eps(eps_vp, x_t, t):
    r = (t**2 + (1 - t) ** 2) ** 0.5
    alpha, sigma = t / r, (1 - t) / r              # 同一 SNR 的 VP 系数，alpha² + sigma² = 1
    eps_hat = eps_vp(x_t / r, alpha, sigma)        # VP 坐标下的同一个点：y = x_t / r
    return (x_t - eps_hat) / t


means, std = np.array([[-1.5], [0.4], [1.5]]), 0.3
grid, t = np.linspace(-2.5, 2.5, 11)[:, None], 0.6
v = marginal_velocity(grid, t, means, std)
x_hat, eps_hat, score = from_velocity(grid, v, t)
w, x1_k, eps_k = posterior(grid, t, means, std)
print("x_hat 误差:", np.abs(x_hat - (w[..., None] * x1_k).sum(1)).max(),
      "eps_hat 误差:", np.abs(eps_hat - (w[..., None] * eps_k).sum(1)).max())


def log_p(x, t):
    var = t**2 * std**2 + (1 - t) ** 2
    return np.log(np.exp(-0.5 * (x - t * means.T) ** 2 / var).sum(1, keepdims=True))


h = 1e-5
print("score 误差:", np.abs(score - (log_p(grid + h, t) - log_p(grid - h, t)) / (2 * h)).max())


def exact_vp_eps(y, alpha, sigma):     # 解析的 VP 噪声预测 E[ε | alpha x + sigma ε = y]
    w, _, eps_k = posterior(y, None, means, std, path=lambda _: (alpha, sigma, 0.0, 0.0))
    return (w[..., None] * eps_k).sum(1)


print("VP ε → 速度 误差:", np.abs(velocity_from_vp_eps(exact_vp_eps, grid, t) - v).max())

# --- §9 one path, a family of samplers: ODE (c = 0) and SDE (c > 0) ----------------------
rng = np.random.default_rng(1)
for c in (0.0, 1.0, 3.0):
    x, steps = rng.normal(size=(100_000, 1)), 500
    for k in range(steps):
        t, dt = k / steps, 1 / steps
        v = marginal_velocity(x, t, means, std)
        eps_hat = x - t * v
        # dx = (v + κ s) dt + sqrt(2 κ) dW，κ_t = c (1 - t)，所以 κ s = -c ε_hat
        x = x + (v - c * eps_hat) * dt + np.sqrt(2 * c * (1 - t) * dt) * rng.normal(size=x.shape)
    print(f"c = {c}: 均值 {x.mean():+.3f}（数据 {means.mean():+.3f}），"
          f"方差 {x.var():.3f}（数据 {means.var() + std**2:.3f}）")

# --- §8 minibatch OT pairing --------------------------------------------------------------
torch.manual_seed(0)
x = sample_data(8, torch.default_generator)
eps = torch.randn_like(x)
before = (x - eps).pow(2).sum(1).mean()
cost = torch.cdist(eps, x).pow(2)                                   # cost[i, j] = |ε_i - x_j|²
perms = torch.tensor(list(itertools.permutations(range(len(x)))))   # 全部 B! 个排列，B ≤ 8 时可枚举
rho = perms[cost[torch.arange(len(x)), perms].sum(1).argmin()]      # ρ = argmin Σ_i cost[i, ρ(i)]
print("枚举与 Hungarian 的最优成本之差:",
      float(cost[torch.arange(8), rho].sum() - cost[torch.arange(8), torch.as_tensor(assignment(cost.numpy()))].sum()))
x = x[rho]                                                          # 配对后照常构造 x_t 与目标 x - ε
print(f"B = 8 的 batch 平均 |x-ε|²: 独立 {before:.2f} → OT {(x - eps).pow(2).sum(1).mean():.2f}")
