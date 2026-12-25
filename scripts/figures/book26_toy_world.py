"""Book 26: a tiny action-controlled world, a learned transition model, and rollout drift.

World: a Gaussian bump on a ring of 32 pixels. An action in {left, stay, right} moves it by 1.3 pixels.
The next frame is a deterministic function of (frame, action), so an MSE regressor is the right model and
all rollout error is model error.

Part 1 trains the same MLP twice, with a clean context and with a noisy context (noise level is an input,
as in GameNGen), then rolls both out for 400 steps on their own predictions.
Part 2 trains a latent action model (inverse dynamics + bottleneck + forward decoder) without action labels
and transplants the inferred code into another frame.

Run from the repository root (a few minutes on one CPU core):
    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book26_toy_world.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
D, WIDTH, SPEED = 32, 1.6, 1.3
C = ["#1f5f99", "#da6a18", "#2a9d5c", "#b03a2e", "#8a8a8a"]


def render(pos):
    """Frame of a bump at (fractional) position pos on the ring; shape [..., 32]."""
    d = torch.remainder(torch.arange(D) - pos[..., None] + D / 2, D) - D / 2
    return torch.exp(-0.5 * (d / WIDTH) ** 2)


def locate(frame):
    """Position of the bump: phase of the first Fourier coefficient."""
    ang = 2 * np.pi * torch.arange(D) / D
    return torch.remainder(torch.atan2((frame * ang.sin()).sum(-1), (frame * ang.cos()).sum(-1)) * D / (2 * np.pi), D)


def ring_dist(p, q):
    return (torch.remainder(p - q + D / 2, D) - D / 2).abs()


GRID = render(torch.arange(0, D, 0.05))                        # the manifold of legal frames


def off_manifold(frame):
    return torch.cdist(frame, GRID).min(-1).values


def mlp(n_in, n_out, h=256):
    return nn.Sequential(nn.Linear(n_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, n_out))


def batch(n):
    pos, a = torch.rand(n) * D, torch.randint(0, 3, (n,))
    return render(pos), a, render(pos + SPEED * (a - 1))


def step(net, o, a, kappa):
    k = torch.full((len(o), 1), float(kappa)) if not torch.is_tensor(kappa) else kappa
    return net(torch.cat([o, nn.functional.one_hot(a, 3).float(), k], -1))


def train_model(kappa_max, iters=4000):
    torch.manual_seed(0)
    net = mlp(D + 4, D)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        o, a, o_next = batch(256)
        kappa = kappa_max * torch.rand(len(o), 1)
        loss = ((step(net, o + kappa * torch.randn_like(o), a, kappa) - o_next) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def rollout(net, kappa, actions, pos0):
    """actions: [K, B]. Returns frames, off-manifold distance and position error for every step."""
    o, pos, frames, off, err = render(pos0), pos0, [], [], []
    for a in actions:
        o = step(net, o + kappa * torch.randn_like(o), a, kappa)
        pos = pos + SPEED * (a - 1)
        frames.append(o); off.append(off_manifold(o)); err.append(ring_dist(locate(o), pos))
    # a rollout that has blown up stays at a large finite value, so medians remain defined
    off = torch.stack(off).nan_to_num(1e6, 1e6).clamp(max=1e6)
    return torch.stack(frames), off, torch.stack(err).nan_to_num(D / 4)


@torch.no_grad()
def one_step_error(net, kappa):
    o, a, o_next = batch(4000)
    return (step(net, o + kappa * torch.randn_like(o), a, kappa) - o_next).norm(dim=-1).mean().item()


def gains(net):
    """Local amplification of an input error, along the manifold (moving the bump) and across it."""
    o, a, _ = batch(400)
    pos = locate(o)
    tang = (render(pos + 0.05) - render(pos - 0.05)); tang = tang / tang.norm(dim=-1, keepdim=True)
    v = torch.randn_like(o); v = v - (v * tang).sum(-1, keepdim=True) * tang; v = v / v.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        mean = [((step(net, o + 1e-2 * d, a, 0.0) - step(net, o - 1e-2 * d, a, 0.0)).norm(dim=-1) / 2e-2).mean().item()
                for d in (tang, v)]
    worst = []                                              # largest singular value of the Jacobian across the manifold
    for i in range(40):
        J = torch.autograd.functional.jacobian(lambda x: step(net, x[None], a[i:i + 1], 0.0)[0], o[i])
        worst.append(torch.linalg.matrix_norm(J - (J @ tang[i])[:, None] * tang[i], 2).item())
    return mean + [float(np.mean(worst))]


def part1(out):
    models = [("干净上下文训练", train_model(0.0), 0.0, C[3]), ("带噪上下文训练", train_model(0.3), 0.0, C[0])]
    torch.manual_seed(1)
    K, B = 400, 200
    actions, pos0 = torch.randint(0, 3, (K, B)), torch.rand(B) * D
    true = render(pos0 + SPEED * (actions - 1).cumsum(0))
    fig = plt.figure(figsize=(12.5, 6.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    ax = top.subplots(1, 3, sharey=True)
    ax[0].imshow(true[:, 0].T, aspect="auto", cmap="magma", vmin=0, vmax=1); ax[0].set_title("真实世界（一条动作序列）")
    ax[0].set_ylabel("像素")
    bx = bottom.subplots(1, 3)
    print("Part 1: one-step error, off-manifold distance and position error (pixels) along the rollout")
    print(f"  frame norm {GRID.norm(dim=-1).mean():.3f}")
    for i, (name, net, kappa, col) in enumerate(models):
        frames, off, err = rollout(net, kappa, actions, pos0)
        ax[i + 1].imshow(frames[:, 0].T, aspect="auto", cmap="magma", vmin=0, vmax=1); ax[i + 1].set_title(name + "：自回归滚动")
        g_t, g_n, g_w = gains(net)
        print(f"  kappa_max {[0, 0.3][i]}: one-step {one_step_error(net, kappa):.4f}, gain along {g_t:.3f}, across {g_n:.3f}, worst direction across {g_w:.3f}")
        for k in (1, 10, 30, 100, 200, 400):
            print(f"     step {k:3d}: off-manifold median {off[k-1].median():.4f}  position error median {err[k-1].median():.3f}"
                  f"  broken frames (distance > 0.5) {(off[k-1] > 0.5).float().mean():.2f}")
        steps = np.arange(1, K + 1)
        bx[0].plot(steps, off.median(1).values, color=col, lw=1.8, label=name)
        bx[1].plot(steps, err.median(1).values, color=col, lw=1.8, label=name)
        bx[2].bar(np.arange(3) + 0.36 * (i - 0.5), [g_t, g_n, g_w], 0.34, color=col, label=name)
        for x, g in zip(np.arange(3) + 0.36 * (i - 0.5), [g_t, g_n, g_w]):
            bx[2].text(x, g + 0.02, f"{g:.2f}", ha="center", fontsize=9, bbox=dict(fc="w", ec="none", pad=0.5))
    bx[0].set(yscale="log", xlabel="环境步 k", ylabel="到合法画面的距离（中位数）", ylim=(0.01, 10), title="画面坏掉的程度（流形外误差）")
    bx[1].set(yscale="log", xlabel="环境步 k", ylabel="位置误差（像素，中位数）", title="走错的程度（沿流形误差）")
    bx[2].set(xticks=[0, 1, 2], xticklabels=["沿流形", "垂直流形\n（平均）", "垂直流形\n（最坏方向）"], ylabel="一步误差增益", title="单步把输入误差放大多少倍")
    bx[2].margins(y=0.12)
    bx[2].axhline(1, color="k", lw=0.8, ls=":")
    for a_ in ax:
        a_.set_xlabel("环境步 k")
    bottom.legend(*bx[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(out / "book26-rollout.png", dpi=160)


# ------------------------------------------------------------------ latent actions
class ConvEnc(nn.Module):
    """Same rule at every pixel (circular convolution), then average over the ring."""
    def __init__(self, dim, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2, h, 7, padding=3, padding_mode="circular"), nn.SiLU(),
                                 nn.Conv1d(h, h, 7, padding=3, padding_mode="circular"), nn.SiLU())
        self.out = nn.Linear(h, dim)

    def forward(self, pair):
        return self.out(self.net(pair.view(-1, 2, D)).mean(-1))


class ConvDec(nn.Module):
    """Every pixel sees its neighbourhood and the same broadcast code."""
    def __init__(self, dim, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1 + dim, h, 7, padding=3, padding_mode="circular"), nn.SiLU(),
                                 nn.Conv1d(h, h, 7, padding=3, padding_mode="circular"), nn.SiLU(), nn.Conv1d(h, 1, 1))

    def forward(self, o_code):
        o, code = o_code[:, :D], o_code[:, D:]
        return self.net(torch.cat([o[:, None], code[..., None].expand(-1, -1, D)], 1))[:, 0]


class LAM(nn.Module):
    """Inverse dynamics encoder -> bottleneck -> forward decoder. codes = 0 means no bottleneck."""
    def __init__(self, codes, dim, shared):
        super().__init__()
        self.enc = ConvEnc(dim) if shared else mlp(2 * D, dim)
        self.dec = ConvDec(dim) if shared else mlp(D + dim, D)
        self.codes = codes
        if codes:
            self.book = nn.Parameter(torch.randn(codes, dim) * 0.5)

    def infer(self, o, o_next):
        e = self.enc(torch.cat([o, o_next], -1))
        if not self.codes:
            return e, None, 0.0
        idx = torch.cdist(e, self.book).argmin(-1)
        q = self.book[idx]
        vq = ((q - e.detach()) ** 2).sum(-1).mean() + 0.25 * ((e - q.detach()) ** 2).sum(-1).mean()
        return e + (q - e).detach(), idx, vq

    def forward(self, o, code):
        return self.dec(torch.cat([o, code], -1))


def train_lam(codes, dim, shared, iters=1500, seed=0):
    torch.manual_seed(seed)
    m = LAM(codes, dim, shared)
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for i in range(iters):
        o, _, o_next = batch(128)                                  # the action label is thrown away
        code, idx, vq = m.infer(o, o_next)
        loss = ((m(o, code) - o_next) ** 2).sum(-1).mean() + vq
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if codes and i % 100 == 99 and i < 0.6 * iters:            # revive unused codes (chapter 11, codebook collapse)
            with torch.no_grad():
                used = torch.bincount(idx, minlength=codes)
                e = m.enc(torch.cat([o, o_next], -1))
                for c in torch.where(used == 0)[0]:
                    m.book[c] = e[torch.randint(len(e), (1,))]
    return m


@torch.no_grad()
def transplant(m, n=4000):
    """Infer the code on pair A, apply it at frame B; compare with the true action applied at B."""
    pa, pb, a = torch.rand(n) * D, torch.rand(n) * D, torch.randint(0, 3, (n,))
    oa, oa2, ob = render(pa), render(pa + SPEED * (a - 1)), render(pb)
    code, idx, _ = m.infer(oa, oa2)
    recon = (m(oa, code) - oa2).norm(dim=-1).mean().item()
    err = (m(ob, code) - render(pb + SPEED * (a - 1))).norm(dim=-1).mean().item()
    return recon, err, idx, a


def part2(out):
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    print("Part 2: latent action model; own-pair reconstruction error vs. error after transplanting the code")
    names, rec, tr = [], [], []
    runs = [(0, 32, False, "无瓶颈\n全连接"), (3, 8, False, "3 个码\n全连接"), (2, 8, True, "2 个码\n卷积"),
            (3, 8, True, "3 个码\n卷积"), (8, 8, True, "8 个码\n卷积"), (0, 32, True, None)]
    for codes, dim, shared, label in runs:
        m = train_lam(codes, dim, shared)
        r, e, idx, a = transplant(m)
        if label:
            names.append(label); rec.append(r); tr.append(e)
        print(f"  codes {codes}, shared rule {shared}: reconstruction {r:.3f}, transplanted {e:.3f}")
        if codes:
            table = torch.zeros(codes, 3)
            table.index_put_((idx, a), torch.ones(len(a)), accumulate=True)
            table = table / table.sum(0)
            print("    P(code | true action), rows = codes:\n", np.round(table.numpy(), 2))
            if codes == 3:
                axis = ax[2] if shared else ax[1]
                axis.imshow(table, cmap="Blues", vmin=0, vmax=1)
                for i in range(3):
                    for j in range(3):
                        axis.text(j, i, f"{table[i, j]:.2f}", ha="center", va="center", color="w" if table[i, j] > 0.5 else "k")
                axis.set(xticks=range(3), xticklabels=["左", "停", "右"], yticks=range(3), xlabel="真实动作（训练时未给出）",
                         ylabel="推断出的码", title="3 个码，" + ("卷积：码 = 动作" if shared else "全连接：码随位置变义"))
    print(f"  reference: frame distance between 'stay' and 'right' = {(render(torch.zeros(1)) - render(torch.tensor([SPEED]))).norm():.3f}")
    x = np.arange(len(names))
    for dx, v, col, lab in ((-0.2, rec, C[4], "在原来那一对画面上重建"), (0.2, tr, C[1], "把码移植到另一幅画面")):
        ax[0].bar(x + dx, v, 0.38, color=col, label=lab)
        for xi, y in zip(x, v):
            ax[0].text(xi + dx, y + 0.02, f"{y:.2f}", ha="center", fontsize=9)
    ax[0].set(xticks=x, xticklabels=names, ylabel="下一帧误差", title="码里装的是动作，还是别的东西", ylim=(0, max(tr) * 1.2))
    ax[0].legend(fontsize=9, loc="upper right", frameon=False)
    fig.savefig(out / "book26-latent-action.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="docs/assets")
    parser.add_argument("--part", type=int, default=0, help="1 or 2 runs a single part")
    args = parser.parse_args()
    if args.part != 2:
        part1(Path(args.outdir))
    if args.part != 1:
        part2(Path(args.outdir))
