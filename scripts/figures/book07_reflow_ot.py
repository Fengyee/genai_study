"""Train three 2D velocity fields on the eight-Gaussian toy and draw the chapter 07 figures
about reflow and minibatch OT coupling.

    .venv/bin/python scripts/figures/book07_reflow_ot.py --outdir docs/assets

Models (same TimeMLP, Adam lr 1e-3, batch 256, 4000 updates each, CPU, one thread):
  indep  : independent coupling (1-rectified flow)
  ot     : minibatch OT coupling, exact assignment inside groups of 64
  reflow : 2-rectified flow, trained on 50000 (noise, ODE endpoint) pairs from `indep`
Seeds are fixed; the script prints the numbers quoted in docs/book/07-flow-matching.md.
`--cache DIR` stores the trained weights so that only the plots are redone.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from book07_common import ACCENT, DATA, DPI, GREY, NOISE, assignment, plt  # noqa: E402
from genai_study.toy import TimeMLP, centers, diagnostics, sample_data  # noqa: E402

STEPS, BATCH, OT_GROUP, PAIRS = 4000, 256, 64, 50_000
NFES = (1, 2, 4, 8, 16, 100)


def ot_pair(eps, x):
    """Permute x inside each group so that sum |eps_i - x_s(i)|^2 is minimal."""
    out = x.clone()
    for a in range(0, len(x), OT_GROUP):
        cost = torch.cdist(eps[a:a + OT_GROUP], x[a:a + OT_GROUP]).pow(2).numpy()
        out[a:a + OT_GROUP] = x[a:a + OT_GROUP][torch.as_tensor(assignment(cost))]
    return out


def train(sample_pair, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    model = TimeMLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(STEPS):
        eps, x = sample_pair(rng)
        t = torch.rand(BATCH, generator=rng)
        x_t = (1 - t[:, None]) * eps + t[:, None] * x
        loss = (model(x_t, t) - (x - eps)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def euler(model, eps, steps):
    xs, vs = [eps], []
    x = eps
    for k in range(steps):
        v = model(x, torch.full((len(x),), k / steps))
        x = x + v / steps
        xs.append(x)
        vs.append(v)
    return torch.stack(xs), torch.stack(vs)


def build(cache):
    names = ("indep", "ot", "reflow")
    if cache and all((cache / f"{n}.pt").exists() for n in names):
        models = {}
        for n in names:
            models[n] = TimeMLP()
            models[n].load_state_dict(torch.load(cache / f"{n}.pt"))
            models[n].eval()
        return models

    def indep(rng):
        return torch.randn(BATCH, 2, generator=rng), sample_data(BATCH, rng)

    def ot(rng):
        eps, x = indep(rng)
        return eps, ot_pair(eps, x)

    models = {}
    for name, sampler in (("indep", indep), ("ot", ot)):
        start = time.time()
        models[name] = train(sampler, seed=7)
        print(f"trained {name}: {time.time() - start:.0f} s")

    rng = torch.Generator().manual_seed(100)
    z0 = torch.randn(PAIRS, 2, generator=rng)
    z1 = euler(models["indep"], z0, 100)[0][-1]      # ODE endpoints: the new coupling

    def reflow(rng):
        index = torch.randint(PAIRS, (BATCH,), generator=rng)
        return z0[index], z1[index]                  # same index on both ends

    start = time.time()
    models["reflow"] = train(reflow, seed=7)
    print(f"trained reflow: {time.time() - start:.0f} s")
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        for n in names:
            torch.save(models[n].state_dict(), cache / f"{n}.pt")
    return models


def style(ax, title):
    c = centers().numpy()
    ax.scatter(c[:, 0], c[:, 1], s=260, facecolors="none", edgecolors=GREY, lw=1.0, zorder=1)
    ax.set(title=title, xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), aspect="equal", xticks=[], yticks=[])


def draw_paths(ax, xs, color=DATA):
    xs = xs.numpy()
    ax.plot(xs[:, :, 0], xs[:, :, 1], color=color, lw=0.7, alpha=0.6, zorder=2)
    ax.scatter(xs[0, :, 0], xs[0, :, 1], s=7, color=NOISE, zorder=3)
    ax.scatter(xs[-1, :, 0], xs[-1, :, 1], s=7, color=DATA, zorder=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = build(args.cache)
    label = {"indep": "独立耦合", "ot": "minibatch OT", "reflow": "reflow 一次"}

    rng = torch.Generator().manual_seed(123)
    eps = torch.randn(4096, 2, generator=rng)
    reference = sample_data(4096, torch.Generator().manual_seed(124))
    results = {}
    for name, model in models.items():
        xs, vs = euler(model, eps, 100)
        chord = xs[-1] - xs[0]
        straight = (chord[None] - vs).pow(2).sum(-1).mean().item()
        cost = chord.pow(2).sum(-1).mean().item()
        within, energy = [], []
        for nfe in NFES:
            d = diagnostics(euler(model, eps, nfe)[0][-1], reference)
            within.append(d["fraction_within_3sigma"])
            energy.append(d["energy_distance_v_statistic"])
        results[name] = dict(xs=xs, within=within, energy=energy)
        print(f"{name:7s} Str={straight:.3f} E|z1-z0|^2={cost:.3f} within@NFE{NFES}="
              + " ".join(f"{w:.3f}" for w in within)
              + " energy=" + " ".join(f"{e:.4f}" for e in energy))

    show = slice(0, 160)
    one = {n: euler(models[n], eps[:1500], 1)[0][-1].numpy() for n in models}

    # Figure: reflow before / after.
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.75), layout="constrained")
    draw_paths(ax[0], results["indep"]["xs"][:, show])
    style(ax[0], "第 1 轮（独立耦合）：ODE 轨迹弯曲")
    draw_paths(ax[1], results["reflow"]["xs"][:, show])
    style(ax[1], "reflow 一次：轨迹接近直线")
    ax[2].scatter(*one["indep"].T, s=5, color=ACCENT, alpha=0.5, label="第 1 轮")
    ax[2].scatter(*one["reflow"].T, s=5, color=DATA, alpha=0.5, label="reflow 一次")
    style(ax[2], "只走 1 步 Euler 的落点")
    ax[2].legend(loc="upper right", fontsize=9, markerscale=3, framealpha=0.9)
    fig.savefig(args.outdir / "book07-reflow.png", dpi=DPI)
    plt.close(fig)

    # Figure: independent vs minibatch OT coupling.
    rng = torch.Generator().manual_seed(5)
    e, x = torch.randn(OT_GROUP, 2, generator=rng), sample_data(OT_GROUP, rng)
    paired = ot_pair(e, x)
    print(f"batch mean |x-eps|^2: independent {(x - e).pow(2).sum(-1).mean():.2f}, "
          f"OT {(paired - e).pow(2).sum(-1).mean():.2f}")
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.75), layout="constrained")
    for axis, target, title in ((ax[0], x, "独立耦合：一个 batch 的 64 对"),
                                (ax[1], paired, "同一个 batch，OT 重新配对")):
        draw_paths(axis, torch.stack((e, target)), color=GREY)
        style(axis, title)
    draw_paths(ax[2], results["ot"]["xs"][:, show])
    style(ax[2], "用 OT 配对训练后的 ODE 轨迹")
    fig.savefig(args.outdir / "book07-coupling.png", dpi=DPI)
    plt.close(fig)

    # Figure: quality against the number of Euler steps.
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    colors = {"indep": ACCENT, "ot": NOISE, "reflow": DATA}
    for name in models:
        ax[0].plot(NFES, results[name]["within"], "o-", color=colors[name], label=label[name])
        ax[1].plot(NFES, results[name]["energy"], "o-", color=colors[name], label=label[name])
    ax[0].set(xscale="log", xlabel="Euler 步数（NFE）", ylabel="落在某个模式 3σ 内的比例",
              title="越高越好", xticks=NFES, xticklabels=NFES)
    ax[1].set(xscale="log", yscale="log", xlabel="Euler 步数（NFE）", ylabel="energy distance",
              title="越低越好", xticks=NFES, xticklabels=NFES)
    ax[0].legend(fontsize=9)
    for a in ax:
        a.grid(alpha=0.3)
        a.minorticks_off()
    fig.savefig(args.outdir / "book07-nfe.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    main()
