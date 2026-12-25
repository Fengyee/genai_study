"""2-D distillation experiment of docs/book/16-distribution-matching.md (trains teacher and four students).

About two minutes on one CPU core.  Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book16_distill.py --outdir docs/assets
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book16_toy as T  # noqa: E402

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

NARROW, WIDE = (0.02, 0.2), (0.02, 0.8)
RUNS = [
    ("只有教师 score，没有 fake", dict(use_fake=False, u_range=(0.02, 0.95))),
    ("DMD，只用小噪声 $u\\in[0.02,0.2]$", dict(u_range=NARROW)),
    ("小噪声 DMD + 回归正则", dict(u_range=NARROW, reg=1.0)),
    ("DMD，噪声范围放宽到 $u\\in[0.02,0.8]$", dict(u_range=WIDE)),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr-g", type=float, default=3e-4, help="student learning rate")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    teacher = T.train_teacher(6000)
    z = torch.randn(4000, 2)
    ref = T.ode_sample(teacher, z)
    zp = torch.randn(20000, 2)
    pairs = (zp, T.ode_sample(teacher, zp))
    print("teacher (100-step ODE)", T.metrics(ref))
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.9), layout="constrained", sharex=True, sharey=True)
    panels = [("教师（100 步 ODE）", ref)]
    for name, kw in RUNS:
        torch.manual_seed(args.seed)
        gen, _ = T.distill(teacher, 3000, start=(1.4, 0.0), scale=0.1, lr_g=args.lr_g, pairs=pairs, **kw)
        x = gen(z).detach()
        print(name, T.metrics(x), "mean", x.mean(0).numpy().round(3), "std", x.std(0).numpy().round(3), flush=True)
        panels.append((name, x))
    for k, (ax, (name, x)) in enumerate(zip(axes, panels)):
        m = T.metrics(x)
        for c in T.CENTERS:
            ax.add_patch(plt.Circle(c.tolist(), 3 * T.STD, fill=False, color="#8a8a8a", lw=0.9))
        ax.scatter(*x.T.numpy(), s=2, color="#1f5f99" if k == 0 else "#da6a18", alpha=0.35, linewidths=0, rasterized=True)
        if k:
            ax.plot(1.4, 0, marker="+", color="black", ms=9)
        ax.set(aspect="equal", xlim=(-2.7, 2.7), ylim=(-2.7, 2.7))
        ax.set_title(name, fontsize=10.5)
        ax.set_xlabel(f"模式数 {m['modes']}，圈内样本 {100 * m['good']:.0f}%")
    fig.savefig(Path(args.outdir) / "book16-distill-2d.png", dpi=160)
