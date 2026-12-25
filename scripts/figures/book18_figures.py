"""Draw three figures for docs/book/18-video-dit.md and print the numbers quoted there.

  book18-latent-tokens.png      causal temporal compression and the shape bookkeeping
  book18-attention-cost.png     attention cost vs. number of frames, full vs. factorized
  book18-noise-schedules.png    per-frame noise levels: training support and sampling schedules

Run from the repository root (about 2 seconds on CPU):
    .venv/bin/python scripts/figures/book18_figures.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

C_A, C_B, C_C, C_D, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#b03a2e", "#8a8a8a"
DPI = 160

# Published configurations (2024-2025). d_ff is the MLP hidden width; n_text counts text tokens.
COG5B = dict(name="CogVideoX-5B", N=42, d=3072, d_ff=4 * 3072, n_text=226, joint=True, st=4, ss=8, p=(1, 2, 2))
WAN14B = dict(name="Wan2.1-14B", N=40, d=5120, d_ff=13824, n_text=512, joint=False, st=4, ss=8, p=(1, 2, 2))


def video_tokens(F, H, W, m):
    lat_f = 1 + (F - 1) // m["st"]
    return (lat_f // m["p"][0]) * (H // m["ss"] // m["p"][1]) * (W // m["ss"] // m["p"][2])


def block_flops(Lv, m):
    """Forward FLOPs of one block (one multiply-add = 2 FLOPs), split into linear and quadratic parts."""
    d, d_ff, Lc = m["d"], m["d_ff"], m["n_text"]
    if m["joint"]:                       # text tokens sit in the same sequence (CogVideoX, MMDiT)
        L = Lv + Lc
        return 8 * L * d**2 + 4 * L * d * d_ff, 4 * L**2 * d
    # self-attention + cross-attention to Lc text tokens + MLP (Wan)
    linear = 8 * Lv * d**2 + 4 * Lv * d * d_ff + 4 * Lv * d**2 + 4 * Lc * d**2 + 4 * Lv * Lc * d
    return linear, 4 * Lv**2 * d


def factorized_flops(lat_f, S, m):
    """Spatial attention (lat_f sequences of S tokens) + temporal attention (S sequences of lat_f tokens) + MLP."""
    d, d_ff, L, Lc = m["d"], m["d_ff"], lat_f * S, m["n_text"]
    cross = 0 if m["joint"] else 4 * L * d**2 + 4 * Lc * d**2 + 4 * L * Lc * d
    return 2 * 8 * L * d**2 + 4 * L * d * d_ff + cross, 4 * lat_f * S**2 * d + 4 * S * lat_f**2 * d


def report():
    print("model, video, L_v, per-block linear / quadratic FLOPs, quadratic share, forward FLOPs")
    for m, (F, H, W) in [(COG5B, (49, 480, 720)), (WAN14B, (81, 480, 832)), (WAN14B, (81, 720, 1280))]:
        Lv = video_tokens(F, H, W, m)
        lin, quad = block_flops(Lv, m)
        print(f"  {m['name']:13s} {F}x{H}x{W}: L_v = {Lv}, {lin:.3e} / {quad:.3e}, "
              f"share {quad / (lin + quad):.3f}, forward {m['N'] * (lin + quad):.3e} FLOPs "
              f"= {m['N'] * (lin + quad) / 2e12:.0f} T multiply-adds")
    d, dff = WAN14B["d"], WAN14B["d_ff"]
    print(f"  Wan-14B block params ~ 8 d^2 + 2 d d_ff = {(8 * d * d + 2 * d * dff) / 1e6:.1f}M, x40 = "
          f"{40 * (8 * d * d + 2 * d * dff) / 1e9:.2f}B")
    d = COG5B["d"]
    print(f"  CogVideoX-5B block params ~ 12 d^2 = {12 * d * d / 1e6:.1f}M, x42 = {42 * 12 * d * d / 1e9:.2f}B")
    lat_f, S = 21, 30 * 52
    f_lin, f_quad = factorized_flops(lat_f, S, WAN14B)
    lin, quad = block_flops(lat_f * S, WAN14B)
    print(f"  Wan-14B 480p, factorized: quadratic {f_quad:.3e} (full / factorized = {quad / f_quad:.1f}), "
          f"total block {f_lin + f_quad:.3e} vs full {lin + quad:.3e}")
    S = 45 * 80
    f_lin, f_quad = factorized_flops(lat_f, S, WAN14B)
    lin, quad = block_flops(lat_f * S, WAN14B)
    print(f"  Wan-14B 720p, factorized: quadratic {f_quad:.3e} (full / factorized = {quad / f_quad:.1f}), "
          f"total block {f_lin + f_quad:.3e} vs full {lin + quad:.3e}")
    print(f"  scalars: video {81 * 480 * 832 * 3}, latent {21 * 60 * 104 * 16}, ratio {81 * 480 * 832 * 3 / (21 * 60 * 104 * 16):.2f}")
    for name, Lv in [("CogVideoX stage 256x384x49", 13 * 16 * 24), ("CogVideoX stage 480x720x49", 13 * 30 * 45)]:
        lin, quad = block_flops(Lv, COG5B)
        print(f"  {name}: L_v = {Lv}, block FLOPs {lin + quad:.3e}")


# ------------------------------------------------------------------ figure 1
def fig_latent_tokens(out):
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12.5, 6.2), layout="constrained", height_ratios=[1.05, 1])
    # top: 1 + 4k frames -> 1 + k latent frames, causal
    k, w = 3, 0.62
    xs = np.arange(1 + 4 * k) * 0.8
    for i, x in enumerate(xs):
        ax0.add_patch(Rectangle((x, 2.0), w, 0.9, fc="#f3c9a5" if i == 0 else "#bcd4ea", ec="k", lw=0.8))
        ax0.text(x + w / 2, 2.45, str(i), ha="center", va="center", fontsize=9)
    lat_x = [xs[0]] + [xs[1 + 4 * j: 5 + 4 * j].mean() for j in range(k)]
    for j, x in enumerate(lat_x):
        ax0.add_patch(Rectangle((x, 0.2), w, 0.9, fc="#e8a063" if j == 0 else "#6fa3d0", ec="k", lw=0.8))
        ax0.text(x + w / 2, 0.65, str(j), ha="center", va="center", fontsize=9, color="w" if j else "k")
        lo = 0 if j == 0 else 1 + 4 * (j - 1)
        hi = 0 if j == 0 else 4 * j
        ax0.plot([xs[lo], xs[lo], xs[hi] + w, xs[hi] + w], [1.92, 1.82, 1.82, 1.92], color="k", lw=0.9)
        ax0.add_patch(FancyArrowPatch(((xs[lo] + xs[hi] + w) / 2, 1.8), (x + w / 2, 1.13), arrowstyle="-|>",
                                      mutation_scale=11, color="k", lw=0.9))
        if j:                                # causal dependence on everything earlier
            ax0.add_patch(FancyArrowPatch((xs[lo] - 0.25, 1.95), (x + 0.1, 1.13), arrowstyle="-|>", ls=":",
                                          mutation_scale=8, color=C_REF, lw=0.9))
    ax0.text(xs[-1] + 1.1, 2.45, "F = 1 + 4k video frames", va="center", fontsize=10.5)
    ax0.text(xs[-1] + 1.1, 0.65, "F' = 1 + k latent frames", va="center", fontsize=10.5)
    ax0.text(xs[-1] + 1.1, 1.5, "causal 3D convolutions:\nlatent j sees frames 0 .. 4j only\n(dotted: earlier frames)", va="center",
             fontsize=9, color="#444444")
    ax0.text(xs[0], 3.1, "an image = frame 0 alone", ha="left", fontsize=9, color="#a0522d")
    ax0.set(xlim=(-0.4, xs[-1] + 5.2), ylim=(0, 3.4)); ax0.axis("off")
    # bottom: shape bookkeeping for Wan 14B at 81 x 480 x 832
    boxes = [
        ("video", "81 x 480 x 832 x 3", "97.0M numbers", "#bcd4ea"),
        ("latent video", "21 x 60 x 104 x 16", "2.10M numbers (1/46)", "#6fa3d0"),
        ("token grid", "21 x 30 x 52", "L = 32,760 tokens, 64 numbers each", "#a8d5ba"),
        ("DiT input", "32,760 x 5120", "attention matrix: 1.07e9 entries", "#f3c9a5"),
    ]
    arrows = ["causal 3D VAE\n4 x 8 x 8, 16 ch", "patchify\n1 x 2 x 2", "linear\n64 -> d"]
    for i, (title, shape, note, fc) in enumerate(boxes):
        x = i * 3.4
        ax1.add_patch(Rectangle((x, 0.5), 2.1, 1.5, fc=fc, ec="k", lw=0.9))
        ax1.text(x + 1.05, 1.62, title, ha="center", va="center", fontsize=10.5, weight="bold")
        ax1.text(x + 1.05, 1.1, shape, ha="center", va="center", fontsize=10.5)
        ax1.text(x + 1.05, 0.22, note, ha="center", va="center", fontsize=9, color="#444444")
        if i < 3:
            ax1.add_patch(FancyArrowPatch((x + 2.15, 1.25), (x + 3.35, 1.25), arrowstyle="-|>", mutation_scale=13, color="k"))
            ax1.text(x + 2.75, 1.78, arrows[i], ha="center", va="center", fontsize=9)
    ax1.text(6.15, 2.5, "Wan2.1-14B (2025), 81 frames at 480 x 832", ha="center", fontsize=10.5)
    ax1.set(xlim=(-0.3, 12.6), ylim=(0, 2.8)); ax1.axis("off")
    fig.savefig(out / "book18-latent-tokens.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def fig_attention_cost(out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained")
    frames = 1 + 4 * np.arange(0, 61)
    ax = axes[0]
    for (H, W), ls in [((480, 832), "-"), ((720, 1280), "--")]:
        S = (H // 16) * (W // 16)
        lat = 1 + (frames - 1) // 4
        full = np.array([sum(block_flops(l * S, WAN14B)) for l in lat]) * WAN14B["N"]
        fact = np.array([sum(factorized_flops(l, S, WAN14B)) for l in lat]) * WAN14B["N"]
        ax.plot(frames, full, ls, color=C_D, label=f"full 3D attention, {H}x{W}")
        ax.plot(frames, fact, ls, color=C_A, label=f"spatial + temporal, {H}x{W}")
    ax.axvline(81, color=C_REF, lw=0.8, ls=":")
    ax.text(85, 6e13, "81 frames", fontsize=8.5, color="#444444")
    ax.set(xlabel="video frames F", ylabel="FLOPs per forward pass", yscale="log",
           title="Wan2.1-14B widths: cost vs. length")
    ax = axes[1]
    for m, (H, W), c in [(COG5B, (480, 720), C_C), (WAN14B, (480, 832), C_B), (WAN14B, (720, 1280), "#8e44ad")]:
        Lv = np.array([video_tokens(F, H, W, m) for F in frames])
        share = np.array([q / (l + q) for l, q in (block_flops(v, m) for v in Lv)])
        ax.plot(frames, share, color=c, label=f"{m['name']}, {H}x{W}")
        F0 = 49 if m is COG5B else 81
        l, q = block_flops(video_tokens(F0, H, W, m), m)
        ax.plot(F0, q / (l + q), "o", color=c, ms=7)
        dx, dy = (-60, 18) if H == 720 else ((55, -48) if m is COG5B else (45, -30))      # clear of all curves
        ax.annotate(f"{q / (l + q):.0%}", (F0, q / (l + q)), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                    color=c, arrowprops=dict(arrowstyle="-", color=c, lw=0.7))
    ax.set(xlabel="video frames F", ylabel="share of the $4L^2d$ term", ylim=(0, 1), title="Share of the attention-matrix term")
    ax = axes[2]
    lat = np.arange(1, 62)
    S = 30 * 52
    ax.plot(1 + 4 * (lat - 1), lat * S / (S + lat), color=C_A)
    ax.axvline(81, color=C_REF, lw=0.8, ls=":")
    ax.plot(81, 21 * S / (S + 21), "o", color=C_A)
    ax.annotate("20.7x at 81 frames", (81, 21 * S / (S + 21)), textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax.set(xlabel="video frames F  (480x832, $L_s$ = 1560)", ylabel="$L^2$ / ($F' L_s^2 + L_s F'^2$)",
           title="Attention-matrix entries: full / factorized")
    handles, labels = [], []
    for a in axes[:2]:
        h, l = a.get_legend_handles_labels(); handles += h; labels += l
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8.5)
    fig.savefig(out / "book18-attention-cost.png", dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def fig_noise_schedules(out):
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9), layout="constrained", width_ratios=[1.15, 1, 1, 1])
    ax = axes[0]
    rng = np.random.default_rng(0)
    pts = rng.random((500, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=4, color=C_A, alpha=0.35, label="diffusion forcing: independent levels")
    ax.plot([0, 1], [0, 1], color=C_D, lw=2.2, label="full-sequence: one shared level")
    ax.plot([0, 0], [0, 1], color=C_C, lw=4, label="teacher forcing: context clean", solid_capstyle="butt")
    ax.annotate("", (0.03, 0.97), (0.97, 0.97), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.annotate("", (0.03, 0.03), (0.03, 0.95), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(0.5, 0.9, "autoregressive sampling path", ha="center", fontsize=8.5)
    ax.plot(1, 1, "k*", ms=11); ax.plot(0, 0, "ko", ms=6)
    ax.text(0.96, 1.04, "noise", ha="right", fontsize=8.5); ax.text(0.04, -0.075, "data", fontsize=8.5)
    ax.set(xlabel="noise level of frame 1, $u_1$", ylabel="noise level of frame 2, $u_2$", xlim=(-0.05, 1.05), ylim=(-0.1, 1.1),
           title="Where training puts its samples", aspect="equal")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    n, steps = 8, 8
    line = np.linspace(1, 0, steps + 1)
    full = np.repeat(line[:, None], n, 1)
    ar = np.ones((n * steps + 1, n))
    for f in range(n):
        ar[f * steps:(f + 1) * steps + 1, f] = line
        ar[(f + 1) * steps + 1:, f] = 0
    m = np.arange((n - 1) * 2 + steps + 1)[:, None]
    pyramid = np.clip(1 - (m - 2 * np.arange(n)[None, :]) / steps, 0, 1)
    for ax, K, title in zip(axes[1:], [full, ar, pyramid], ["Full-sequence", "Autoregressive", "Pyramid"]):
        im = ax.imshow(K, aspect="auto", cmap="magma_r", vmin=0, vmax=1, interpolation="nearest",
                       extent=(0.5, n + 0.5, len(K) - 0.5, -0.5))
        ax.set(xlabel="frame f", ylabel="denoising iteration m", title=f"{title}: {len(K) - 1} network calls")
    fig.colorbar(im, ax=axes[1:], label="noise level $u_f$ (1 = pure noise, 0 = clean)", shrink=0.9)
    fig.savefig(out / "book18-noise-schedules.png", dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="docs/assets")
    out = Path(parser.parse_args().outdir)
    report()
    fig_latent_tokens(out)
    fig_attention_cost(out)
    fig_noise_schedules(out)


if __name__ == "__main__":
    main()
