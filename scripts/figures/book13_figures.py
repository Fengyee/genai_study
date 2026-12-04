"""Draw the five figures used by docs/book/13-high-resolution-efficiency.md.

Closed-form curves plus small fixed-seed numpy experiments (about 3 seconds on CPU).
Run from the repository root:

    .venv/bin/python scripts/figures/book13_figures.py --outdir docs/assets

The script also prints the numbers quoted in the chapter.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

C_A = "#1f5f99"
C_B = "#da6a18"
C_C = "#2a9d5c"
C_D = "#8e44ad"
C_E = "#b03a2e"
C_REF = "#8a8a8a"
DPI = 160


# ---------------------------------------------------------------- shared helpers
def smooth_image(d):
    """A resolution-independent image: low-frequency waves plus a disk, zero mean, unit variance."""
    c = (np.arange(d) + 0.5) / d
    y, x = np.meshgrid(c, c, indexing="ij")
    img = np.sin(2 * np.pi * (1.5 * x + 0.5 * y)) + 0.8 * np.cos(2 * np.pi * (2.0 * y - 1.0 * x))
    img = img + 1.5 * (((x - 0.68) ** 2 + (y - 0.35) ** 2) < 0.18**2)
    img = img - 1.2 * ((np.abs(x - 0.25) < 0.07) & (np.abs(y - 0.7) < 0.16))
    return (img - img.mean()) / img.std()


def pool(x, r):
    """Average pooling with an r x r window."""
    d = x.shape[0] // r
    return x.reshape(d, r, d, r).mean(axis=(1, 3))


def cosine_logsnr(u):
    """simple diffusion's cosine schedule in diffusion time u: log S = -2 log tan(pi u / 2)."""
    return -2 * np.log(np.tan(np.pi * u / 2))


def shift_time(u, r):
    """SD3 timestep shift in diffusion time: u' / (1 - u') = r * u / (1 - u)."""
    return r * u / (1 + (r - 1) * u)


# ---------------------------------------------------------------- figure 1
def snr_resolution(path):
    rng = np.random.default_rng(0)
    alpha, sigma = 0.316, 0.949  # S = 0.111, log S = -2.2
    fig, ax = plt.subplots(1, 4, figsize=(15.0, 4.1), layout="constrained", width_ratios=[1, 1, 1, 1.25])
    print("[fig1] S = %.3f" % (alpha**2 / sigma**2))
    for a, d in zip(ax[:3], [64, 256, 1024]):
        r = d // 64
        x0 = smooth_image(d)
        eps = rng.standard_normal((d, d))
        coarse = pool(alpha * x0 + sigma * eps, r)
        snr = alpha**2 * pool(x0, r).var() / (sigma**2 * pool(eps, r).var())
        print("[fig1] d=%4d  r=%2d  pooled SNR=%.3f  ratio to S=%.1f" % (d, r, snr, snr / (alpha**2 / sigma**2)))
        a.imshow(coarse, cmap="gray", vmin=-1.6, vmax=1.6, interpolation="nearest")
        a.set_title("%d×%d 加噪后池化到 64×64\n粗尺度 SNR = %.2f" % (d, d, snr), fontsize=11)
        a.set_xticks([])
        a.set_yticks([])

    a = ax[3]
    rs = np.array([1, 2, 4, 8, 16, 32])
    d = 1024
    x_smooth = smooth_image(d)
    x_tex = rng.choice([-1.0, 1.0], size=(d, d))
    eps = rng.standard_normal((d, d))
    gain_s = [pool(x_smooth, r).var() / pool(eps, r).var() for r in rs]
    gain_t = [pool(x_tex, r).var() / pool(eps, r).var() for r in rs]
    print("[fig1] gain smooth:", np.round(gain_s, 2), " texture:", np.round(gain_t, 2))
    print("[fig1] signal variance kept by pooling (smooth):", np.round([pool(x_smooth, r).var() for r in rs], 4))
    a.loglog(rs, rs.astype(float) ** 2, color=C_REF, ls="--", lw=1.5, label="$r^2$")
    a.loglog(rs, gain_s, "o-", color=C_A, lw=2, label="低频图像（左侧三图所用）")
    a.loglog(rs, gain_t, "s-", color=C_B, lw=2, label="逐像素独立的纹理")
    a.set_xscale("log", base=2)
    a.set_xlabel("池化倍数 $r$")
    a.set_ylabel("池化后 SNR / 池化前 SNR")
    a.set_title("SNR 增益：只有低频内容拿到 $r^2$", fontsize=11)
    a.grid(alpha=0.3, which="both")
    a.legend(loc="upper left", fontsize=9.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def schedule_shift(path):
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.3), layout="constrained")
    u = np.linspace(1e-3, 1 - 1e-3, 600)
    colors = [C_REF, C_A, C_C, C_B, C_E]

    a = ax[0]
    for d, c in zip([64, 128, 256, 512, 1024], colors):
        a.plot(u, cosine_logsnr(u) + 2 * np.log(64 / d), color=c, lw=2, label="d=%d" % d)
    a.axhline(0, color="k", lw=0.6)
    a.set_ylim(-16, 12)
    a.set_xlabel("扩散时间 $u$（0 = 数据，1 = 噪声）")
    a.set_ylabel(r"名义 $\ell=\log S$")
    a.set_title(r"cosine 日程按分辨率平移：$\ell_d=\ell_{64}+2\log(64/d)$", fontsize=11)
    a.grid(alpha=0.3)
    a.legend(fontsize=9.5, loc="upper right", title="像素边长")

    a = ax[1]
    for r, c in zip([1, 2, 3, 4, 8], colors):
        a.plot(u, shift_time(u, r), color=c, lw=2, label="r=%g" % r)
    a.set_xlabel("原时间 $u$")
    a.set_ylabel("平移后的时间 $u'$")
    a.set_title(r"线性路径上的同一平移：$u'=ru/(1+(r-1)u)$", fontsize=11)
    a.set_aspect("equal")
    a.grid(alpha=0.3)
    a.legend(fontsize=9.5, loc="lower right", title="平移系数")

    a = ax[2]
    ell = np.linspace(-12, 10, 600)
    m, s = 0.0, 1.0
    for r, c in zip([1, 2, 3, 4, 8], colors):
        mean, std = -2 * (m + np.log(r)), 2 * s
        pdf = np.exp(-0.5 * ((ell - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        a.plot(ell, pdf, color=c, lw=2, label="r=%g" % r)
    a.set_xlabel(r"名义 $\ell=\log S$")
    a.set_ylabel("训练时的采样密度")
    a.set_title("logit-normal(0,1) 经平移后：整体移向噪声端 $2\\log r$", fontsize=11)
    a.grid(alpha=0.3)
    a.legend(fontsize=9.5, loc="upper right", title="平移系数")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    for r in [2, 3, 4]:
        print("[fig2] r=%g: u=0.5 -> u'=%.3f ; 2 log r = %.2f" % (r, shift_time(0.5, r), 2 * np.log(r)))
    print("[fig2] 2 log(64/d):", {d: round(2 * np.log(64 / d), 2) for d in [128, 256, 512, 1024]})


# ---------------------------------------------------------------- figure 3
def cascade_mismatch(path):
    """Gaussian toy: coarse c ~ N(0,1), detail h = rho c + sqrt(1-rho^2) n. Base model outputs N(0, s_b^2)."""
    rng = np.random.default_rng(1)
    rho, s_b, n = 0.8, 1.5, 4000

    def cascade(kappa):
        c_hat = s_b * rng.standard_normal(n)
        y = c_hat + kappa * rng.standard_normal(n)
        c_out = y / (1 + kappa**2) + np.sqrt(kappa**2 / (1 + kappa**2)) * rng.standard_normal(n)
        h_out = rho * c_out + np.sqrt(1 - rho**2) * rng.standard_normal(n)
        return c_out, h_out

    fig, ax = plt.subplots(1, 4, figsize=(15.0, 4.0), layout="constrained", width_ratios=[1, 1, 1, 1.3])
    c_true = rng.standard_normal(n)
    h_true = rho * c_true + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    panels = [("真实数据", c_true, h_true, C_REF)]
    for kappa, color in [(0.0, C_E), (1.0, C_A)]:
        c_out, h_out = cascade(kappa)
        print("[fig3] kappa=%.1f  var(c)=%.3f (theory %.3f)  var(h)=%.3f" % (
            kappa, c_out.var(), 1 + (s_b**2 - 1) / (1 + kappa**2) ** 2, h_out.var()))
        panels.append(("级联输出，$\\kappa=%g$\n粗分量方差 %.2f" % (kappa, c_out.var()), c_out, h_out, color))
    for a, (title, c, h, color) in zip(ax[:3], panels):
        a.scatter(c, h, s=2, color=color, alpha=0.35, rasterized=True)
        a.set_xlim(-5, 5)
        a.set_ylim(-5, 5)
        a.set_aspect("equal")
        a.set_xlabel("粗分量 $c$")
        a.set_ylabel("细节分量 $h$")
        a.set_title(title, fontsize=11)
        a.grid(alpha=0.3)

    a = ax[3]
    kap = np.linspace(0, 3, 300)
    for sb, color in [(1.5, C_E), (1.2, C_B), (0.7, C_D)]:
        a.plot(kap, np.abs(sb**2 - 1) / (1 + kap**2) ** 2, color=color, lw=2, label="$s_b=%g$" % sb)
    a.plot(kap, kap**2 / (1 + kap**2), color=C_REF, lw=2, ls="--", label="超分级自己生成的粗分量方差占比")
    a.set_xlabel("增强噪声强度 $\\kappa$")
    a.set_ylabel("粗分量方差误差 $|\\mathrm{Var}(c')-1|$")
    a.set_title("误差按 $(1+\\kappa^2)^{-2}$ 收缩", fontsize=11)
    a.set_ylim(0, 1.3)
    a.grid(alpha=0.3)
    a.legend(fontsize=9, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 4
def multidiffusion(path):
    """1D Gaussian-process 'images': exact denoiser on a 32-sample window, canvas of 96 samples."""
    rng = np.random.default_rng(3)
    w, length, steps = 32, 96, 50
    idx = np.arange(w)
    kern = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / 5.0) ** 2) + 1e-6 * np.eye(w)

    def denoise(x, alpha, sigma):  # E[x0 | x_u] for x0 ~ N(0, K) on one window
        with np.errstate(all="ignore"):  # Accelerate raises spurious matmul warnings on macOS
            return alpha * kern @ np.linalg.solve(alpha**2 * kern + sigma**2 * np.eye(w), x)

    def ddim(x, a0, s0, a1, s1):  # one deterministic step on one window
        x0_hat = denoise(x, a0, s0)
        return a1 * x0_hat + s1 * (x - a0 * x0_hat) / s0

    us = np.linspace(0.999, 0.0, steps + 1)
    alphas, sigmas = np.cos(np.pi * us / 2), np.sin(np.pi * us / 2)

    def sample(stride, noise):
        starts = list(range(0, length - w + 1, stride))
        x = noise.copy()
        for k in range(steps):
            acc, cnt = np.zeros(length), np.zeros(length)
            for s0 in starts:
                acc[s0:s0 + w] += ddim(x[s0:s0 + w], alphas[k], sigmas[k], alphas[k + 1], sigmas[k + 1])
                cnt[s0:s0 + w] += 1
            x = acc / cnt
        return x

    def seam_stats(stride, trials=300):
        seam, inner = [], []
        for _ in range(trials):
            x = sample(stride, rng.standard_normal(length))
            jumps = np.abs(np.diff(x))
            seam += [jumps[31], jumps[63]]
            inner += list(np.delete(jumps, [31, 63]))
        return np.mean(seam), np.mean(inner)

    noise = rng.standard_normal(length)
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 3.9), layout="constrained", width_ratios=[1.25, 1.25, 1])
    for a, stride, color, title in [
        (ax[0], 32, C_E, "三块不重叠，各自去噪"),
        (ax[1], 8, C_A, "步长 8 的重叠窗口，每步逐像素平均"),
    ]:
        a.plot(sample(stride, noise), color=color, lw=2)
        for b in [31.5, 63.5]:
            a.axvline(b, color=C_REF, ls="--", lw=1)
        a.set_xlabel("位置")
        a.set_ylim(-3, 3)
        a.set_title(title, fontsize=11)
        a.grid(alpha=0.3)
    ax[0].set_ylabel("生成的一维信号")

    a = ax[2]
    stats = {s: seam_stats(s) for s in [32, 16, 8]}
    for s, (seam, inner) in stats.items():
        print("[fig4] stride=%2d  mean |jump| at seams=%.3f  elsewhere=%.3f" % (s, seam, inner))
    pos = np.arange(3)
    a.bar(pos - 0.2, [stats[s][0] for s in [32, 16, 8]], width=0.4, color=C_E, label="窗口边界处（位置 31→32、63→64）")
    a.bar(pos + 0.2, [stats[s][1] for s in [32, 16, 8]], width=0.4, color=C_A, label="其余位置")
    a.set_xticks(pos, ["步长 32\n（不重叠）", "步长 16", "步长 8"])
    a.set_ylabel("相邻采样点差的平均绝对值")
    a.set_title("300 次采样的接缝统计", fontsize=11)
    a.grid(alpha=0.3, axis="y")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower right", ncols=2, fontsize=9.5)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- figure 5
def attention_io(path):
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.3), layout="constrained")

    a = ax[0]
    side = np.array([256, 512, 1024, 2048, 4096])
    for (f, p, label), color in zip([(8, 2, "F8 潜空间，patch 2"), (32, 1, "F32 潜空间，patch 1"), (64, 1, "F64 潜空间，patch 1")], [C_E, C_A, C_C]):
        tokens = (side / (f * p)) ** 2
        a.loglog(side, 16 * 2 * tokens**2 / 2**30, "o-", color=color, lw=2, label=label)
        print("[fig5] %s: tokens" % label, tokens.astype(int), " score GiB/head", np.round(2 * tokens**2 / 2**30, 4))
    a.axhline(80, color=C_REF, ls="--", lw=1.2)
    a.text(260, 110, "80 GB 显存", color=C_REF, fontsize=9.5)
    a.set_xscale("log", base=2)
    a.set_xticks(side, [str(s) for s in side])
    a.set_xlabel("图像边长（像素）")
    a.set_ylabel("16 个头的分数矩阵（GiB，fp16）")
    a.set_title("显式存 $N\\times N$ 分数矩阵的内存", fontsize=11)
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=9.5, loc="lower right")

    a = ax[1]
    n = np.logspace(2.5, 5, 200)
    d = 64
    a.loglog(n, 4 * n**2 + 4 * n * d, color=C_E, lw=2.4, label="标准实现：$4N^2+4Nd_h$")
    for m, color in zip([1e4, 1e5, 1e6], [C_B, C_A, C_C]):
        bc = np.ceil(m / (4 * d))
        a.loglog(n, 2 * n * d + 3 * n * d * np.ceil(n / bc), color=color, lw=2,
                 label="分块：$M=10^{%d}$" % int(np.log10(m)))
        print("[fig5] d=64 M=%g: B_c=%d  ratio std/flash at N=4096: %.1f" % (
            m, bc, (4 * 4096**2 + 4 * 4096 * d) / (2 * 4096 * d + 3 * 4096 * d * np.ceil(4096 / bc))))
    a.loglog(n, 4 * n * d, color=C_REF, ls="--", lw=1.5, label="下限：读写输入输出 $4Nd_h$")
    a.set_xlabel("token 数 $N$")
    a.set_ylabel("HBM 读写的元素个数")
    a.set_title("HBM 访问量（头宽 $d_h=64$，计数模型）", fontsize=11)
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=9.5, loc="upper left")

    a = ax[2]
    n = np.logspace(2, 5.3, 300)
    for width, color in zip([1152, 3072, 5120], [C_A, C_B, C_E]):
        ratio = n / (6 * width)
        a.semilogx(n, ratio / (1 + ratio), color=color, lw=2, label="softmax，宽度 %d" % width)
    ratio_lin = np.full_like(n, 1152 / (6 * 1152))  # linear attention: 4 N d^2 vs 24 N d^2
    a.semilogx(n, ratio_lin / (1 + ratio_lin), color=C_C, lw=2, ls="--", label="线性注意力（与 $N$ 无关）")
    for tok, name in [(1024, "1024²\nF32P1"), (4096, "1024²\nF8P2"), (75600, "视频\n75,600")]:
        a.axvline(tok, color=C_REF, lw=0.9, ls=":")
        a.text(tok, 1.02, name, fontsize=8.5, ha="center", va="bottom", color="#444444")
    a.set_ylim(0, 1.0)
    a.set_xlabel("token 数 $N$")
    a.set_ylabel("注意力占一层 FLOPs 的比例")
    a.set_title("注意力何时成为主导项\n\n", fontsize=11)
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=9.5, loc="upper left")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    snr_resolution(args.outdir / "book13-snr-resolution.png")
    schedule_shift(args.outdir / "book13-schedule-shift.png")
    cascade_mismatch(args.outdir / "book13-cascade-mismatch.png")
    multidiffusion(args.outdir / "book13-multidiffusion.png")
    attention_io(args.outdir / "book13-attention-io.png")


if __name__ == "__main__":
    main()
