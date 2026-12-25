"""Draw the analytic and small-numerics figures of docs/book/24-signal-frequency.md.

Numpy only (plus a tiny Adam loop written by hand), fixed seeds, about 20 s on one CPU core.
Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book24_figures.py --outdir docs/assets

The script prints every number quoted in the chapter.
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

C_A, C_B, C_C, C_D, C_E, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#b03a2e", "#8a8a8a"
DPI = 160


# ---------------------------------------------------------------- shared helpers
def radius2d(d):
    """|f| in cycles per image for every DFT mode of a d x d image."""
    f = np.fft.fftfreq(d) * d
    return np.hypot(*np.meshgrid(f, f, indexing="ij"))


def power_law(d, beta=2.0):
    """P(f) = A^2 d^2 / f^beta, scaled so that the mean pixel variance is 1. Returns P and A."""
    r = radius2d(d)
    p = np.where(r > 0, 1 / np.maximum(r, 1) ** beta, 0.0)
    a2 = 1 / p.sum()
    return a2 * d**2 * p, np.sqrt(a2)


def sample_field(p, rng):
    """Gaussian image whose unitary-DFT power is p."""
    d = p.shape[0]
    white = np.fft.fft2(rng.standard_normal((d, d))) / d
    return np.fft.ifft2(np.sqrt(p) * white * d).real


def radial_mean(power, d):
    r = np.rint(radius2d(d)).astype(int).ravel()
    s = np.bincount(r, power.ravel()) / np.maximum(np.bincount(r), 1)
    return np.arange(1, d // 2 + 1), s[1 : d // 2 + 1]


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- 1. convolution theorem
def fig_convolution(path):
    n = 64
    rng = np.random.default_rng(0)
    k = np.arange(n)
    x = np.sin(2 * np.pi * 2 * k / n) + 0.7 * np.sin(2 * np.pi * 20 * k / n + 0.5)
    h = np.zeros(n)
    h[[0, 1, 2, -1, -2]] = 1 / 5                                   # centred 5-tap box
    y_space = np.array([sum(h[(i - j) % n] * x[j] for j in range(n)) for i in range(n)])
    y_freq = np.fft.ifft(np.fft.fft(h) * np.fft.fft(x)).real
    print("[conv] max |space - freq| =", np.abs(y_space - y_freq).max())
    H = np.fft.fft(h).real
    print("[conv] H at f=2, 20:", H[2].round(4), H[20].round(4))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    ax[0].plot(k, x, color=C_REF, lw=1.2, label="输入 x")
    ax[0].plot(k, y_space, color=C_A, lw=2.4, label="空域循环卷积")
    ax[0].plot(k, y_freq, "o", color=C_B, ms=3, label="频域相乘再逆变换")
    ax[0].set(title="空域", xlabel="位置 n")
    half = np.arange(n // 2 + 1)
    two = np.array([2, 20])
    ax[1].stem(two, np.abs(np.fft.fft(x))[two] / n * 2, linefmt=C_REF, markerfmt="o", basefmt=" ", label="输入")
    ax[1].plot(half, np.abs(H[half]), color=C_C, lw=2, label="|H(f)|")
    ax[1].stem(two + 0.45, np.abs(np.fft.fft(y_space))[two] / n * 2, linefmt=C_A, markerfmt="s", basefmt=" ", label="输出")
    ax[1].set(title="频域：每个频率各乘一个数", xlabel="频率 f（周期 / 信号长度）")
    C = np.array([[h[(i - j) % n] for j in range(n)] for i in range(n)])
    F = np.fft.fft(np.eye(n)) / np.sqrt(n)
    im = ax[2].imshow(np.abs(F @ C @ F.conj().T)[:24, :24], cmap="Blues")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    ax[2].set(title="循环卷积矩阵换到傅里叶基：只剩对角线", xlabel="f'", ylabel="f")
    for a in ax[:2]:
        a.set_ylim(top=a.get_ylim()[1] * 1.45)
        a.legend(fontsize=8, loc="upper center", ncol=3)
    save(fig, path)


# ---------------------------------------------------------------- 2. Wiener vs learned linear denoiser
def fig_wiener(path):
    n, sigma = 64, 1.0
    rng = np.random.default_rng(1)
    f = np.abs(np.fft.fftfreq(n) * n)
    p = 1 / np.maximum(f, 1) ** 2
    p[0] = 0
    p *= n / p.sum()
    W = np.zeros((n, n))
    m = v = np.zeros((n, n))
    F = np.fft.fft(np.eye(n)) / np.sqrt(n)
    root = np.sqrt(p)
    for step in range(1, 6001):
        x0 = np.fft.ifft(np.fft.fft(rng.standard_normal((256, n)), axis=1) * root, axis=1).real
        xb = x0 + sigma * rng.standard_normal((256, n))
        g = 2 * (xb @ W.T - x0).T @ xb / 256
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        lr = 3e-3 * 0.5 * (1 + np.cos(np.pi * step / 6000))
        W = W - lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    G = p / (p + sigma**2)
    T = F @ W @ F.conj().T
    gain = np.diag(T).real
    off = T - np.diag(np.diag(T))
    print("[wiener] max|gain - G| =", np.abs(gain - G).max().round(4), " rms off-diag =", np.sqrt((np.abs(off) ** 2).mean()).round(5))
    print("[wiener] theoretical MSE per pixel:", (p * sigma**2 / (p + sigma**2)).mean().round(4),
          " learned:", (((1 - gain) ** 2 * p + gain**2 * sigma**2).sum() / n + (np.abs(off) ** 2 @ (p + sigma**2)).sum() / n).round(4))
    for q in (1, 2, 4, 8, 16):
        print(f"   f={q:2d} P={p[q]:.3f} G={G[q]:.3f} learned={gain[q]:.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    fr = np.arange(1, n // 2 + 1)
    ax[0].loglog(fr, p[fr], color=C_A, lw=2, label="信号功率 P(f)")
    ax[0].axhline(sigma**2, color=C_E, ls="--", label="噪声功率")
    fc = np.sqrt(p[1]) / sigma
    ax[0].axvline(fc, color=C_REF, ls=":")
    ax[0].text(fc * 1.08, p[fr].min() * 1.2, f"$f_c$={fc:.1f}")
    ax[0].set(title="信号与噪声的谱", xlabel="频率 f")
    ax[0].legend(fontsize=8)
    ax[1].semilogx(fr, G[fr], color=C_A, lw=2, label="Wiener 增益 P/(P+噪声)")
    ax[1].semilogx(fr, gain[fr], "o", color=C_B, ms=4, label="训练出来的矩阵的对角元")
    ax[1].set(title="每个频率的增益", xlabel="频率 f", ylim=(-0.05, 1.05))
    ax[1].legend(fontsize=8)
    pos = (np.arange(n) + n // 2) % n
    kern = np.fft.ifft(G).real
    ax[2].plot(np.arange(n) - n // 2, kern[pos], color=C_A, lw=2, label="Wiener 的卷积核")
    row = np.stack([np.roll(W[i], -i) for i in range(n)]).mean(0)
    ax[2].plot(np.arange(n) - n // 2, row[pos], "o", color=C_B, ms=3, label="学到的矩阵（各行对齐后平均）")
    ax[2].set(title="同一个滤波器的空域样子", xlabel="相对位置", xlim=(-20, 20), ylim=(-0.03, 0.26))
    ax[2].legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- 3. 1/f^2 images under noise
def fig_spectrum(path):
    d = 256
    rng = np.random.default_rng(4)
    p, a = power_law(d)
    x0 = sample_field(p, rng)
    eps = rng.standard_normal((d, d))
    r = radius2d(d)
    print(f"[spectrum] d={d}  A={a:.4f}  A*d={a*d:.2f}")
    fr, ps = radial_mean(np.abs(np.fft.fft2(x0) / d) ** 2, d)
    sigmas = [0.35, 1, 3, 10, 30]
    inside = (r > 0)
    print("[spectrum] sigma  fc_theory  fc_measured  modes<fc  energy<fc  corr(x0hat,x0)")
    den = []
    for s in sigmas:
        fc = a * d / s
        above = np.where(ps >= s**2)[0]
        # measured: frequency where smoothed radial power crosses the noise level (log-log fit)
        slope, inter = np.polyfit(np.log(fr[:100]), np.log(ps[:100]), 1, w=np.sqrt(fr[:100]))
        fm = np.exp((np.log(s**2) - inter) / slope)
        keep = inside & (r <= fc)
        G = p / (p + s**2)
        xh = np.fft.ifft2(np.fft.fft2(x0 + s * eps) * G).real
        den.append(xh)
        c = np.corrcoef(xh.ravel(), x0.ravel())[0, 1]
        print(f"   {s:5.2f} {fc:9.1f} {fm:9.1f} {keep.sum()/inside.sum():9.4%} {p[keep].sum()/p.sum():8.3f} {c:8.3f}  u={s/(1+s):.3f}")
    print("[spectrum] fitted slope", slope.round(3))
    e = [p[(r >= 2**k) & (r < 2 ** (k + 1))].sum() / p.sum() for k in range(7)]
    cnt = [int(((r >= 2**k) & (r < 2 ** (k + 1))).sum()) for k in range(7)]
    print("[spectrum] octave energy share", np.round(e, 3), " modes", cnt)
    fig = plt.figure(figsize=(13, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 8)
    ax = fig.add_subplot(gs[:, :3])
    ax.loglog(fr, ps, color=C_REF, lw=1, label="一张样本的径向平均谱")
    ax.loglog(fr, (a * d) ** 2 / fr**2, color="k", lw=1.8, label="$P(f)=A^2d^2/f^2$")
    for s, c in zip(sigmas, [C_A, C_C, C_B, C_E, C_D]):
        ax.axhline(s**2, color=c, ls="--", lw=1.2)
        ax.plot(a * d / s, s**2, "o", color=c, ms=7)
        ax.text(1.05, s**2 * 1.12, f"σ={s:g}", color=c, fontsize=9)
    ax.set(xlabel="频率 f（周期 / 图）", title="噪声地板与信号谱的交点就是截止频率")
    ax.legend(fontsize=8, loc="upper right")
    for j, s in enumerate(sigmas):
        a1 = fig.add_subplot(gs[0, 3 + j])
        a1.imshow((x0 + s * eps) / np.sqrt(1 + s**2), cmap="gray", vmin=-2.5, vmax=2.5)
        a1.set_title(f"σ={s:g}", fontsize=10)
        a2 = fig.add_subplot(gs[1, 3 + j])
        a2.imshow(den[j], cmap="gray", vmin=-2.5, vmax=2.5)
        a2.set_title(f"截止频率 {a*d/s:.1f}", fontsize=10)
        for q in (a1, a2):
            q.set_xticks([]); q.set_yticks([])
        if j == 0:
            a1.set_ylabel("带噪图"); a2.set_ylabel("Wiener 去噪")
    save(fig, path)


# ---------------------------------------------------------------- 4. why many noise levels
def fig_multilevel(path):
    d = 256
    _, a = power_law(d)
    f = np.geomspace(1, 128, 200)
    p = (a * d) ** 2 / f**2
    smax, smin = 200.0, 0.1

    def euler(n):
        grid = np.append(np.geomspace(smax, smin, n), 0.0) if n > 1 else np.array([smax, 0.0])
        amp = np.sqrt(p + smax**2)
        for s, s2 in zip(grid[:-1], grid[1:]):
            G = p / (p + s**2)
            amp = amp * (G + s2 / s * (1 - G))
        return amp**2 / p

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    print("[multilevel] output power / true power at f=1,8,64")
    for n, c in zip([1, 4, 8, 16, 64], [C_E, C_B, C_D, C_C, C_A]):
        ratio = euler(n)
        ax[0].semilogx(f, 10 * np.log10(ratio), color=c, lw=2, label=f"{n} 步")
        print(f"   n={n:3d}", [float(np.interp(q, f, ratio).round(4)) for q in (1, 8, 64)])
    ax[0].axhline(0, color="k", lw=0.8, ls=":")
    ax[0].set(title="生成结果的功率 / 真实功率（dB）", xlabel="频率 f", ylim=(-55, 8))
    ax[0].legend(fontsize=8, ncol=2)
    s = np.geomspace(300, 0.05, 300)
    for q, c in zip([1, 4, 16, 64], [C_E, C_B, C_C, C_A]):
        pq = (a * d) ** 2 / q**2
        ax[1].semilogx(s, pq / (pq + s**2), color=c, lw=2, label=f"f={q}")
        ax[1].axvline(np.sqrt(pq), color=c, ls=":", lw=1)
    ax[1].invert_xaxis()
    ax[1].set(title="每个频率已确定的比例 G", xlabel="噪声水平 σ（从左到右生成）")
    ax[1].legend(fontsize=8)
    for q, c in zip([1, 4, 16, 64], [C_E, C_B, C_C, C_A]):
        pq = (a * d) ** 2 / q**2
        G = pq / (pq + s**2)
        ax[2].semilogx(s, 2 * G * (1 - G), color=c, lw=2, label=f"f={q}")
    ax[2].invert_xaxis()
    ax[2].set(title="每单位 ln σ 里新确定的量 2G(1−G)", xlabel="噪声水平 σ")
    ax[2].legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- 5. uncertainty
def fig_uncertainty(path):
    n, span = 2**16, 400.0
    x = (np.arange(n) - n // 2) * span / n
    dx = x[1] - x[0]
    w = 2 * np.pi * np.fft.fftfreq(n, dx)
    ax_ = np.abs(x)
    windows = {
        "高斯": np.exp(-x**2 / 4),
        "Hann": np.where(ax_ < 3, 0.5 * (1 + np.cos(np.pi * x / 3)), 0),
        "三角": np.maximum(1 - ax_ / 3, 0),
        "方窗": (ax_ < 3).astype(float),
    }
    print("[uncertainty] window  dx  dw  product")
    out = {}
    for name, g in windows.items():
        gx = g / np.sqrt((g**2).sum() * dx)
        G2 = np.abs(np.fft.fft(gx)) ** 2
        G2 /= G2.sum()
        sx, sw = np.sqrt((x**2 * gx**2).sum() * dx), np.sqrt((w**2 * G2).sum())
        out[name] = (gx, G2, sx, sw)
        print(f"   {name}: {sx:.4f} {sw:.4f} {sx*sw:.4f}")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for s, c in zip([0.5, 1, 2], [C_A, C_C, C_E]):
        g = np.exp(-x**2 / (4 * s**2)) / (2 * np.pi * s**2) ** 0.25
        ax[0].plot(x, g**2, color=c, lw=2, label=rf"$\Delta x$={s:g}")
        dw = 1 / (2 * s)
        ax[1].plot(np.sort(w), (np.exp(-w**2 / (2 * dw**2)) / np.sqrt(2 * np.pi) / dw)[np.argsort(w)], color=c, lw=2, label=rf"$\Delta\omega$={dw:g}")
    ax[0].set(xlim=(-6, 6), title="空间里的能量密度", xlabel="x")
    ax[1].set(xlim=(-4, 4), title="频率里的能量密度", xlabel=r"$\omega$")
    ax[0].legend(fontsize=9); ax[1].legend(fontsize=9)
    names = ["高斯", "Hann", "三角"]
    vals = [out[k][2] * out[k][3] for k in names]
    ax[2].bar(names, vals, color=[C_A, C_C, C_B], width=0.55)
    for i, v in enumerate(vals):
        ax[2].text(i, v + 0.003, f"{v:.4f}", ha="center")
    ax[2].axhline(0.5, color="k", ls="--", lw=1)
    ax[2].text(0.02, 0.96, "虚线：下界 1/2", fontsize=9, transform=ax[2].transAxes, va="top")
    ax[2].set(ylim=(0.45, 0.57), title="Δx·Δω（方窗为无穷大，未画）")
    save(fig, path)


# ---------------------------------------------------------------- 6. time shift
def fig_shift(path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    _, a = power_law(256)
    for d, c in zip([64, 256, 1024], [C_A, C_C, C_E]):
        f = np.geomspace(1, d / 2, 50)
        ax[0].loglog(f, a * d / f, color=c, lw=2.2, label=f"边长 {d}")
        ax[0].plot([1, d / 2], [a * d, 2 * a], "o", color=c)
    ax[0].axhline(2 * a, color=C_REF, ls=":")
    ax[0].text(1.1, 2 * a * 1.15, "Nyquist 端：与边长无关", fontsize=9)
    ax[0].set(xlabel="频率 f（周期 / 图）", title="决定频率 f 的噪声水平 σ(f)=√P(f)")
    ax[0].legend(fontsize=9)
    print("[shift] sigma range: ", {d: (round(a * d, 2), round(2 * a, 3), np.log2(d / 2)) for d in (64, 256, 1024)})
    u = np.linspace(0, 1, 200)
    sh = lambda q, s: s * q / (1 + (s - 1) * q)
    ax[1].plot(u, u, color=C_REF, ls=":")
    ax[1].plot(u, sh(u, 3), color=C_A, lw=2.4, label="噪声占比 u：3u/(1+2u)")
    ax[1].plot(u, sh(u, 1 / 3), color=C_B, lw=2.4, label="流时间 t：t/(3−2t)")
    ax[1].plot([0.5, 0.5], [0.75, 0.25], "o", color="k")
    ax[1].set(xlabel="平移前的时间", ylabel="平移后的时间", title="同一个平移（s=3）在两种时间方向下")
    ax[1].legend(fontsize=9, loc="upper left")
    n = 28
    g = np.linspace(1, 0, n + 1)[1:-1]
    fc = lambda uu: a * 1024 * (1 - uu) / uu
    ug = sh(g, 3.0)
    tw = sh(1 - g, 3.0)                    # shift wrongly applied to flow time
    for lim in (8, 16):
        print(f"[shift] steps with fc<{lim} (d=1024): none, right, wrong =",
              int((fc(g) < lim).sum()), int((fc(ug) < lim).sum()), int((fc(1 - tw) < lim).sum()), "of", n - 1)
    k = np.arange(1, n)
    ax[2].semilogy(k, fc(g), "o-", ms=3, color=C_REF, label="不平移")
    ax[2].semilogy(k, fc(ug), "o-", ms=3, color=C_A, label="正确：s=3 用在 u 上")
    ax[2].semilogy(k, fc(1 - tw), "o-", ms=3, color=C_E, label="方向弄反：s=3 用在 t 上")
    ax[2].axhline(512, color="k", ls="--", lw=1)
    ax[2].text(1, 560, "Nyquist", fontsize=8)
    ax[2].set(xlabel="采样步", title="边长 1024：每一步已揭示到的频率", ylim=(3, 9e3))
    ax[2].legend(fontsize=8, loc="lower right")
    save(fig, path)


# ---------------------------------------------------------------- 7. Laplacian pyramid on a terrain
BINOM = np.array([1, 4, 6, 4, 1]) / 16


def blur(x):
    for axis in (0, 1):
        pad = [(2, 2) if q == axis else (0, 0) for q in range(2)]
        y = np.pad(x, pad, mode="reflect")
        x = sum(w * np.take(y, np.arange(i, i + x.shape[axis]), axis=axis) for i, w in enumerate(BINOM))
    return x


def down(x):
    return blur(x)[::2, ::2]


def up(x, shape):
    y = np.zeros(shape)
    y[::2, ::2] = x
    return 4 * blur(y)


def pyramid(x, levels):
    bands = []
    for _ in range(levels):
        lo = down(x)
        bands.append(x - up(lo, x.shape))
        x = lo
    return bands, x


def terrain(d, seed=3):
    rng = np.random.default_rng(seed)
    p, _ = power_law(d, beta=3.6)
    h = sample_field(p, rng)
    h = (h - h.min()) / (h.max() - h.min())
    return 500 + 3000 * h


def fig_terrain(path):
    d = 256
    h = terrain(d)
    bands, base = pyramid(h, 3)
    x = base
    for b in reversed(bands):
        x = b + up(x, b.shape)
    print("[terrain] recon error", np.abs(x - h).max(), " range", h.min(), h.max(), " std", h.std().round(1))
    print("[terrain] band std (m)", [b.std().round(2) for b in bands], " band max", [np.abs(b).max().round(1) for b in bands], " base std", base.std().round(1), base.shape)
    base_up = base
    for b in reversed(bands):
        base_up = up(base_up, b.shape)
    res = h - base_up
    q8 = lambda z: np.round((z - z.min()) / (z.max() - z.min()) * 255) / 255 * (z.max() - z.min()) + z.min()
    rms = lambda z: np.sqrt((z**2).mean())
    bq = q8(base)
    bu = bq
    for b in reversed(bands):
        bu = up(bu, b.shape)
    e_direct = rms(q8(h) - h)
    e_open = rms(bu + q8(res) - h)
    e_closed = rms(bu + q8(h - bu) - h)
    print(f"[terrain] residual std {res.std():.2f} m, range {res.min():.1f}..{res.max():.1f}")
    print(f"[terrain] 8-bit rmse (m): direct {e_direct:.3f}  open-loop {e_open:.3f}  closed-loop {e_closed:.3f}")
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.3), layout="constrained")
    for a_, z, t in zip(ax[:4], [h, base_up, res, bands[0]], ["高程 h（m）", "低频底座（32×32 上采样）", "残差 = h − 底座（m）", "最高频带（m）"]):
        im = a_.imshow(z, cmap="terrain" if z.min() > 0 else "RdBu_r", **({} if z.min() > 0 else dict(vmin=-np.abs(z).max(), vmax=np.abs(z).max())))
        fig.colorbar(im, ax=a_, shrink=0.75)
        a_.set(title=t, xticks=[], yticks=[])
    vals = [e_direct, e_open, e_closed]
    ax[4].bar(["直接 8 bit", "两层·开环", "两层·闭环"], vals, color=[C_E, C_B, C_A], width=0.55)
    for i, v in enumerate(vals):
        ax[4].text(i, v + 0.04, f"{v:.2f}", ha="center")
    ax[4].set(title="量化 RMSE（m）", ylim=(0, max(vals) * 1.15))
    save(fig, path)


# ---------------------------------------------------------------- 8. local frequency map -> mask
def test_image(d=256, seed=0):
    """Smooth shading everywhere, a fine texture patch, a medium texture patch and a sharp disk edge."""
    rng = np.random.default_rng(seed)
    c = (np.arange(d) + 0.5) / d
    y, x = np.meshgrid(c, c, indexing="ij")
    img = 0.8 * np.sin(2 * np.pi * (0.7 * x + 0.4 * y))
    win = lambda cx, cy, s: np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s**2)) ** 3)
    white = rng.standard_normal((d, d))
    r = radius2d(d)
    tex = lambda lo, hi: (lambda z: z / z.std())(np.fft.ifft2(np.fft.fft2(white) * ((r > lo) & (r < hi))).real)
    img = img + 0.7 * win(0.27, 0.3, 0.09) * tex(60, 110) + 0.7 * win(0.72, 0.27, 0.09) * tex(18, 30)
    return img + 0.9 * (((x - 0.55) ** 2 + (y - 0.75) ** 2) < 0.14**2)


def box_smooth(z, s):
    f = np.fft.fftfreq(z.shape[0])
    g = np.exp(-2 * np.pi**2 * s**2 * f**2)
    m = int(4 * s) + 1
    zz = np.pad(z, m, mode="reflect")
    f = np.fft.fftfreq(zz.shape[0])
    g = np.exp(-2 * np.pi**2 * s**2 * f**2)
    return np.fft.ifft2(np.fft.fft2(zz) * g[:, None] * g[None, :]).real[m:-m, m:-m]


def band_noise_var(d, levels):
    """Variance of unit white noise in each Laplacian band (Monte Carlo)."""
    rng = np.random.default_rng(9)
    v = np.zeros(levels)
    for _ in range(8):
        b, _lo = pyramid(rng.standard_normal((d, d)), levels)
        v += [q.var() / 8 for q in b]
    return v


def fig_local(path, path_share):
    d, levels, s = 256, 4, 0.3
    x0 = test_image(d)
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((d, d))
    nv = band_noise_var(d, levels)
    print("[local] band noise variance", nv.round(3), " image var", x0.var().round(3))
    clean, _ = pyramid(x0, levels)
    noisy, lo = pyramid(x0 + s * noise, levels)
    rec, rec_g = lo, lo
    masks = []
    for k in range(levels):
        win = 4.0
        total = box_smooth(noisy[k] ** 2, win)
        E = np.maximum(total - s**2 * nv[k], 0)                   # signal energy estimated from noisy data
        masks.append(E / (E + s**2 * nv[k]))
    for k in reversed(range(levels)):
        rec = masks[k] * noisy[k] + up(rec, noisy[k].shape)
        g = clean[k].var() / (clean[k].var() + s**2 * nv[k])
        rec_g = g * noisy[k] + up(rec_g, noisy[k].shape)
    psnr = lambda z: -10 * np.log10(((z - x0) ** 2).mean() / x0.var())
    print(f"[local] SNR dB: noisy {psnr(x0+s*noise):.2f}  global per-band gain {psnr(rec_g):.2f}  local mask {psnr(rec):.2f}")
    print("[local] global gains", [round(float(clean[k].var() / (clean[k].var() + s**2 * nv[k])), 3) for k in range(levels)])
    print("[local] mean mask", [m.mean().round(3) for m in masks])
    fig, ax = plt.subplots(2, 4, figsize=(12.5, 6.2), layout="constrained")
    im_kw = dict(cmap="gray", vmin=-2, vmax=2.4)
    for a_, z, t in zip(ax[0], [x0, x0 + s * noise, rec_g, rec],
                        ["干净图", f"带噪图（{psnr(x0+s*noise):.1f} dB）", f"每个频带一个全局增益（{psnr(rec_g):.1f} dB）", f"每个频带一张掩码（{psnr(rec):.1f} dB）"]):
        a_.imshow(z, **im_kw); a_.set_title(t, fontsize=10)
    for k in range(4):
        im = ax[1, k].imshow(masks[k], cmap="viridis", vmin=0, vmax=1)
        ax[1, k].set_title(f"频带 {k} 的掩码（{d//2**(k+1)//2}–{d//2**k//2} 周期/图）", fontsize=10)
    fig.colorbar(im, ax=ax[1, :], shrink=0.8)
    for a_ in ax.ravel():
        a_.set(xticks=[], yticks=[])
    save(fig, path)

    # ---- oracle token share: a cell needs level k if the clean local band energy exceeds the noise
    cell = 32
    E = []
    for k in range(levels):
        e = clean[k] ** 2
        c = cell // 2**k
        E.append(e.reshape(d // cell, c, d // cell, c).mean((1, 3)) / nv[k])
    E = np.stack(E)                                               # [level, cell, cell], in units of sigma^2
    grid = np.geomspace(20, 0.05, 28)

    def level_map(sig):
        need = E > sig**2                                         # local SNR above one
        lev = np.full(E.shape[1:], levels)
        for k in reversed(range(levels)):
            lev = np.where(need[k], k, lev)
        return lev

    maps = [level_map(q) for q in grid]
    both = np.array([(4.0 ** -m).mean() for m in maps])
    time_only = np.array([4.0 ** -m.min() for m in maps])
    space_only = np.full(len(grid), (4.0 ** -maps[-1]).mean())
    print("[share] token share averaged over steps: full 1, space-only %.3f, time-only %.3f, both %.3f" % (space_only.mean(), time_only.mean(), both.mean()))
    print("[share] mean of share^2 (attention): %.3f %.3f %.3f" % ((space_only**2).mean(), (time_only**2).mean(), (both**2).mean()))
    print("[share] final-step level histogram", np.bincount(maps[-1].ravel(), minlength=levels + 1))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.5), layout="constrained", width_ratios=[1.7, 1, 1, 1])
    ax[0].semilogx(grid, np.ones_like(grid), color=C_REF, lw=2, label="均匀细网格")
    ax[0].semilogx(grid, space_only, color=C_C, lw=2, label="只按空间")
    ax[0].semilogx(grid, time_only, color=C_B, lw=2, drawstyle="steps-mid", label="只按时间")
    ax[0].semilogx(grid, both, color=C_A, lw=2.4, drawstyle="steps-mid", label="空间 × 时间")
    ax[0].invert_xaxis()
    ax[0].set(xlabel="噪声水平 σ（从左到右生成）", title="需要的 token 占均匀细网格的比例", ylim=(0, 1.42))
    ax[0].legend(fontsize=8, ncol=2, loc="upper center")
    for a_, q in zip(ax[1:], [3, 0.8, 0.05]):
        im = a_.imshow(level_map(q), cmap="viridis_r", vmin=0, vmax=levels)
        a_.set(title=f"σ={q:g} 时每格的层级", xticks=[], yticks=[])
    cb = fig.colorbar(im, ax=ax[1:], shrink=0.8, ticks=range(levels + 1))
    cb.set_label("0 = 最细")
    save(fig, path_share)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig_convolution(out / "book24-convolution.png")
    fig_wiener(out / "book24-wiener-learned.png")
    fig_spectrum(out / "book24-spectrum-noise.png")
    fig_multilevel(out / "book24-multilevel.png")
    fig_uncertainty(out / "book24-uncertainty.png")
    fig_shift(out / "book24-time-shift.png")
    fig_terrain(out / "book24-terrain-pyramid.png")
    fig_local(out / "book24-local-mask.png", out / "book24-token-share.png")


if __name__ == "__main__":
    main()
