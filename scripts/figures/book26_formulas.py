"""Book 26: closed-form results of the chapter, checked by Monte Carlo, plus the numbers quoted in the text.

  book26-overview.png       the interaction loop, and training vs. imagination in a latent world model
  book26-error-bound.png    error recursion for three Lipschitz constants; gain of a noisy context per direction
  book26-memory.png         memory cost of a context window vs. an explicit 3D cache; frame rate vs. network calls
  book26-best-of-n.png      best-of-N with a binary verifier, a noisy score, and a verifier with a loophole
  book26-check-step.png     when a check step pays off; per-shot precision vs. whole-video success

Run from the repository root (about 20 seconds on one CPU core):
    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book26_formulas.py --outdir docs/assets
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = ["#1f5f99", "#da6a18", "#2a9d5c", "#b03a2e", "#8a8a8a"]
rng = np.random.default_rng(0)


# ------------------------------------------------------------------ figure 1: schematic
def box(ax, x, y, text, color, w=1.0, h=0.62, fs=11):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03", fc=color + "22", ec=color, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color="k", ls="-", rad=0.0):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=color, lw=1.4, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def overview(out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.35, 1.35]))
    a = ax[0]
    box(a, 1, 2.6, "玩家 / 策略", C[1], 1.5); box(a, 1, 0.6, "世界模型", C[0], 1.5)
    arrow(a, (1.45, 2.22), (1.45, 0.98)); a.text(1.55, 1.75, "动作", fontsize=11, va="center"); a.text(1.55, 1.42, "$a_k$", fontsize=12, va="center")
    arrow(a, (0.55, 0.98), (0.55, 2.22)); a.text(0.45, 1.75, "画面", fontsize=11, va="center", ha="right"); a.text(0.45, 1.42, "$o_{k+1}$", fontsize=12, va="center", ha="right")
    a.set(xlim=(-0.6, 2.7), ylim=(-0.2, 3.4), title="交互回路：一步动作换一帧画面")
    for a, imagine in zip(ax[1:], (False, True)):
        for i, k in enumerate(["k-1", "k", "k+1"]):
            x = 0.7 + 1.75 * i
            box(a, x, 2.6, f"$h_{{{k}}}$", C[4]); box(a, x, 1.4, f"$z_{{{k}}}$", C[0] if imagine and i else C[2])
            arrow(a, (x, 2.25), (x, 1.76))
            show = (not imagine) or i == 0
            box(a, x, 0.25, f"$o_{{{k}}}$" if show else r"$\hat o_{%s}$" % k, C[1] if show else C[4])
            if show:
                arrow(a, (x - 0.14, 0.6), (x - 0.14, 1.05), C[2])
            if not show or not imagine:
                arrow(a, (x + 0.14, 1.05), (x + 0.14, 0.6), C[4], "--")
            if i < 2:
                arrow(a, (x + 0.52, 2.6), (x + 1.2, 2.6)); arrow(a, (x + 0.52, 1.55), (x + 1.2, 2.4))
                a.text(x + 0.87, 2.95, f"$a_{{{k}}}$", ha="center", fontsize=11)
                arrow(a, (x + 0.87, 2.87), (x + 0.87, 2.64))
        a.set(xlim=(0, 5), ylim=(-0.2, 3.4))
        a.set_title("想象：只看第一帧，之后 z 从先验抽（蓝）" if imagine
                    else "训练：z 从后验抽（绿，看得到当前画面）")
    for a in ax:
        a.axis("off")
    fig.savefig(out / "book26-overview.png", dpi=160)


# ------------------------------------------------------------------ figure 2: error recursion
def error_bound(out):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    k = np.arange(1, 121)
    print("Error bound eps (L^K - 1)/(L - 1), eps = 0.01")
    for L, c in zip((0.9, 1.0, 1.1), (C[0], C[4], C[3])):
        e = 0.01 * (k if L == 1 else (L**k - 1) / (L - 1))
        ax[0].plot(k, e, color=c, lw=2, label=f"L = {L}")
        print(f"  L = {L}: K = 15 {e[14]:.3f}, K = 60 {e[59]:.3f}, K = 120 {e[119]:.3g}")
    ax[0].set(yscale="log", xlabel="环境步 K", ylabel="误差上界（单步误差 ε = 0.01）", title="同样的单步误差，三种命运")
    ax[0].axhline(1, color="k", lw=0.8, ls=":"); ax[0].text(2, 1.25, "画面本身的尺度", fontsize=9)
    ax[0].legend(frameon=False)
    s2 = np.logspace(-4, 1, 200)
    print("Gain factor s^2/(s^2 + kappa^2)")
    for kap, c in zip((0.1, 0.3, 0.7), C):
        ax[1].plot(s2, s2 / (s2 + kap**2), color=c, lw=2, label=f"κ = {kap}")
        print(f"  kappa = {kap}: s2=1 {1/(1+kap**2):.3f}, s2=0.01 {0.01/(0.01+kap**2):.3f}, s2=1e-4 {1e-4/(1e-4+kap**2):.4f}")
    ax[1].set(xscale="log", xlabel="数据在该方向上的方差 s²", ylabel="增益被乘上的因子", title="上下文加噪：只压数据里没有变化的方向")
    ax[1].text(1.3e-4, 0.55, "垂直流形\n（画质误差）", fontsize=9); ax[1].text(1.6, 0.5, "沿流形\n（位置误差）", fontsize=9)
    ax[1].legend(frameon=False, loc="upper left")
    # linear-regression check: fit next = A c by least squares with a noisy context
    n, kap = 400_000, 0.3
    s = np.array([1.0, 0.1, 0.01])
    x = rng.standard_normal((n, 3)) * s
    y = x * 0.98
    c = x + kap * rng.standard_normal(x.shape)
    A = np.linalg.solve(c.T @ c, c.T @ y).T
    print("  fitted gains", np.round(np.diag(A), 4), "formula", np.round(0.98 * s**2 / (s**2 + kap**2), 4))
    fig.savefig(out / "book26-error-bound.png", dpi=160)


# ------------------------------------------------------------------ figure 3: memory and frame rate
def memory(out):
    N, d = 40, 5120                                                  # Wan2.1-14B sized Transformer (chapter 18)
    per_token = 2 * N * d * 2                                        # K and V, 2 bytes per number
    tok_720 = 45 * 80
    minutes = np.logspace(-2, 2, 200)
    latent_frames = minutes * 60 * 16 / 4                            # 16 fps, 4x temporal compression
    kv = latent_frames * tok_720 * per_token
    gs = 59 * 4                                                      # one Gaussian: 3 + 4 + 3 + 1 + 48 numbers, float32
    print(f"KV bytes per token {per_token}, per 720p latent frame {tok_720 * per_token / 1e9:.2f} GB, "
          f"per minute {60 * 4 * tok_720 * per_token / 1e12:.2f} TB, tokens per minute {60 * 4 * tok_720}")
    print(f"3DGS: 1e6 Gaussians = {1e6 * gs / 1e6:.0f} MB")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    ax[0].plot(minutes, kv / 1e9, color=C[3], lw=2, label="把全部历史放进 KV cache")
    ax[0].axhline(20 * tok_720 * per_token / 1e9, color=C[1], lw=2, label="滑动窗口：20 个潜帧（5 秒）")
    ax[0].axhline(1e6 * gs / 1e9, color=C[0], lw=2, label="一个 100 万高斯的 3DGS 场景")
    ax[0].axhline(80, color="k", lw=0.8, ls=":"); ax[0].text(0.011, 95, "80 GB 显存", fontsize=9)
    ax[0].set(xscale="log", yscale="log", xlabel="交互时长（分钟）", ylabel="记忆占用（GB）", title="记忆随时间长，还是随场景长", ylim=(0.05, 1e6))
    ax[0].legend(fontsize=9, frameon=False, loc="upper left")
    n = np.arange(1, 51)
    for m, c, name in zip((1, 4), C, ("潜帧不压缩时间：每次出 1 帧", "4 倍时间压缩：每次出 4 帧")):
        ax[1].plot(n, m * 1000 / (n * 10 + 10), color=c, lw=2, label=name)
    ax[1].axhline(24, color="k", lw=0.8, ls=":"); ax[1].text(1.0, 26, "24 fps", fontsize=9)
    ax[1].set(xscale="log", yscale="log", xlabel="网络调用次数 n", ylabel="帧率（每次调用、解码各 10 ms）", title="实时预算：先砍调用次数")
    ax[1].legend(fontsize=9, frameon=False)
    fig.savefig(out / "book26-memory.png", dpi=160)
    for m, nn in ((1, 4), (1, 1), (1, 50), (4, 4), (4, 15), (4, 50)):
        print(f"  frames per chunk {m}, calls {nn}: {m * 1000 / (nn * 10 + 10):.1f} fps, latency {nn * 10 + 10} ms, chunk lasts {m * 1000 / 24:.0f} ms at 24 fps")
    # causal DiT cost per latent frame, 480p, 1.3B-sized model
    N, d, dff, L = 30, 1536, 8960, 1560
    for ctx in (0, 20):
        f = N * (8 * L * d**2 + 4 * L * (L * (1 + ctx)) * d + 4 * L * d * dff)
        print(f"  1.3B-sized DiT, 480p latent frame, context {ctx} latent frames: {f / 1e12:.2f} TFLOPs per call")


# ------------------------------------------------------------------ figure 4: best-of-N
def binary_formula(p, fr, fa, N):
    A = p * (1 - fr) + (1 - p) * fa
    q, p0 = p * (1 - fr) / A, p * fr / (1 - A)
    return q * (1 - (1 - A) ** N) + p0 * (1 - A) ** N


def binary_sim(p, fr, fa, N, trials=100_000):
    good = rng.random((trials, N)) < p
    accept = np.where(good, rng.random((trials, N)) > fr, rng.random((trials, N)) < fa)
    pick = np.where(accept.any(1), accept.argmax(1), 0)              # first accepted, else the first sample
    return good[np.arange(trials), pick].mean()


def best_of_n(out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    p, Ns = 0.4, np.array([1, 2, 3, 4, 6, 8, 12, 16])
    print("Binary verifier, p = 0.4: formula / simulation")
    for (fr, fa), c in zip([(0, 0), (0.1, 0.05), (0.1, 0.2), (0.1, 0.5)], [C[4], C[2], C[0], C[3]]):
        f = binary_formula(p, fr, fa, Ns.astype(float))
        s = np.array([binary_sim(p, fr, fa, N) for N in Ns])
        q = p * (1 - fr) / (p * (1 - fr) + (1 - p) * fa)
        name = "完美验证器" if fr == 0 else f"误拒 {fr}，误收 {fa}"
        ax[0].plot(Ns, f, color=c, lw=1.8, label=name); ax[0].plot(Ns, s, "o", color=c, ms=5, mfc="w")
        ax[0].axhline(q, color=c, lw=0.8, ls=":")
        print(f"  FR {fr} FA {fa}: ceiling {q:.3f}", np.round(f, 3), np.round(s, 3))
    ax[0].set(xlabel="候选数 N", ylabel="交付物合格的概率", title="二元验证器：天花板是精确率", ylim=(0.3, 1.15))
    ax[0].legend(fontsize=9, frameon=False, ncol=2, loc="upper center")
    Ns = np.unique(np.round(np.logspace(0, 3, 16)).astype(int))
    trials = 20_000
    curves = {"gauss": [], "hack": []}
    for N in Ns:
        for mode in curves:
            T = trials if N <= 200 else 4000
            true = rng.standard_normal((T, N)).astype(np.float32)
            score = true + 0.5 * rng.standard_normal((T, N)).astype(np.float32) if mode == "hack" else true + rng.standard_normal((T, N)).astype(np.float32)
            if mode == "hack":                                       # 1% of samples hit a loophole: high score, bad quality
                h = rng.random((T, N)) < 0.01
                true = np.where(h, -2, true); score = np.where(h, score + 6, score)
            i = score.argmax(1); r = np.arange(T)
            curves[mode].append((score[r, i].mean(), true[r, i].mean()))
    for a, mode, title in zip(ax[1:], curves, ["带噪打分：想象分与真实分的差", "1% 的样本能骗过验证器"]):
        v = np.array(curves[mode])
        a.plot(Ns, v[:, 0], "o-", color=C[3], ms=4, label="验证器给出的分")
        a.plot(Ns, v[:, 1], "o-", color=C[0], ms=4, label="真实质量")
        a.set(xscale="log", xlabel="候选数 N", ylabel="被选中样本的平均分", title=title); a.legend(fontsize=9, frameon=False)
        print(mode); [print(f"  N = {N}: score {x:.2f}, true {y:.2f}") for N, (x, y) in zip(Ns, v)]
    fig.savefig(out / "book26-best-of-n.png", dpi=160)


# ------------------------------------------------------------------ figure 5: check step and shots
def costs(p, fr, fa, c, cv, dn):
    A = p * (1 - fr) + (1 - p) * fa
    q = p * (1 - fr) / A
    return (c + dn) / p, ((c + cv) / A + dn) / q


def cost_sim(p, fr, fa, c, cv, dn, check, runs=20_000):
    total = 0.0
    for _ in range(runs):
        while True:
            good = rng.random() < p
            total += c + (cv if check else 0)
            if check and rng.random() < (fr if good else 1 - fa):    # rejected: regenerate this step only
                continue
            total += dn
            if good:
                break
    return total / runs


def check_step(out):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    fr, fa, c, cv, ps = 0.1, 0.2, 1.0, 0.2, np.linspace(0.15, 0.99, 100)
    print("Cost per good result, step cost 1, check cost 0.2, FR 0.1, FA 0.2")
    for dn, col in zip((1, 10), (C[4], C[0])):
        no, yes = costs(ps, fr, fa, c, cv, dn)
        ax[0].plot(ps, no, color=col, lw=2, ls="--", label=f"下游成本 {dn}：不检查")
        ax[0].plot(ps, yes, color=col, lw=2, label=f"下游成本 {dn}：检查")
        for p in (0.4, 0.7):
            a, b = costs(p, fr, fa, c, cv, dn)
            sa, sb = cost_sim(p, fr, fa, c, cv, dn, False), cost_sim(p, fr, fa, c, cv, dn, True)
            ax[0].plot([p], [sa], "s", color=col, mfc="w"); ax[0].plot([p], [sb], "o", color=col, mfc="w")
            thr = (1 - p) * (1 - fr - fa) * dn - fr * c
            print(f"  downstream {dn}, p {p}: no check {a:.2f} (sim {sa:.2f}), check {b:.2f} (sim {sb:.2f}); threshold on check cost {thr:.2f}")
    ax[0].set(yscale="log", xlabel="这一步的合格率 p", ylabel="每个合格成品的期望成本", title="检查步值不值：看下游有多贵")
    ax[0].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    m = np.arange(1, 21)
    for q, col in zip((0.5, 0.82, 0.95, 0.99), (C[3], C[1], C[0], C[2])):
        ax[1].plot(m, q**m, "o-", ms=3.5, color=col, label=f"单镜头合格率 {q}")
    ax[1].set(xlabel="镜头数 M", ylabel="整片全部合格的概率", title="串联：单步的小缺口被镜头数放大", ylim=(0, 1.02), xticks=range(0, 21, 4))
    ax[1].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, columnspacing=1.0, handlelength=1.5)
    print("q^6:", {q: round(q**6, 3) for q in (0.5, 0.818, 0.95, 0.983)}, " 0.95^10 =", round(0.95**10, 3))
    fig.savefig(out / "book26-check-step.png", dpi=160)


def small_numbers():
    print("KL(N(0.8, 0.36) || N(0, 1)) =", round(np.log(1 / 0.6) + (0.36 + 0.64) / 2 - 0.5, 3))
    b = np.array([0.5, 0.5]); T = np.array([[0.9, 0.1], [0.1, 0.9]]); O = np.array([0.8, 0.2])
    for i in range(2):
        b = O * b / (O @ b); print("  belief after observing 'left':", np.round(b, 3), end=" "); b = T @ b
        print("predicted:", np.round(b, 3), "next obs 'left' prob", round(O @ b, 3))
    print("simulation lemma eps = 0.01: H = 15", 0.01 * 15 * 14 / 2, " H = 100", 0.01 * 100 * 99 / 2)
    x = rng.standard_normal((100_000, 100)).max(1).mean()
    print(f"E max of 100 normals {x:.3f}; imagined {x * 2**0.5:.2f}, real {x / 2**0.5:.2f} at omega = 1")
    p, r, dmg = 0.4, 0.4, 0.1
    print("critique-revise:", [round((p - 0.8) * 0.5**n + 0.8, 3) for n in range(6)])
    print("two prompt types, 3 tries:", round(0.7 * (1 - 0.1**3) + 0.3 * (1 - 0.98**3), 3), "vs independent", round(1 - 0.364**3, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="docs/assets")
    o = Path(parser.parse_args().outdir)
    small_numbers(); overview(o); error_bound(o); memory(o); best_of_n(o); check_step(o)
