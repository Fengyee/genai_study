"""Spatial-redundancy figures for docs/book/25-efficient-high-resolution.md.

Token merging, local attention and adaptive token allocation, all measured on one
Stable Diffusion 1.4 output already stored in docs/assets (about 15 seconds of CPU time).
Run from the repository root:

    OMP_NUM_THREADS=1 .venv/bin/python scripts/figures/book25_spatial.py --outdir docs/assets
"""
import argparse
import heapq
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C_A, C_B, C_C, C_D, C_E, C_REF = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#b03a2e", "#8a8a8a"
DPI = 160
IMAGE = "docs/assets/sd14-pilot-cabin-seed19.png"


def load_image():
    img = plt.imread(IMAGE)[..., :3].astype(np.float64)
    return img


def patchify(img, p):
    h = img.shape[0] // p
    return img.reshape(h, p, h, p, 3).transpose(0, 2, 1, 3, 4).reshape(h * h, p * p * 3)


def softmax(a):
    a = np.exp(a - a.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- one attention layer on image tokens
def image_attention(img, p=16, pos_weight=1.0, scale=5.0):
    """Tokens = PCA of patches + Fourier position code; returns Q, K, V and grid coordinates."""
    x = patchify(img, p)
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    c = x @ vt[:32].T
    c = c / np.sqrt((c**2).sum(1).mean())
    g = img.shape[0] // p
    yy, xx = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    pos = np.stack([yy.ravel(), xx.ravel()], 1).astype(float)
    b = np.random.default_rng(0).normal(0, 0.06, (32, 2))
    ph = 2 * np.pi * pos @ b.T
    e = np.concatenate([np.cos(ph), np.sin(ph)], 1) / np.sqrt(32)
    h = np.concatenate([c, pos_weight * e], 1)
    q = k = h * np.sqrt(scale * np.sqrt(h.shape[1]))
    return q, k, c, pos


# ---------------------------------------------------------------- token merging
def match(h, g, rng):
    """Bipartite matching: one random destination per 2x2 cell, every other token is a source."""
    cell = np.arange(g * g).reshape(g, g)
    blocks = cell.reshape(g // 2, 2, g // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    dst = blocks[np.arange(len(blocks)), rng.integers(0, 4, len(blocks))]
    src = np.setdiff1d(cell.ravel(), dst)
    u = h / np.linalg.norm(h, axis=1, keepdims=True)
    sim = u[src] @ u[dst].T
    return src, dst, sim.argmax(1), sim.max(1)


def groups(n, src, dst, best, order, r):
    """label[i] = index of the merged token that token i belongs to, after merging r sources."""
    label = np.full(n, -1)
    label[dst] = np.arange(len(dst))
    label[src[order[:r]]] = best[order[:r]]
    keep = label < 0
    label[keep] = len(dst) + np.arange(keep.sum())
    return label


def merged_attention(q, k, v, label, proportional=True):
    m = label.max() + 1
    s = np.bincount(label, minlength=m).astype(float)
    mean = lambda x: np.stack([np.bincount(label, x[:, j], m) for j in range(x.shape[1])], 1) / s[:, None]
    qm, km, vm = mean(q), mean(k), mean(v)
    logits = qm @ km.T / np.sqrt(q.shape[1]) + (np.log(s) if proportional else 0.0)
    return (softmax(logits) @ vm)[label], qm[label], km[label], vm[label]


def token_merging(img, path):
    q, k, v, pos = image_attention(img)
    n, g = len(q), int(np.sqrt(len(q)))
    d = q.shape[1]
    full = softmax(q @ k.T / np.sqrt(d)) @ v
    rel = lambda o: np.linalg.norm(o - full) / np.linalg.norm(full)
    ratios = np.linspace(0, 0.75, 13)
    res = {key: [] for key in ("prop", "noprop", "random", "bound")}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        src, dst, best, sim = match(k, g, rng)
        by_sim, by_rand = np.argsort(-sim), rng.permutation(len(src))
        rows = {key: [] for key in res}
        for rho in ratios:
            r = min(int(round(rho * n)), len(src))
            lab = groups(n, src, dst, best, by_sim, r)
            o, qb, kb, vb = merged_attention(q, k, v, lab)
            rows["prop"].append(rel(o))
            rows["noprop"].append(rel(merged_attention(q, k, v, lab, False)[0]))
            rows["random"].append(rel(merged_attention(q, k, v, groups(n, src, dst, best, by_rand, r))[0]))
            dq = np.linalg.norm(q - qb, axis=1).max()
            dk = np.linalg.norm(k - kb, axis=1).max()
            eps = (dq * np.linalg.norm(k, axis=1).max() + np.linalg.norm(qb, axis=1).max() * dk) / np.sqrt(d)
            bound = eps * np.linalg.norm(v, axis=1).max() + np.linalg.norm(v - vb, axis=1).max()
            exact = softmax(qb @ kb.T / np.sqrt(d)) @ vb          # full-size attention on projected Q, K, V
            assert np.abs(exact - o).max() < 1e-10
            assert np.linalg.norm(o - full, axis=1).max() <= bound + 1e-12
            rows["bound"].append(np.linalg.norm(o - full, axis=1).max() / bound if r else 0)
        for key in res:
            res[key].append(rows[key])
    res = {key: np.mean(val, 0) for key, val in res.items()}
    print("token merging, relative output error")
    for i, rho in enumerate(ratios):
        print(f"  merged {rho:.3f}  prop {res['prop'][i]:.4f}  no-size {res['noprop'][i]:.4f}  random {res['random'][i]:.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    rng = np.random.default_rng(0)
    src, dst, best, sim = match(k, g, rng)
    lab = groups(n, src, dst, best, np.argsort(-sim), n // 2)
    size = np.bincount(lab)[lab].reshape(g, g)
    ax[0].imshow(img, extent=(0, g, g, 0))
    im = ax[0].imshow(np.ma.masked_less(size, 2), extent=(0, g, g, 0), cmap="viridis", alpha=0.62, vmax=12)
    ax[0].set_title("合并 50% token：颜色是所在组的大小")
    ax[0].set_xticks([]), ax[0].set_yticks([])
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="组内 token 数（未着色 = 没被合并）")
    ax[1].plot(ratios * 100, res["random"] * 100, "-^", color=C_REF, label="随机挑选 + log 组大小")
    ax[1].plot(ratios * 100, res["noprop"] * 100, "-s", color=C_B, label="按相似度挑选，不修正")
    ax[1].plot(ratios * 100, res["prop"] * 100, "-o", color=C_A, label="按相似度挑选 + log 组大小")
    ax[1].set_xlabel("被合并掉的 token 比例（%）"), ax[1].set_ylabel("注意力输出的相对误差（%）")
    ax[1].set_title("该合并谁、要不要按大小修正"), ax[1].legend(), ax[1].grid(alpha=0.3)
    keep = 1 - ratios
    for share, col in ((0.2, C_C), (0.5, C_D), (0.78, C_E)):
        ax[2].plot(ratios * 100, 1 / (1 - share + share * keep**2), "-", color=col, lw=2, label=f"注意力占 {share:.0%}")
    ax[2].set_xlabel("被合并掉的 token 比例（%）"), ax[2].set_ylabel("整层 FLOPs 的理论倍数")
    ax[2].set_title("只合并注意力时，整层能省多少"), ax[2].legend(), ax[2].grid(alpha=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- local attention
def local_attention(img, path):
    q, k, v, pos = image_attention(img)
    p = softmax(q @ k.T / np.sqrt(q.shape[1]))
    full = p @ v
    vmax = np.linalg.norm(v, axis=1).max()
    dist = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
    radii = [2, 4, 6, 8, 12, 16]
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), layout="constrained")
    print("content head: radius, mean dropped mass, relative error")
    curve = []
    for r, col in zip(radii, plt.cm.viridis(np.linspace(0, 0.9, len(radii)))):
        keep = dist <= r
        kept = (p * keep).sum(1)
        out = (p * keep) @ v / kept[:, None]
        err = np.linalg.norm(out - full, axis=1) / vmax
        comp = (p * ~keep) @ v / np.maximum(1 - kept, 1e-300)[:, None]
        assert np.abs((full - out) - (1 - kept)[:, None] * (comp - out)).max() < 1e-10
        assert (err <= 2 * (1 - kept) + 1e-12).all()
        ax[0].loglog(1 - kept, err, ".", ms=3, color=col, label=f"R={r}")
        rel = np.linalg.norm(out - full) / np.linalg.norm(full)
        curve.append((r, (1 - kept).mean(), rel, keep.mean()))
        print(f"  R={r:2d}  dropped {(1 - kept).mean():.4f}  rel err {rel:.4f}  keys kept {keep.mean():.3f}")
        sq = ((out - full) ** 2).sum(1)
        worst = np.argsort(-sq)[:len(sq) // 10]
        print(f"        median query rel err {np.median(np.sqrt(sq) / np.linalg.norm(full, axis=1)):.4f}; "
              f"worst 10% of queries hold {sq[worst].sum() / sq.sum():.3f} of the squared error, dropped mass {(1 - kept)[worst].mean():.3f}")
    z = np.logspace(-3, 0, 20)
    ax[0].loglog(z, 2 * z, "k--", lw=1.5, label="上界 2(1−P)")
    ax[0].set_xlim(1e-3, 1.2), ax[0].set_ylim(1e-6, 4)
    ax[0].set_xlabel("丢掉的注意力质量 1−P"), ax[0].set_ylabel("输出误差 / max‖v‖")
    ax[0].set_title("每个点是一个查询：误差受丢掉的质量控制")
    ax[0].legend(fontsize=8, markerscale=3, loc="lower right"), ax[0].grid(alpha=0.3)
    # A second head whose scores are dominated by the position code.
    q2, k2, v2, _ = image_attention(img, pos_weight=2.0, scale=2.0)
    p2 = softmax(q2 @ k2.T / np.sqrt(q2.shape[1]))
    full2, curve2 = p2 @ v2, []
    print("position head: radius, mean dropped mass, relative error")
    for r in radii:
        keep = dist <= r
        kept = (p2 * keep).sum(1)
        out = (p2 * keep) @ v2 / kept[:, None]
        curve2.append((r, (1 - kept).mean(), np.linalg.norm(out - full2) / np.linalg.norm(full2)))
        print(f"  R={r:2d}  dropped {curve2[-1][1]:.4f}  rel err {curve2[-1][2]:.4f}")
    c, c2 = np.array(curve), np.array(curve2)
    ax[1].plot(c[:, 0], c[:, 1] * 100, "-o", color=C_A, label="内容主导的头：丢掉的质量")
    ax[1].plot(c[:, 0], c[:, 2] * 100, "--o", color=C_A, mfc="white", label="内容主导的头：输出误差")
    ax[1].plot(c2[:, 0], c2[:, 1] * 100, "-s", color=C_B, label="位置主导的头：丢掉的质量")
    ax[1].plot(c2[:, 0], c2[:, 2] * 100, "--s", color=C_B, mfc="white", label="位置主导的头：输出误差")
    ax[1].set_xlabel("局部半径 R（token）"), ax[1].set_ylabel("百分比")
    ax[1].set_title("同一个窗口，对不同的头代价不同"), ax[1].legend(fontsize=8), ax[1].grid(alpha=0.3)
    t = np.linspace(0, 12, 200)
    ax[2].semilogy(t, (1 + t) * np.exp(-t), color=C_A, lw=2, label="二维网格：(1+R/ξ)e^{−R/ξ}")
    ax[2].semilogy(t, np.exp(-t), "--", color=C_REF, label="一维序列：e^{−R/ξ}")
    ax[2].axhline(0.02, color=C_E, lw=1, ls=":")
    ax[2].text(0.2, 0.0225, "2%", color=C_E, va="bottom")
    ax[2].set_ylim(1e-4, 1.5)
    ax[2].set_xlabel("半径 / 相关长度  R/ξ"), ax[2].set_ylabel("丢掉的质量")
    ax[2].set_title("指数衰减的注意力：窗口要开多大"), ax[2].legend(), ax[2].grid(alpha=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ---------------------------------------------------------------- adaptive token allocation
CAP = 8                                                # every token stores an 8x8 RGB thumbnail


def block_recon(img, y, x, s):
    b = img[y:y + s, x:x + s]
    f = s // CAP
    if f == 1:
        return b
    small = b.reshape(CAP, f, CAP, f, 3).mean((1, 3))
    return small.repeat(f, 0).repeat(f, 1)


def adaptive(img, path):
    size = img.shape[0]
    err = lambda y, x, s: ((img[y:y + s, x:x + s] - block_recon(img, y, x, s)) ** 2).sum()
    psnr = lambda e: -10 * np.log10(e / img.size)
    uni = []
    for s in (128, 64, 32, 16):
        e = sum(err(y, x, s) for y in range(0, size, s) for x in range(0, size, s))
        uni.append(((size // s) ** 2, psnr(e)))
    # Greedy quadtree: always split the block with the largest error reduction (3 extra tokens each).
    leaves, heap, total = {}, [], 0.0

    def push(y, x, s):
        nonlocal total
        e = err(y, x, s)
        leaves[(y, x, s)] = e
        total += e
        if s > CAP:
            h = s // 2
            gain = e - sum(err(y + a, x + b, h) for a in (0, h) for b in (0, h))
            heapq.heappush(heap, (-gain, y, x, s))

    for y in range(0, size, 128):
        for x in range(0, size, 128):
            push(y, x, 128)
    curve, snap = [(len(leaves), psnr(total))], None
    while heap and len(leaves) < 1100:
        _, y, x, s = heapq.heappop(heap)
        total -= leaves.pop((y, x, s))
        h = s // 2
        for a in (0, h):
            for b in (0, h):
                push(y + a, x + b, h)
        curve.append((len(leaves), psnr(total)))
        if snap is None and len(leaves) >= 256:
            snap = dict(leaves)
    curve = np.array(curve)
    print("adaptive tokens: uniform", [(a, round(b, 2)) for a, b in uni])
    for a, b in uni[1:]:
        i = np.searchsorted(curve[:, 0], a)
        j = np.searchsorted(curve[:, 1], b)
        print(f"  uniform {a} tokens {b:.2f} dB; adaptive same count {curve[min(i, len(curve)-1), 1]:.2f} dB; same PSNR needs {curve[j, 0]:.0f}")

    detail = np.array([err(y, x, 32) for y in range(0, size, 32) for x in range(0, size, 32)])
    order = np.sort(detail)[::-1]
    cum = np.cumsum(order) / order.sum()
    n = len(order)
    share20 = cum[int(round(0.2 * n)) - 1]
    print(f"detail energy: top 20% of blocks hold {share20:.3f}; top 50% hold {cum[n // 2 - 1]:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.4), layout="constrained")
    ax[0].imshow(img)
    for (y, x, s) in snap:
        ax[0].add_patch(Rectangle((x, y), s, s, fill=False, ec="white", lw=0.7))
    ax[0].set_title(f"误差驱动的四叉树：{len(snap)} 个 token")
    ax[0].set_xticks([]), ax[0].set_yticks([])
    ax[1].plot(np.arange(1, n + 1) / n * 100, cum * 100, color=C_A, lw=2, label="细节能量")
    ax[1].plot([0, 100], [0, 100], "--", color=C_REF, label="完全均匀时")
    ax[1].plot([20], [share20 * 100], "o", color=C_B)
    ax[1].annotate(f"20% 的块占 {share20:.0%}", (20, share20 * 100), (3, share20 * 100 + 22), color=C_B)
    ax[1].set_xlabel("按细节从多到少排序的图像块（%）"), ax[1].set_ylabel("累计细节能量（%）")
    ax[1].set_title("细节集中在少数块里"), ax[1].legend(loc="lower right"), ax[1].grid(alpha=0.3)
    ax[2].semilogx(curve[:, 0], curve[:, 1], color=C_A, lw=2, label="自适应（四叉树）", base=2)
    ax[2].semilogx(*np.array(uni).T, "s--", color=C_B, label="均匀网格", base=2)
    ax[2].set_xlabel("token 数（每个 token 容量相同）"), ax[2].set_ylabel("重建 PSNR（dB）")
    ax[2].set_title("同样多的 token，花在细节处更值"), ax[2].legend(), ax[2].grid(alpha=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def uniform_vs_adaptive(img, target):
    """Tokens the greedy quadtree needs to match the PSNR of a uniform grid with `target` tokens."""
    size, s0 = img.shape[0], int(img.shape[0] / np.sqrt(target))
    err = lambda y, x, s: ((img[y:y + s, x:x + s] - block_recon(img, y, x, s)) ** 2).sum()
    goal = sum(err(y, x, s0) for y in range(0, size, s0) for x in range(0, size, s0))
    count, total, heap = 0, 0.0, []
    todo = [(y, x, 128) for y in range(0, size, 128) for x in range(0, size, 128)]
    while True:
        for y, x, s in todo:
            e, h = err(y, x, s), s // 2
            count, total = count + 1, total + e
            if s > CAP:
                gain = e - sum(err(y + a, x + b, h) for a in (0, h) for b in (0, h))
                heapq.heappush(heap, (-gain, y, x, s, e))
        if total <= goal:
            return count
        _, y, x, s, e = heapq.heappop(heap)
        count, total, h = count - 1, total - e, s // 2
        todo = [(y + a, x + b, h) for a in (0, h) for b in (0, h)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/assets")
    out = Path(ap.parse_args().outdir)
    image = load_image()
    token_merging(image, out / "book25-token-merging.png")
    local_attention(image, out / "book25-local-attention.png")
    adaptive(image, out / "book25-adaptive-tokens.png")
    for name in ("sd14-pilot-cabin-seed43", "sd14-pilot-scene-seed19", "sd14-pilot-scene-seed43",
                 "sd14-attributes-single-red-cube-seed101", "sd14-attributes-single-blue-cube-seed211"):
        other = plt.imread(f"docs/assets/{name}.png")[..., :3].astype(np.float64)
        print(f"  {name}: tokens needed to match 1024 uniform tokens = {uniform_vs_adaptive(other, 1024)}")
