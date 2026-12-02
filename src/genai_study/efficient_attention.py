"""Efficient-attention algebra on small CPU tensors (chapter 11).

Reference implementations for checking the mathematics of tiled online softmax,
block-sparse masks, calibrated (CalibAtt-style) block selection, asymmetric
condition masks and shifted-window attention. Every function materialises or
loops over small tensors; nothing here measures GPU speed. Tile counts are the
quantity a block-sparse kernel would skip, reported as counts, not timings.

Conventions: one head, row-vector Q/K/V with shapes (..., L, d); boolean masks
have shape (Lq, Lk) and True means "this query may attend to this key".
"""
import argparse
import math

import torch


# --------------------------------------------------------------------------
# Dense reference and cost model
# --------------------------------------------------------------------------

def attention_probs(q, k, mask=None):
    """Softmax over keys of q k^T / sqrt(d); masked entries get probability 0."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if mask is not None:
        if not bool(mask.any(-1).all()):
            raise ValueError("every query must keep at least one key")
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


def dense_attention(q, k, v, mask=None):
    return attention_probs(q, k, mask) @ v


def attention_flops(lq, lk, d):
    """Multiply-add FLOPs of QK^T plus PV for one head: 2*lq*lk*d each."""
    return 4 * lq * lk * d


def block_linear_flops(n_tokens, width):
    """FLOPs of QKV, output projection and a 4x MLP: 2 * 12 * width^2 per token."""
    return 24 * n_tokens * width * width


# --------------------------------------------------------------------------
# Tiled online softmax (FlashAttention's exact recurrence) with tile skipping
# --------------------------------------------------------------------------

def num_blocks(length, block):
    return (length + block - 1) // block


def expand_block_mask(block_mask, block_q, block_k, lq, lk):
    """Element mask (lq, lk) whose entries copy their tile's boolean."""
    rows = torch.arange(lq) // block_q
    cols = torch.arange(lk) // block_k
    return block_mask[rows][:, cols]


def tiled_attention(q, k, v, block_q, block_k, block_mask=None):
    """Exact attention visiting key tiles one at a time with running max/sum.

    For each query tile, the state (m, l, acc) after a key tile satisfies
    m = running row max, l = sum exp(s - m), acc = sum exp(s - m) v.
    A False entry of ``block_mask`` (shape nQ x nK) skips that tile entirely.
    Returns (output, number_of_tiles_computed).
    """
    lq, d = q.shape[-2], q.shape[-1]
    lk = k.shape[-2]
    nq, nk = num_blocks(lq, block_q), num_blocks(lk, block_k)
    if block_mask is not None and tuple(block_mask.shape) != (nq, nk):
        raise ValueError(f"block_mask must have shape {(nq, nk)}")
    scale = 1.0 / math.sqrt(d)
    out = torch.empty(*q.shape[:-1], v.shape[-1], dtype=q.dtype)
    computed = 0
    for i in range(nq):
        rows = slice(i * block_q, min((i + 1) * block_q, lq))
        qi = q[..., rows, :]
        m = torch.full((*qi.shape[:-1], 1), float("-inf"), dtype=q.dtype)
        l = torch.zeros_like(m)
        acc = torch.zeros(*qi.shape[:-1], v.shape[-1], dtype=q.dtype)
        visited = False
        for j in range(nk):
            if block_mask is not None and not bool(block_mask[i, j]):
                continue
            visited = True
            computed += 1
            cols = slice(j * block_k, min((j + 1) * block_k, lk))
            s = qi @ k[..., cols, :].transpose(-1, -2) * scale
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            alpha = torch.exp(m - m_new)  # rescales the old state; 0 on the first tile
            p = torch.exp(s - m_new)
            l = alpha * l + p.sum(-1, keepdim=True)
            acc = alpha * acc + p @ v[..., cols, :]
            m = m_new
        if not visited:
            raise ValueError(f"query tile {i} keeps no key tile")
        out[..., rows, :] = acc / l
    return out, computed


# --------------------------------------------------------------------------
# Block energy, top-mass selection and offline calibration (CalibAtt-style)
# --------------------------------------------------------------------------

def block_energy(probs, block_q, block_k):
    """E[i, j] = mean over queries of tile row i of their mass on key tile j.

    ``probs`` is (Lq, Lk) or (S, Lq, Lk); leading samples are averaged.
    Each row of E sums to 1.
    """
    if probs.dim() == 3:
        probs = probs.mean(0)
    lq, lk = probs.shape
    nq, nk = num_blocks(lq, block_q), num_blocks(lk, block_k)
    energy = torch.zeros(nq, nk, dtype=probs.dtype)
    for i in range(nq):
        row = probs[i * block_q:(i + 1) * block_q]
        for j in range(nk):
            energy[i, j] = row[:, j * block_k:(j + 1) * block_k].sum(-1).mean()
    return energy


def topmass_block_mask(energy, eps):
    """Per row, the smallest set of tiles whose energy sum reaches ``eps``."""
    if not 0.0 < eps <= 1.0:
        raise ValueError("eps must lie in (0, 1]")
    values, order = energy.sort(dim=-1, descending=True)
    before = values.cumsum(-1) - values  # mass of strictly larger tiles
    keep_sorted = before < eps
    mask = torch.zeros_like(energy, dtype=torch.bool)
    mask.scatter_(-1, order, keep_sorted)
    return mask


def calibrate_block_mask(energies, eps, rho):
    """Vote over per-input top-mass masks; keep tiles selected in >= rho of inputs.

    Rows left empty by the vote keep their highest mean-energy tile.
    """
    masks = torch.stack([topmass_block_mask(e, eps) for e in energies])
    mask = masks.float().mean(0) >= rho
    mean_energy = torch.stack(list(energies)).mean(0)
    empty = ~mask.any(-1)
    mask[empty, mean_energy[empty].argmax(-1)] = True
    return mask


def sparse_error_terms(probs, mask, v):
    """Per query: kept mass P_S, ||o - o_S||, and the bound 2 (1 - P_S) max ||v_j||.

    Uses the identity o - o_S = (1 - P_S)(o_{S^c} - o_S).
    """
    kept = (probs * mask).sum(-1)
    o = probs @ v
    o_s = (probs * mask) @ v / kept.unsqueeze(-1)
    err = (o - o_s).norm(dim=-1)
    bound = 2 * (1 - kept) * v.norm(dim=-1).max()
    return kept, err, bound


# --------------------------------------------------------------------------
# Asymmetric condition attention
# --------------------------------------------------------------------------

def asymmetric_mask(n_x, n_c):
    """Sequence [X; C]: X attends to everything, C attends only to C."""
    n = n_x + n_c
    mask = torch.ones(n, n, dtype=torch.bool)
    mask[n_x:, :n_x] = False
    return mask


# --------------------------------------------------------------------------
# Windows, shifted windows and token layout
# --------------------------------------------------------------------------

def _region(coord, size, window, shift):
    """Swin region label along one axis of the cyclically shifted grid."""
    if shift == 0:
        return torch.zeros_like(coord)
    return (coord >= size - window).long() + (coord >= size - shift).long()


def window_mask(height, width, window, shift=0):
    """Raster-order (HW, HW) mask of Swin (shifted-)window attention.

    Token (r, c) moves to ((r - shift) mod H, (c - shift) mod W). Two tokens
    interact when they share a window there and were adjacent before the roll
    (same region label), which is what Swin's cyclic shift + mask computes.
    """
    if height % window or width % window:
        raise ValueError("grid must be divisible by the window size")
    if not 0 <= shift < window:
        raise ValueError("shift must lie in [0, window)")
    r = torch.arange(height).repeat_interleave(width)
    c = torch.arange(width).repeat(height)
    rs, cs = (r - shift) % height, (c - shift) % width
    win = (rs // window) * (width // window) + cs // window
    reg = _region(rs, height, window, shift) * 3 + _region(cs, width, window, shift)
    return (win[:, None] == win[None, :]) & (reg[:, None] == reg[None, :])


def to_windows(grid, window):
    """(H, W, d) -> (num_windows, window*window, d), windows in raster order."""
    h, w, d = grid.shape
    x = grid.reshape(h // window, window, w // window, window, d)
    return x.permute(0, 2, 1, 3, 4).reshape(-1, window * window, d)


def from_windows(windows, height, width, window):
    d = windows.shape[-1]
    x = windows.reshape(height // window, width // window, window, window, d)
    return x.permute(0, 2, 1, 3, 4).reshape(height, width, d)


def window_attention(q, k, v, window, shift=0):
    """Swin-style implementation on (H, W, d) grids: roll, partition, mask, unroll."""
    h, w, _ = q.shape
    roll = lambda x: torch.roll(x, shifts=(-shift, -shift), dims=(0, 1))
    qw, kw, vw = (to_windows(roll(x), window) for x in (q, k, v))
    coord_r = torch.arange(h)[:, None].expand(h, w)
    coord_c = torch.arange(w)[None, :].expand(h, w)
    reg = _region(coord_r, h, window, shift) * 3 + _region(coord_c, w, window, shift)
    reg_w = to_windows(reg.unsqueeze(-1), window).squeeze(-1)
    mask = reg_w[:, :, None] == reg_w[:, None, :]
    out = from_windows(dense_attention(qw, kw, vw, mask), h, w, window)
    return torch.roll(out, shifts=(shift, shift), dims=(0, 1))


def window_major_order(height, width, window, shift=0):
    """Permutation p with new_token[n] = raster_token[p[n]], grouping each window.

    With ``shift`` the grid is first rolled as in Swin, so the shifted windows
    become contiguous runs of window*window tokens.
    """
    idx = torch.arange(height * width).reshape(height, width, 1)
    idx = torch.roll(idx, shifts=(-shift, -shift), dims=(0, 1))
    return to_windows(idx, window).reshape(-1)


def tile_counts(mask, block):
    """Count (full, partial, empty) block x block tiles of a boolean mask."""
    nq, nk = num_blocks(mask.shape[0], block), num_blocks(mask.shape[1], block)
    full = partial = empty = 0
    for i in range(nq):
        for j in range(nk):
            tile = mask[i * block:(i + 1) * block, j * block:(j + 1) * block]
            if bool(tile.all()):
                full += 1
            elif bool(tile.any()):
                partial += 1
            else:
                empty += 1
    return full, partial, empty


# --------------------------------------------------------------------------
# Toy "prompts" with stable locality (for calibration experiments)
# --------------------------------------------------------------------------

def fourier_positions(height, width, n_freq, bandwidth, seed=0):
    """Random Fourier features of 2D grid positions; their dot products form a
    shift-invariant kernel of the position offset (Rahimi & Recht)."""
    g = torch.Generator().manual_seed(seed)
    freqs = torch.randn(n_freq, 2, generator=g) * bandwidth
    r = torch.arange(height).repeat_interleave(width).float() / height
    c = torch.arange(width).repeat(height).float() / width
    phase = 2 * math.pi * (torch.stack([r, c], -1) @ freqs.T)
    return torch.cat([phase.cos(), phase.sin()], -1) / math.sqrt(n_freq)


def toy_qkv(pos, prompt_seed, sharpness=3.0, content=0.3):
    """Q/K share the positional code plus prompt-dependent content noise."""
    g = torch.Generator().manual_seed(prompt_seed)
    n, d = pos.shape
    scale = sharpness * d ** 0.25  # undo the 1/sqrt(d) of attention_probs
    q = scale * pos + content * torch.randn(n, d, generator=g)
    k = scale * pos + content * torch.randn(n, d, generator=g)
    v = torch.randn(n, d, generator=g)
    return q, k, v


# --------------------------------------------------------------------------
# Demo report
# --------------------------------------------------------------------------

def run_demo(side=16, block=16, n_freq=32, bandwidth=1.0, calib=16, held_out=8,
             eps_values=(0.8, 0.9, 0.95, 0.99), rho=0.5, seed=0):
    torch.manual_seed(seed)
    lines = []
    pos = fourier_positions(side, side, n_freq, bandwidth, seed)
    n = side * side

    q, k, v = toy_qkv(pos, 10_000)
    ref = dense_attention(q, k, v)
    tiled, tiles = tiled_attention(q, k, v, block, block)
    lines.append(f"[1] tiled vs dense: max|diff|={float((tiled - ref).abs().max()):.2e}, "
                 f"tiles={tiles}/{num_blocks(n, block) ** 2}")

    energies = [block_energy(attention_probs(*toy_qkv(pos, s)[:2]), block, block)
                for s in range(calib)]
    lines.append(f"[2] calibration on {calib} prompts, rho={rho}; held-out {held_out} prompts")
    lines.append("    eps    kept tiles  min mass  mean mass  max rel err  bound holds")
    for eps in eps_values:
        mask = calibrate_block_mask(energies, eps, rho)
        elem = expand_block_mask(mask, block, block, n, n)
        masses, rel, ok = [], [], True
        for s in range(calib, calib + held_out):
            qs, ks, vs = toy_qkv(pos, s)
            probs = attention_probs(qs, ks)
            kept, err, bound = sparse_error_terms(probs, elem, vs)
            out, _ = tiled_attention(qs, ks, vs, block, block, mask)
            ok &= bool((err <= bound + 1e-6).all())
            ok &= bool(torch.allclose(out, dense_attention(qs, ks, vs, elem), atol=1e-5))
            masses.append(kept)
            rel.append(float((err.norm() / (probs @ vs).norm())))
        masses = torch.cat(masses)
        lines.append(f"    {eps:<6} {int(mask.sum()):>4}/{mask.numel():<6} {float(masses.min()):8.3f}"
                     f"  {float(masses.mean()):8.3f}  {max(rel):11.4f}  {ok}")

    nx, nc = 1024, 1024
    full = attention_flops(nx + nc, nx + nc, 64)
    cached = attention_flops(nx, nx + nc, 64)
    lines.append(f"[3] asymmetric, N_x=N_c={nx}: per-step attention FLOPs cached/full = {cached / full:.2f}")

    window = 4
    for shift in (0, 2):
        mask = window_mask(side, side, window, shift)
        raster = tile_counts(mask, block)
        unrolled = window_major_order(side, side, window)
        rolled = window_major_order(side, side, window, shift)
        lines.append(f"[4] window={window} shift={shift}: (full, partial, empty) tiles "
                     f"raster={raster} window-major={tile_counts(mask[unrolled][:, unrolled], block)} "
                     f"rolled window-major={tile_counts(mask[rolled][:, rolled], block)}")

    flex = flex_window_check(side, window, 2, block)
    if flex is None:
        lines.append("[5] FlexAttention unavailable in this torch build; skipped")
    else:
        err, full_blocks, partial_blocks = flex
        lines.append(f"[5] FlexAttention (eager, CPU) shifted window: max|diff| vs dense={err:.2e}, "
                     f"BlockMask full={full_blocks} partial={partial_blocks}")
    return "\n".join(lines)


def flex_window_check(side, window, shift, block, d=32, seed=0):
    """Run the shifted-window mask through FlexAttention; None if unsupported.

    Returns (max abs difference to dense, full block count, partial block count).
    Eager CPU execution checks semantics only; speed requires torch.compile on GPU.
    """
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except ImportError:
        return None
    mask = window_mask(side, side, window, shift)

    def mask_mod(b, h, q_idx, kv_idx):
        return mask[q_idx, kv_idx]

    n = side * side
    block_mask = create_block_mask(mask_mod, None, None, n, n, device="cpu", BLOCK_SIZE=block)
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(1, 1, n, d, generator=g) for _ in range(3))
    out = flex_attention(q, k, v, block_mask=block_mask)
    err = float((out - dense_attention(q, k, v, mask)).abs().max())
    full = block_mask.full_kv_num_blocks
    return err, int(full.sum()) if full is not None else 0, int(block_mask.kv_num_blocks.sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", type=int, default=16, help="token grid side (default 16)")
    parser.add_argument("--block", type=int, default=16, help="tile size (default 16)")
    parser.add_argument("--bandwidth", type=float, default=1.0,
                        help="Fourier frequency scale; larger = more local attention")
    parser.add_argument("--rho", type=float, default=0.5, help="calibration vote threshold")
    args = parser.parse_args(argv)
    print(run_demo(side=args.side, block=args.block, bandwidth=args.bandwidth, rho=args.rho))


if __name__ == "__main__":
    main()
