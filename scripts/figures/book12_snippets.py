"""Code blocks of docs/book/12-architectures.md and the numbers quoted next to them.

    .venv/bin/python scripts/figures/book12_snippets.py

CPU only, a few seconds, fixed seeds. Each section mirrors one code block of the chapter.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)


# ---- §2.3 sinusoidal time embedding -------------------------------------------------------
def time_embedding(tau, dim=256, max_period=10000.0):
    half = dim // 2
    omega = torch.exp(-math.log(max_period) * torch.arange(half) / half)   # omega_i
    angle = tau[:, None].float() * omega[None]                            # omega_i * tau
    return torch.cat([angle.cos(), angle.sin()], dim=-1)                  # psi(tau)


g = time_embedding(torch.tensor([100.0, 130.0, 900.0, 930.0]))
print("time embedding: <g(100),g(130)> = %.4f, <g(900),g(930)> = %.4f" % (g[0] @ g[1], g[2] @ g[3]))


# ---- §2.4 residual block with scale/shift conditioning ------------------------------------
class ResBlock(nn.Module):
    def __init__(self, ch, emb_dim, groups=8):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(groups, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(groups, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * ch)              # e -> (y_s, y_b)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)

    def forward(self, h, e):
        mid = self.conv1(F.silu(self.norm1(h)))            # h_mid
        y_s, y_b = self.emb(e)[:, :, None, None].chunk(2, dim=1)
        mid = (1 + y_s) * self.norm2(mid) + y_b            # AdaGN
        return h + self.conv2(F.silu(mid))                 # identity at init


h, e = torch.randn(2, 32, 16, 16), torch.randn(2, 128)
print("ResBlock identity at init:", torch.equal(ResBlock(32, 128)(h, e), h))


# ---- §3.1 patchify / unpatchify -----------------------------------------------------------
def patchify(z, p):                                        # z: [B, C, H, W]
    B, C, H, W = z.shape
    z = z.reshape(B, C, H // p, p, W // p, p)
    return z.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)


def unpatchify(tok, p, H, W):                              # tok: [B, L, p*p*C]
    B, L, m = tok.shape
    C = m // (p * p)
    tok = tok.reshape(B, H // p, W // p, p, p, C)
    return tok.permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)


z = torch.randn(2, 4, 32, 32)
tok = patchify(z, 2)
print("patchify:", tuple(z.shape), "->", tuple(tok.shape), "| round trip exact:",
      torch.equal(unpatchify(tok, 2, 32, 32), z))


# ---- §3.3 adaLN-Zero block ----------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)).softmax(dim=-1)   # [B, h, L, L]
        return self.out((attn @ v).transpose(1, 2).reshape(B, L, d))


class DiTBlock(nn.Module):
    def __init__(self, d, heads, zero=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))        # e -> 6 vectors
        if zero:
            nn.init.zeros_(self.mod[1].weight); nn.init.zeros_(self.mod[1].bias)

    def forward(self, h, e):                                            # h: [B, L, d], e: [B, d]
        g1, b1, a1, g2, b2, a2 = self.mod(e)[:, None].chunk(6, dim=-1)
        h = h + a1 * self.attn((1 + g1) * self.norm1(h) + b1)
        return h + a2 * self.mlp((1 + g2) * self.norm2(h) + b2)


d, L = 64, 16
blk, h, e = DiTBlock(d, 4), torch.randn(2, L, d), torch.randn(2, d)
out = blk(h, e)
out.pow(2).sum().backward()
grad = {name: p.grad.norm().item() for name, p in blk.named_parameters()}
print("adaLN-Zero identity at init:", torch.equal(out, h))
print("  grad norm: mod.weight %.2f | attn.qkv.weight %.2f | mlp.0.weight %.2f"
      % (grad["mod.1.weight"], grad["attn.qkv.weight"], grad["mlp.0.weight"]))


# ---- §5 parameters and FLOPs of one block -------------------------------------------------
class Block(nn.Module):                                    # plain pre-LN transformer block
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def block_params(d):
    return 12 * d**2 + 13 * d                  # 4d^2+4d attention, 8d^2+5d MLP, 4d LayerNorms


def block_flops(L, d):
    return 24 * L * d**2 + 4 * L**2 * d        # one multiply-add = 2 FLOPs


d, heads, L = 64, 4, 50
block = Block(d, heads)
with FlopCounterMode(display=False) as counter:
    block(torch.randn(1, L, d))
print("params: torch %d | formula %d" % (sum(p.numel() for p in block.parameters()), block_params(d)))
print("FLOPs:  torch %d | formula %d" % (counter.get_total_flops(), block_flops(L, d)))

# DiT Table 4: Gflops there are multiply-adds, i.e. half of block_flops.
DIT = {"S": (12, 384), "B": (12, 768), "L": (24, 1024), "XL": (28, 1152)}
TABLE4 = {("S", 2): (6.06, 33), ("B", 2): (23.01, 130), ("L", 2): (80.71, 458), ("XL", 2): (118.64, 675),
          ("XL", 4): (29.05, 675), ("XL", 8): (7.39, 676)}
print("DiT (latent 32x32): model/p  L  Gflops formula|paper  params(M) formula|paper  L^2 share")
for (name, p), (gflops, params) in TABLE4.items():
    N, d = DIT[name]
    L = (32 // p) ** 2
    macs = N * block_flops(L, d) / 2
    print("  %-2s/%d %4d   %7.2f | %7.2f   %6.1f | %d   %.3f"
          % (name, p, L, macs / 1e9, gflops, N * 18 * d**2 / 1e6, params, N * 2 * L**2 * d / macs))
N, d = DIT["XL"]
print("DiT-XL/2 at 512 px (L=1024): %.1f Gflops (paper 524.60)" % (N * block_flops(1024, d) / 2e9))
for L in (256, 1024, 4096, 16384):
    print("  L=%5d: quadratic share %.3f" % (L, 4 * L**2 * d / block_flops(L, d)))


# ---- §4 MMDiT joint attention -------------------------------------------------------------
class JointAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv_x, self.out_x = nn.Linear(d, 3 * d), nn.Linear(d, d)   # image weights
        self.qkv_c, self.out_c = nn.Linear(d, 3 * d), nn.Linear(d, d)   # text weights

    def forward(self, x, c):                                            # x: [B, Lx, d], c: [B, Lc, d]
        B, Lx, d = x.shape
        qkv = torch.cat([self.qkv_c(c), self.qkv_x(x)], dim=1)          # one sequence, Lc + Lx
        q, k, v = qkv.view(B, -1, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, d)
        return self.out_x(y[:, -Lx:]), self.out_c(y[:, :-Lx])


ja = JointAttention(64, 4)
yx, yc = ja(torch.randn(2, 16, 64), torch.randn(2, 5, 64))
print("joint attention:", tuple(yx.shape), tuple(yc.shape),
      "| params %d = 2 x (4d^2+4d) = %d" % (sum(p.numel() for p in ja.parameters()), 2 * (4 * 64**2 + 4 * 64)))
d = 64 * 38
print("SD3 depth 38: d = %d, 38 * 36 d^2 = %.2fe9 parameters" % (d, 38 * 36 * d**2 / 1e9))
Lx, Lc = 64 * 64, 154
print("  1024 px: Lx=%d, Lc=%d, FLOPs/step = %.0f G, quadratic share %.3f"
      % (Lx, Lc, 38 * block_flops(Lx + Lc, d) / 1e9, 4 * (Lx + Lc) ** 2 * d / block_flops(Lx + Lc, d)))
