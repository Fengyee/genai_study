"""Code blocks of docs/book/17-video-diffusion.md and the numbers quoted next to them.

    .venv/bin/python scripts/figures/book17_snippets.py

CPU only, a few seconds, fixed seeds. Each section mirrors one code block of the chapter.
"""
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)


# ---- §3.2 factorized space-time attention: two reshapes ------------------------------------
class Attention(nn.Module):                                 # same layer as chapter 12
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):                                   # x: [batch, length, d]
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)).softmax(dim=-1)
        return self.out((attn @ v).transpose(1, 2).reshape(B, L, d))


def spatial_attn(h, attn):                                  # h: [B, C, F, H, W]
    B, C, F, H, W = h.shape
    t = h.permute(0, 2, 3, 4, 1).reshape(B * F, H * W, C)   # frames -> batch, length N = H W
    return attn(t).reshape(B, F, H, W, C).permute(0, 4, 1, 2, 3)


def temporal_attn(h, attn):
    B, C, F, H, W = h.shape
    t = h.permute(0, 3, 4, 2, 1).reshape(B * H * W, F, C)   # positions -> batch, length F
    return attn(t).reshape(B, H, W, F, C).permute(0, 4, 3, 1, 2)


def full_attn(h, attn):
    B, C, F, H, W = h.shape
    t = h.permute(0, 2, 3, 4, 1).reshape(B, F * H * W, C)   # one sequence of length F N
    return attn(t).reshape(B, F, H, W, C).permute(0, 4, 1, 2, 3)


def flops(fn, *args):
    with FlopCounterMode(display=False) as counter:
        fn(*args)
    return counter.get_total_flops()


B, d, F, H, W = 1, 64, 8, 6, 6
N, attn, h = H * W, Attention(d, 4), torch.randn(B, d, F, H, W)
proj = 8 * F * N * d**2                                     # Q, K, V, O projections, any layout
print("attention FLOPs, measured vs formula (F=%d, N=%d, d=%d)" % (F, N, d))
print("  full    :", flops(full_attn, h, attn), proj + 4 * (F * N) ** 2 * d)
print("  spatial :", flops(spatial_attn, h, attn), proj + 4 * F * N**2 * d)
print("  temporal:", flops(temporal_attn, h, attn), proj + 4 * N * F**2 * d)

# a frame permutation commutes with spatial attention but not with temporal attention + positions
perm = torch.randperm(F)
print("spatial attention commutes with frame shuffling:",
      torch.allclose(spatial_attn(h[:, :, perm], attn), spatial_attn(h, attn)[:, :, perm], atol=1e-5))
out = temporal_attn(spatial_attn(h, attn), attn)
h2 = h.clone(); h2[:, :, 0, 0, 0] += 1.0                    # perturb token (f=0, y=0, x=0)
delta = (temporal_attn(spatial_attn(h2, attn), attn) - out).abs().amax(dim=(0, 1)) > 1e-7
print("tokens reached from (f=0, y=0, x=0) after spatial -> temporal: %d of %d" % (delta.sum(), F * N))
delta = (spatial_attn(h2, attn) - spatial_attn(h, attn)).abs().amax(dim=(0, 1)) > 1e-7
print("tokens reached after spatial only: %d (= N)" % delta.sum())


# ---- §4.2 inflate: temporal layer with zero-initialised output projection -------------------
class TemporalLayer(nn.Module):
    def __init__(self, d, heads=4, zero_init=True):
        super().__init__()
        self.norm, self.attn = nn.LayerNorm(d), Attention(d, heads)
        if zero_init:
            nn.init.zeros_(self.attn.out.weight); nn.init.zeros_(self.attn.out.bias)

    def forward(self, h):                                   # h: [B, C, F, H, W]
        B, C, F, H, W = h.shape
        t = h.permute(0, 3, 4, 2, 1).reshape(B * H * W, F, C)
        t = self.attn(self.norm(t))                         # W_O = 0  ->  t = 0
        return h + t.reshape(B, H, W, F, C).permute(0, 4, 3, 1, 2)


image_layer = nn.Conv2d(d, d, 3, padding=1)                 # stands for a pretrained spatial layer


def video_forward(h, temporal):                             # image layer per frame, then temporal
    B, C, F, H, W = h.shape
    y = image_layer(h.transpose(1, 2).reshape(B * F, C, H, W))          # (B F) C H W
    return temporal(y.reshape(B, F, C, H, W).transpose(1, 2))


per_frame = torch.stack([image_layer(h[:, :, f]) for f in range(F)], dim=2)
for zero in (True, False):
    layer = TemporalLayer(d, zero_init=zero)
    y = video_forward(h, layer)
    y.pow(2).sum().backward()
    print("zero_init=%-5s max|video - per-frame image| = %.3f | grad W_O %.2f, grad W_QKV %.2f" % (
        zero, (y - per_frame).abs().max(), layer.attn.out.weight.grad.norm(), layer.attn.qkv.weight.grad.norm()))


# ---- §5.2 chunked temporal decoding: a 3-tap temporal convolution ---------------------------
def decode(x):                                              # y_f = x_{f-1}/4 + x_f/2 + x_{f+1}/4
    p = np.pad(np.asarray(x, dtype=np.float64), (1, 1))     # zero padding at both ends
    return (p[:-2] + 2 * p[1:-1] + p[2:]) / 4


def chunk_decode(x, size):
    return np.concatenate([decode(x[i:i + size]) for i in range(0, len(x), size)])


x = np.arange(1, 15, dtype=np.float64)
print("chunked - full decoding, chunk 7:", chunk_decode(x, 7) - decode(x))


# ---- §5.3 temporal latent length and token counts -------------------------------------------
def latent_frames(F, ct=4):
    return 1 + (F - 1) // ct                                # first frame kept, the rest ct -> 1


for F, Hh, Ww, cs, ct, patch in [(14, 576, 1024, 8, 1, 1), (49, 480, 720, 8, 4, 2)]:
    Fz = F if ct == 1 else latent_frames(F, ct)
    n = (Hh // cs // patch) * (Ww // cs // patch)
    print(f"{F}x{Hh}x{Ww}: latent frames {Fz}, tokens per frame {n}, total {Fz * n}, "
          f"full attention matrix {(Fz * n) ** 2:.3e} entries")
