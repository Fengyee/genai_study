"""Shared plotting style and camera helpers for the figures of chapter 22."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "WenQuanYi Zen Hei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

BLUE, ORANGE, GREEN, PURPLE, GRAY = "#1f5f99", "#da6a18", "#2a9d5c", "#8e44ad", "#8a8a8a"
DPI = 160


def look_at(elev_deg, azim_deg, radius):
    """Camera looking at the origin. Returns R (rows: right, down, forward) and centre o."""
    e, a = np.deg2rad([elev_deg, azim_deg])
    o = radius * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    forward = -o / np.linalg.norm(o)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward]), o


def pixel_rays(R, o, n, focal):
    """Unit ray directions of an n x n grid; focal is in units of the image width."""
    c = (np.arange(n) + 0.5) / n - 0.5
    px, py = np.meshgrid(c, c)                       # image coordinates in [-0.5, 0.5]
    d = np.stack([px / focal, py / focal, np.ones_like(px)], -1) @ R
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.broadcast_to(o, d.shape), d


def pluecker(o, d):
    return np.concatenate([d, np.cross(o, d)], -1)


def line_distance(p, q):
    """Distance between two lines from the reciprocal product of their Pluecker vectors."""
    num = np.abs((p[..., :3] * q[..., 3:]).sum(-1) + (p[..., 3:] * q[..., :3]).sum(-1))
    return num / np.linalg.norm(np.cross(p[..., :3], q[..., :3]), axis=-1)


def project(X, R, o, focal):
    Xc = (X - o) @ R.T
    return focal * Xc[..., :2] / Xc[..., 2:]
