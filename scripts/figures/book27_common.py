"""Shared style and statistics constants for the chapter 27 figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for _font in Path("/usr/share/fonts/opentype/noto").glob("NotoSansCJK-*.ttc"):   # Linux: not always in the font cache
    if _font.stem.split("-")[1] in ("Regular", "Bold"):
        font_manager.fontManager.addfont(str(_font))
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "PingFang SC", "Heiti SC",
                                   "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATA, NOISE, ACCENT, GREY, GREEN = "#1f5f99", "#da6a18", "#b3261e", "#8a8a8a", "#2e7d32"
DPI = 160
# Two-sided 95% Student t quantiles by degrees of freedom.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 14: 2.145, 18: 2.101, 19: 2.093}
