"""像素当量 vs 视场：说明 5/8MP 只有在窄视场下才有意义。"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

fov = np.linspace(200, 1200, 501)
curves = [
    (1920, "1080p 1920px", "#8a8a8a"),
    (2448, "5MP 2448px", "#1f77b4"),
    (4096, "8MP 4096px", "#d62728"),
]

fig, ax = plt.subplots(figsize=(13, 7.2), dpi=140)
for width, label, color in curves:
    ax.plot(fov, width / fov, label=label, color=color, linewidth=2.4)

ax.axhline(5.0, color="#2ca02c", linestyle="--", linewidth=1.4)
ax.axhline(6.0, color="#2ca02c", linestyle=":", linewidth=1.2)
ax.text(1180, 5.12, "P1 下限 5 px/mm", color="#2ca02c", ha="right", fontsize=11)
ax.text(1180, 6.12, "建议 6 px/mm", color="#2ca02c", ha="right", fontsize=11)

# 5 px/mm 对应的最大 FOV
for width, label, color in curves:
    x = width / 5.0
    if 200 <= x <= 1200:
        ax.plot([x], [5.0], "o", color=color, markersize=7)
        ax.annotate(f"{x:.0f}mm", (x, 5.0), textcoords="offset points",
                    xytext=(6, -18), fontsize=10, color=color)

# 参考视频全景：约 1.7m 宽
ax.axvspan(1600, 1750, color="#ffd8a8", alpha=0.35)
ax.annotate("参考视频整包约 1.7m 宽\n1080p≈1.1px/mm，8MP≈2.4px/mm\n仍远低于 P1",
            xy=(1700, 1.1), xytext=(880, 2.4), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="#b35c00"), color="#8a4b00")

ax.set_xlim(200, 1750)
ax.set_ylim(0, 12)
ax.set_xlabel("水平视场 FOV（mm）", fontsize=12)
ax.set_ylabel("像素当量（px/mm）", fontsize=12)
ax.set_title("像素当量 vs 视场：相机 MP 只是分子，FOV 才是分母", fontsize=15)
ax.grid(True, alpha=0.25)
ax.legend(loc="upper right", fontsize=11)
fig.tight_layout()

out = os.path.join("out", "_camera_compare", "fov_vs_pxmm.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print("wrote", out)
