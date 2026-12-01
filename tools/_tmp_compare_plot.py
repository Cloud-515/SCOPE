"""生成优化前后对照时间线（0~20s，四角状态）。"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

for cand in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
             "C:/Windows/Fonts/simsun.ttc"):
    try:
        font_manager.FontProperties(fname=cand)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=cand).get_name()]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

NAMES = ["左上螺丝", "右上螺丝", "左下螺丝", "右下螺丝"]


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    t = np.array([float(r["t"]) for r in rows])
    st = []
    for n in NAMES:
        code = []
        for r in rows:
            if r[n + "_removed"] == "1":
                code.append(2)
            elif r[n + "_present"] == "1":
                code.append(1)
            else:
                code.append(0)
        st.append(np.array(code))
    return t, st


def draw(ax, t, states, title):
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#f4a3a3", "#7bc96f"])
    states = states[::-1]                    # 左上放最上面
    for i, s in enumerate(states):
        seg = s[None, :]
        ax.imshow(seg, aspect="auto", cmap=cmap, vmin=0, vmax=2,
                  extent=[t[0], t[-1], i, i + 1], interpolation="nearest")
    ax.set_yticks([i + 0.5 for i in range(4)])
    ax.set_yticklabels([n[:2] for n in NAMES[::-1]])
    ax.set_ylim(0, 4)
    ax.set_xlim(0, 20)
    ax.set_xlabel("视频时间 (s)")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", color="#bbbbbb", linestyle=":", linewidth=0.5)


fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
t0, s0 = load("out/screw_diag/corners_probe.csv")
draw(axes[0], t0, s0, "优化前：四个角的状态（0~20s）—— 已拆的角判不出、没拆的角提前误报")
t1, s1 = load("out/screw_diag/corners_final.csv")
draw(axes[1], t1, s1, "优化后：四个角的状态（0~20s）—— 8.9/9.0s 判出早已拆除的两个角，13.9/14.4s 判出正在拆的两个角")
handles = [Patch(color="#d9d9d9", label="未判定/遮挡"),
           Patch(color="#f4a3a3", label="有螺丝"),
           Patch(color="#7bc96f", label="已拆(锁定)")]
axes[0].legend(handles=handles, loc="upper right", fontsize=8, ncol=3, framealpha=0.9)
fig.tight_layout()
fig.savefig("out/screw_diag/compare_before_after.png", dpi=140)
print("saved out/screw_diag/compare_before_after.png")
