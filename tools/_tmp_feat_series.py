"""在提取的角块序列上比较候选特征的可分性。"""
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
print("frames", len(times), "times", times[0], times[-1])


def features(p: np.ndarray):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    c0, c1 = int(S * 0.20), int(S * 0.80)
    vv = v[c0:c1, c0:c1]
    ss = s[c0:c1, c0:c1]
    bright = ((vv > 150) & (ss < 80)).astype(np.uint8)
    core = cv2.erode(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    core_r = float(core.mean())
    bright_r = float(bright.mean())
    vstd = float(vv.std())
    # 最大连通域
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    area = 0
    min_side = 0
    fill = 0.0
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw, bh = int(stats[k, 2]), int(stats[k, 3])
        min_side = min(bw, bh)
        fill = area / max(1, bw * bh)
    # 中心区域最亮/最暗
    vmax = float(vv.max())
    vmed = float(np.median(vv))
    return bright_r, core_r, area, min_side, fill, vstd, vmax - vmed, vmed


for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci} (t, bright, core, area, minSide, fill, vstd, span, vmed)")
    last = -1.0
    for k, t in enumerate(times):
        if t - last < 0.25:
            continue
        last = t
        f = features(arr[k])
        print(f"{t:5.2f} " + " ".join(
            f"{x:7.3f}" if isinstance(x, float) else f"{x:7d}" for x in f))
