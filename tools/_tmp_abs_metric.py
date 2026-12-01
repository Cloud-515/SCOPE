"""候选绝对判据：金属亮核（腐蚀后）大小 + 垫片可见性，逐帧打印。"""
import sys

import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
E = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def measure(p: np.ndarray):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    c0, c1 = int(S * 0.14), int(S * 0.86)
    vc, sc = v[c0:c1, c0:c1], s[c0:c1, c0:c1]
    # 中心环（避开螺丝头）：半径 0.28~0.45
    yy, xx = np.mgrid[0:S, 0:S]
    r = np.hypot(xx - S / 2.0, yy - S / 2.0) / (S / 2.0)
    ring = (r > 0.30) & (r < 0.46)
    ring_med = float(np.median(v[ring]))
    # 垫片可见性：灰度中等、低饱和
    gray = (sc < 70) & (vc > 70) & (vc < 205)
    gray_core = cv2.erode(gray.astype(np.uint8), E, iterations=2)
    gray_frac = float(gray.mean())
    gray_core_frac = float(gray_core.mean())
    # 金属亮核
    thr = max(120.0, ring_med + 26.0)
    metal = ((vc > thr) & (sc < 90)).astype(np.uint8)
    # 去掉接触边界的连通域
    core = cv2.erode(metal, E, iterations=1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    best = (0, 0, 0, 0.0)
    H, W = core.shape
    for k in range(1, n):
        x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                         int(stats[k, 3]), int(stats[k, 4]))
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        if a > best[0]:
            fill = a / max(1, w * h)
            best = (a, min(w, h), max(w, h), fill)
    return ring_med, gray_frac, gray_core_frac, best


for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci} t ring gray grayCore | area minSide fill")
    last = -1.0
    for k, t in enumerate(times):
        if t - last < 0.25:
            continue
        last = t
        ring, gf, gcf, (a, mn, mx, fill) = measure(arr[k])
        print(f"{t:5.2f} {ring:6.1f} {gf:5.2f} {gcf:5.2f} | {a:5d} {mn:3d} {fill:4.2f}")
