"""检查“螺丝头下方阴影”特征（用于区分螺丝与刮痕）。"""
import glob
import os

import cv2
import numpy as np

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def comps(p):
    h, w = p.shape[:2]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    pad = float(np.percentile(v[neutral], 35)) if neutral.any() else 0.0
    thr = max(110, pad + 30)
    metal = ((v > thr) & (s < 95)).astype(np.uint8)
    core = cv2.erode(metal, E3, 1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                           int(stats[k, 3]), int(stats[k, 4]))
        if a < 6 or x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        if a > 0.30 * w * h or max(bw, bh) > 0.75 * min(w, h):
            continue
        y0 = min(h - 1, y + bh)
        y1 = min(h, y0 + max(3, int(bh * 0.8)))
        band = v[y0:y1, x:x + bw]
        dark = float((band < pad - 45).mean()) if band.size else 0.0
        d = float(np.hypot(cent[k][0] - w / 2, cent[k][1] - h / 2))
        out.append((d, a, min(bw, bh), max(bw, bh), dark))
    return out


print("### refs")
for path in sorted(glob.glob("视频内拧螺丝参考/*.png")):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    cs = comps(im)
    cs.sort(key=lambda z: z[0])
    name = os.path.basename(path)
    if cs:
        d, a, mn, mx, dark = cs[0]
        print(f"{name:14s} d={d:5.1f} a={a:4d} {mn:2d}x{mx:3d} shadow={dark:.2f}")
    else:
        print(f"{name:14s} none")

print("\n### seq")
data = np.load("out/screw_diag/seq/patches_e1.2_s2.npz")
times = data["times"]
for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"c{ci}: ", end="")
    for t in [1.5, 8.5, 9.5, 11.5, 13.9, 14.5, 16.0, 18.0]:
        k = int(np.argmin(np.abs(times - t)))
        cs = comps(arr[k])
        cs.sort(key=lambda z: z[0])
        if cs:
            d, a, mn, mx, dark = cs[0]
            print(f"[{times[k]:.1f} a{a} {mn}x{mx} sh{dark:.2f}]", end=" ")
        else:
            print(f"[{times[k]:.1f} none]", end=" ")
    print()
