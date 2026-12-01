"""查看参考图里的金属连通域（调试右下有螺丝误判）。"""
import glob
import os

import cv2
import numpy as np

E3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
for path in sorted(glob.glob("视频内拧螺丝参考/*.png")):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)
    S = min(im.shape[:2])
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    pad = float(np.percentile(v[neutral], 35)) if neutral.any() else 0.0
    thr = max(110, pad + 30)
    metal = ((v > thr) & (s < 95)).astype(np.uint8)
    core = cv2.erode(metal, E3, 1)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(core, 8)
    print(f"\n{os.path.basename(path)} pad={pad:.0f} thr={thr:.0f} S={S}")
    for k in range(1, n):
        x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                         int(stats[k, 3]), int(stats[k, 4]))
        if a < 5:
            continue
        border = x <= 1 or y <= 1 or x + w >= im.shape[1] - 1 or y + h >= im.shape[0] - 1
        d = float(np.hypot(cent[k][0] - im.shape[1] / 2, cent[k][1] - im.shape[0] / 2))
        print(f"  a={a:4d} {w:2d}x{h:2d} fill={a / max(1, w * h):.2f} "
              f"d={d:5.1f} border={int(border)}")
