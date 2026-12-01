"""检查“垫片可见性”指标：中性且接近垫片亮度的像素占比。"""
import sys

import cv2
import numpy as np

path = "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]


def pad_frac(p):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 95
    lvl = float(np.percentile(v[neutral], 35)) if neutral.any() else 0.0
    pad_like = neutral & (np.abs(v.astype(np.int16) - lvl) < 22)
    return float(pad_like.mean()), lvl, float(neutral.mean())


for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci}")
    for t in [0.5, 1.5, 3.0, 4.5, 6.0, 7.5, 8.5, 9.5, 11.0, 13.0, 14.5, 16.0, 18.0]:
        k = int(np.argmin(np.abs(times - t)))
        pf, lvl, nf = pad_frac(arr[k])
        print(f"  t={times[k]:5.2f} pad_frac={pf:.2f} level={lvl:.0f} neutral={nf:.2f}")
