"""检查亮金属面积占比（V>190,S<60）随时间的分布。"""
import cv2
import numpy as np

path = "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci}  (t: hi_frac)")
    line = []
    for k, t in enumerate(times):
        if k % 15:
            continue
        p = arr[k]
        hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
        v, s = hsv[:, :, 2], hsv[:, :, 1]
        hi = float(((v > 190) & (s < 60)).mean())
        line.append(f"{t:.0f}:{hi:.2f}")
    print("  " + " ".join(line))
