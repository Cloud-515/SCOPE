"""检查“垫片矩形可见性”：最大中性灰连通域的 bbox 占比。"""
import cv2
import numpy as np

path = "out/screw_diag/seq/patches_e1.2_s2.npz"
data = np.load(path)
times = data["times"]
E5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def pad_rect(p):
    S = p.shape[0]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    neutral = s < 70
    lvl = float(np.percentile(v[neutral], 35)) if neutral.any() else 0.0
    m = (neutral & (np.abs(v.astype(np.int16) - lvl) <= 20)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, E5)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return 0.0, 0.0, 0.0, lvl
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = (int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]),
                     int(stats[k, 3]), int(stats[k, 4]))
    return w / S, h / S, a / max(1, w * h), lvl


for ci in range(4):
    arr = data[f"c{ci}"]
    print(f"\n=== c{ci}")
    for t in [0.5, 1.5, 3.0, 4.5, 6.0, 7.5, 8.5, 9.5, 11.0, 13.0, 14.5, 16.0, 18.0]:
        k = int(np.argmin(np.abs(times - t)))
        wr, hr, fill, lvl = pad_rect(arr[k])
        print(f"  t={times[k]:5.2f} w={wr:.2f} h={hr:.2f} fill={fill:.2f} lvl={lvl:.0f}")
