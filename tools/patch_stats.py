"""打印指定矩形区域的灰度/HSV 统计，用于确定阈值。"""
import sys

import cv2
import numpy as np

src = sys.argv[1]
rects = sys.argv[2:]  # 形如 x,y,w,h 的多个区域
img = cv2.imread(src)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
b, g, r = cv2.split(img)

for spec in rects:
    x, y, w, h = [int(v) for v in spec.split(",")]
    gy = gray[y:y + h, x:x + w]
    vv = hsv[y:y + h, x:x + w, 2]
    ss = hsv[y:y + h, x:x + w, 1]
    hh = hsv[y:y + h, x:x + w, 0]
    bb = b[y:y + h, x:x + w]
    gg = g[y:y + h, x:x + w]
    rr = r[y:y + h, x:x + w]
    print(f"区域({x},{y},{w},{h}):")
    print(f"  gray: mean={gy.mean():6.1f} p10={np.percentile(gy,10):6.1f} "
          f"p50={np.percentile(gy,50):6.1f} p90={np.percentile(gy,90):6.1f} max={gy.max():4d}")
    print(f"  HSV : H_med={np.median(hh):5.1f} S: p10={np.percentile(ss,10):5.1f} "
          f"p50={np.percentile(ss,50):5.1f} p90={np.percentile(ss,90):5.1f} "
          f"V: p10={np.percentile(vv,10):5.1f} p50={np.percentile(vv,50):5.1f} p90={np.percentile(vv,90):5.1f}")
    print(f"  BGR均值: B={bb.mean():6.1f} G={gg.mean():6.1f} R={rr.mean():6.1f}")
