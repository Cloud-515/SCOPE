"""用“亮且低饱和”掩膜统计各列 x 处的焊盘纵向范围（排除黄色 FPC 条干扰）。"""
import sys

import cv2
import numpy as np

img = cv2.imread("frames/stable/plate_t26.4_s1.jpg")
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
S = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
pad = ((g > 160) & (S < 80)).astype(np.float32)

xs = [int(v) for v in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                       ["290", "422", "553", "684", "811", "935", "1058", "1179", "1299", "1418", "1536", "1652"])]
y0, y1 = 280, 800
print("x     焊盘纵向亮区(y范围, 长度>=20)")
for x in xs:
    col = pad[y0:y1, x - 3:x + 4].mean(axis=1)
    marks = []
    on = False
    for i, v in enumerate(col):
        y = y0 + i
        if v > 0.6 and not on:
            on, st = True, y
        elif v <= 0.6 and on:
            on = False
            if y - st >= 20:
                marks.append((st, y))
    if on and (y1 - st) >= 20:
        marks.append((st, y1))
    print(f"{x:5d} {marks}")
