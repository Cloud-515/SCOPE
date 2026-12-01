"""打印指定 x 处 y 方向的灰度数值表。"""
import sys

import cv2
import numpy as np

img = cv2.imread("frames/stable/plate_t26.4_s1.jpg")
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

spec = sys.argv[1]                      # x0,x1,y0,y1
x0, x1, y0, y1 = [int(v) for v in spec.split(",")]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 5
for x in range(x0, x1 + 1, max(1, (x1 - x0) // 4 or 1)):
    col = g[y0:y1, x - 5:x + 6].mean(axis=1)
    print(f"x={x}:")
    line = ""
    for i, v in enumerate(col):
        y = y0 + i
        if y % step:
            continue
        line += f"{y}:{v:.0f} "
        if len(line) > 100:
            print("   " + line)
            line = ""
    if line:
        print("   " + line)
