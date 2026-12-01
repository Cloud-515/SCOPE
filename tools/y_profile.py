"""打印若干 x 处的纵向灰度剖面，精确定位焊盘的上下边界。"""
import cv2
import numpy as np

img = cv2.imread("frames/stable/plate_t26.4_s1.jpg")
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

for x in (290, 420, 553, 684, 811, 1058, 1299, 1536):
    col = g[280:800, x - 6:x + 7].mean(axis=1)
    marks = []
    bright = False
    for i, v in enumerate(col):
        y = 280 + i
        if v > 150 and not bright:
            bright = True
            start = y
        elif v <= 150 and bright:
            bright = False
            if y - start >= 15:
                marks.append((start, y))
    if bright:
        marks.append((start, 800))
    print(f"x={x:5d} 亮区(y)={marks}")
