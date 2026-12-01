"""打印窄 y 带内的列灰度剖面（数值表），用于确定焊盘中心 x。"""
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
img = cv2.imread(PLATE)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
S = hsv[:, :, 1].astype(np.float32)

y0, y1, x0, x1 = [int(v) for v in sys.argv[1].split(",")]
step = int(sys.argv[2]) if len(sys.argv) > 2 else 5

band = gray[y0:y1, x0:x1]
sat = S[y0:y1, x0:x1]
# 焊盘像素：亮且低饱和
pad = ((band > 165) & (sat < 75)).astype(np.float32)
col_pad = pad.mean(axis=0)
col_gray = band.mean(axis=0)
col_pad = cv2.GaussianBlur(col_pad.reshape(1, -1), (11, 1), 0).ravel()
col_gray = cv2.GaussianBlur(col_gray.reshape(1, -1), (11, 1), 0).ravel()

print(f"y 带 [{y0},{y1}) x 从 {x0} 起, 步长 {step}")
print("   x    pad率   灰度")
for i in range(0, len(col_pad), step):
    bar = "#" * int(col_pad[i] * 40)
    print(f"{x0 + i:6d} {col_pad[i]:7.2f} {col_gray[i]:7.1f} {bar}")

# 谷值（焊盘之间的暗缝）
th = 0.5
valleys = []
i = 0
while i < len(col_pad):
    if col_pad[i] < th:
        j = i
        while j < len(col_pad) and col_pad[j] < th:
            j += 1
        seg = col_pad[i:j]
        valleys.append(x0 + i + int(np.argmin(seg)))
        i = j
    else:
        i += 1
print(f"\n谷值(暗缝)位置: {valleys}")
if len(valleys) > 1:
    print(f"谷间距: {list(np.diff(valleys))}")
