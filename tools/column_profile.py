"""在指定 y 带内打印列投影数值，用于精确读取焊盘列间距与相位。"""
import sys

import cv2
import numpy as np

PLATE = "frames/stable/plate_t26.4_s1.jpg"
img = cv2.imread(PLATE)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
V, S = hsv[:, :, 2].astype(np.int16), hsv[:, :, 1].astype(np.int16)

bands = []
for a in sys.argv[1:]:
    y0, y1 = [int(v) for v in a.split(",")]
    bands.append((y0, y1))

for y0, y1 in bands:
    print(f"\n===== y 带 [{y0}, {y1}) =====")
    m = ((V[y0:y1] > 170) & (S[y0:y1] < 70)).astype(np.float32)
    col = m.mean(axis=0)
    col = cv2.GaussianBlur(col.reshape(1, -1), (25, 1), 0).ravel()
    # 压缩打印：每 10 px 取一个值，用字符表示
    chars = " .:-=+*#%@"
    line = ""
    for x in range(0, len(col), 10):
        v = col[x]
        line += chars[min(9, int(v * 12))]
    print("x起始 每字符=10px, 字符越靠后表示焊盘覆盖率越高")
    for start in range(0, len(col), 200):
        seg = line[start // 10:(start + 200) // 10]
        print(f"x={start:5d} |{seg}|")
    # 峰值检测
    th = 0.5 * col.max()
    peaks = []
    i = 0
    while i < len(col):
        if col[i] > th:
            j = i
            while j < len(col) and col[j] > th:
                j += 1
            seg = col[i:j]
            peaks.append(i + int(np.argmax(seg)))
            i = j
        else:
            i += 1
    if len(peaks) > 1:
        d = np.diff(peaks)
        print(f"峰数={len(peaks)} 峰位={peaks}")
        print(f"间距={list(d)}  中位间距={np.median(d):.1f}")
    else:
        print(f"峰数={len(peaks)} 峰位={peaks}")
