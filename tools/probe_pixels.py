"""在标注图上按给定位置采样颜色，用于调整框线阈值。"""
import sys

import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
pts = [tuple(int(v) for v in p.split(",")) for p in sys.argv[2:]]
print(f"图像 {img.shape[1]}x{img.shape[0]}")
for x, y in pts:
    patch = img[max(0, y - 30):y + 30, max(0, x - 30):x + 30]
    b, g, r = patch[:, :, 0].astype(np.int16), patch[:, :, 1].astype(np.int16), patch[:, :, 2].astype(np.int16)
    d = r - b
    print(f"({x},{y}) 邻域60x60: R-b 最大={d.max()} 均值={d.mean():.0f}  "
          f"其中>40 的比例={(d > 40).mean() * 100:.1f}%  R最大={r.max()} "
          f"中心像素 BGR={img[y, x].tolist()}")
