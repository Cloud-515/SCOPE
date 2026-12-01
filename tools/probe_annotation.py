"""探查标注图中红色像素的实际取值范围，用于确定红框阈值。"""
import sys

import cv2
import numpy as np

p = sys.argv[1]
img = cv2.imread(p)
print("尺寸", img.shape)
b, g, r = cv2.split(img)
# 找出“红明显强于绿蓝”的像素
d = r.astype(np.int16) - np.maximum(g, b).astype(np.int16)
print(f"R-max(G,B) 分布: max={d.max()} p99.9={np.percentile(d,99.9):.0f} "
      f"p99={np.percentile(d,99):.0f} p95={np.percentile(d,95):.0f}")
for th in (20, 40, 60, 80, 100):
    m = (d > th)
    print(f"  阈值 {th}: 像素数 {int(m.sum())} 占比 {m.mean()*100:.3f}%")
m = d > 60
ys, xs = np.where(m)
if len(xs):
    print(f"红色像素范围: x {xs.min()}~{xs.max()} y {ys.min()}~{ys.max()}")
    # 保存掩膜
    cv2.imwrite("frames/ann_red_mask.png", (m * 255).astype(np.uint8))
    # 采样若干红色像素的 BGR
    idx = np.linspace(0, len(xs) - 1, 8).astype(int)
    for i in idx:
        y, x = ys[i], xs[i]
        print(f"   样本 ({x},{y}) BGR={img[y,x]}")
