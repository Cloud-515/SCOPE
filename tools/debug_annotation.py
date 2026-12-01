"""调试：打印标注图中标注框候选轮廓的尺寸分布。"""
import sys

import cv2
import numpy as np

p = sys.argv[1]
ann = cv2.imread(p)
b, g, r = cv2.split(ann.astype(np.int16))
for name, mask in {
    "rb>60,R>140": ((r - b) > 60) & (r > 140) & (b < 120),
    "rb>40,R>120": ((r - b) > 40) & (r > 120),
    "R-maxBG>40": (r - np.maximum(g, b).astype(np.int16)) > 40,
}.items():
    m = (mask.astype(np.uint8)) * 255
    m2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sizes = sorted(((cv2.boundingRect(c)[2], cv2.boundingRect(c)[3], int(cv2.contourArea(c)))
                    for c in cnts), key=lambda s: -s[0] * s[1])[:30]
    print(f"\n[{name}] 掩膜占比 {mask.mean()*100:.2f}%  轮廓数 {len(cnts)}")
    print("  尺寸(w,h,area) 前 30:", sizes)
