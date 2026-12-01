"""分别用背景区/板面区做相位相关，判断 15->18s 是板动还是相机动。"""
from __future__ import annotations

import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 15 * 30)
ok, a = cap.read()
cap.set(cv2.CAP_PROP_POS_FRAMES, 18 * 30)
ok2, b = cap.read()
cap.release()
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
regions = {
    "背景绿箱": (0, 40, 260, 380),
    "背景地面": (700, 0, 1400, 170),
    "板面中下": (300, 520, 1400, 700),
    "板面右侧": (1300, 350, 1800, 650),
}
for name, (x0, y0, x1, y1) in regions.items():
    ra = ga[y0:y1, x0:x1]
    rb = gb[y0:y1, x0:x1]
    (dx, dy), resp = cv2.phaseCorrelate(
        ra, rb, cv2.createHanningWindow((ra.shape[1], ra.shape[0]), cv2.CV_32F))
    print(f"{name:8s} shift=({dx:+.1f},{dy:+.1f}) resp={resp:.3f}")
