"""全帧亮银占比随时间（判断“工件已在工位”是否可分）。"""
import cv2
import numpy as np

cap = cv2.VideoCapture("参考视频.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("fps", fps, "total", total)
for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 70, 80, 88]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, f = cap.read()
    if not ok:
        continue
    small = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    hi = float(((v > 200) & (s < 45)).mean())
    mid = float(((v > 150) & (s < 80)).mean())
    print(f"t={t:3d} hi={hi:.3f} mid={mid:.3f}")
cap.release()
