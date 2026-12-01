"""从原始视频按给定时间点取四角大图（不做跟踪，粗对位即可看状态）。"""
import os
import sys

import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT = "out/screw_diag/shots"
TIMES = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                            "0,4,8,10,12,14,16,18,20,24,28,32,40,50,60,70,80,88".split(","))]
# CL01 四角 quad（参考帧 15s，原始像素）
QUADS = [
    ("左上", [[173.4, 325.2], [226.4, 325.2], [226.4, 378.2], [173.4, 378.2]]),
    ("右上", [[1668.6, 351.2], [1716.2, 345.9], [1736.3, 392.6], [1684.7, 393.9]]),
    ("左下", [[109.0, 526.0], [156.4, 529.4], [146.1, 574.4], [92.6, 572.9]]),
    ("右下", [[1798.4, 547.8], [1854.4, 547.8], [1854.4, 600.8], [1798.4, 600.8]]),
]

os.makedirs(OUT, exist_ok=True)
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
for t in TIMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok:
        print("skip", t)
        continue
    tiles = []
    for name, q in QUADS:
        q = np.asarray(q, np.float32)
        cx, cy = q.mean(axis=0)
        half = 62.0
        x0, y0 = int(cx - half), int(cy - half)
        crop = frame[max(0, y0):y0 + 124, max(0, x0):x0 + 124]
        crop = cv2.resize(crop, (248, 248), interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, f"{name}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2, cv2.LINE_AA)
        tiles.append(crop)
    img = np.hstack(tiles)
    cv2.putText(img, f"t={t:.0f}s", (8, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, f"t{int(t):03d}.png"), img)
    print("saved", t)
cap.release()
