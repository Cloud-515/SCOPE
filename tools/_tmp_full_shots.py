import os
import sys

import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT = "out/screw_diag/full"
TIMES = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else
                            "0,4,8,10,12,14,16,20,30,45,60,75,88".split(","))]
os.makedirs(OUT, exist_ok=True)
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
for t in TIMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok:
        continue
    small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.putText(small, f"t={t:.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, f"t{int(t):03d}.png"), small)
    print("saved", t)
cap.release()
