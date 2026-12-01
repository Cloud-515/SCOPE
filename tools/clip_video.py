"""截取一段视频并可选缩放/转码（不重新识别）。"""
import os
import sys

import cv2

src = sys.argv[1]
dst = sys.argv[2]
start = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
out_w = int(sys.argv[5]) if len(sys.argv) > 5 else 0
out_h = int(sys.argv[6]) if len(sys.argv) > 6 else 0

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    raise SystemExit(f"无法打开 {src}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if out_w <= 0 or out_h <= 0:
    out_w, out_h = w, h
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)))
writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
n = 0
while n < int(round(seconds * fps)):
    ok, frame = cap.read()
    if not ok:
        break
    if (out_w, out_h) != (w, h):
        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
    writer.write(frame)
    n += 1
cap.release()
writer.release()
print("frames", n, "size", os.path.getsize(dst))
