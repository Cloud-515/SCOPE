"""把结果视频缩到 720p（只转码，不重新识别）。"""
import os
import sys

import cv2

src = sys.argv[1] if len(sys.argv) > 1 else "out/mono_test/ref_mono_result_full.mp4"
dst = sys.argv[2] if len(sys.argv) > 2 else "out/mono_test/ref_mono_result_720p.mp4"
out_w = int(sys.argv[3]) if len(sys.argv) > 3 else 1280
out_h = int(sys.argv[4]) if len(sys.argv) > 4 else 720

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    raise SystemExit(f"无法打开 {src}")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (out_w, out_h))
if not writer.isOpened():
    raise SystemExit(f"无法创建 {dst}")
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    writer.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
    n += 1
    if n % 300 == 0:
        print(n)
cap.release()
writer.release()
print("frames", n, "size", os.path.getsize(dst))
