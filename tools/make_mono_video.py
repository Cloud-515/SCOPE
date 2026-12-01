"""把参考视频转成灰度视频，用于“彩色依赖审计”。

注意：这不是黑白相机的真实成像。它只把 BGR 三通道压成同一个灰度值，
用来暴露现有代码里哪些判据依赖颜色；真实黑白相机还会多约 1 档灵敏度、
没有 Bayer 插值，边缘更锐。
"""
from __future__ import annotations

import os
import sys

import cv2

src = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "out/mono_test"
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(src)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"src={w}x{h} fps={fps:.2f} frames={total}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
full_path = os.path.join(out_dir, "ref_mono_full.mp4")
clip_path = os.path.join(out_dir, "ref_mono_20-30s.mp4")
full = cv2.VideoWriter(full_path, fourcc, fps, (w, h), isColor=True)
clip = cv2.VideoWriter(clip_path, fourcc, fps, (w, h), isColor=True)

i = 0
fps_t = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    full.write(bgr)
    t = i / fps
    if 20.0 <= t <= 30.0:
        clip.write(bgr)
    if i == int(round(26.4 * fps)):
        cv2.imwrite(os.path.join(out_dir, "frame_26.4_mono.png"), bgr)
    i += 1
    if i % 300 == 0:
        print(f"  {i}/{total}")
cap.release()
full.release()
clip.release()
print("wrote", full_path, os.path.getsize(full_path))
print("wrote", clip_path, os.path.getsize(clip_path))
