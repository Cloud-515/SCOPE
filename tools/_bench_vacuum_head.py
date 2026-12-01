#!/usr/bin/env python
"""测 VacuumHeadDetector 单帧开销（全分辨率 / 半分辨率）。"""
from __future__ import annotations

import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402


def bench(scale: float, n: int = 120) -> None:
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(70 * fps))
    det = VacuumHeadDetector(input_scale=scale)
    times = []
    frames = 0
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t = (int(70 * fps) + i) / fps
        t0 = time.perf_counter()
        det.detect(frame, hsv, gray, t=t)
        times.append((time.perf_counter() - t0) * 1000.0)
        frames += 1
    cap.release()
    times.sort()
    if times:
        print(f"scale={scale:.2f} {frame.shape[1]}x{frame.shape[0]} "
              f"frames={frames} mean={sum(times)/len(times):.2f}ms "
              f"p50={times[len(times)//2]:.2f}ms "
              f"p95={times[int(len(times)*0.95)]:.2f}ms "
              f"max={times[-1]:.2f}ms")


if __name__ == "__main__":
    bench(1.0, 90)
    bench(0.5, 120)
