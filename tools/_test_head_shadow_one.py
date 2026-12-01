#!/usr/bin/env python
"""单帧检查 head_shadow 内部状态。"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.detectors import DustCoverageDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(72 * fps))
ok, frame = cap.read()
cap.release()
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
det = DustCoverageDetector(roi, tool_mode="head_shadow")
for k in range(4):
    det.update(frame, t=72.0 + k / 30.0, gray=gray, hsv=hsv, active=True,
               ref_bgr=frame, ref_hsv=hsv, ref_gray=gray, ref_scale=1.0)
    h = det.head
    print(f"k={k} head={h is not None} "
          f"info={getattr(h, 'last_info', '-')} "
          f"result={det.head_result is not None} "
          f"rect={det.head_tip_rect} conf={det.head_conf}")
    if det.head_result is not None:
        print("  best", det.head_result.best)
