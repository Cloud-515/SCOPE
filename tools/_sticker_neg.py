# -*- coding: utf-8 -*-
"""在两长边带里跑“淡黄贴纸”掩膜，看参考视频（贴纸已撕）上的虚警底噪。"""
from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.roi import RoiConfig  # noqa: E402

roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
rects = [e.rect_in(roi.H_board) for e in roi.long_edges]
cap = cv2.VideoCapture(os.path.join(tempfile.gettempdir(), "scope_ref.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

LO = np.array([24, 55, 145])
HI = np.array([38, 180, 255])

print("bands", rects)
tot = 0
rows = []
for t in [10, 12, 14, 16, 20, 24, 26.4, 30, 35, 40, 45, 50, 55, 60, 66, 70, 75, 80]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    if not ok:
        continue
    rect = cv2.warpPerspective(frame, roi.H_board, roi.rect_size,
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    line = []
    for i, (x, y, w, h) in enumerate(rects):
        # 带内 + 上下各扩 30px（贴纸会跨在台阶上）
        y0, y1 = max(0, y - 30), min(rect.shape[0], y + h + 30)
        band = hsv[y0:y1, x:x + w]
        mask = cv2.inRange(band, LO, HI)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        blobs = [(int(a), tuple(int(v) for v in box)) for a, box in
                 ((stats[j][4], stats[j][:4]) for j in range(1, n)) if a >= 250]
        blobs.sort(reverse=True)
        tot += len(blobs)
        line.append("E%d:%d%s" % (i, len(blobs), (" " + str(blobs[:2])) if blobs else ""))
    rows.append((t, " | ".join(line)))
cap.release()
for t, s in rows:
    print("t=%5.1f  %s" % (t, s))
print("total blobs(>=250px) =", tot)
