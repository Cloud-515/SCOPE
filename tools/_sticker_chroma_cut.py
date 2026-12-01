# -*- coding: utf-8 -*-
"""量远带假块（FPC 金带高光）与真贴纸的色差/饱和度差异，定 chroma_max / s_max。"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.roi import PlaneHomography  # noqa: E402

OUT = os.path.join(ROOT, "out", "_probe_sticker")
cal = json.load(io.open(os.path.join(ROOT, "config", "calib", "CL01.json"), encoding="utf-8"))
groups = {g["name"]: g for g in cal["groups"]}
ph = PlaneHomography(groups["main_board"]["rois"][0]["quad"], cal["rectified_size"])

cap = cv2.VideoCapture(os.path.join(tempfile.gettempdir(), "scope_ref.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
for t in (12.0, 15.0, 20.0, 30.0, 45.0, 60.0):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, frame = cap.read()
    if not ok:
        continue
    rect = cv2.warpPerspective(frame, ph.H_board, ph.rect_size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    H, W = rect.shape[:2]
    print("\n== t=%.0f" % t)
    for e in groups["long_edges"]["rois"]:
        poly = cv2.perspectiveTransform(np.array(e["quad"], np.float32).reshape(-1, 1, 2),
                                        ph.H_board).reshape(-1, 2)
        x0, y0 = np.floor(poly.min(0)).astype(int)
        x1, y1 = np.ceil(poly.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        crop = rect[y0:y1, x0:x1]
        pm = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(pm, [np.int32(np.round(poly - [x0, y0]))], 255)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        b, g, r = [crop[:, :, i].astype(np.int16) for i in range(3)]
        ch = np.minimum(g, r) - b
        yl = cv2.inRange(hsv, (24, 55, 140), (38, 210, 255))
        yl[(ch < 40)] = 0
        yl &= pm
        yl = cv2.morphologyEx(yl, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        yl = cv2.morphologyEx(yl, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(yl, 8)
        for j in range(1, n):
            bx, by, bw, bh, a = [int(v) for v in st[j]]
            if a < 400 or min(bw, bh) < 12 or max(bw, bh) > 150 or a / (bw * bh) < 0.35:
                continue
            m = (lab == j)
            c = ch[m].astype(float)
            s = hsv[:, :, 1][m].astype(float)
            v = hsv[:, :, 2][m].astype(float)
            print("  %s 块 area=%5d box=%s chroma p25/50/75=%s  S p25/50/75=%s  V p50=%s"
                  % (e["name"], a, (bx, by, bw, bh),
                     np.percentile(c, [25, 50, 75]).round(0),
                     np.percentile(s, [25, 50, 75]).round(0),
                     round(float(np.percentile(v, 50)), 0)))
cap.release()

# 真贴纸（用户图）
src = cv2.imread(os.path.join(OUT, "user_0.png"))
hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
b, g, r = [src[:, :, i].astype(np.int16) for i in range(3)]
ch = np.minimum(g, r) - b
m = (cv2.inRange(hsv, (24, 55, 140), (38, 210, 255)) > 0) & (ch >= 40)
print("\n真贴纸 user_0: chroma p5/50/95=%s  S p5/50/95=%s"
      % (np.percentile(ch[m], [5, 50, 95]).round(0),
         np.percentile(hsv[:, :, 1][m], [5, 50, 95]).round(0)))
src = cv2.imread(os.path.join(OUT, "user_2.png"))
hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
b, g, r = [src[:, :, i].astype(np.int16) for i in range(3)]
ch = np.minimum(g, r) - b
m = (cv2.inRange(hsv, (24, 55, 140), (38, 210, 255)) > 0) & (ch >= 40)
print("真贴纸 user_2: chroma p5/50/95=%s  S p5/50/95=%s"
      % (np.percentile(ch[m], [5, 50, 95]).round(0),
         np.percentile(hsv[:, :, 1][m], [5, 50, 95]).round(0)))
