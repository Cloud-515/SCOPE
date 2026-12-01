#!/usr/bin/env python
"""统计人工蒙版（机体）与板面像素的 HSV/Lab 分布，判断颜色 profile 可行性。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")


def load_mask(rel, fw, fh):
    p = os.path.join(OUT, rel)
    if not os.path.isfile(p):
        return None
    m = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.shape[1] != fw or m.shape[0] != fh:
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
    return m


meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
fw, fh = meta.get("frame_size") or [1920, 1080]
by_frame = {}
for cid, lab in labels.items():
    c = cands.get(cid, {})
    fr = int(c.get("frame", 0))
    m = load_mask(lab.get("mask", ""), fw, fh)
    if m is not None:
        by_frame.setdefault(fr, []).append(m)

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
print("frame  bodyHSV(med)  boardHSV(med)  bodyLab(med)  boardLab(med)")
for fr in sorted(by_frame):
    mask = np.zeros((fh, fw), np.uint8)
    for m in by_frame[fr]:
        mask = cv2.bitwise_or(mask, m)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, f = cap.read()
    if not ok:
        continue
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        continue
    bmask = mask > 0
    # 板面：蒙版最低点下方 10~90 px，x 范围与蒙版相同
    ymax = int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0 = min(fh - 1, ymax + 10)
    y1 = min(fh, ymax + 90)
    board = np.zeros((fh, fw), bool)
    board[y0:y1, x0:x1] = True
    board &= ~bmask
    if board.sum() < 100:
        continue
    bh = hsv[bmask]
    ph = hsv[board]
    bl = lab[bmask]
    pl = lab[board]
    print(f"{fr}  H{np.median(bh[:,0]):5.1f} S{np.median(bh[:,1]):5.1f} "
          f"V{np.median(bh[:,2]):5.1f}  |  "
          f"H{np.median(ph[:,0]):5.1f} S{np.median(ph[:,1]):5.1f} "
          f"V{np.median(ph[:,2]):5.1f}  |  "
          f"L{np.median(bl[:,0]):5.1f} a{np.median(bl[:,1]):5.1f} "
          f"b{np.median(bl[:,2]):5.1f}  |  "
          f"L{np.median(pl[:,0]):5.1f} a{np.median(pl[:,1]):5.1f} "
          f"b{np.median(pl[:,2]):5.1f}")
cap.release()
