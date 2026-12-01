#!/usr/bin/env python
"""原型：右侧边缘灰色管身兜底（不依赖黄胶带）。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402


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
masks = {}
for fr, ms in by_frame.items():
    u = np.zeros((fh, fw), np.uint8)
    for m in ms:
        u = cv2.bitwise_or(u, m)
    masks[fr] = u

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
det = VacuumHeadDetector()
for fr in (2295, 2385, 2415):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, f = cap.read()
    if not ok:
        continue
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hands = det._hand_blobs(f, hsv)
    grey = ((S <= 65) & (V >= 65) & (V <= 190)).astype(np.uint8) * 255
    grey = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(grey, 8)
    mask = masks.get(fr)
    ma = float((mask > 0).sum()) if mask is not None else 0
    print(f"\nframe {fr} hands={len(hands)} comps={n - 1}")
    mb = None
    if mask is not None:
        ys, xs = np.nonzero(mask)
        if len(xs):
            mb = (int(xs.min()), int(ys.min()),
                  int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    print(f"  true mask bbox={mb}")
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(stats[i, 0]), int(stats[i, 1]),
                      int(stats[i, 2]), int(stats[i, 3]))
        if mb is not None:
            ix0 = max(x, mb[0])
            iy0 = max(y, mb[1])
            ix1 = min(x + w, mb[0] + mb[2])
            iy1 = min(y + h, mb[1] + mb[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
        else:
            continue
        dmin = min([float(np.hypot(cent[i][0] - hx, cent[i][1] - hy))
                    for hx, hy, _a in hands], default=9999)
        comp = lab == i
        ys, xs = np.nonzero(comp)
        ymax = int(ys.max())
        band = max(2, int(0.05 * (ys.max() - ys.min() + 1)))
        sel = ys >= ymax - band
        tip = (float(np.median(xs[sel])), float(ymax))
        print(f"  near-true i={i} area={area} box=({x},{y},{w},{h}) "
              f"dhand={dmin:.0f} tip=({tip[0]:.0f},{tip[1]:.0f})")
        continue
cap.release()
