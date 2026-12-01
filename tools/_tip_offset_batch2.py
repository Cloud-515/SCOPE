#!/usr/bin/env python
"""看真接触点相对检测器 head/tube 框的偏移，找尖端修正规则。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")


def load_mask(rel, fw, fh):
    if not rel:
        return None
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
# frame tips / masks
by_frame = {}
for cid, lab in labels.items():
    c = cands.get(cid, {})
    fr = int(c.get("frame", 0))
    e = by_frame.setdefault(fr, {"masks": [], "tips": []})
    m = load_mask(lab.get("mask", ""), fw, fh)
    if m is not None:
        e["masks"].append(m)
    if lab.get("tip_label"):
        e["tips"].append(lab["tip_label"])
truth = {}
for fr, e in by_frame.items():
    tip = None
    if e["tips"]:
        tip = (float(np.median([p[0] for p in e["tips"]])),
               float(np.median([p[1] for p in e["tips"]])))
    mask = None
    if e["masks"]:
        mask = np.zeros((fh, fw), np.uint8)
        for m in e["masks"]:
            mask = cv2.bitwise_or(mask, m)
    truth[fr] = (mask, tip)

print("id frame covMask trueTip detTip headBox tubeTip "
      "relHeadX relHeadY dx dy")
for cid, c in sorted(cands.items(), key=lambda kv: int(kv[0])):
    fr = int(c.get("frame", 0))
    mask, tip = truth.get(fr, (None, None))
    if mask is None or tip is None or not c.get("tip"):
        continue
    b = c.get("bbox")
    x, y, w, h = [int(round(float(v))) for v in b]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + w), min(fh, y + h)
    sub = mask[y0:y1, x0:x1] > 0
    ma = float((mask > 0).sum())
    cov = float(sub.sum()) / max(1.0, ma)
    if cov < 0.4:
        continue
    hb = c.get("head_bbox")
    tb = c.get("tube_tip")
    if hb:
        hx, hy, hw, hh = [float(v) for v in hb]
        rx = (tip[0] - hx) / max(1.0, hw)
        ry = (tip[1] - hy) / max(1.0, hh)
        hs = f"({hx:.0f},{hy:.0f},{hw:.0f},{hh:.0f})"
    else:
        rx = ry = float("nan")
        hs = "-"
    dt = c.get("tip")
    dx = tip[0] - dt[0]
    dy = tip[1] - dt[1]
    print(f"{cid:>2} {fr} cov={cov:.2f} true=({tip[0]:.0f},{tip[1]:.0f}) "
          f"det=({dt[0]:.0f},{dt[1]:.0f}) head={hs} tube={tb} "
          f"relHead=({rx:.2f},{ry:.2f}) d=({dx:+.0f},{dy:+.0f})")
