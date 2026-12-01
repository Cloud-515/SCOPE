#!/usr/bin/env python
"""比较人工蒙版最低点与人工接触点，判断“整体最低点”能否当尖端。"""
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
print("frame maskBottom tipLabel dist  maskBottomX")
for fr in sorted(by_frame):
    e = by_frame[fr]
    if not e["masks"] or not e["tips"]:
        continue
    mask = np.zeros((fh, fw), np.uint8)
    for m in e["masks"]:
        mask = cv2.bitwise_or(mask, m)
    ys, xs = np.nonzero(mask)
    ymax = int(ys.max())
    band = max(2, int(0.05 * (ymax - ys.min() + 1)))
    sel = ys >= ymax - band
    bx = float(np.median(xs[sel]))
    by = float(ymax)
    tip = (float(np.median([p[0] for p in e["tips"]])),
           float(np.median([p[1] for p in e["tips"]])))
    d = float(np.hypot(bx - tip[0], by - tip[1]))
    print(f"f={fr} bottom=({bx:.0f},{by:.0f}) tip=({tip[0]:.0f},{tip[1]:.0f}) "
          f"d={d:.1f} bottomX={bx:.0f}")
