#!/usr/bin/env python
"""按蒙版真值算候选 top-1/top-3 命中率。"""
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
# frame masks
by_frame_masks = {}
for cid, lab in labels.items():
    c = cands.get(cid, {})
    fr = int(c.get("frame", 0))
    m = load_mask(lab.get("mask", ""), fw, fh)
    if m is not None:
        by_frame_masks.setdefault(fr, []).append(m)
masks = {}
for fr, ms in by_frame_masks.items():
    u = np.zeros((fh, fw), np.uint8)
    for m in ms:
        u = cv2.bitwise_or(u, m)
    masks[fr] = u

by_frame = {}
for cid, c in cands.items():
    by_frame.setdefault(int(c.get("frame", 0)), []).append((cid, c))

top1 = top3 = nframe = 0
for fr in sorted(by_frame):
    if fr not in masks:
        continue
    nframe += 1
    mask = masks[fr]
    ma = float((mask > 0).sum())
    items = []
    for cid, c in by_frame[fr]:
        b = c.get("bbox")
        if not b:
            continue
        x, y, w, h = [int(round(float(v))) for v in b]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + h)
        sub = mask[y0:y1, x0:x1] > 0
        cov = float(sub.sum()) / max(1.0, ma)
        items.append((float(c.get("score", 0)), cid, cov,
                      str(c.get("stage", ""))))
    items.sort(key=lambda t: -t[0])
    hit = [i for i, it in enumerate(items) if it[2] >= 0.4]
    r = (hit[0] + 1) if hit else 0
    if r == 1:
        top1 += 1
    if 1 <= r <= 3:
        top3 += 1
    print(f"f={fr} n={len(items)} true_rank={r} "
          f"items={[(cid, round(sc, 2), st, round(cv, 2)) for sc, cid, cv, st in items]}")
print(f"frames={nframe} top1={top1}/{nframe} "
      f"top3={top3}/{nframe} "
      f"top1_rate={top1/max(1,nframe):.2f} top3_rate={top3/max(1,nframe):.2f}")
