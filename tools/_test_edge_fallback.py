#!/usr/bin/env python
"""检查右侧边缘帧是否出现真候选。"""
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
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    cs = det.candidates(f, hsv, gray, t=fr / 30.0, frame_idx=fr,
                        include_rejects=False)
    mask = masks.get(fr)
    ma = float((mask > 0).sum()) if mask is not None else 0
    print(f"frame {fr}: candidates={len(cs)}")
    for c in cs:
        cov = 0.0
        if mask is not None and c.bbox:
            x, y, w, h = [int(round(float(v))) for v in c.bbox]
            sub = mask[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)] > 0
            cov = float(sub.sum()) / max(1.0, ma)
        print(f"  #{c.cand_id} {c.stage:5s} score={c.score:.2f} "
              f"band={c.band_bbox} edge={c.features.get('edge', 0)} "
              f"cov={cov:.2f} tip={c.tip}")
cap.release()
