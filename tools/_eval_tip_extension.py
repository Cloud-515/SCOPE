#!/usr/bin/env python
"""评估“管端沿杆轴延伸 L”相对人工接触点的误差。"""
from __future__ import annotations

import json
import math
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

rows = []
for cid, c in sorted(cands.items(), key=lambda kv: int(kv[0])):
    fr = int(c.get("frame", 0))
    mask, ttip = truth.get(fr, (None, None))
    if mask is None or ttip is None:
        continue
    b = c.get("bbox")
    x, y, w, h = [int(round(float(v))) for v in b]
    sub = mask[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)] > 0
    cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
    if cov < 0.4:
        continue
    bt = c.get("band_center")
    tt = c.get("tube_tip")
    det = c.get("tip")
    if not bt or not tt:
        continue
    ax = np.array([tt[0] - bt[0], tt[1] - bt[1]], float)
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        continue
    ax /= n
    rows.append((cid, fr, cov, np.array(tt, float), ax, np.array(ttip, float),
                 np.array(det, float) if det else None))

print("id frame cov tube_tip true_tip axis "
      + " ".join(f"L{L}" for L in (40, 60, 80, 100, 120, 140)))
for cid, fr, cov, tt, ax, tp, det in rows:
    errs = []
    for L in (40, 60, 80, 100, 120, 140):
        p = tt + ax * L
        errs.append(float(np.linalg.norm(p - tp)))
    print(f"{cid:>2} {fr} {cov:.2f} ({tt[0]:.0f},{tt[1]:.0f}) "
          f"({tp[0]:.0f},{tp[1]:.0f}) ({ax[0]:.2f},{ax[1]:.2f}) "
          + " ".join(f"{e:6.1f}" for e in errs))

print("\nmedian errors:")
for L in (40, 60, 80, 100, 120, 140):
    es = [float(np.linalg.norm(tt + ax * L - tp))
          for _cid, _fr, _cov, tt, ax, tp, _det in rows]
    es.sort()
    if es:
        print(f"  L={L:3d} n={len(es)} median={es[len(es)//2]:.1f} "
              f"mean={sum(es)/len(es):.1f} max={es[-1]:.1f}")
es = [float(np.linalg.norm(det - tp)) for *_x, det, tp in
      [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows] if det is not None]
