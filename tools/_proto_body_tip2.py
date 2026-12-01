#!/usr/bin/env python
"""原型2：用“工具专用黄（偏绿、低饱和）+ 灰管”隔离吸尘器本体，排除板上黄 FPC。"""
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
    e = by_frame.setdefault(fr, {"masks": [], "tips": []})
    m = load_mask(lab.get("mask", ""), fw, fh)
    if m is not None:
        e["masks"].append(m)
    if lab.get("tip_label"):
        e["tips"].append(lab["tip_label"])
truth = {}
for fr, e in by_frame.items():
    tip = (float(np.median([p[0] for p in e["tips"]])),
           float(np.median([p[1] for p in e["tips"]]))) if e["tips"] else None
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
    if mask is None or ttip is None or not c.get("tube_tip"):
        continue
    x, y, w, h = [int(round(float(v))) for v in c["bbox"]]
    sub = mask[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)] > 0
    cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
    if cov < 0.4:
        continue
    rows.append((cid, fr, c, np.array(ttip, float)))

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
frames = {}
for _cid, fr, _c, _tp in rows:
    if fr not in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, f = cap.read()
        frames[fr] = f if ok else None
cap.release()


def body_tip(frame, c, h_lo, h_hi, s_lo, s_hi, gs, gv, max_len):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bx, by, bw, bh = [float(v) for v in c["band_bbox"]]
    cx, cy = [float(v) for v in c["band_center"]]
    x0 = int(max(0, bx - 3.0 * bw))
    x1 = int(min(fw, bx + 4.0 * bw))
    y0 = int(max(0, by - 0.5 * bh))
    y1 = int(min(fh, by + max_len))
    roi = hsv[y0:y1, x0:x1]
    H, S, V = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    yellow = ((H >= h_lo) & (H <= h_hi) & (S >= s_lo) & (S <= s_hi)
              & (V >= 90))
    grey = ((S <= gs) & (V >= gv[0]) & (V <= gv[1]))
    body = (yellow | grey).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(body, 8)
    tx, ty = [float(v) for v in c["tube_tip"]]
    sx = int(np.clip(round(tx - x0), 0, lab.shape[1] - 1))
    sy = int(np.clip(round(ty - y0), 0, lab.shape[0] - 1))
    seed = int(lab[sy, sx])
    if seed == 0:
        sx = int(np.clip(round(cx - x0), 0, lab.shape[1] - 1))
        sy = int(np.clip(round(cy - y0), 0, lab.shape[0] - 1))
        seed = int(lab[sy, sx])
    if seed == 0:
        return None
    comp = lab == seed
    ys, xs = np.nonzero(comp)
    if len(xs) < 30:
        return None
    ymax = int(ys.max())
    band = max(2, int(0.05 * (ys.max() - ys.min() + 1)))
    sel = ys >= ymax - band
    return (float(np.median(xs[sel])) + x0, float(ymax) + y0)


configs = [
    ("tool yellow 40-58, S70-170, grey<=55 V75-190", 40, 58, 70, 170, 55, (75, 190), 160),
    ("tool yellow 42-58, S90-180, grey<=50 V80-190", 42, 58, 90, 180, 50, (80, 190), 160),
    ("tool yellow 38-58, S60-170, grey<=60 V70-185", 38, 58, 60, 170, 60, (70, 185), 180),
    ("tool yellow 40-58, S70-170, grey<=55 V75-190", 40, 58, 70, 170, 55, (75, 190), 200),
]
for name, h0, h1, s0, s1, gs, gv, ml in configs:
    errs = []
    print(f"\n=== {name} max_len={ml}")
    for cid, fr, c, tp in rows:
        f = frames.get(fr)
        if f is None:
            continue
        p = body_tip(f, c, h0, h1, s0, s1, gs, gv, ml)
        if p is None:
            print(f"#{cid} f={fr} no body")
            continue
        d = float(np.hypot(p[0] - tp[0], p[1] - tp[1]))
        errs.append(d)
        print(f"#{cid} f={fr} pred=({p[0]:.0f},{p[1]:.0f}) "
              f"true=({tp[0]:.0f},{tp[1]:.0f}) d={d:.1f}")
    if errs:
        errs.sort()
        print(f"n={len(errs)} median={errs[len(errs)//2]:.1f} "
              f"mean={sum(errs)/len(errs):.1f} max={errs[-1]:.1f}")
