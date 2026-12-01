#!/usr/bin/env python
"""原型：整把吸尘器连通体（胶带+灰管+灰嘴）最低点当接触点。"""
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
    if mask is None or ttip is None or not c.get("tube_tip"):
        continue
    b = c.get("bbox")
    x, y, w, h = [int(round(float(v))) for v in b]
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


def body_tip(frame, c, max_len=220, grey_s=60, grey_v=(70, 185)):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bx, by, bw, bh = [float(v) for v in c["band_bbox"]]
    cx, cy = [float(v) for v in c["band_center"]]
    x0 = int(max(0, bx - 3.0 * bw))
    x1 = int(min(fw, bx + 4.0 * bw))
    y0 = int(max(0, by - 0.5 * bh))
    y1 = int(min(fh, by + max_len))
    roi = hsv[y0:y1, x0:x1]
    H, S, V = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    yellow = ((H >= 15) & (H <= 50) & (S >= 100) & (V >= 90))
    grey = ((S <= grey_s) & (V >= grey_v[0]) & (V <= grey_v[1]))
    dark = ((V <= 125) & (S <= 160))
    body = (yellow | grey | dark).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(body, 8)
    seed_x = int(np.clip(round(cx - x0), 0, lab.shape[1] - 1))
    seed_y = int(np.clip(round(cy - y0), 0, lab.shape[0] - 1))
    seed = int(lab[seed_y, seed_x])
    if seed == 0:
        # 胶带中心可能落在空洞：取与胶带框重叠最多的组件
        best = None
        for i in range(1, n):
            x, y, w, h = (int(stats[i, 0]), int(stats[i, 1]),
                          int(stats[i, 2]), int(stats[i, 3]))
            ix0 = max(x, int(bx - x0))
            iy0 = max(y, int(by - y0))
            ix1 = min(x + w, int(bx + bw - x0))
            iy1 = min(y + h, int(by + bh - y0))
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if best is None or inter > best[0]:
                best = (inter, i)
        if best is None or best[0] <= 0:
            return None
        seed = best[1]
    comp = lab == seed
    ys, xs = np.nonzero(comp)
    if len(xs) < 30:
        return None
    ymax = int(ys.max())
    band = max(2, int(0.05 * (ys.max() - ys.min() + 1)))
    sel = ys >= ymax - band
    return (float(np.median(xs[sel])) + x0, float(ymax) + y0)


for ml in (180, 220, 260, 300):
    errs = []
    print(f"\n=== max_len={ml}")
    for cid, fr, c, tp in rows:
        f = frames.get(fr)
        if f is None:
            continue
        p = body_tip(f, c, ml)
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
