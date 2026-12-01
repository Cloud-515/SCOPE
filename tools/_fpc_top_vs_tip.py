#!/usr/bin/env python
"""看板上黄 FPC 顶边能否作为吸嘴接触行（只评 y）。"""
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
    mask = None
    if e["masks"]:
        mask = np.zeros((fh, fw), np.uint8)
        for m in e["masks"]:
            mask = cv2.bitwise_or(mask, m)
    tip = (float(np.median([p[0] for p in e["tips"]])),
           float(np.median([p[1] for p in e["tips"]]))) if e["tips"] else None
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
    rows.append((cid, fr, c, ttip))

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
frames = {}
for _cid, fr, _c, _tp in rows:
    if fr not in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, f = cap.read()
        frames[fr] = f if ok else None
cap.release()

print("id frame true_y fpc_top dy tube_y head_box")
for cid, fr, c, ttip in rows:
    f = frames.get(fr)
    if f is None:
        continue
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    tx, ty = [float(v) for v in c["tube_tip"]]
    bw = float(c["band_bbox"][2])
    x0 = int(max(0, tx - 2.5 * bw))
    x1 = int(min(fw, tx + 2.5 * bw))
    y0 = int(max(0, ty - 10))
    y1 = int(min(fh, ty + 220))
    roi = hsv[y0:y1, x0:x1]
    H, S, V = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    fpc = ((H >= 15) & (H <= 35) & (S >= 120) & (V >= 120)).astype(np.uint8)
    fpc = cv2.morphologyEx(fpc, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnt = fpc.sum(axis=1)
    thr = max(8, int(0.25 * (x1 - x0)))
    top = None
    run = 0
    for i in range(len(cnt)):
        if cnt[i] >= thr:
            run += 1
            if run >= 3:
                top = i - 2
                break
        else:
            run = 0
    top_y = (top + y0) if top is not None else None
    dy = (top_y - ttip[1]) if top_y is not None else None
    print(f"{cid:>2} {fr} true_y={ttip[1]:.0f} fpc_top={top_y} "
          f"dy={dy} tube_y={ty:.0f} head={c.get('head_bbox')}")
