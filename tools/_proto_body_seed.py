#!/usr/bin/env python
"""原型：从黄胶带组件种子长机体（可选运动掩膜），取最低点。"""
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
    if mask is None or ttip is None:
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
    for idx in (fr, fr - 1, fr - 3):
        if idx not in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
            ok, f = cap.read()
            frames[idx] = f if ok else None
cap.release()

det = VacuumHeadDetector()


def body_tip(frame, prev, c, use_motion=True, thr=15, max_len=200):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bx, by, bw, bh = [float(v) for v in c["band_bbox"]]
    cx, cy = [float(v) for v in c["band_center"]]
    x0 = int(max(0, bx - 3.0 * bw))
    x1 = int(min(fw, bx + 4.0 * bw))
    y0 = int(max(0, by - 0.5 * bh))
    y1 = int(min(fh, by + max_len))
    roi = hsv[y0:y1, x0:x1]
    H, S, V = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    tape = ((H >= 18) & (H <= 45) & (S >= 100) & (V >= 100))
    grey = ((S <= 60) & (V >= 70) & (V <= 185))
    dark = ((V <= 125) & (S <= 160))
    body = (tape | grey | dark).astype(np.uint8) * 255
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 种子：与候选 band_center 最近的黄胶带组件
    bands = det._yellow_bands(hsv)
    seed = None
    if bands:
        bands.sort(key=lambda b: float(np.hypot(b["cx"] - cx, b["cy"] - cy)))
        b = bands[0]
        seed_mask = np.zeros((fh, fw), np.uint8)
        seed_mask[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]] = 255
        # 黄胶带掩膜交回原图，拿到组件像素质心
        seed_mask = cv2.bitwise_and(
            seed_mask, cv2.inRange(hsv, np.array([18, 100, 100]),
                                   np.array([45, 255, 255])))
        ys, xs = np.nonzero(seed_mask)
        if len(xs):
            seed = (int(np.median(xs)), int(np.median(ys)))
    if seed is None:
        seed = (int(cx), int(cy))
    if use_motion and prev is not None:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pg = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        if pg.shape == g.shape:
            m = (cv2.absdiff(g, pg) > thr).astype(np.uint8) * 255
            m = cv2.dilate(m, np.ones((7, 7), np.uint8))
            body = cv2.bitwise_and(body, m[y0:y1, x0:x1])
    n, lab, stats, cent = cv2.connectedComponentsWithStats(body, 8)
    sx = int(np.clip(seed[0] - x0, 0, lab.shape[1] - 1))
    sy = int(np.clip(seed[1] - y0, 0, lab.shape[0] - 1))
    sid = int(lab[sy, sx])
    if sid == 0:
        return None
    comp = lab == sid
    ys, xs = np.nonzero(comp)
    if len(xs) < 30:
        return None
    ymax = int(ys.max())
    band = max(2, int(0.05 * (ys.max() - ys.min() + 1)))
    sel = ys >= ymax - band
    return (float(np.median(xs[sel])) + x0, float(ymax) + y0)


for use_motion in (False, True):
    for off in (1, 3):
        errs = []
        print(f"\n=== motion={use_motion} off={off}")
        for cid, fr, c, tp in rows:
            prev = frames.get(max(0, fr - off)) if use_motion else None
            p = body_tip(frames.get(fr), prev, c, use_motion=use_motion)
            if p is None:
                print(f"#{cid} f={fr} none")
                continue
            d = float(np.hypot(p[0] - tp[0], p[1] - tp[1]))
            errs.append(d)
            print(f"#{cid} f={fr} pred=({p[0]:.0f},{p[1]:.0f}) "
                  f"true=({tp[0]:.0f},{tp[1]:.0f}) d={d:.1f}")
        if errs:
            errs.sort()
            print(f"n={len(errs)} median={errs[len(errs)//2]:.1f} "
                  f"mean={sum(errs)/len(errs):.1f} max={errs[-1]:.1f}")
