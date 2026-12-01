#!/usr/bin/env python
"""多姿态模板匹配：用人工蒙版裁模板，留一帧验证尖端误差。"""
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

cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
frames = {}
for fr in truth:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, f = cap.read()
    if ok:
        frames[fr] = f
cap.release()

# ---- 模板：每帧的机体 bbox + 人工 tip 偏移
# 同时记录该帧真候选的胶带中心相对模板原点的偏移，用于匹配后的空间门控。
templates = []
for fr, (mask, tip) in truth.items():
    if mask is None or tip is None or fr not in frames:
        continue
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        continue
    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    # 找该帧真候选（covMask 最大）的胶带中心
    best_c = None
    for c in cands.values():
        if int(c.get("frame", 0)) != fr or not c.get("band_center"):
            continue
        b = c.get("bbox")
        if not b:
            continue
        bx, by, bw, bh = [int(round(float(v))) for v in b]
        sub = mask[max(0, by):min(fh, by + bh),
                   max(0, bx):min(fw, bx + bw)] > 0
        cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
        if best_c is None or cov > best_c[0]:
            best_c = (cov, c)
    if best_c is None or best_c[0] < 0.4:
        continue
    band = best_c[1]["band_center"]
    m = 8
    x0 = max(0, x0 - m)
    y0 = max(0, y0 - m)
    x1 = min(fw, x1 + m)
    y1 = min(fh, y1 + m)
    patch = frames[fr][y0:y1, x0:x1].copy()
    mask_patch = mask[y0:y1, x0:x1].copy()
    tp = (tip[0] - x0, tip[1] - y0)
    bo = (float(band[0]) - x0, float(band[1]) - y0)
    templates.append(dict(frame=fr, img=patch, mask=mask_patch, tip=tp,
                          band_off=bo,
                          box=(x0, y0, x1 - x0, y1 - y0)))
print(f"templates={len(templates)}")

# ---- 真候选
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
    rows.append((cid, fr, c, ttip))

results = []
for cid, fr, c, ttip in rows:
    frame = frames.get(fr)
    if frame is None:
        continue
    x, y, w, h = [int(round(float(v))) for v in c["bbox"]]
    ex = int(0.8 * max(w, h))
    sx0 = max(0, x - ex)
    sy0 = max(0, y - ex)
    sx1 = min(fw, x + w + ex)
    sy1 = min(fh, y + h + ex)
    search = frame[sy0:sy1, sx0:sx1]
    band = c.get("band_center")
    best = None
    for t in templates:
        if t["frame"] == fr:
            continue
        tw, th = t["img"].shape[1], t["img"].shape[0]
        if tw > search.shape[1] or th > search.shape[0]:
            continue
        try:
            res = cv2.matchTemplate(search, t["img"],
                                    cv2.TM_CCORR_NORMED, mask=t["mask"])
        except cv2.error:
            continue
        _mn, mx, _ml, ml = cv2.minMaxLoc(res)
        if band is not None:
            pb = (sx0 + ml[0] + t["band_off"][0],
                  sy0 + ml[1] + t["band_off"][1])
            if float(np.hypot(pb[0] - band[0], pb[1] - band[1])) > 80:
                continue
        if best is None or mx > best[0]:
            best = (mx, ml, t)
    if best is None:
        print(f"#{cid} f={fr} no match")
        continue
    mx, ml, t = best
    pred = (sx0 + ml[0] + t["tip"][0], sy0 + ml[1] + t["tip"][1])
    d = float(np.hypot(pred[0] - ttip[0], pred[1] - ttip[1]))
    results.append(d)
    print(f"#{cid} f={fr} score={mx:.3f} templ=f{t['frame']} "
          f"pred=({pred[0]:.0f},{pred[1]:.0f}) "
          f"true=({ttip[0]:.0f},{ttip[1]:.0f}) d={d:.1f}")

if results:
    results.sort()
    print(f"\nn={len(results)} median={results[len(results)//2]:.1f} "
          f"mean={sum(results)/len(results):.1f} max={results[-1]:.1f}")

# ---- 再试 SQDIFF + mask
print("\n=== TM_SQDIFF mask")
results = []
for cid, fr, c, ttip in rows:
    frame = frames.get(fr)
    if frame is None:
        continue
    x, y, w, h = [int(round(float(v))) for v in c["bbox"]]
    ex = int(0.8 * max(w, h))
    sx0 = max(0, x - ex)
    sy0 = max(0, y - ex)
    sx1 = min(fw, x + w + ex)
    sy1 = min(fh, y + h + ex)
    search = frame[sy0:sy1, sx0:sx1]
    band = c.get("band_center")
    best = None
    for t in templates:
        if t["frame"] == fr:
            continue
        tw, th = t["img"].shape[1], t["img"].shape[0]
        if tw > search.shape[1] or th > search.shape[0]:
            continue
        try:
            res = cv2.matchTemplate(search, t["img"],
                                    cv2.TM_SQDIFF, mask=t["mask"])
        except cv2.error:
            continue
        mn, _mx, ml, _xl = cv2.minMaxLoc(res)
        if band is not None:
            pb = (sx0 + ml[0] + t["band_off"][0],
                  sy0 + ml[1] + t["band_off"][1])
            if float(np.hypot(pb[0] - band[0], pb[1] - band[1])) > 80:
                continue
        if best is None or mn < best[0]:
            best = (mn, ml, t)
    if best is None:
        continue
    mn, ml, t = best
    pred = (sx0 + ml[0] + t["tip"][0], sy0 + ml[1] + t["tip"][1])
    d = float(np.hypot(pred[0] - ttip[0], pred[1] - ttip[1]))
    results.append(d)
    print(f"#{cid} f={fr} sq={mn:.0f} templ=f{t['frame']} "
          f"pred=({pred[0]:.0f},{pred[1]:.0f}) "
          f"true=({ttip[0]:.0f},{ttip[1]:.0f}) d={d:.1f}")
if results:
    results.sort()
    print(f"\nn={len(results)} median={results[len(results)//2]:.1f} "
          f"mean={sum(results)/len(results):.1f} max={results[-1]:.1f}")
