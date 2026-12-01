#!/usr/bin/env python
"""原型：沿管轴做 1D 灰度/非灰剖面，找吸嘴接触点。"""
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

# collect true rows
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
    if cov < 0.4 or not c.get("tube_tip") or not c.get("band_center"):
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


def profile_tip(frame, c, grey_frac_min=0.30, non_frac_max=0.75,
                max_len=240):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bt = np.array(c["band_center"], float)
    tt = np.array(c["tube_tip"], float)
    ax = tt - bt
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        return None
    ax /= n
    perp = np.array([-ax[1], ax[0]])
    bw = max(40.0, float(c["band_bbox"][2]))
    half = max(50.0, 1.6 * bw)
    last_good = None
    bad_run = 0
    for s in range(0, max_len):
        p = tt + ax * s
        ts = np.linspace(-half, half, int(2 * half / 2) + 1)
        pts = p[None, :] + perp[None, :] * ts[:, None]
        xs = np.clip(np.round(pts[:, 0]).astype(int), 0, fw - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(int), 0, fh - 1)
        hh = hsv[ys, xs]
        S = hh[:, 1].astype(float)
        V = hh[:, 2].astype(float)
        H = hh[:, 0].astype(float)
        grey = (S <= 60) & (V >= 70) & (V <= 185)
        non = ((S >= 90) & (H >= 15) & (H <= 45)) | (V <= 65) | (V >= 195)
        gf = float(grey.mean())
        nf = float(non.mean())
        ok = (gf >= grey_frac_min) and (nf <= non_frac_max)
        if ok:
            last_good = (s, pts[grey])
            bad_run = 0
        else:
            bad_run += 1
            if bad_run >= 3 and last_good is not None:
                s0, pts0 = last_good
                return (float(np.median(pts0[:, 0])),
                        float(np.median(pts0[:, 1])), s0)
    return None


for gf, nf in ((0.25, 0.70), (0.30, 0.75), (0.35, 0.80), (0.40, 0.80)):
    errs = []
    print(f"\n=== grey>={gf} non<={nf}")
    for cid, fr, c, tp in rows:
        f = frames.get(fr)
        if f is None:
            continue
        r = profile_tip(f, c, gf, nf)
        if r is None:
            print(f"#{cid} f={fr} no stop")
            continue
        p = np.array(r[:2])
        d = float(np.linalg.norm(p - tp))
        errs.append(d)
        print(f"#{cid} f={fr} pred=({p[0]:.0f},{p[1]:.0f}) "
              f"true=({tp[0]:.0f},{tp[1]:.0f}) s={r[2]} d={d:.1f}")
    if errs:
        errs.sort()
        print(f"n={len(errs)} median={errs[len(errs)//2]:.1f} "
              f"mean={sum(errs)/len(errs):.1f} max={errs[-1]:.1f}")
