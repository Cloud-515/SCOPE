#!/usr/bin/env python
"""验证模板尖端精修：全分辨率 + 半分辨率，及单帧耗时。"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.vacuum_head import VacuumHeadDetector  # noqa: E402
PROFILE = os.path.join(ROOT, "config", "tools", "vacuum_body_profile",
                       "profile.json")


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

for scale in (1.0, 0.5):
    det = VacuumHeadDetector({"template_profile_path": PROFILE},
                             input_scale=scale)
    print(f"\n=== scale={scale} templates={len(det.templates)}")
    errs = []
    times = []
    for fr, (mask, ttip) in sorted(truth.items()):
        f = frames.get(fr)
        if f is None or mask is None or ttip is None:
            continue
        img = f if scale == 1.0 else cv2.resize(
            f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        cs = det.candidates(img, hsv, gray, t=fr / 30.0, frame_idx=fr,
                            include_rejects=True, refine=True)
        times.append((time.perf_counter() - t0) * 1000.0)
        # 找蒙版覆盖率最高的候选
        best = None
        for c in cs:
            x, y, w, h = [int(round(float(v))) for v in c.bbox]
            sub = mask[max(0, int(y / scale)):min(fh, int((y + h) / scale)),
                       max(0, int(x / scale)):min(fw, int((x + w) / scale))] > 0
            cov = float(sub.sum()) / max(1.0, float((mask > 0).sum()))
            if best is None or cov > best[0]:
                best = (cov, c)
        if best is None or best[0] < 0.4:
            print(f"  f={fr} no true candidate")
            continue
        c = best[1]
        tip = (c.tip[0] / scale, c.tip[1] / scale) if c.tip else None
        if tip is None:
            print(f"  f={fr} no tip")
            continue
        d = float(np.hypot(tip[0] - ttip[0], tip[1] - ttip[1]))
        errs.append(d)
        print(f"  f={fr} stage={c.stage:5s} src={c.source:8s} "
              f"tpl={c.features.get('template_id')} "
              f"score={c.features.get('template_score')} "
              f"tip=({tip[0]:.0f},{tip[1]:.0f}) "
              f"true=({ttip[0]:.0f},{ttip[1]:.0f}) d={d:.1f}")
    if errs:
        errs.sort()
        print(f"  n={len(errs)} median={errs[len(errs)//2]:.1f} "
              f"mean={sum(errs)/len(errs):.1f} max={errs[-1]:.1f}")
    if times:
        times.sort()
        print(f"  candidates(refine) mean={sum(times)/len(times):.1f}ms "
              f"p50={times[len(times)//2]:.1f}ms "
              f"p95={times[int(len(times)*0.95)]:.1f}ms")
