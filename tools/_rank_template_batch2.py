#!/usr/bin/env python
"""用模板分数给候选排序，评估 top-1/top-3。"""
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
det = VacuumHeadDetector({"template_profile_path": PROFILE}, input_scale=0.5)
print(f"templates={len(det.templates)}")
stats = {"base": [0, 0], "tpl": [0, 0], "comb": [0, 0]}
for fr in sorted(masks):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, f = cap.read()
    if not ok:
        continue
    img = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cs = det.candidates(img, hsv, gray, t=fr / 30.0, frame_idx=fr,
                        include_rejects=True, refine=True)
    mask = masks[fr]
    ma = float((mask > 0).sum())
    rows = []
    for c in cs:
        x, y, w, h = [int(round(float(v) * 2.0)) for v in c.bbox]
        sub = mask[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)] > 0
        cov = float(sub.sum()) / max(1.0, ma)
        ts = c.features.get("template_score")
        if c.features.get("template_method") == "sqdiff":
            ts = 0.5
        if ts is None:
            ts = 0.0
        rows.append((c.cand_id, c.stage, float(c.score), float(ts), cov))
    if not rows:
        continue
    base = sorted(rows, key=lambda r: -r[2])
    tpl = sorted(rows, key=lambda r: -r[3])
    comb = sorted(rows, key=lambda r: -(0.4 * r[2] + 0.6 * r[3]))
    print(f"f={fr}")
    for name, arr in (("base", base), ("tpl", tpl), ("comb", comb)):
        rank = next((i + 1 for i, r in enumerate(arr) if r[4] >= 0.4), 0)
        stats[name][0] += 1 if rank == 1 else 0
        stats[name][1] += 1 if 1 <= rank <= 3 else 0
        print(f"  {name}: rank={rank} "
              f"{[(r[0], round(r[2], 2), round(r[3], 2), round(r[4], 2)) for r in arr]}")
print("\nsummary top1/top3:")
for k, (t1, t3) in stats.items():
    print(f"  {k}: {t1}/11 {t3}/11")
cap.release()
