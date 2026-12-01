#!/usr/bin/env python
"""调试 f=2325 对象 top1 为何不是真候选。"""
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

from scope.tool_profile import ToolProfile  # noqa: E402
from scope.tool_target import ToolHeadDetector  # noqa: E402

meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
fw, fh = meta.get("frame_size") or [1920, 1080]
fr = 2325
mask = None
for cid, lab in labels.items():
    c = cands.get(cid, {})
    if int(c.get("frame", 0)) != fr or not lab.get("mask"):
        continue
    p = os.path.join(OUT, lab["mask"])
    if not os.path.isfile(p):
        continue
    m = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        continue
    if m.shape[1] != fw or m.shape[0] != fh:
        m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
    mask = m if mask is None else cv2.bitwise_or(mask, m)
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
ok, frame = cap.read()
cap.release()
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
prof = ToolProfile.load(os.path.join(ROOT, "config", "tools", "vacuum.json"))
td = ToolHeadDetector(prof)
print("hands", td.backend._hand_blobs(frame, hsv))
bands = td.backend._yellow_bands(hsv)
print("bands", bands)
for b in bands[:8]:
    t = td.backend._tube(hsv, b)
    print(" band", b, "tube", t)
    if t is not None:
        print("  head", td.backend._head(hsv, b, t))
cs = td.candidates(frame, hsv, gray, t=fr / 30.0, frame_idx=fr,
                   include_rejects=True, refine=True)
ma = float((mask > 0).sum()) if mask is not None else 0
print("new candidates:")
for c in cs:
    x, y, w, h = [int(round(float(v))) for v in c.bbox]
    sub = mask[y:y + h, x:x + w] > 0 if mask is not None else None
    cov = float(sub.sum()) / max(1.0, ma) if sub is not None else 0
    print(f"  stage={c.stage} score={c.score:.2f} src={c.source} "
          f"bbox=({x},{y},{w},{h}) cov={cov:.2f} tip={c.tip} "
          f"feat={c.features}")
print("old labels f=2325:")
for cid, lab in labels.items():
    c = cands.get(cid, {})
    if int(c.get("frame", 0)) != fr:
        continue
    print(f"  #{cid} lab={lab.get('label')} stage={c.get('stage')} "
          f"score={c.get('score')} bbox={c.get('bbox')} "
          f"tip={c.get('tip')}")
