#!/usr/bin/env python
"""调试右侧边缘帧的胶带/手套/灰管。"""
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
prof = ToolProfile.load(os.path.join(ROOT, "config", "tools", "vacuum.json"))
td = ToolHeadDetector(prof)
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
for fr in (2295, 2385, 2415):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, frame = cap.read()
    if not ok:
        continue
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    print(f"\n=== f={fr}")
    print("hands", td.backend._hand_blobs(frame, hsv))
    bands = td.backend._yellow_bands(hsv)
    print("bands", bands)
    for b in bands[:8]:
        t = td.backend._tube(hsv, b)
        print(f" band {b} -> tube {t}")
        if t is not None:
            print("   head", td.backend._head(hsv, b, t))
    cs = td.candidates(frame, hsv, gray, t=fr / 30.0, frame_idx=fr,
                       include_rejects=True, refine=True)
    print("candidates:")
    for c in cs:
        print(f"  #{c.cand_id} stage={c.stage} score={c.score:.2f} "
              f"src={c.source} bbox={c.bbox} tip={c.tip} "
              f"reason={c.reject_reason} feat={c.features}")
    print("old labels:")
    for cid, lab in labels.items():
        c = cands.get(cid, {})
        if int(c.get("frame", 0)) != fr:
            continue
        print(f"  #{cid} lab={lab.get('label')} stage={c.get('stage')} "
              f"bbox={c.get('bbox')} tip={c.get('tip')}")
cap.release()
