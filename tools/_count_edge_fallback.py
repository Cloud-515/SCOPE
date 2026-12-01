#!/usr/bin/env python
"""统计边缘模板兜底的触发情况（batch3 + 无真空早期帧），查误触发。"""
from __future__ import annotations

import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch3")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.tool_profile import ToolProfile  # noqa: E402
from scope.vacuum_head import VacuumHeadDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

prof = ToolProfile.load(os.path.join(ROOT, "config", "tools", "vacuum.json"))
det = VacuumHeadDetector(prof.params)
roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
frames = sorted({int(c["frame"]) for c in meta["candidates"]})
frame_set = set(frames + [0, 300, 600, 900, 1200, 1500, 1800, 2295])
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
for fr in sorted(frame_set):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, frame = cap.read()
    if not ok:
        continue
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cs = det.candidates(frame, hsv, gray, t=fr / 30.0, frame_idx=fr,
                        include_rejects=True, refine=True,
                        board_poly=roi.board_quad)
    edges = [c for c in cs if (c.features or {}).get("edge_template")]
    if edges:
        print(f"f={fr} edge_trigger={len(edges)}")
        for c in edges:
            print(f"  score={c.score:.2f} bbox={c.bbox} tip={c.tip} "
                  f"feat={c.features}")
    else:
        print(f"f={fr} edge_trigger=0 candidates={len(cs)}")
cap.release()
