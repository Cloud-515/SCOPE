#!/usr/bin/env python
"""原型：无黄胶带时，以手套为锚在边缘邻域做模板匹配。"""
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
from scope.vacuum_head import VacuumHeadDetector  # noqa: E402

meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
fw, fh = meta.get("frame_size") or [1920, 1080]
prof = ToolProfile.load(os.path.join(ROOT, "config", "tools", "vacuum.json"))
det = VacuumHeadDetector(prof.params)
print("templates", len(det.templates))
for fr in (2295, 2385, 2415):
    tips = []
    for cid, lab in labels.items():
        c = cands.get(cid, {})
        if int(c.get("frame", 0)) == fr and lab.get("tip_label"):
            tips.append(lab["tip_label"])
    true_tip = ((float(np.median([p[0] for p in tips])),
                 float(np.median([p[1] for p in tips]))) if tips else None)
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, frame = cap.read()
    cap.release()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hands = det._hand_blobs(frame, hsv)
    hand = max(hands, key=lambda h: h[2]) if hands else None
    print(f"\nf={fr} hands={hands} hand={hand} true_tip={true_tip}")
    if hand is None:
        continue
    hx, hy, _a = hand
    for padx, pady in ((120, 120), (200, 160), (260, 200)):
        x0 = int(max(0, hx - padx))
        y0 = int(max(0, hy - pady))
        x1 = int(min(fw, hx + 320))
        y1 = int(min(fh, hy + 320))
        search = frame[y0:y1, x0:x1]
        best = None
        for t in det.templates:
            timg, tmask = t["img"], t["mask"]
            if (timg.shape[0] > search.shape[0] or
                    timg.shape[1] > search.shape[1]):
                continue
            try:
                res = cv2.matchTemplate(search, timg,
                                        cv2.TM_CCORR_NORMED, mask=tmask)
            except cv2.error:
                continue
            _mn, mx, _ml, ml = cv2.minMaxLoc(res)
            pb = (x0 + ml[0] + t["band_off"][0],
                  y0 + ml[1] + t["band_off"][1])
            dh = float(np.hypot(pb[0] - hx, pb[1] - hy))
            if dh > 320:
                continue
            if best is None or mx > best[0]:
                best = (mx, ml, t, pb, dh)
        if best is None:
            print(f"  pad=({padx},{pady}) no match")
            continue
        mx, ml, t, pb, dh = best
        pred = (x0 + ml[0] + t["tip"][0], y0 + ml[1] + t["tip"][1])
        d = (float(np.hypot(pred[0] - true_tip[0], pred[1] - true_tip[1]))
             if true_tip else None)
        print(f"  pad=({padx},{pady}) score={mx:.3f} tpl={t['id']} "
              f"pred={pred} band={pb} dhand={dh:.0f} dtrue={d}")
