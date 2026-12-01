#!/usr/bin/env python
"""在人工标注上回放调参规则（开发用）。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "out", "vacuum_head_labels", "label_analysis.json")
rows = json.load(open(p, encoding="utf-8"))
tp = fp = fn = tn = 0
bad = []
for r in rows:
    hd = r.get("hand_dist")
    ba = r.get("band_area")
    st = r.get("stage")
    pred = 0
    if hd is not None and float(hd) <= 220.0:
        if st == "head":
            pred = 1 if (ba is not None and float(ba) >= 500.0) else 0
        else:
            pred = 1
    y = int(r["label"])
    if pred == 1 and y == 1:
        tp += 1
    elif pred == 1 and y == 0:
        fp += 1
        bad.append(("FP", r["id"], st, r.get("score"), ba, hd))
    elif pred == 0 and y == 1:
        fn += 1
        bad.append(("FN", r["id"], st, r.get("score"), ba, hd))
    else:
        tn += 1
print(f"TP={tp} FP={fp} FN={fn} TN={tn} "
      f"precision={tp/max(1, tp+fp):.3f} recall={tp/max(1, tp+fn):.3f}")
for b in bad:
    print(" ", b)
