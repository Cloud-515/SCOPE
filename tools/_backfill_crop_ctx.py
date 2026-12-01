#!/usr/bin/env python
"""给已有 candidates.json 回填 crop_ctx（用于把蒙版画回复核图）。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "out", "vacuum_head_labels", "candidates.json")
with open(p, "r", encoding="utf-8") as f:
    meta = json.load(f)
MARGIN = 0.35
for c in meta.get("candidates", []):
    if c.get("crop_ctx"):
        continue
    b = c.get("bbox")
    if not b:
        continue
    x, y, w, h = [float(v) for v in b]
    side = max(8.0, max(w, h) * (1.0 + 2.0 * MARGIN))
    x0 = int(round(x + w / 2.0 - side / 2.0))
    y0 = int(round(y + h / 2.0 - side / 2.0))
    c["crop_ctx"] = [x0, y0, int(round(side))]
with open(p, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"回填 {len(meta.get('candidates', []))} 个候选的 crop_ctx")
