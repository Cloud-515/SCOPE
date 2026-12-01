#!/usr/bin/env python
"""导出第二批标注明细 + 生成带标注复核图。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vacuum_head_label import imwrite_u, render_sheet  # noqa: E402

OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch2")
meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
print("id lab stage score frame bbox tip tipL reason feats")
for cid in sorted(labels, key=lambda k: int(k)):
    c = cands.get(cid, {})
    lab = labels[cid]
    f = c.get("features", {}) or {}
    print(f"{cid:>2} {lab.get('label')} {c.get('stage'):5s} "
          f"{float(c.get('score', 0)):.2f} f={c.get('frame')} "
          f"bbox={c.get('bbox')} tip={c.get('tip')} "
          f"tipL={lab.get('tip_label')} reason={c.get('reject_reason')} "
          f"hand={f.get('hand_dist')} band={f.get('band_area')} "
          f"tube={f.get('tube_width')} head={f.get('head_area')}")

sheets = {}
for c in meta["candidates"]:
    sheets.setdefault(int(c.get("sheet", 1)), []).append(c)
out_dir = os.path.join(OUT, "sheets_labeled")
os.makedirs(out_dir, exist_ok=True)
for s, chunk in sorted(sheets.items()):
    img = render_sheet(chunk, labels, s - 1, meta["sheets"], OUT,
                       meta.get("frame_size"))
    imwrite_u(os.path.join(out_dir, f"sheet_{s:03d}.jpg"), img)
print("复核图", out_dir)
