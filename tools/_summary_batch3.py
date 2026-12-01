#!/usr/bin/env python
"""汇总第三批“红点 OK/NG”标注。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch3")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.vacuum_head_label import imwrite_u, render_sheet  # noqa: E402

meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
ids = sorted(labels, key=lambda k: int(k))
ok = [k for k in ids if labels[k].get("label") == 1]
ng = [k for k in ids if labels[k].get("label") == 0]
unk = [k for k in ids if labels[k].get("label") is None]
masks = sum(1 for k in ids if labels[k].get("mask"))
tips = sum(1 for k in ids if labels[k].get("tip_label"))
print(f"labels={len(ids)} ok={len(ok)} ng={len(ng)} unknown={len(unk)} "
      f"mask={masks} tipL={tips}")
# 按帧
by_frame = {}
for k in ids:
    c = cands.get(k, {})
    by_frame.setdefault(int(c.get("frame", 0)), []).append((k, c))
print("\nper frame:")
for fr in sorted(by_frame):
    rows = []
    for k, c in sorted(by_frame[fr], key=lambda kv: int(kv[0])):
        f = c.get("features") or {}
        rows.append(f"#{k}:{labels[k].get('label')}"
                    f"({c.get('stage')},tpl={f.get('template_id','-')},"
                    f"ts={f.get('template_score')})")
    print(f"  f={fr}  " + "  ".join(rows))
# 按阶段/来源
print("\nby stage/source:")
for key in ("head", "tube", "band"):
    sub = [k for k in ids if (cands.get(k, {}) or {}).get("stage") == key]
    if sub:
        o = sum(1 for k in sub if labels[k].get("label") == 1)
        print(f"  {key:5s} n={len(sub)} ok={o} rate={o/len(sub):.2f}")
for src in ("template", ""):
    sub = [k for k in ids
           if str((cands.get(k, {}) or {}).get("source", "")) == src]
    if sub:
        o = sum(1 for k in sub if labels[k].get("label") == 1)
        print(f"  src={src or '(old)':8s} n={len(sub)} ok={o} "
              f"rate={o/len(sub):.2f}")
# 标注复核图
sheets = {}
for c in meta["candidates"]:
    sheets.setdefault(int(c.get("sheet", 1)), []).append(c)
out_dir = os.path.join(OUT, "sheets_labeled")
os.makedirs(out_dir, exist_ok=True)
for s, chunk in sorted(sheets.items()):
    img = render_sheet(chunk, labels, s - 1, meta.get("sheets", 1),
                       OUT, meta.get("frame_size"))
    imwrite_u(os.path.join(out_dir, f"sheet_{s:03d}.jpg"), img)
print(f"\n复核图: {out_dir}")
