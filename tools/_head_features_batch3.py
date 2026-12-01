#!/usr/bin/env python
"""对比 batch3 head 候选 OK/NG 的特征。"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "vacuum_head_labels_batch3")
meta = json.load(open(os.path.join(OUT, "candidates.json"), encoding="utf-8"))
labels = json.load(open(os.path.join(OUT, "labels.json"), encoding="utf-8"))["labels"]
cands = {str(c["cand_id"]): c for c in meta["candidates"]}
print("id lab frame band tube_len grey tw hand head score tpl ts tip")
for cid in sorted(labels, key=lambda k: int(k)):
    c = cands.get(cid, {})
    if c.get("stage") != "head":
        continue
    f = c.get("features") or {}
    print(f"{cid:>2} {labels[cid].get('label')} f={c.get('frame')} "
          f"band={f.get('band_area')} tl={f.get('tube_len')} "
          f"grey={f.get('grey_frac')} tw={f.get('tube_width')} "
          f"hand={f.get('hand_dist')} head={f.get('head_area')} "
          f"score={c.get('score'):.2f} tpl={f.get('template_id')} "
          f"ts={f.get('template_score')} tip={c.get('tip')}")
