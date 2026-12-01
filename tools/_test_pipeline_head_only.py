#!/usr/bin/env python
"""整片 head_shadow 跑一遍，确认吸尘工步激活后头部字段有值。"""
from __future__ import annotations

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402

csv_path = os.path.join(ROOT, "out", "vac_shadow_head_only.csv")
cfg = PipelineConfig(
    video=os.path.join(ROOT, "参考视频.mp4"),
    roi_path=os.path.join(ROOT, "config", "roi.json"),
    start=0.0, limit=82.0, stride=1,
    detector_params={"dust_coverage": {"tool_mode": "head_shadow",
                                       "head_stride": 2}},
    log_csv=csv_path, out_scale=0.667)
p = ScopePipeline(cfg)
res = p.run()
with open(csv_path, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
nonempty = sum(1 for r in rows if r.get("head_x"))
print(f"frames={res['frames']} elapsed={res['elapsed']:.1f}s "
      f"coverage={p.vacuum.coverage:.4f} passed={p.vacuum.passed_count} "
      f"done={p.vacuum.done} head_stage={getattr(p.vacuum, 'head_stage', '-')}")
print(f"head fields non-empty: {nonempty}/{len(rows)}")
