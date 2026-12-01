#!/usr/bin/env python
"""生产流水线 shadow 回归：head_shadow 不得改变吸尘判据。"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402


def run(mode: str):
    csv = os.path.join(ROOT, "out", f"vac_shadow_{mode}.csv")
    cfg = PipelineConfig(
        video=os.path.join(ROOT, "参考视频.mp4"),
        roi_path=os.path.join(ROOT, "config", "roi.json"),
        start=0.0, limit=82.0, stride=4,
        detector_params={"dust_coverage": {"tool_mode": mode,
                                           "head_stride": 2}},
        log_csv=csv, out_scale=0.667)
    p = ScopePipeline(cfg)
    res = p.run()
    print(f"[{mode}] frames={res['frames']} elapsed={res['elapsed']:.1f}s "
          f"coverage={p.vacuum.coverage:.4f} "
          f"passed={p.vacuum.passed_count} "
          f"done={p.vacuum.done} "
          f"head_stage={getattr(p.vacuum, 'head_stage', '-')}")
    return csv


def main() -> None:
    csv_off = run("off")
    csv_head = run("head_shadow")
    # 读 CSV 比较吸尘信号 + 头部字段
    import csv
    def load(path):
        with open(path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    a = load(csv_off)
    b = load(csv_head)
    print(f"csv rows off={len(a)} head={len(b)}")
    nonempty = sum(1 for r in b if r.get("head_x"))
    print(f"head fields non-empty: {nonempty}/{len(b)}")
    # 吸尘覆盖/激活逐帧一致
    n = min(len(a), len(b))
    bad = 0
    for i in range(n):
        if (a[i].get("vacuum_cov"), a[i].get("vac_active")) != (
                b[i].get("vacuum_cov"), b[i].get("vac_active")):
            bad += 1
            if bad <= 5:
                print("  diff", i, a[i].get("vacuum_cov"),
                      b[i].get("vacuum_cov"), a[i].get("vac_active"),
                      b[i].get("vac_active"))
    print(f"吸尘信号不一致帧: {bad}/{n}")


if __name__ == "__main__":
    main()
