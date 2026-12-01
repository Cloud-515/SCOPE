#!/usr/bin/env python
"""生产配方等价 A/B：off vs head_gate（ST01/RP01 + CL01 标定）。"""
from __future__ import annotations

import csv
import os
import sys
from dataclasses import replace

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.config.schema import compile_plan  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from scope.pipeline import PipelineConfig, ScopePipeline  # noqa: E402


def run(mode: str):
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    calib = store.load_calibration("CL01")
    recipe = store.load_recipe("RP01")
    if station is None or calib is None or recipe is None:
        raise SystemExit("缺 ST01/CL01/RP01")
    cvw = calib.primary_view()
    plan = compile_plan(recipe)
    plan2 = []
    for p in plan:
        if p.detector == "dust_coverage":
            params = dict(p.params or {})
            params.update({
                "tool_mode": mode,
                "head_stride": 1,
                "head_conf_min": 0.85,
                "head_gate_frames": 2,
                "head_gate_hold_s": 0.3,
                "head_gate_use_rows": 1,
                "head_gate_row_pad": 1,
            })
            plan2.append(replace(p, params=params))
        else:
            plan2.append(p)
    csv_path = os.path.join(ROOT, "out", f"vac_prod_{mode}.csv")
    cfg = PipelineConfig(
        video=str(getattr(station.camera, "fallback_file", "") or
                  os.path.join(ROOT, "参考视频.mp4")),
        roi_path=os.path.join(ROOT, "config", "roi.json"),
        detector_params=recipe.detector_params(),
        step_plan=plan2,
        tracking={k: v for k, v in vars(station.tracking).items()},
        ref_time=None,
        stride=max(1, int(recipe.runtime.stride)),
        strict=bool(recipe.runtime.strict),
        warmup_frames=int(recipe.runtime.warmup_frames),
        corner_need=4,
        weld_unlock_fallback_s=float(recipe.runtime.weld_unlock_fallback_s),
        vac_start_ratio=float(recipe.runtime.vac_start_ratio),
        log_csv=csv_path,
    )
    p = ScopePipeline(cfg)
    res = p.run()
    dust = [s for s in (p.seq.steps if p.seq is not None else [])
            if getattr(s, "detector", "") == "dust_coverage"]
    d = dust[0] if dust else None
    print(f"[{mode}] frames={res['frames']} elapsed={res['elapsed']:.1f}s "
          f"vac_cov={p.vacuum.coverage:.4f} passed={p.vacuum.passed_count} "
          f"done={p.vacuum.done} "
          f"step_status={getattr(d, 'status', '-')} "
          f"done_at={getattr(d, 'done_at', 0.0):.1f}")
    return csv_path


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    a = run("off")
    b = run("head_gate")
    ra, rb = load(a), load(b)
    n = min(len(ra), len(rb))
    diff = sum(1 for i in range(n)
               if (ra[i].get("vacuum_cov"), ra[i].get("vac_active")) !=
                  (rb[i].get("vacuum_cov"), rb[i].get("vac_active")))
    print(f"csv rows off={len(ra)} gate={len(rb)} "
          f"vacuum signal diff={diff}/{n}")


if __name__ == "__main__":
    main()

