#!/usr/bin/env python
"""只跑 dust 工步的生产等价 A/B（EnginePipeline + CL01 ROI + 真音频）。"""
from __future__ import annotations

import copy
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "SCOPE_App") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.schema import GateRule  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def run(mode: str):
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    calib = store.load_calibration("CL01")
    dust = [s for s in recipe.steps if s.detector == "dust_coverage"]
    if station is None or not dust or calib is None:
        raise SystemExit("缺 ST01/RP01 dust/CL01")
    dust = dust[0]
    dust.gate = GateRule(mode="at_start")
    dust.params.update({
        "tool_mode": mode,
        "head_stride": 1,
        "head_conf_min": 0.85,
        "head_gate_frames": 2,
        "head_gate_hold_s": 0.3,
        "head_gate_use_rows": 1,
        "head_gate_row_pad": 1,
    })
    recipe.steps = [dust]
    ep = EnginePipeline(station, recipe, calib)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    i0 = min(n - 1, int(60 * fps))
    i1 = min(n, int(82 * fps))
    ep.seek(i0)
    print(f"[{mode}] dust id={dust.id} frames {i0}~{i1}")
    last = -5.0
    done_at = None
    for idx in range(i0, i1):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        det = ep.detect(frame, t)
        st = det.get("state")
        s = st.steps.get(dust.id) if st is not None else None
        if s is not None and s.status in ("ok", "ng") and done_at is None:
            done_at = t
        if t - last >= 2.0:
            last = t
            print(f"  t={t:5.1f} status={getattr(s, 'status', '-')} "
                  f"prog={getattr(s, 'progress', 0):.2f} "
                  f"cov={det.get('vac_cov', 0):.3f} "
                  f"detail={getattr(s, 'detail', '-')}")
    p = ep.pipe
    print(f"[{mode}] END cov={p.vacuum.coverage:.4f} "
          f"passed={p.vacuum.passed_count} done={p.vacuum.done} "
          f"status={getattr(s, 'status', '-')} done_at={done_at}")
    try:
        p.cap.release()
    except Exception:
        pass
    return (p.vacuum.coverage, p.vacuum.passed_count, p.vacuum.done,
            getattr(s, "status", "-"), done_at)


def main():
    a = run("off")
    b = run("head_gate")
    print("off", a)
    print("head_gate", b)


if __name__ == "__main__":
    main()
