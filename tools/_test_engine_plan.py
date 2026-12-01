#!/usr/bin/env python
"""用应用 EnginePipeline 诊断 RP01 计划是否推进。"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "SCOPE_App") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    calib = store.load_calibration("CL01")
    if station is None or recipe is None or calib is None:
        raise SystemExit("缺 ST01/RP01/CL01")
    print("calib views", [v.camera_id for v in calib.views])
    ep = EnginePipeline(station, recipe, calib)
    print("views", [v.id for v in ep.views.values()], "primary", ep.primary_id)
    print("assigned", {k: len(v) for k, v in
                        [(v.id, v.assigned_steps) for v in ep.views.values()]})
    ep.seek(0)
    fps = 30.0
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print("frames", n)
    for idx in range(0, min(n, int(20 * fps))):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        det = ep.detect(frame, t)
        if idx % 60 == 0:
            st = det.get("state")
            parts = []
            if st is not None:
                for sid, s in st.steps.items():
                    parts.append(f"{sid}:{s.detector}:{s.status}"
                                 f"/{s.progress:.2f}/{s.detail}")
            print(f"t={t:5.1f} " + " | ".join(parts))
    print("final")
    st = det.get("state") if 'det' in locals() else None
    if st is not None:
        for sid, s in st.steps.items():
            print(f"  {sid} {s.detector} status={s.status} "
                  f"progress={s.progress:.2f} done={s.done} "
                  f"detail={s.detail}")


if __name__ == "__main__":
    main()
