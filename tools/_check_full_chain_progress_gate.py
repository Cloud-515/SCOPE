#!/usr/bin/env python
"""验证 s4 用 after_progress(0.6) 解锁是否能补回 31–45s 画的焊环。"""
from __future__ import annotations

import copy
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "SCOPE_App")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    for st in recipe.steps:
        if st.id == "s4":
            st.gate.mode = "after_progress"
        if st.id == "s5":
            st.gate.mode = "after_progress"
    ep = EnginePipeline(store.load_station("ST01"), recipe,
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    t0 = time.perf_counter()
    last = -5.0
    states = {}
    for idx in range(n):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
        st = det.get("state")
        if st is not None:
            states = st.steps
        if t - last >= 5.0:
            last = t
            parts = [f"{sid}:{s.status}/{s.progress:.2f}"
                     for sid, s in states.items()]
            print(f"t={t:5.1f} " + " | ".join(parts)
                  + f" | vac_cov={det.get('vac_cov', 0):.3f}")
    p = ep.pipe
    print(f"END elapsed={time.perf_counter() - t0:.1f}s "
          f"vac_cov={p.vacuum.coverage:.4f} passed={p.vacuum.passed_count} "
          f"done={p.vacuum.done} rings={p.weld.ratio:.3f} "
          f"ring_done={p.weld.done}")
    for sid, s in states.items():
        print(f"  {sid} {s.detector:14s} {s.status:5s} prog={s.progress:.2f} "
              f"detail={s.detail}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
