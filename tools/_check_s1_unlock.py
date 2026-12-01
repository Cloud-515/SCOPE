#!/usr/bin/env python
"""短检查：s1 放大搜索窗后，s2/s3/s4 是否能解锁推进（0–35s）。"""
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

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    for st in recipe.steps:
        if st.detector == "corner_shim":
            st.params["patch_size"] = 120
            st.params["search_expand"] = 1.8
    calib = store.load_calibration("CL01")
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    det = None
    for idx in range(int(60 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        ep.track(frame)
        det = ep.detect(frame, idx / fps)
        if idx % int(5 * fps) == 0:
            print(f"\nt={idx / fps:5.1f}")
            st = (det or {}).get("state")
            if st is not None:
                for sid, s in st.steps.items():
                    print(f"  {sid} {s.detector:14s} {s.status:5s} "
                          f"prog={s.progress:.2f} done={int(s.done)} "
                          f"detail={s.detail}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()

