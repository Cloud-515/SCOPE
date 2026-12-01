#!/usr/bin/env python
"""s1 四角亮核随时间变化：看能否当“板已上料”的存在性信号。"""
from __future__ import annotations

import copy
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "SCOPE_App")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    ep = EnginePipeline(store.load_station("ST01"),
                        copy.deepcopy(store.load_recipe("RP01")),
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    last = -1
    for idx in range(int(22 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
        st = det.get("state")
        if int(t) == last:
            continue
        last = int(t)
        corners = det.get("corners") or []
        vals = " ".join(
            f"{getattr(c, 'name', '?')}:{int(getattr(c, 'metal_area', 0))}"
            f"/{getattr(c, 'stable_frames', 0)}" for c in corners)
        print(f"t={t:4.1f} {vals}")
        for sid, s in (st.steps.items() if st is not None else []):
            if s.detector == "corner_shim":
                print(f"      s1 {s.status} {s.progress:.2f} {s.detail}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
