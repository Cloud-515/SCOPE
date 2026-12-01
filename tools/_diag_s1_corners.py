#!/usr/bin/env python
"""诊断 RP01 s1：逐角打印 CornerState，找 3/4 的原因。"""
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
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(ep.pipe.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    end = min(n, int(30 * fps))
    last = -1.0
    for idx in range(end):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        det = ep.detect(frame, t)
        if t - last >= 1.0:
            last = t
            print(f"\nt={t:5.1f}")
            for c in det.get("corners") or []:
                print(f"  {getattr(c, 'name', '?'):8s} "
                      f"state={getattr(c, 'state', '-'):6s} "
                      f"present={int(bool(getattr(c, 'present', False)))} "
                      f"removed={int(bool(getattr(c, 'removed', False)))} "
                      f"installed={int(bool(getattr(c, 'installed', False)))} "
                      f"changed={int(bool(getattr(c, 'changed', False)))} "
                      f"done={int(bool(getattr(c, 'done', False)))} "
                      f"stable={getattr(c, 'stable_frames', '-')} "
                      f"contrast={getattr(c, 'contrast', 0):.1f} "
                      f"shadow={getattr(c, 'shadow', 0):.2f} "
                      f"metal={getattr(c, 'metal_area', 0)}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
