#!/usr/bin/env python
"""相位相关测矫正图相对参考帧的漂移（用下方模块区，避开手臂）。"""
from __future__ import annotations

import copy
import os
import sys

import cv2
import numpy as np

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
    ref_gray = None
    marks = [15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    mi = 0
    for idx in range(int(62 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        ep.detect(frame, t)
        if mi >= len(marks) or t + 1e-6 < marks[mi]:
            continue
        mi += 1
        m = ep.pipe.tracker.frame_to_ref_matrix()
        rect = ep.pipe.roi.to_rectified(frame, m)
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY).astype(np.float32)
        roi = gray[300:430, 40:1260]
        if ref_gray is None:
            ref_gray = roi
            print(f"t={t:.1f} ref")
            continue
        (dx, dy), resp = cv2.phaseCorrelate(ref_gray, roi,
                                            cv2.createHanningWindow(
                                                (roi.shape[1], roi.shape[0]),
                                                cv2.CV_32F))
        print(f"t={t:4.1f} shift dx={dx:+.1f} dy={dy:+.1f} resp={resp:.3f}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
