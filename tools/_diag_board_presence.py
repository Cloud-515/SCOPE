#!/usr/bin/env python
"""用矫正图里的金带/黄色占比判断“板是否已上料”。"""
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
    last = -1
    for idx in range(int(22 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.detect(frame, t)
        if int(t * 2) == last:
            continue
        last = int(t * 2)
        m = ep.pipe.tracker.frame_to_ref_matrix()
        rect = ep.pipe.roi.to_rectified(frame, m)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gold = ((h >= 15) & (h <= 35) & (s >= 120) & (v >= 80))
        bright = ((v >= 200) & (s <= 40))
        print(f"t={t:4.1f} gold={gold.mean():.4f} bright={bright.mean():.4f} "
              f"mean_v={v.mean():.1f}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
