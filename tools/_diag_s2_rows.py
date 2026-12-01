#!/usr/bin/env python
"""远边带遮挡的行分布：判断遮挡是压在贴纸条上，还是压在带外侧背景。"""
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
    det = ep.pipe.sticker
    marks = [20, 30, 40, 50]
    mi = 0
    for idx in range(int(60 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.detect(frame, t)
        if mi >= len(marks) or t + 1e-6 < marks[mi]:
            continue
        mi += 1
        m = ep.pipe.tracker.frame_to_ref_matrix()
        rect = ep.pipe.roi.to_rectified(frame, m)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        box, pmask, colh, _poly = det.bands[0]
        x, y, w, h = box
        hc = hsv[y:y + h, x:x + w]
        is_band = pmask > 0
        skin = cv2.inRange(hc, (0, 40, 80), (22, 190, 255))
        glove = cv2.inRange(hc, (95, 60, 60), (135, 255, 255))
        occ = ((skin | glove) > 0) & is_band
        print(f"\n== t={t:.1f} band0 rows={h}")
        row = (occ.sum(axis=1) / np.maximum(1, is_band.sum(axis=1))).round(2)
        for r0 in range(0, h, 8):
            seg = row[r0:r0 + 8]
            print(f"  y{y:3d}+{r0:3d}: max={seg.max():.2f} mean={seg.mean():.2f}")
        if mi >= len(marks):
            break
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
