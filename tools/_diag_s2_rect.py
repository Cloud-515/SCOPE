#!/usr/bin/env python
"""存带贴纸条多边形的矫正图，确认远边带相对板面的位置。"""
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
    marks = (20, 35, 55)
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
        vis = rect.copy()
        for i, (_box, _pmask, _colh, poly) in enumerate(det.bands):
            pts = np.int32(np.round(poly))
            cv2.polylines(vis, [pts], True, (0, 0, 255), 2)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(vis, f"band{i} {det.states[i].name}", (int(c[0]) - 60, int(c[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        p = os.path.join(ROOT, "out", "s2_occl", f"rect_t{int(t)}.png")
        cv2.imencode(".png", vis)[1].tofile(p)
        print(p)
        if mi >= len(marks):
            break
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
