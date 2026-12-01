#!/usr/bin/env python
"""在矫正图上画 4 条环行中心线，核对每行是否落在焊盘带上。"""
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
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    next(s for s in recipe.steps if s.id == "s4").gate.mode = "at_start"
    ep = EnginePipeline(store.load_station("ST01"), recipe,
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    target = int(60 * fps)
    for idx in range(target + 1):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        ep.detect(frame, t)
    m = ep.pipe.tracker.frame_to_ref_matrix()
    rect = ep.pipe.roi.to_rectified(frame, m)
    vis = rect.copy()
    w = ep.pipe.weld
    rows = {}
    for st in w.states:
        g = w._geom[w.states.index(st)]
        rows.setdefault(st.row, []).append((g["y0"] + g["y1"]) // 2)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for r in sorted(rows):
        y = int(np.median(rows[r]))
        cv2.line(vis, (0, y), (vis.shape[1] - 1, y), colors[r % 4], 2)
        cv2.putText(vis, f"row{r} y={y}", (4, max(14, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[r % 4], 2)
    p = os.path.join(ROOT, "out", "weld_rows_t60.png")
    cv2.imencode(".png", vis)[1].tofile(p)
    print(p)
    for r in sorted(rows):
        print("row", r, "y", int(np.median(rows[r])))
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
