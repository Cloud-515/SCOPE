#!/usr/bin/env python
"""看当前 CL01 下焊环几何是否对齐：存 t=56/62 的矫正图+环框。"""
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
    s4 = next(s for s in recipe.steps if s.id == "s4")
    s4.gate.mode = "at_start"
    ep = EnginePipeline(store.load_station("ST01"), recipe,
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    marks = {56, 62}
    mi = 0
    for idx in range(int(66 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
        if mi >= 2 or int(t) not in marks:
            continue
        marks.discard(int(t))
        mi += 1
        m = ep.pipe.tracker.frame_to_ref_matrix()
        rect = ep.pipe.roi.to_rectified(frame, m)
        vis = rect.copy()
        w = ep.pipe.weld
        for i, st in enumerate(w.states):
            g = w._geom[i] if hasattr(w, "_geom") else None
            if g is None:
                continue
            col = (0, 255, 0) if st.marked else (0, 0, 255)
            cv2.rectangle(vis, (g["x0"], g["y0"]), (g["x1"], g["y1"]), col, 1)
            cv2.putText(vis, st.name, (g["x0"], max(10, g["y0"] - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1)
        p = os.path.join(ROOT, "out", f"weld_geom_t{int(t)}.png")
        cv2.imencode(".png", vis)[1].tofile(p)
        print(p, "marked", sum(1 for s in w.states if s.marked))
        # row2/3 放大
        for row in (2, 3):
            ss = [s for s in w.states if s.row == row]
            tiles = []
            for st in ss:
                g = w._geom[w.states.index(st)]
                x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
                pad = 10
                crop = rect[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                crop = cv2.resize(crop, (120, 120), interpolation=cv2.INTER_NEAREST)
                crop = cv2.copyMakeBorder(crop, 12, 2, 2, 2, cv2.BORDER_CONSTANT,
                                          value=(20, 20, 20))
                cv2.putText(crop, st.name, (2, 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.3, (0, 255, 255), 1)
                tiles.append(crop)
            img = np.hstack(tiles)
            p2 = os.path.join(ROOT, "out", f"weld_row{row}_t{int(t)}.png")
            cv2.imencode(".png", img)[1].tofile(p2)
            print(p2)
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
