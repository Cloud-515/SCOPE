#!/usr/bin/env python
"""s5 结束时缺失的 4 个环：看画面里是否真的没吸到。"""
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
    target = int(78 * fps)
    for idx in range(target + 1):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.track(frame)
        det = ep.detect(frame, t)
    rect = det.get("rect")
    vac = ep.pipe.vacuum
    items = {it["label"]: it for it in vac.ring_items()}
    print("coverage", vac.coverage, "passed", vac.passed_count)
    vis = rect.copy()
    for i, ring in enumerate(ep.pipe.roi.rings):
        q = np.int32(np.round(ep.pipe.roi.ref_quad_in_rect(ring.quad)))
        done = bool(vac._ring_visited[i])
        col = (90, 220, 90) if done else (60, 60, 255)
        cv2.polylines(vis, [q], True, col, 1)
        if not done:
            c = q.mean(axis=0).astype(int)
            cv2.putText(vis, ring.name, (c[0] - 14, c[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 255), 1)
    p = os.path.join(ROOT, "out", "dust_missing_t78.png")
    cv2.imencode(".png", vis)[1].tofile(p)
    print(p)
    for name in ("R3C0", "R3C1", "R3C10", "R3C11"):
        print(name, items.get(name))
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
