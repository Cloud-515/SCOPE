#!/usr/bin/env python
"""板面特征在原始帧中的位移 vs 跟踪矩阵补偿后的参考坐标。

若原始帧里板子下移、而映射回参考帧后仍下移，说明跟踪矩阵没跟上板子。
"""
from __future__ import annotations

import copy
import json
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
    d = json.load(open(os.path.join(ROOT, "config", "calib", "CL01.json"),
                       encoding="utf-8-sig"))
    rings = {g["name"]: g for g in d["groups"]}["weld_rings"]["rois"]
    ring = next(r for r in rings if r["name"] == "R1C6")
    cx, cy = ring["extra"]["center"]
    print("ring R1C6 ref center", cx, cy)

    store = ConfigStore(os.path.join(ROOT, "config"))
    ep = EnginePipeline(store.load_station("ST01"),
                        copy.deepcopy(store.load_recipe("RP01")),
                        store.load_calibration("CL01"))
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    patch = None
    marks = [15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    mi = 0
    for idx in range(int(62 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        ep.detect(frame, t)
        if mi >= len(marks) or t + 1e-6 < marks[mi]:
            continue
        mi += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0, y0 = int(cx - 35), int(cy - 35)
        if patch is None:
            patch = gray[y0:y0 + 70, x0:x0 + 70].copy()
            print(f"t={t:.1f} ref raw=({cx:.0f},{cy:.0f})")
            continue
        # 在参考位置附近搜索
        sx0, sy0 = max(0, x0 - 160), max(0, y0 - 160)
        sx1 = min(gray.shape[1], x0 + 70 + 160)
        sy1 = min(gray.shape[0], y0 + 70 + 160)
        search = gray[sy0:sy1, sx0:sx1]
        res = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        rx = sx0 + loc[0] + 35
        ry = sy0 + loc[1] + 35
        m = ep.pipe.tracker.frame_to_ref_matrix()
        p = cv2.perspectiveTransform(
            np.asarray([[[rx, ry]]], np.float32), m).reshape(2)
        print(f"t={t:4.1f} raw=({rx:6.1f},{ry:6.1f}) score={score:.3f} "
              f"-> ref=({p[0]:6.1f},{p[1]:6.1f}) dref=({p[0]-cx:+.1f},{p[1]-cy:+.1f})")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
