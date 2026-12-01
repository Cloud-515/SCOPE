#!/usr/bin/env python
"""对比 s1 四角：CL01 顶面标定 vs roi.json 旧标定。"""
from __future__ import annotations

import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "SCOPE_App") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.schema import Calibration  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from app.services.engine import EnginePipeline  # noqa: E402


def run(calib, tag: str):
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = store.load_recipe("RP01")
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    det = None
    for idx in range(int(20 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        det = ep.detect(frame, idx / fps)
    print(f"\n== {tag} ref={calib.reference_time}")
    for c in (det or {}).get("corners") or []:
        print(f"  {getattr(c, 'name', '?'):8s} state={getattr(c, 'state', '-')} "
              f"removed={int(bool(getattr(c, 'removed', False)))} "
              f"done={int(bool(getattr(c, 'done', False)))} "
              f"stable={getattr(c, 'stable_frames', '-')} "
              f"contrast={getattr(c, 'contrast', 0):.1f} "
              f"metal={getattr(c, 'metal_area', 0)}")
    ep.pipe.cap.release()


def main():
    store = ConfigStore(os.path.join(ROOT, "config"))
    cl01 = store.load_calibration("CL01")
    with open(os.path.join(ROOT, "config", "roi.json"), "r",
              encoding="utf-8") as f:
        roi = json.load(f)
    old = Calibration.from_roi_dict(roi, "ROIOLD", "旧 roi.json")
    run(cl01, "CL01")
    run(old, "roi.json")


if __name__ == "__main__":
    main()
