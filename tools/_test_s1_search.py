#!/usr/bin/env python
"""测试 s1 放大角块搜索窗能否找回上两角。"""
from __future__ import annotations

import copy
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


def run(patch: int, expand: float):
    store = ConfigStore(os.path.join(ROOT, "config"))
    station = store.load_station("ST01")
    recipe = copy.deepcopy(store.load_recipe("RP01"))
    for st in recipe.steps:
        if st.detector == "corner_shim":
            st.params["patch_size"] = patch
            st.params["search_expand"] = expand
    calib = store.load_calibration("CL01")
    ep = EnginePipeline(station, recipe, calib)
    ep.seek(0)
    fps = float(ep.pipe.cap.get(cv2.CAP_PROP_FPS) or 30.0)
    det = None
    for idx in range(int(20 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        ep.track(frame)
        det = ep.detect(frame, idx / fps)
    print(f"\n== patch={patch} expand={expand}")
    for c in (det or {}).get("corners") or []:
        print(f"  {getattr(c, 'name', '?'):8s} state={getattr(c, 'state', '-')} "
              f"removed={int(bool(getattr(c, 'removed', False)))} "
              f"done={int(bool(getattr(c, 'done', False)))} "
              f"stable={getattr(c, 'stable_frames', '-')} "
              f"contrast={getattr(c, 'contrast', 0):.1f} "
              f"metal={getattr(c, 'metal_area', 0)}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    run(80, 1.25)
    run(120, 1.8)
    run(140, 2.0)
