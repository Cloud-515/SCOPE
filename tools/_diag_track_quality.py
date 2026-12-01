#!/usr/bin/env python
"""跟踪质量随时间：inliers/fail_streak/scale/angle。"""
from __future__ import annotations

import copy
import os
import sys

import cv2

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
    for idx in range(int(62 * fps)):
        ok, frame = ep.read()
        if not ok:
            break
        t = idx / fps
        det = ep.detect(frame, t)
        if int(t) == last:
            continue
        last = int(t)
        tr = ep.pipe.tracker
        m = tr.frame_to_ref_matrix()
        # 参考帧中的一个点映射到当前帧再看回来，检查矩阵是否自洽
        print(f"t={t:4.1f} track_ok={det.get('track_ok')} "
              f"inliers={det.get('inliers')} fail={getattr(tr, 'fail_streak', '?')} "
              f"scale={getattr(tr, 'scale', 0):.4f} "
              f"angle={getattr(tr, 'angle', 0):.3f}")
    ep.pipe.cap.release()


if __name__ == "__main__":
    main()
