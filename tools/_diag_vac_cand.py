"""调试点：目标候选各阶段通过数（70~76s）。"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import VacuumTarget  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    target = VacuumTarget({})
    target.set_board(roi.board_quad * 0.5)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    n = 0
    while idx < int(round(76.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if t >= 69.0:
            n += 1
            if n % 2 == 0:                     # 1/15s，与生产 tool_stride≈2 一致
                refv = tracker.warp_to_reference(frame)
                hsv = cv2.cvtColor(refv, cv2.COLOR_BGR2HSV)
                gray = cv2.cvtColor(refv, cv2.COLOR_BGR2GRAY)
                cand = target._candidate(refv, hsv)
                print(f"[{t:6.2f}s] cand={cand is not None} dbg={target.last_debug} "
                      f"locked={target.locked} hits={target._hits}")
                target._prev_dark = target._last_dark
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
