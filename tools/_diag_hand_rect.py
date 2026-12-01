"""检查 70~82s 矫正视图里的手套检测数量（HandTarget）。"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.targets import HandTarget  # noqa: E402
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
    hand = HandTarget({"half_res": 1})
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    nxt = 69.0
    while idx < int(round(83.0 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        if t >= nxt:
            rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
            hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
            hands = hand.update(rect, hsv, gray, t)
            print(f"[{t:5.2f}s] hands={len(hands)} {hands}")
            nxt += 1.0
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
