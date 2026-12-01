"""实验：68s 复位吸尘检测器，68~70s 建基线，统计 70~81s 环点亮情况。

用于判断：仅修正“启动时刻 + 基线时机”是否足以覆盖真实吸尘窗口。
"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.schema import coerce_params, ctor_kwargs  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import DustCoverageDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402


def main() -> int:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    recipe = store.load_recipe("RP01")
    roi = RoiConfig(calib.to_roi_dict())
    params = {}
    for s in recipe.steps:
        if s.step_key() == "vacuum":
            params = dict(s.params or {})
    clean, _ = coerce_params("dust_coverage", params)
    vac = DustCoverageDetector(roi, **ctor_kwargs(DustCoverageDetector.__init__, clean))
    print("ring_mode", vac.ring_mode, "confirm", vac.ring_confirm,
          "settle", vac.settle_s, "base_frames", vac.ring_base_frames)

    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    reset_t = 68.0
    started = False
    prev = set()
    while idx < int(round(82.0 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        tracker.update(frame)
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        if t >= reset_t and not started:
            vac.reset_counts()
            started = True
            print(f"[{t:.2f}s] reset")
        cov = vac.update(rect, t=t, gray=gray, hsv=hsv, active=started)
        if started:
            cur = {i for i in range(len(vac.ring_rects)) if vac._ring_visited[i]}
            for i in sorted(cur - prev):
                print(f"[{t:6.2f}s] +{vac.ring_labels[i]:5s} "
                      f"base={int(vac._ring_base_ready)} "
                      f"{vac.passed_count}/{vac.valid_count}")
            prev = cur
        idx += 1
    cap.release()
    print("final", vac.passed_count, "/", vac.valid_count,
          "coverage", f"{vac.coverage:.3f}", "done", vac.done)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
