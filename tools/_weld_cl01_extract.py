"""按生产标定 CL01 抽取任意时刻的矫正图（默认 24s/66s 参考对）。

用法:
    python tools/_weld_cl01_extract.py            # 24s、66s
    python tools/_weld_cl01_extract.py 30.5 31.5  # 自定义时刻
输出 out/_weld_cl01/rect_<时刻>.png
"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

VIDEO = os.path.join(ROOT, "参考视频.mp4")
OUT = os.path.join(ROOT, "out", "_weld_cl01")


def main() -> None:
    times = [float(x) for x in sys.argv[1:]] or [24.0, 66.0]
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ref_idx = int(round(roi.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    want = {int(round(t * fps)): t for t in times}
    # 只向前跟踪；早于参考帧的时刻需要倒序跟踪，这里不做
    while want:
        ok, fr = cap.read()
        if not ok:
            break
        tracker.update(fr)
        if idx in want:
            t = want.pop(idx)
            rect = roi.to_rectified(fr, tracker.frame_to_ref_matrix())
            p = os.path.join(OUT, f"rect_{t:g}.png")
            cv2.imwrite(p, rect)
            print("saved", p)
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()
