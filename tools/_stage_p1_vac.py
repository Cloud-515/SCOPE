"""P1 吸尘 v2 验证：帧差作用点 + 圆盘热力图，出关键帧效果图。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scope.config.store import ConfigStore
from scope.detectors import DustCoverageDetector
from scope.roi import RoiConfig
from scope.tracking import SceneTracker

VIDEO = "参考视频.mp4"
REF_T = 15.0
ACTIVE_T = 66.0
END_T = 89.0
SNAP_T = [68, 72, 76, 80, 84, 87]
OUT = os.path.join("frames", "_diag", "p1_vac")


def main():
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore("config")
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    vac = DustCoverageDetector(roi)

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(REF_T * fps))
    end_idx = int(round(END_T * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)

    snap = set(int(round(t * fps)) for t in SNAP_T)
    idx = ref_idx
    while idx < end_idx:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        t = idx / fps
        rect = roi.to_rectified(frame, tracker.frame_to_ref_matrix())
        gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
        active = t >= ACTIVE_T
        cov = vac.update(rect, t=t, gray=gray, hsv=hsv, active=active)
        if idx in snap:
            img = rect.copy()
            heat = vac.heat_overlay(roi.rect_size)
            a = (heat[:, :, 3:4].astype(np.float32) / 255.0) * 0.55
            img = (img.astype(np.float32) * (1 - a) +
                   heat[:, :, :3].astype(np.float32) * a).astype(np.uint8)
            if vac.tip is not None:
                cx, cy = int(round(vac.tip[0])), int(round(vac.tip[1]))
                cv2.drawMarker(img, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
                cv2.circle(img, (cx, cy), vac.radius_px, (0, 255, 255), 2)
            cv2.putText(img, "t=%.1fs cov=%.1f%% tip=%s fg=%.2f" % (
                t, cov * 100, str(vac.tip), vac.last_fg_ratio),
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                cv2.LINE_AA)
            p = os.path.join(OUT, "vac_%d.png" % int(round(t)))
            cv2.imwrite(p, img)
            print("t=%.1f active=%s cov=%.1f%% tip=%s fg=%.2f -> %s" % (
                t, active, cov * 100, vac.tip, vac.last_fg_ratio, p))
        idx += 1
    cap.release()


if __name__ == "__main__":
    main()
