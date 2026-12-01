"""验证：吸尘前后焊环外观是否发生持久变化（用于“擦过才算”判据）。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SCOPE_App"))

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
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

    def grab(t):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            return None
        tracker.update(fr)
        return roi.to_rectified(fr, tracker.frame_to_ref_matrix())

    pre = grab(66.0)
    post = grab(86.0)
    if pre is None or post is None:
        print("grab failed")
        return 1
    cv2.imwrite(os.path.join(OUT, "pre_66_rect.png"), pre)
    cv2.imwrite(os.path.join(OUT, "post_86_rect.png"), post)
    pg = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY).astype(np.int16)
    qg = cv2.cvtColor(post, cv2.COLOR_BGR2GRAY).astype(np.int16)
    diff = np.abs(qg - pg).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "diff_66_86.png"),
                cv2.applyColorMap(np.clip(diff * 3, 0, 255).astype(np.uint8),
                                  cv2.COLORMAP_JET))
    print("ring  pre_mean post_mean  delta")
    for r in roi.rings:
        x, y, w, h = r.rect_in(roi.H_board)
        a = pg[y:y + h, x:x + w]
        b = qg[y:y + h, x:x + w]
        print(f"{r.name:6s} {a.mean():8.1f} {b.mean():9.1f} {b.mean() - a.mean():7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
