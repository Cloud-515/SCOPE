"""输出 70.2s 的稳像参考视图（带 100px 网格），并打印吸嘴局部 HSV 统计。"""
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
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ref_idx = int(round(calib.reference_time * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    ok, ref = cap.read()
    assert ok
    tracker = SceneTracker(ref, scale=0.5, model="homography")
    tracker.reset(ref)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    target = int(round(70.2 * fps))
    while idx <= target:
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx == target:
            refv = tracker.warp_to_reference(frame)
            im = refv.copy()
            for x in range(0, im.shape[1], 100):
                cv2.line(im, (x, 0), (x, im.shape[0]), (0, 255, 0), 1)
                cv2.putText(im, str(x), (x + 2, 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
            for y in range(0, im.shape[0], 100):
                cv2.line(im, (0, y), (im.shape[1], y), (0, 255, 0), 1)
                cv2.putText(im, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
            cv2.polylines(im, [np.int32(np.round(roi.board_quad))], True,
                          (255, 200, 0), 2)
            cv2.imwrite(os.path.join(OUT, "ref70_grid.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(os.path.join(OUT, "ref70_full.jpg"), refv,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            print("saved ref70_grid.jpg / ref70_full.jpg", refv.shape)
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
