"""v6 调试：逐 0.25s 打印 VacuumTarget 的锁定/位置/板内状态。"""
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
from scope.targets import VacuumTarget  # noqa: E402
from scope.tracking import SceneTracker  # noqa: E402

OUT = os.path.join(ROOT, "out", "_vac_diag")
TS = list(np.arange(46, 88.5, 0.25))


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
    target = VacuumTarget({})
    target.set_board(roi.board_quad * 0.5)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    idx = ref_idx
    wanted = {int(round(t * fps)): t for t in TS}
    saved = 0
    while idx < int(round(88.5 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        tracker.update(frame)
        if idx in wanted:
            t = wanted[idx]
            refv = tracker.warp_to_reference(frame)
            hsv = cv2.cvtColor(refv, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(refv, cv2.COLOR_BGR2GRAY)
            target.update(refv, hsv, gray, t)
            print(f"[{t:6.2f}s] locked={target.locked} conf={target.conf:.2f} "
                  f"band={None if target.band is None else tuple(round(v) for v in target.band)} "
                  f"tip={None if target.tip is None else tuple(round(v) for v in target.tip)} "
                  f"in={target.in_board} seen={target.seen_in_board_s:.2f} "
                  f"| {target.last_info}")
            if saved < 20 and t in (50, 54, 58, 62, 66, 68, 69, 70, 70.25, 70.5,
                                    71, 72, 74, 76, 78, 80, 81, 82):
                im = refv.copy()
                cv2.polylines(im, [np.int32(np.round(roi.board_quad * 0.5))],
                              True, (255, 200, 0), 2)
                if target.tip is not None:
                    p = (int(round(target.tip[0])), int(round(target.tip[1])))
                    cv2.drawMarker(im, p, (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
                if target.band is not None:
                    p = (int(round(target.band[0])), int(round(target.band[1])))
                    cv2.drawMarker(im, p, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
                cv2.putText(im, f"{t:g}s L={int(target.locked)} in={int(target.in_board)}",
                            (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.imwrite(os.path.join(OUT, f"vt_{t:g}.jpg"), im,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                saved += 1
        idx += 1
    cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
