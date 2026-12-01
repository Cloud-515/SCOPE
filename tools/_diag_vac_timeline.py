"""吸尘段目视诊断：抽关键帧拼时间线，叠加焊环框（CL01 平面坐标）。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

TS = [60, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74, 76, 78, 80, 84, 86, 88]
OUT = os.path.join(ROOT, "out", "_vac_diag")


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())

    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    imgs = []
    for t in TS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        im = fr.copy()
        for r in roi.rings:
            pts = np.int32(np.round(r.quad))
            cv2.polylines(im, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
        bq = np.int32(np.round(roi.board_quad))
        cv2.polylines(im, [bq], True, (255, 200, 0), 2, cv2.LINE_AA)
        cv2.putText(im, f"{t}s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6, (0, 255, 255), 3, cv2.LINE_AA)
        imgs.append(cv2.resize(im, (640, 360)))
    cols = 3
    rows = [np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)]
    sheet = np.vstack(rows)
    p = os.path.join(OUT, "timeline_60_88.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", p, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
