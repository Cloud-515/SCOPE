#!/usr/bin/env python
"""把 CL01 / roi.json 的四角 ROI 在参考帧上裁出来，拼图检查是否对齐。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.config.schema import Calibration  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402


def imwrite_u(path, img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(path)


def montage(calib, tag, video):
    view = calib.primary_view()
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(view.reference_time * 30))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(tag, "read fail")
        return
    group = view.group("corners")
    tiles = []
    if group:
        for roi in group.rois:
            q = np.asarray(roi.quad, np.float32).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(q.astype(np.int32))
            m = 30
            x0 = max(0, x - m)
            y0 = max(0, y - m)
            x1 = min(frame.shape[1], x + w + m)
            y1 = min(frame.shape[0], y + h + m)
            crop = frame[y0:y1, x0:x1]
            crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            crop = cv2.copyMakeBorder(crop, 20, 4, 4, 4,
                                      cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(crop, f"{tag} {roi.name}", (4, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(crop)
    if not tiles:
        return
    row = np.hstack(tiles)
    imwrite_u(os.path.join(ROOT, "out", f"corner_{tag}.jpg"), row)
    print(tag, "->", os.path.join(ROOT, "out", f"corner_{tag}.jpg"))


def main():
    store = ConfigStore(os.path.join(ROOT, "config"))
    cl01 = store.load_calibration("CL01")
    with open(os.path.join(ROOT, "config", "roi.json"), "r",
              encoding="utf-8") as f:
        old = Calibration.from_roi_dict(json.load(f), "ROIOLD", "旧 roi")
    video = os.path.join(ROOT, "参考视频.mp4")
    montage(cl01, "CL01", video)
    montage(old, "roi", video)


if __name__ == "__main__":
    main()
