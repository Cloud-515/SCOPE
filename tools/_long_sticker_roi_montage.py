#!/usr/bin/env python
"""裁出 CL01 的 long_sticker / long_edges ROI，检查 s2 远长边是否对齐。"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scope.config.store import ConfigStore  # noqa: E402


def imwrite_u(path, img):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if ok:
        buf.tofile(path)


def main():
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    view = calib.primary_view()
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(view.reference_time * 30))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("取帧失败")
    for group_name in ("long_sticker", "long_edges"):
        group = view.group(group_name)
        if group is None:
            print(group_name, "missing")
            continue
        tiles = []
        for roi in group.rois:
            q = np.asarray(roi.quad, np.float32).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(q.astype(np.int32))
            m = 40
            x0 = max(0, x - m)
            y0 = max(0, y - m)
            x1 = min(frame.shape[1], x + w + m)
            y1 = min(frame.shape[0], y + h + m)
            crop = frame[y0:y1, x0:x1]
            crop = cv2.resize(crop, (300, 180), interpolation=cv2.INTER_AREA)
            crop = cv2.copyMakeBorder(crop, 22, 4, 4, 4,
                                      cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(crop, f"{group_name} {roi.name}",
                        (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 255), 1)
            tiles.append(crop)
            print(f"{group_name} {roi.name} bbox=({x},{y},{w},{h}) quad={q.tolist()}")
        if tiles:
            img = np.hstack(tiles)
            p = os.path.join(ROOT, "out", f"roi_{group_name}.jpg")
            imwrite_u(p, img)
            print("->", p)


if __name__ == "__main__":
    main()
