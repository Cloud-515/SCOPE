#!/usr/bin/env python
"""把 CL01 环框同时画到 15s 与 26.4s 原始帧，判断环框是按哪个时刻标的。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> None:
    d = json.load(open(os.path.join(ROOT, "config", "calib", "CL01.json"),
                       encoding="utf-8-sig"))
    groups = {g["name"]: g for g in d["groups"]}
    rings = groups["weld_rings"]["rois"]
    board = np.asarray(groups["main_board"]["rois"][0]["quad"], np.float32)
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    for tt in (15.0, 26.4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * 30)))
        ok, frame = cap.read()
        if not ok:
            continue
        vis = frame.copy()
        cv2.polylines(vis, [np.int32(board)], True, (0, 255, 255), 2)
        for r in rings:
            q = np.asarray(r["quad"], np.float32)
            row = int(r["extra"]["row"])
            col = (0, 0, 255) if row % 2 == 0 else (0, 255, 0)
            cv2.polylines(vis, [np.int32(q)], True, col, 1)
        p = os.path.join(ROOT, "out", f"ring_overlay_{int(tt * 10)}.jpg")
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            buf.tofile(p)
        print(p)
    cap.release()


if __name__ == "__main__":
    main()
