import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def overlay(path, t, out):
    d = json.load(open(os.path.join(ROOT, path), encoding="utf-8-sig"))
    board = np.asarray(d["roi_main_board"]["quad"], np.float32)
    rings = d.get("roi_weld_rings") or []
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 30)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return
    vis = frame.copy()
    cv2.polylines(vis, [np.int32(board)], True, (0, 255, 255), 2)
    for r in rings:
        q = np.asarray(r["quad"], np.float32)
        row = int(r.get("row", r.get("extra", {}).get("row", 0)))
        col = (0, 0, 255) if row % 2 == 0 else (0, 255, 0)
        cv2.polylines(vis, [np.int32(q)], True, col, 1)
    p = os.path.join(ROOT, "out", out)
    cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tofile(p)
    print(p)


overlay("config/roi.json", 26.4, "roi_json_rings_264.jpg")
overlay("config/roi.json", 15.0, "roi_json_rings_150.jpg")
