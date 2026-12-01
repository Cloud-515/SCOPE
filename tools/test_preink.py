"""合成图验证 preink 分支：基线里已有黑线时 accept/review 的行为。"""
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

roi = RoiConfig.load("config/roi.json")
for mode in ("review", "accept"):
    det = WeldMarkDetector(roi, preink_mode=mode)
    i = next(k for k, s in enumerate(det.states) if s.name == "R0C3")
    g = det._geom[i]
    h, w = roi.rect_size[1], roi.rect_size[0]
    gray = np.full((h, w), 60, np.uint8)
    crop = gray[g["y0"]:g["y1"], g["x0"]:g["x1"]]
    crop[g["poly"]] = 200
    # 在焊环中心画一条 20x2 的黑线
    cx = int((g["x0"] + g["x1"]) / 2)
    cy = int((g["y0"] + g["y1"]) / 2)
    cv2.line(gray, (cx - 10, cy), (cx + 10, cy), 0, 2)
    v = gray.copy()
    s = np.zeros_like(gray)
    y0, y1, x0, x1 = g["y0"], g["y1"], g["x0"], g["x1"]
    frames_patch = [(gray[y0:y1, x0:x1], v[y0:y1, x0:x1],
                     s[y0:y1, x0:x1], 0.0)] * 10
    d = det._build_base(i, frames_patch)
    det._base[i] = d
    det._apply_preink(i, d)
    st = det.states[i]
    print(mode, "preink", st.preink, "marked", st.marked, "state", st.state,
          "line_ratio", round(st.line_ratio, 4))
