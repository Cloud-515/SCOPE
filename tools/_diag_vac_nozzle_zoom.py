"""吸尘接触段放大：裁剪吸嘴附近，观察悬空/接触的视觉差异。"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_vac_diag")
TS = [63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74]


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    imgs = []
    for t in TS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        crop = fr[180:860, 1120:1920].copy()
        crop = cv2.resize(crop, (800, 680))
        cv2.putText(crop, f"{t}s", (16, 56), cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 255), 3, cv2.LINE_AA)
        imgs.append(crop)
    cols = 3
    rows = [np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)]
    sheet = np.vstack(rows)
    p = os.path.join(OUT, "nozzle_zoom_63_74.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", p, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
