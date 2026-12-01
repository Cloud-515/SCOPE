"""吸尘器入场轨迹：64~70s 每 0.5s，宽裁剪观察吸嘴是否已经越过板面。"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_vac_diag")


def main() -> int:
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts = [64.0, 64.5, 65.0, 65.5, 66.0, 66.5, 67.0, 67.5,
          68.0, 68.5, 69.0, 69.5, 70.0, 70.5, 71.0, 71.5]
    ims = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        c = fr[80:560, 1150:1850].copy()
        c = cv2.resize(c, (700, 480), interpolation=cv2.INTER_AREA)
        cv2.putText(c, f"{t:g}s", (10, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (0, 255, 255), 3)
        ims.append(c)
    cols = 4
    rows = [np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]
    p = os.path.join(OUT, "approach_64_71.jpg")
    cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
