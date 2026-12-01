"""吸嘴接触瞬间放大：裁剪原始帧吸嘴附近并 3x 放大，观察到板面的贴合/阴影。"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_vac_diag")


def main() -> int:
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ims = []
    for t in [68.0, 68.5, 69.0, 69.5, 70.0, 70.5, 71.0, 71.5,
              72.0, 72.5, 73.0, 73.5]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        crop = fr[80:400, 1400:1800].copy()
        crop = cv2.resize(crop, None, fx=3.0, fy=3.0,
                          interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, f"{t:g}s", (12, 46), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (0, 255, 255), 3, cv2.LINE_AA)
        ims.append(crop)
    cols = 4
    rows = [np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]
    p = os.path.join(OUT, "contact_zoom_68_73.jpg")
    cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
