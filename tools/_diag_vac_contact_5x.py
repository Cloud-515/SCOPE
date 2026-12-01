"""接触瞬间 5x 放大：观察吸嘴与板面之间的缝隙/阴影。"""
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "_vac_diag")


def main() -> int:
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts = [69.6, 69.8, 70.0, 70.2, 70.4, 70.6, 70.8, 71.0]
    ims = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            continue
        c = fr[150:380, 1480:1720].copy()
        c = cv2.resize(c, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, f"{t:g}s", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3)
        ims.append(c)
    sheet = np.vstack([np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)])
    p = os.path.join(OUT, "contact_5x.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
