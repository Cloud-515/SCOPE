"""抽帧拼图：python tools/_make_sheet.py 44 64 2 输出名"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    a, b, step = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    name = sys.argv[4] if len(sys.argv) > 4 else "sheet"
    cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ts = np.arange(a, b + 1e-6, step)
    ims = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        if not ok:
            print("fail", t)
            continue
        im = cv2.resize(fr, (480, 270))
        cv2.putText(im, f"{t:g}s", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 255), 2)
        ims.append(im)
    cols = 4
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]
    out = os.path.join(ROOT, "out", "_vac_diag", f"{name}.jpg")
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
