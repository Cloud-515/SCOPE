import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 2385)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("read failed")

c28 = (1536, 437, 80, 68)
band28 = (1552, 453, 48, 36)
vis = frame.copy()
cv2.rectangle(vis, (c28[0], c28[1]), (c28[0] + c28[2], c28[1] + c28[3]),
              (255, 255, 255), 2)
cv2.rectangle(vis, (band28[0], band28[1]),
              (band28[0] + band28[2], band28[1] + band28[3]), (0, 165, 255), 2)
cv2.putText(vis, "DETECTOR OUTPUT", (c28[0] - 250, c28[1] - 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(vis, "tape box only / tip = none", (c28[0] - 250, c28[1] - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
x0, y0, x1, y1 = 1380, 360, 1760, 740
crop = vis[y0:y1, x0:x1]
crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
p = os.path.join(ROOT, "out", "f2385_detector_only.jpg")
cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(p)
print(p)
