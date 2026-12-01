import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cap = cv2.VideoCapture(os.path.join(ROOT, "参考视频.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 2385)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("read failed")

# 标注：cand28=只看到胶带；真值尖端；cand27=板上假候选
c28 = (1536, 437, 80, 68)
band28 = (1552, 453, 48, 36)
c27 = (493, 390, 126, 91)
tip = (1555, 631)
vis = frame.copy()
cv2.rectangle(vis, (c28[0], c28[1]), (c28[0] + c28[2], c28[1] + c28[3]),
              (255, 255, 255), 2)
cv2.rectangle(vis, (band28[0], band28[1]),
              (band28[0] + band28[2], band28[1] + band28[3]), (0, 165, 255), 2)
cv2.putText(vis, "cand28: only tape detected", (c28[0] - 150, c28[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
cv2.drawMarker(vis, tip, (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
cv2.circle(vis, tip, 9, (0, 0, 255), 2)
cv2.putText(vis, "TRUE TIP (1555,631)", (tip[0] + 14, tip[1] + 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
cv2.rectangle(vis, (c27[0], c27[1]), (c27[0] + c27[2], c27[1] + c27[3]),
              (0, 255, 255), 1)
cv2.putText(vis, "cand27: false", (c27[0], c27[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
cv2.line(vis, (c28[0] + 40, c28[1] + c28[3]), (tip[0], tip[1] - 12),
         (0, 0, 255), 1)
cv2.putText(vis, "tape 126px above tip", (c28[0] - 60, c28[1] + c28[3] + 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
p1 = os.path.join(ROOT, "out", "f2385_annotated.jpg")
cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(p1)

# 右侧放大：看手、胶带、真值尖端和吸嘴是否可见
x0, y0, x1, y1 = 1380, 360, 1760, 740
crop = vis[y0:y1, x0:x1]
crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
p2 = os.path.join(ROOT, "out", "f2385_zoom.jpg")
cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(p2)
print(p1)
print(p2)
