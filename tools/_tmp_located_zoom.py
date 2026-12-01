"""把定位到的参考截图位置在对应时刻放大输出，核对参考图来源。"""
import os

import cv2
import numpy as np

VIDEO = "参考视频.mp4"
OUT = "out/screw_diag/located"
os.makedirs(OUT, exist_ok=True)
ITEMS = [
    ("lt_screw", 9.499463680843057, (136, 318), (65, 47)),
    ("lb_screw", 9.499463680843057, (54, 523), (75, 62)),
    ("rb_screw", 2.833173378497052, (488, 455), (70, 58)),
    ("lt_none", 13.832552377367959, (212, 260), (70, 52)),
    ("lb_none", 13.832552377367959, (132, 439), (82, 67)),
    ("rt_none", 5.333032241876803, (1062, 386), (79, 67)),
    ("rb_none", 5.333032241876803, (1092, 635), (79, 63)),
]
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
for name, t, (x, y), (w, h) in ITEMS:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
    ok, fr = cap.read()
    if not ok:
        continue
    pad = 50
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = fr[y0:y + h + pad, x0:x + w + pad]
    big = cv2.resize(crop, (crop.shape[1] * 5, crop.shape[0] * 5),
                     interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(big, ((x - x0) * 5, (y - y0) * 5),
                  ((x - x0 + w) * 5, (y - y0 + h) * 5), (0, 255, 0), 2)
    cv2.putText(big, f"{name} t={t:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", big)
    if ok:
        buf.tofile(os.path.join(OUT, f"{name}.png"))
        print("saved", name, big.shape)
cap.release()
