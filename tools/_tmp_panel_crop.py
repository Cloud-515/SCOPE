import cv2
import numpy as np

for t in ("008.4", "009.2", "012.5", "013.6", "014.6", "016.0"):
    im = cv2.imread(f"out/screw_diag/renders/t{t}.png")
    if im is None:
        continue
    crop = im[30:260, 0:560]
    big = cv2.resize(crop, None, fx=2.2, fy=2.2, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", big)
    if ok:
        buf.tofile(f"out/screw_diag/renders/panel_{t}.png")
        print("saved", t)
