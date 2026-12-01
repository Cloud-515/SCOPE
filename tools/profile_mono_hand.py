"""cProfile 黑白 HandTarget：定位优化后仍然慢的函数。"""
import cProfile
import pstats
import sys
from io import StringIO

import cv2

sys.path.insert(0, ".")
from scope.targets import HandTarget  # noqa: E402

cap = cv2.VideoCapture("参考视频.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.set(cv2.CAP_PROP_POS_FRAMES, int(26.0 * fps))
frames = []
for _ in range(40):
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()

ht = HandTarget({"mono": 1, "half_res": 1})
try:
    import json
    with open("config/roi.json", encoding="utf-8") as fh:
        ht.set_work_area(json.load(fh)["roi_main_board"]["quad"])
except Exception:
    pass

pr = cProfile.Profile()
pr.enable()
for i, f in enumerate(frames):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    mb = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(mb, cv2.COLOR_BGR2HSV)
    ht.update(mb, hsv, g, i / fps)
pr.disable()
s = StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumtime").print_stats(25)
print(s.getvalue())
