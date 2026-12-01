"""保存黑白手部掩膜，肉眼检查前景/开运算是否把袖子/反光带进来。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scope.targets import HandTarget  # noqa: E402

video = sys.argv[1] if len(sys.argv) > 1 else "参考视频.mp4"
samples = [float(x) for x in sys.argv[2:]] or [26.4, 45, 55, 60]
out = "out/mono_test/masks"
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
t0, t1 = min(samples) - 4, max(samples) + 0.2
cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t0 * fps)))
ht = HandTarget({"mono": 1, "half_res": 1})
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = t0 + i / fps
    if t > t1:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(mb, cv2.COLOR_BGR2HSV)
    pos = ht.update(mb, hsv, gray, t)
    if any(abs(t - s) < 0.5 / fps for s in samples):
        mask = ht.last_mask if ht.last_mask is not None else np.zeros_like(gray)
        if mask.shape[:2] != gray.shape[:2]:
            mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        vis = cv2.addWeighted(mb, 0.55, mask3, 0.45, 0)
        for x, y in pos:
            cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.imwrite(os.path.join(out, f"t{t:05.1f}.png"), vis)
        print(t, "pos", [(round(x, 0), round(y, 0)) for x, y in pos],
              "mask_px", int((mask > 0).sum()))
    i += 1
cap.release()
