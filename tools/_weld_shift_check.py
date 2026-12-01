"""检查 30.5s 与 32.5/40/44/50/60/66s 矫正图的全局/逐环位移。"""
from __future__ import annotations

import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

OUT = ROOT + r"\out\_weld_cl01"
roi = RoiConfig(ConfigStore(ROOT + r"\config").load_calibration("CL01").to_roi_dict())
params = dict(ConfigStore(ROOT + r"\config").load_recipe("RP01").detector_params()
              .get("weld_mark", {}))
weld = WeldMarkDetector(roi, **params)
ref = cv2.cvtColor(cv2.imread(OUT + r"\rect_30.5.png"), cv2.COLOR_BGR2GRAY)


def tm_shift(ba, bb, pad=12):
    gx = cv2.Sobel(ba.astype(np.float32), cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(ba.astype(np.float32), cv2.CV_32F, 0, 1, 3)
    tg = cv2.magnitude(gx, gy)
    gx = cv2.Sobel(bb.astype(np.float32), cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(bb.astype(np.float32), cv2.CV_32F, 0, 1, 3)
    ig = cv2.magnitude(gx, gy)
    ip = cv2.copyMakeBorder(ig, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(ip, tg, cv2.TM_CCOEFF_NORMED)
    _, sc, _, loc = cv2.minMaxLoc(res)
    return loc[0] - pad, loc[1] - pad, sc


for name in ("32.5", "40", "44", "50", "60", "66"):
    p = OUT + rf"\rect_{name}.png"
    import os
    if not os.path.exists(p):
        continue
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    shifts = []
    for r in roi.rings:
        # 用环中心附近 40x40 做模板，避免整幅同纹理
        x, y, w, h = roi.ring_rects[[q.name for q in roi.rings].index(r.name)]
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = max(0, cx - 20), max(0, cy - 20)
        ba = ref[y0:y0 + 40, x0:x0 + 40]
        bb = img[y0:y0 + 40, x0:x0 + 40]
        if ba.shape != (40, 40) or bb.shape != (40, 40):
            continue
        dx, dy, sc = tm_shift(ba, bb)
        shifts.append((dx, dy, sc))
    arr = np.array([(s[0], s[1]) for s in shifts])
    print(f"{name}: n={len(shifts)} |dx|,|dy| max={np.abs(arr).max(0)} "
          f"mean={arr.mean(0).round(2)} | >6px: {int((np.abs(arr) > 6).sum())} "
          f"score_min={min(s[2] for s in shifts):.2f}")
