"""用梯度模板匹配做逐环局部对齐，检查 24s->66s 的残余位移。"""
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
store = ConfigStore(ROOT + r"\config")
roi = RoiConfig(store.load_calibration("CL01").to_roi_dict())
params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
weld = WeldMarkDetector(roi, **params)
a = cv2.imread(OUT + r"\rect_24.png")
b = cv2.imread(OUT + r"\rect_66.png")
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

names = sys.argv[1:] or ["R0C1", "R1C2", "R1C8", "R1C1", "R3C11", "R0C7",
                         "R1C6", "R1C4", "R1C0"]
for name in names:
    i = next(j for j, r in enumerate(roi.rings) if r.name == name)
    g = weld._geom[i]
    x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
    ba = ga[y0:y1, x0:x1].astype(np.float32)
    bb = gb[y0:y1, x0:x1].astype(np.float32)
    # 梯度模板：对光照不敏感
    def grad(x):
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)
    tg, ig = grad(ba), grad(bb)
    pad = 12
    ip = cv2.copyMakeBorder(ig, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(ip, tg, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    dx, dy = loc[0] - pad, loc[1] - pad
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    ba_w = cv2.warpAffine(ba, M, (ba.shape[1], ba.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 亮度增益
    gain = float(np.percentile(bb, 85) / max(1.0, np.percentile(ba_w, 85)))
    diff = ba_w * gain - bb
    # 与 _pad_align 的平移对比
    info = weld._build_base(i, [(ba.astype(np.uint8),
                                 cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 2],
                                 cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 1],
                                 0.0)] * 6)
    m = ((cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 2] > weld.pad_v_min)
         & (cv2.cvtColor(b[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 1] < weld.pad_s_max)
         & g["poly"]).astype(np.uint8)
    n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        pcx, pcy = cent[k]
        area = st[k, cv2.CC_STAT_AREA]
    else:
        pcx = pcy = area = 0
    print(f"{name}: tm dx={dx} dy={dy} score={mx:.3f} | pad centroid "
          f"dx={pcx-info['pad_c'][0]:.1f} dy={pcy-info['pad_c'][1]:.1f} "
          f"area_ratio={area/max(1,info['pad_area']):.2f}")
    panels = []
    for arr, lab_ in ((ba_w, "base_tm"), (bb, "cur"),
                      (np.clip(diff, 0, 90), "diff")):
        p = np.clip(arr, 0, 255).astype(np.uint8)
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
        p = cv2.resize(p, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        cv2.putText(p, lab_, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        panels.append(p)
    cv2.imwrite(OUT + rf"\tm_{name}.png", np.hstack(panels))
