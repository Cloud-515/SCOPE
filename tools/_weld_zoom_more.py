"""放大检查指定环 24s/66s 的实际墨线位置与 ROI 关系。"""
import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

OUT = ROOT + r"\out\_weld_cl01"
roi = RoiConfig(ConfigStore(ROOT + r"\config").load_calibration("CL01").to_roi_dict())
a = cv2.imread(OUT + r"\rect_24.png")
b = cv2.imread(OUT + r"\rect_44.0.png")
names = sys.argv[1:] or ["R0C1", "R1C2", "R1C8", "R1C1", "R3C11", "R0C7"]
tiles = []
for name in names:
    i = next(j for j, r in enumerate(roi.rings) if r.name == name)
    x, y, w, h = roi.ring_rects[i]
    pad = 10
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(a.shape[1], x + w + pad), min(a.shape[0], y + h + pad)
    pa, pb = a[y0:y1, x0:x1].copy(), b[y0:y1, x0:x1].copy()
    for p in (pa, pb):
        cv2.rectangle(p, (x - x0, y - y0), (x - x0 + w, y - y0 + h), (0, 0, 255), 1)
        # 画叉标中心
        cv2.drawMarker(p, (x - x0 + w // 2, y - y0 + h // 2), (0, 255, 0),
                       cv2.MARKER_CROSS, 6, 1)
    row = np.hstack([pa, pb])
    row = cv2.resize(row, None, fx=7, fy=7, interpolation=cv2.INTER_NEAREST)
    cv2.putText(row, f"{name} 24s | 66s", (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 2)
    tiles.append(row)
hmax = max(t.shape[0] for t in tiles)
wmax = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                            cv2.BORDER_CONSTANT, value=0) for t in tiles]
cv2.imwrite(OUT + r"\zoom_more.png", np.vstack(tiles))
print("saved", names)
