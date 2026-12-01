"""逐环高倍对比：24s(无墨) | 66s(已画) | 差分。用于确认每环真实墨线与 ROI 覆盖关系。"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, r"E:\c#code\SCOPE")
from scope.roi import RoiConfig  # noqa: E402

OUT = r"E:\c#code\SCOPE\out\_weld_ref"
roi = RoiConfig.load(r"E:\c#code\SCOPE\config\roi.json")
a = cv2.imread(os.path.join(OUT, "rect_24_0.png"))
b = cv2.imread(os.path.join(OUT, "rect_66_0.png"))
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)

groups = {
    "missing": ["R0C10", "R1C6", "R1C10", "R1C12", "R2C3"],
    "ok": ["R1C4", "R2C5", "R3C6", "R0C7"],
}
W, H = roi.rect_size
idx = {r.name: (i, r) for i, r in enumerate(roi.rings)}
for gname, names in groups.items():
    tiles = []
    for name in names:
        i, r = idx[name]
        quad = np.asarray(r.quad, np.float32).reshape(-1, 1, 2)
        poly = cv2.perspectiveTransform(quad, roi.H_board).reshape(-1, 2)
        x0 = max(0, int(poly[:, 0].min()) - 10)
        y0 = max(0, int(poly[:, 1].min()) - 10)
        x1 = min(W, int(poly[:, 0].max()) + 10)
        y1 = min(H, int(poly[:, 1].max()) + 10)
        pa = a[y0:y1, x0:x1].copy()
        pb = b[y0:y1, x0:x1].copy()
        pl = (poly - [x0, y0]).astype(np.int32)
        cv2.polylines(pa, [pl], True, (0, 0, 255), 1)
        cv2.polylines(pb, [pl], True, (0, 0, 255), 1)
        d = np.clip(ga[y0:y1, x0:x1].astype(np.int16) -
                    gb[y0:y1, x0:x1].astype(np.int16), 0, 255).astype(np.uint8)
        d = cv2.applyColorMap(d, cv2.COLORMAP_JET)
        row = np.hstack([pa, pb, d])
        row = cv2.resize(row, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.putText(row, f"{name}  24s | 66s | diff", (5, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(row)
    hmax = max(t.shape[0] for t in tiles)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for t in tiles]
    cv2.imwrite(os.path.join(OUT, f"zoom_{gname}.png"), np.vstack(tiles))
    print("saved", gname)

# 打印 ROI 尺寸与墨线位置关系
print("ring   rect(x,y,w,h)  region_area  pad_area  66 dark<110  66 dark<140")
for name, (i, r) in idx.items():
    x, y, w, h = roi.ring_rects[i]
    quad = np.asarray(r.quad, np.float32).reshape(-1, 1, 2)
    poly = cv2.perspectiveTransform(quad, roi.H_board).reshape(-1, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.round(poly))], 255)
    reg = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 127
    crop = gb[y:y + h, x:x + w]
    rm = reg[y:y + h, x:x + w]
    print(f"{name:6s} {str((x,y,w,h)):22s} {int(rm.sum()):5d}  "
          f"{float((crop[rm] < 110).mean()):.4f} {float((crop[rm] < 140).mean()):.4f}")
