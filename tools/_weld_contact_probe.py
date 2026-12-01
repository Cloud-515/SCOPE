"""检查 66s 各环的暗像素构成：为什么 dark_frac>=0.14 会被误判成接触。

对每个环在 66s 矫正图上计算（与检测器同口径）：
  dark_all = cur < 0.70*ref_pmed（poly 内）
  dark_pad = 同上但只在焊盘亮区 pad 内
  largest_cc / dark  —— 暗像素是否成块（手/笔才是大块）
  dark_on_edge —— 暗像素中落在基线高梯度（印刷圆环/边缘）的比例
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.config.store import ConfigStore  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

REF = os.path.join(ROOT, "out", "_weld_ref")
TARGETS = {"R0C10", "R1C6", "R1C10", "R1C12", "R2C3", "R1C4", "R3C6", "R0C7"}

store = ConfigStore(os.path.join(ROOT, "config"))
recipe = store.load_recipe("RP01")
calib = store.load_calibration("CL01")
roi = RoiConfig(calib.to_roi_dict())
params = dict(recipe.detector_params().get("weld_mark", {}))
weld = WeldMarkDetector(roi, **params)

a = cv2.imread(os.path.join(REF, "rect_24_0.png"))
b = cv2.imread(os.path.join(REF, "rect_66_0.png"))
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)

rows = []
tiles = []
for i, r in enumerate(roi.rings):
    g = weld._geom[i]
    x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
    poly = g["poly"]
    ba, bb = ga[y0:y1, x0:x1], gb[y0:y1, x0:x1]
    va, sa = hsv_a[y0:y1, x0:x1, 2], hsv_a[y0:y1, x0:x1, 1]
    vb, sb = hsv_b[y0:y1, x0:x1, 2], hsv_b[y0:y1, x0:x1, 1]
    glare_a = float(((va > weld.glare_v) & (sa < weld.glare_s) & poly).sum()
                    / max(1, poly.sum()))
    info = weld._build_base(i, [(ba, va, sa, glare_a)] * 6)
    info = weld._pad_align(i, bb, vb, sb, poly, info, refine=True)
    pad, region = info["pad"], info["region"]
    base = info["base"]
    ref_pmed = float(np.median(base[pad])) if pad.any() else float(np.median(base))
    cur_pmed = float(np.median(bb[pad])) if pad.any() else float(np.median(bb))
    gain = cur_pmed / max(1.0, ref_pmed)
    ref_use = ref_pmed * max(0.55, gain)
    dark = (bb < 0.70 * ref_use) & region
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), 8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    dark_pad = (bb < 0.70 * ref_use) & pad
    grad = info["grad"]
    edge = (grad > 25) & region
    dark_on_edge = float((dark & edge).sum() / max(1, dark.sum()))
    glare = float(((vb > weld.glare_v) & (sb < weld.glare_s) & poly).sum()
                  / max(1, poly.sum()))
    contact = (float(dark.sum()) / max(1, region.sum()) >= weld.contact_dark) or \
              (gain < weld.contact_gain)
    rows.append(dict(ring=r.name, gain=round(gain, 3), glare=round(glare, 3),
                     dark_frac=round(float(dark.sum() / max(1, region.sum())), 3),
                     dark_pad_frac=round(float(dark_pad.sum() / max(1, pad.sum())), 3),
                     largest_frac=round(largest / max(1, region.sum()), 3),
                     dark_on_edge=round(dark_on_edge, 2),
                     contact=int(contact)))
    if r.name in TARGETS:
        vis = cv2.cvtColor(bb, cv2.COLOR_GRAY2BGR)
        vis[dark] = (0, 0, 255)
        vis[pad] = (vis[pad] * 0.5 + np.array([0, 120, 0])).astype(np.uint8)
        for q in (poly.astype(np.uint8), region):
            pass
        cv2.putText(vis, f"{r.name} dark={rows[-1]['dark_frac']:.2f} "
                          f"pad={rows[-1]['dark_pad_frac']:.2f} "
                          f"cc={rows[-1]['largest_frac']:.2f} "
                          f"edge={dark_on_edge:.2f}", (2, 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
        vis = cv2.resize(vis, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        tiles.append(vis)

with open(os.path.join(REF, "contact_probe.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for rr in rows:
    print(rr)

hmax = max(t.shape[0] for t in tiles)
wmax = max(t.shape[1] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                            cv2.BORDER_CONSTANT, value=0) for t in tiles]
cv2.imwrite(os.path.join(REF, "contact_probe.png"), np.vstack(tiles))
