"""测量 5 个漏检环在 66s 的墨线绝对灰度/对比度/尺寸（CL01 空间）。"""
from __future__ import annotations

import sys

import cv2
import numpy as np

ROOT = r"E:\c#code\SCOPE"
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

store = ConfigStore(ROOT + r"\config")
roi = RoiConfig(store.load_calibration("CL01").to_roi_dict())
params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
weld = WeldMarkDetector(roi, **params)
a = cv2.imread(ROOT + r"\out\_weld_cl01\rect_24.png")
b = cv2.imread(ROOT + r"\out\_weld_cl01\rect_66.png")
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)

for name in ["R0C10", "R1C6", "R1C10", "R1C12", "R2C3",
             "R1C4", "R2C5", "R3C6", "R0C3", "R0C0"]:
    i = next(j for j, r in enumerate(roi.rings) if r.name == name)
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
    pad, region, base = info["pad"], info["region"], info["base"]
    p85a = float(np.percentile(base[pad], 85))
    p85b = float(np.percentile(bb[pad], 85))
    gain = p85b / max(1.0, p85a)
    expected = base.astype(np.float32) * gain
    resid = expected - bb.astype(np.float32)
    pad_med66 = float(np.median(bb[pad]))
    pad_med24 = float(np.median(ba[pad]))
    # 候选墨线：resid>18 且比预期暗，形状宽松
    cand = (resid > 18) & (bb < 0.93 * expected) & region
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((1, 1), np.uint8)) > 0
    n, lab, st, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    comps = []
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        if area < 4 or max(bw, bh) > 60:
            continue
        comp = lab[y:y + bh, x:x + bw] == k
        vals = bb[y:y + bh, x:x + bw][comp]
        basevals = ba[y:y + bh, x:x + bw][comp]
        comps.append(dict(area=int(area), len=int(max(bw, bh)),
                          thick=round(float(area) / max(1, max(bw, bh)), 1),
                          gray_min=int(vals.min()), gray_mean=int(vals.mean()),
                          base_mean=int(basevals.mean()),
                          contrast=int(expected[y:y + bh, x:x + bw][comp].mean()
                                       - vals.mean()),
                          x=int(cent[k][0]), y=int(cent[k][1])))
    comps.sort(key=lambda c: -c["area"])
    print(f"\n{name}: pad66={pad_med66:.0f} pad24={pad_med24:.0f} p85={p85b:.0f}/{p85a:.0f} "
          f"gain={gain:.2f} glare={float(((vb>weld.glare_v)&(sb<weld.glare_s)&poly).sum()/poly.sum()):.2f}")
    for c in comps[:4]:
        print("   ", c)
