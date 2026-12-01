"""逐环检查 _pad_align 是否真的把基线对齐到当前帧。"""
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
hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)

for name in ["R0C1", "R1C0", "R1C1", "R3C11", "R0C7", "R1C6", "R1C4"]:
    i = next(j for j, r in enumerate(roi.rings) if r.name == name)
    g = weld._geom[i]
    x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
    poly = g["poly"]
    ba, bb = ga[y0:y1, x0:x1], gb[y0:y1, x0:x1]
    va, sa = hsv_a[y0:y1, x0:x1, 2], hsv_a[y0:y1, x0:x1, 1]
    vb, sb = hsv_b[y0:y1, x0:x1, 2], hsv_b[y0:y1, x0:x1, 1]
    gl = float(((va > weld.glare_v) & (sa < weld.glare_s) & poly).sum() / poly.sum())
    info = weld._build_base(i, [(ba, va, sa, gl)] * 6)
    p85 = info["p85"]
    # 复刻 _pad_align 内部量
    m = ((vb > weld.pad_v_min) & (sb < weld.pad_s_max) & poly).astype(np.uint8)
    n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = float(st[k, cv2.CC_STAT_AREA]); cx, cy = cent[k]
    else:
        area, cx, cy = 0.0, 0, 0
    print(f"\n{name}: base_pad_area={info['pad_area']:.0f} base_c={np.round(info['pad_c'],1)} "
          f"cur_area={area:.0f} cur_c=({cx:.1f},{cy:.1f}) "
          f"ratio={area/max(1,info['pad_area']):.2f}")
    al = weld._pad_align(i, bb, vb, sb, poly, info, refine=True)
    cur_p85 = float(np.percentile(bb[al["pad"]], 85)) if al["pad"].any() else 0
    gain = cur_p85 / max(1, p85)
    cur_use = bb.astype(np.float32) / max(0.55, gain)
    diff = al["base"] - cur_use
    reg = al["region"]
    print(f"   warped={'yes' if al is not info else 'no'} gain={gain:.2f} "
          f"diff>26={int(((diff>26)&reg).sum())} diff>18={int(((diff>18)&reg).sum())} "
          f"pad_sum={int(al['pad'].sum())} core_sum={int(al.get('core', al['pad']).sum())}")
    panels = []
    for arr, lab_ in ((al["base"], "base_aligned"), (bb.astype(np.float32), "cur"),
                      (np.clip(diff, 0, 90), "diff")):
        p = np.clip(arr, 0, 255).astype(np.uint8)
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
        p = cv2.resize(p, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        cv2.putText(p, lab_, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        panels.append(p)
    cv2.imwrite(OUT + rf"\align_{name}.png", np.hstack(panels))
