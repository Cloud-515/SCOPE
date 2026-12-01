"""在 24s/66s 参考对上原型验证新的墨线判据（CL01 空间）。

对比：
  V1 现行：resid>thr + 绝对暗上限 + 线形过滤
  V2 V1 + 允许眩光帧（按瞬时眩光放宽上限）
  V3 V2 + 排除基线静态暗结构 + 细线分裂
输出每环 kept 面积/最大线长/厚度，检查 66s 是否 52/52、24s 是否 0/52。
"""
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


def line_filter(mask, region, base_grad, edge_max=0.0, relax=False):
    h, w = mask.shape
    keep = np.zeros_like(mask, bool)
    if not mask.any():
        return keep, []
    area_min = max(2, weld.line_area_min - (2 if relax else 0))
    len_min = max(2, weld.line_len_min - (1 if relax else 0))
    dt_region = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    n, lab, st, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        length = float(max(bw, bh))
        thick = float(area) / max(1.0, length)
        why = ""
        if area < area_min:
            why = "area"
        elif length < len_min or length > weld.line_len_max:
            why = "len"
        elif thick < weld.line_w_min or thick > weld.line_w_max:
            why = "thick"
        else:
            ix, iy = int(round(cent[k][0])), int(round(cent[k][1]))
            if not (0 <= ix < w and 0 <= iy < h) or not region[iy, ix]:
                why = "outside"
            elif x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                why = "crop"
            else:
                comp = lab[y:y + bh, x:x + bw] == k
                dvals = dt_region[y:y + bh, x:x + bw][comp]
                if dvals.mean() < 1.0:
                    why = "near_edge"
                elif edge_max > 0 and base_grad is not None:
                    gvals = base_grad[y:y + bh, x:x + bw][comp]
                    if np.median(gvals) > edge_max:
                        why = "base_edge"
                else:
                    dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
                    if dt.max() > weld.line_w_max * 0.8:
                        why = "dt_thick"
                    else:
                        keep[y:y + bh, x:x + bw] |= comp
        out.append((why or "KEEP", int(area), int(length), round(thick, 1)))
    return keep, out


rows = []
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
    pad, region, base = info["pad"], info["region"], info["base"]
    p85a = float(np.percentile(base[pad], 85))
    p85b = float(np.percentile(bb[pad], 85))
    gain = p85b / max(1.0, p85a)
    expected = base.astype(np.float32) * gain
    resid = expected - bb.astype(np.float32)
    pad_med_ref = float(np.median(expected[pad]))
    glare = float(((vb > weld.glare_v) & (sb < weld.glare_s) & poly).sum()
                  / max(1, poly.sum()))
    high = glare > 0.25
    dt_region = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    grad = info["grad"]

    # V1: 现行（无眩光放宽）
    thr = min(max(weld.diff_thr, weld.diff_k * 5.0), weld.diff_thr_max)
    raw = (resid > thr) & region
    raw &= (bb < min(weld.ink_abs_max, weld.ink_ratio * pad_med_ref)) & \
           (expected > max(80.0, 0.55 * pad_med_ref))
    k1, d1 = line_filter(raw, region, grad, 0.0, False)

    # V2: 眩光帧放宽（瞬时眩光），不做绝对暗硬上限，用相对上限
    ink_cap = 216 if high else weld.ink_abs_max
    ink_ratio = 0.92 if high else weld.ink_ratio
    limit2 = max(ink_cap, ink_ratio * pad_med_ref)
    raw2 = (resid > thr) & region & (bb < limit2) & (expected > 80.0)
    k2, d2 = line_filter(raw2, region, grad, 0.0, high)

    # V3: V2 + 排除基线静态暗结构 + 细线分裂
    static_dark = (base < 0.82 * p85a) & region
    static_dil = cv2.dilate(static_dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    raw3 = raw2 & ~static_dil
    # 细线分裂：只保留距离变换不超过线宽上限的像素
    dt_raw = cv2.distanceTransform(raw3.astype(np.uint8), cv2.DIST_L2, 3)
    raw3 = raw3 & (dt_raw <= max(1.5, weld.line_w_max * 0.55))
    k3, d3 = line_filter(raw3, region, grad, 30.0, high)

    rows.append((r.name, glare, gain, int(k1.sum()), int(k2.sum()), int(k3.sum()),
                 d3[:4]))
    tag = "MISS" if r.name in ("R0C10", "R1C6", "R1C10", "R1C12", "R2C3") else "    "
    print(f"{tag} {r.name:6s} glare={glare:.2f} gain={gain:.2f} "
          f"V1={int(k1.sum()):3d} V2={int(k2.sum()):3d} V3={int(k3.sum()):3d} {d3[:3]}")

print("\n--- 汇总 ---")
print("V1 命中(>2px):", sum(1 for r in rows if r[3] > 2))
print("V2 命中(>2px):", sum(1 for r in rows if r[4] > 2))
print("V3 命中(>2px):", sum(1 for r in rows if r[5] > 2))
