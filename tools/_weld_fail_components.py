"""对 66s 失败环，打印原始差分连通域与 _filter_lines 的淘汰原因。"""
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
a = cv2.imread(OUT + r"\rect_24.png")
b = cv2.imread(OUT + r"\rect_66.png")
ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
hsv_b = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
names = sys.argv[1:] or ["R0C1", "R1C2", "R1C8", "R1C1", "R3C11", "R0C7",
                         "R1C6", "R1C10"]
for name in names:
    weld = WeldMarkDetector(roi, **params)
    i = next(j for j, r in enumerate(roi.rings) if r.name == name)
    g = weld._geom[i]
    x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
    poly = g["poly"]
    ba, bb = ga[y0:y1, x0:x1], gb[y0:y1, x0:x1]
    va, sa = hsv_a[y0:y1, x0:x1, 2], hsv_a[y0:y1, x0:x1, 1]
    vb, sb = hsv_b[y0:y1, x0:x1, 2], hsv_b[y0:y1, x0:x1, 1]
    gl = float(((va > weld.glare_v) & (sa < weld.glare_s) & poly).sum() / poly.sum())
    info = weld._build_base(i, [(ba, va, sa, gl)] * 6)
    info = weld._pad_align(i, bb, vb, sb, poly, info, refine=True)
    pad, region, base = info["pad"], info["region"], info["base"]
    cur_p85 = float(np.percentile(bb[pad], 85))
    gain = cur_p85 / max(1.0, info["p85"])
    exp_pmed = info["pmed"] * gain
    cur_use = bb.astype(np.float32) / max(0.55, gain)
    diff = base - cur_use
    high = False
    thr = 26.0
    raw = (diff > thr) & region
    ink_limit = min(160.0, 0.8 * exp_pmed)
    bright_min = max(80.0, 0.55 * exp_pmed)
    raw &= (bb < ink_limit) & (base > bright_min)
    if gl > 0.10:
        raw &= ~((vb > weld.glare_v) & (sb < weld.glare_s) & poly)
    bh = cv2.morphologyEx(bb, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                    (weld.blackhat_kernel,
                                                     weld.blackhat_kernel)))
    bh_ink = ((bh > weld.blackhat_thresh) & (diff > max(10.0, 0.45 * thr))
              & (bb < 0.97 * exp_pmed) & (exp_pmed > 60.0) & region)
    if gl > 0.10:
        bh_ink &= ~((vb > weld.glare_v) & (sb < weld.glare_s) & poly)
    print(f"   bh>{weld.blackhat_thresh}: {int((bh > weld.blackhat_thresh).sum())} "
          f"bh_ink={int(bh_ink.sum())}")
    # 看焊盘内最暗的 12 个像素：diff/bh/各项条件
    dark_vals = bb[region]
    order = np.argsort(dark_vals)[:12]
    ys, xs = np.nonzero(region)
    print("   darkest px: cur/gain_diff/bh/diff>10/bh>thr/cur<0.97exp")
    for idx in order[:8]:
        yy, xx = ys[idx], xs[idx]
        print(f"     ({xx},{yy}) cur={bb[yy,xx]:.0f} base={base[yy,xx]:.0f} "
              f"diff={diff[yy,xx]:.0f} bh={bh[yy,xx]:.0f} "
              f"d_ok={int(diff[yy,xx] > 10)} b_ok={int(bh[yy,xx] > weld.blackhat_thresh)} "
              f"c_ok={int(bb[yy,xx] < 0.97 * exp_pmed)}")
    raw |= bh_ink
    dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    print(f"\n{name}: gain={gain:.2f} exp_pmed={exp_pmed:.0f} ink_limit={ink_limit:.0f} "
          f"bright_min={bright_min:.0f} raw_after={int(raw.sum())}")
    n, lab, st, cent = cv2.connectedComponentsWithStats(raw.astype(np.uint8), 8)
    for k in range(1, n):
        x, y, bw, bh, area = st[k]
        length = max(bw, bh)
        thick = area / max(1.0, length)
        ix, iy = int(round(cent[k][0])), int(round(cent[k][1]))
        dvals = dt[y:y+bh, x:x+bw][lab[y:y+bh, x:x+bw] == k]
        comp = lab[y:y+bh, x:x+bw] == k
        dtt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
        print(f"   area={area} len={length} thick={thick:.1f} at=({cent[k][0]:.0f},"
              f"{cent[k][1]:.0f}) edge={dvals.mean():.1f} dtmax={dtt.max():.1f} "
              f"gray={bb[y:y+bh,x:x+bw][comp].mean():.0f} "
              f"base={base[y:y+bh,x:x+bw][comp].mean():.0f}")
    keep = weld._filter_lines(raw, region, info.get("grad"), dt, False)
    print(f"   kept={int(keep.sum())} score={keep.sum()/max(1,region.sum()):.4f}")
