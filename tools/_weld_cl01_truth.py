"""CL01 空间下的 24s/66s 真值测量：均匀增益、遮挡残差、墨线连通域。

用于给「接触/遮挡」与「墨线」重新定阈值，且不依赖帧间冻结的亮度参考。
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.config.store import ConfigStore  # noqa: E402
from scope.detectors import WeldMarkDetector  # noqa: E402
from scope.roi import RoiConfig  # noqa: E402

REF = os.path.join(ROOT, "out", "_weld_cl01")
MISSING = {"R0C10", "R1C6", "R1C10", "R1C12", "R2C3"}


def main() -> None:
    store = ConfigStore(os.path.join(ROOT, "config"))
    calib = store.load_calibration("CL01")
    roi = RoiConfig(calib.to_roi_dict())
    params = dict(store.load_recipe("RP01").detector_params().get("weld_mark", {}))
    weld = WeldMarkDetector(roi, **params)
    a = cv2.imread(os.path.join(REF, "rect_24.png"))
    b = cv2.imread(os.path.join(REF, "rect_66.png"))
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
        if info is None:
            continue
        info = weld._pad_align(i, bb, vb, sb, poly, info, refine=True)
        pad, region, base = info["pad"], info["region"], info["base"]
        pad_core = cv2.erode(pad.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if pad_core.sum() < 30:
            pad_core = pad
        p85a = float(np.percentile(base[pad], 85)) if pad.any() else 1.0
        p85b = float(np.percentile(bb[pad], 85)) if pad.any() else 1.0
        gain = p85b / max(1.0, p85a)
        expected = base.astype(np.float32) * gain
        resid = expected - bb.astype(np.float32)
        # 遮挡：只在亮焊盘核心上看“比预期暗了很多”的成块区域
        occ = (resid > 0.30 * expected) & (bb < 0.72 * expected) & pad_core
        n, lab, stats, _ = cv2.connectedComponentsWithStats(occ.astype(np.uint8), 8)
        occ_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
        occ_frac = float(occ.sum() / max(1, pad_core.sum()))
        occ_cc_frac = occ_cc / max(1, pad_core.sum())
        # 墨线：绝对暗 + 比预期暗 + 基线平坦
        grad = info["grad"]
        ink = ((resid > 25) & (bb < 0.80 * expected) & (bb < 170) & region
               & (grad < 25))
        ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((2, 2), np.uint8)) > 0
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        main = None
        for k in range(1, n2):
            x, y, bw, bh, area = st2[k]
            length = max(bw, bh)
            comp = dict(area=int(area), len=int(length),
                        thick=round(float(area) / max(1.0, length), 2),
                        x=int(x), y=int(y))
            if main is None or area > main["area"]:
                main = comp
        glare = float(((vb > weld.glare_v) & (sb < weld.glare_s) & poly).sum()
                      / max(1, poly.sum()))
        rows.append(dict(ring=r.name, gain=round(gain, 3), glare=round(glare, 3),
                         p85a=round(p85a, 1), p85b=round(p85b, 1),
                         occ_frac=round(occ_frac, 3), occ_cc_frac=round(occ_cc_frac, 3),
                         ink_total=int(ink.sum()),
                         main=str(main)))
        if r.name in MISSING or r.name in ("R1C4", "R0C7"):
            panels = []
            for label, arr in (("base24", base), ("cur66", bb),
                               ("resid", np.clip(resid, 0, 90)),
                               ("occ", (occ.astype(np.uint8) * 255)),
                               ("ink", (ink.astype(np.uint8) * 255))):
                p = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
                p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
                p = cv2.resize(p, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                cv2.putText(p, label, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (0, 255, 255), 1)
                panels.append(p)
            row = np.hstack(panels)
            cv2.putText(row, f"{r.name} gain={gain:.2f} occ={occ_frac:.2f}"
                             f"/{occ_cc_frac:.2f} ink={int(ink.sum())} {main}",
                        (2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            tiles.append(row)

    with open(os.path.join(REF, "truth_cl01.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for rr in rows:
        tag = "MISS" if rr["ring"] in MISSING else "    "
        print(f"{tag} {rr['ring']:6s} gain={rr['gain']:.2f} glare={rr['glare']:.2f} "
              f"occ={rr['occ_frac']:.2f}/{rr['occ_cc_frac']:.2f} "
              f"ink={rr['ink_total']:3d} {rr['main']}")
    hmax = max(t.shape[0] for t in tiles)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for t in tiles]
    cv2.imwrite(os.path.join(REF, "truth_cl01.png"), np.vstack(tiles))


if __name__ == "__main__":
    main()
