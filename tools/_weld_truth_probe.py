"""逐环 ECC 对齐后的 24s->66s 墨线真值测量。

对每个环：
  - 以焊盘亮区为掩膜做 ECC 对齐（欧氏），消除跟踪/相机残差
  - 用低频比值图做亮度归一（消除曝光变化）
  - residual = expected - cur；ink = residual>thr & cur<abs & region
  - 输出最大墨线连通域的 长度/厚度/面积/到 region 边界距离/是否与静态暗结构重合
结果写 out/_weld_ref/truth.csv 和 truth_montage.png
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scope.roi import RoiConfig  # noqa: E402

REF = os.path.join(ROOT, "out", "_weld_ref")
MISSING = {"R0C10", "R1C6", "R1C10", "R1C12", "R2C3"}


def main() -> None:
    roi = RoiConfig.load(os.path.join(ROOT, "config", "roi.json"))
    a = cv2.imread(os.path.join(REF, "rect_24_0.png"))
    b = cv2.imread(os.path.join(REF, "rect_66_0.png"))
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    W, H = roi.rect_size
    rows = []
    tiles = []
    for i, r in enumerate(roi.rings):
        quad = np.asarray(r.quad, np.float32).reshape(-1, 1, 2)
        poly = cv2.perspectiveTransform(quad, roi.H_board).reshape(-1, 2)
        x0 = max(0, int(poly[:, 0].min()) - 6)
        y0 = max(0, int(poly[:, 1].min()) - 6)
        x1 = min(W, int(poly[:, 0].max()) + 6)
        y1 = min(H, int(poly[:, 1].max()) + 6)
        pa = (poly - [x0, y0]).astype(np.float32)
        ba = ga[y0:y1, x0:x1].astype(np.float32)
        bb = gb[y0:y1, x0:x1].astype(np.float32)
        mask = np.zeros(ba.shape, np.uint8)
        cv2.fillPoly(mask, [np.int32(np.round(pa))], 255)
        region = cv2.erode(mask, np.ones((7, 7), np.uint8)) > 127
        if region.sum() < 0.3 * (mask > 0).sum():
            region = mask > 0
        # 亮区掩膜用于 ECC
        va = hsv_a[y0:y1, x0:x1, 2]
        sa = hsv_a[y0:y1, x0:x1, 1]
        pad = ((va > 150) & (sa < 80) & (mask > 0))
        if pad.sum() < 25:
            pad = mask > 0
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(
                bb, ba, warp, cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
                inputMask=(pad.astype(np.uint8) * 255), gaussFiltSize=5)
        except cv2.error:
            cc = -1.0
        # warp 把 base 对齐到 cur（findTransformECC(template=bb, input=ba) 返回 input->template?）
        # OpenCV: warp 使 input 变换后与 template 对齐；这里 input=ba, template=bb
        ba_w = cv2.warpAffine(ba, warp, (ba.shape[1], ba.shape[0]),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        # 低频比值（在对齐后的焊盘上）
        denom = cv2.GaussianBlur(ba_w, (0, 0), 5) + 1e-3
        ratio = (bb + 1e-3) / denom
        ratio = cv2.GaussianBlur(ratio, (0, 0), 7)
        expected = ba_w * ratio
        resid = expected - bb
        dark_abs = bb < 0.82 * expected
        ink = (resid > 24) & dark_abs & (bb < 150) & region
        ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((1, 1), np.uint8)) > 0
        n, lab, stats, cent = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
        # 到 region 边界距离
        dt = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        best = None
        comps = []
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            length = max(bw, bh)
            thick = area / max(1.0, length)
            dvals = dt[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == k]
            comp = dict(area=int(area), len=int(length), thick=round(float(thick), 2),
                        edge=round(float(dvals.mean()), 2), cx=float(cent[k][0]),
                        cy=float(cent[k][1]))
            comps.append(comp)
            if best is None or area > best["area"]:
                best = comp
        # 静态暗结构：24s 基线的暗像素（<110）
        static_dark = (ga[y0:y1, x0:x1] < 110) & region
        if best is not None:
            kbest = max(range(1, n), key=lambda k: stats[k, cv2.CC_STAT_AREA])
            overlap = float((static_dark & (lab == kbest)).sum() / max(1, best["area"]))
        else:
            overlap = 0.0
        rows.append(dict(ring=r.name, cc=round(float(cc), 3),
                         ink_total=int(ink.sum()), n_comp=n - 1,
                         **{f"main_{k}": v for k, v in (best or {}).items()},
                         static_overlap=round(overlap, 2),
                         base_med=round(float(np.median(ba[region])), 1),
                         cur_med=round(float(np.median(bb[region])), 1)))
        # 拼图
        vis = []
        for lab_name, arr in (("base24", ba), ("cur66", bb), ("resid", np.clip(resid, 0, 90)),
                              ("ink", ink.astype(np.uint8) * 255)):
            p = arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
            p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
            cv2.polylines(p, [np.int32(np.round(pa))], True, (0, 0, 255), 1)
            cv2.polylines(p, [np.int32(np.round(pa))], True, (0, 255, 0), 1)
            if arr is ink:
                p[ink] = (0, 255, 255)
            p = cv2.resize(p, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
            cv2.putText(p, lab_name, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1)
            vis.append(p)
        row = np.hstack(vis)
        tag = "MISS " if r.name in MISSING else ""
        cv2.putText(row, f"{tag}{r.name} ink={int(ink.sum())} main={best}", (3, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        tiles.append(row)

    with open(os.path.join(REF, "truth.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for rr in rows:
        print(rr)
    hmax = max(t.shape[0] for t in tiles)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, wmax - t.shape[1],
                                cv2.BORDER_CONSTANT, value=0) for t in tiles]
    rows_img = []
    for rr in range(roi.ring_rows):
        rows_img.append(np.hstack(tiles[rr * roi.ring_cols:(rr + 1) * roi.ring_cols]))
    cv2.imwrite(os.path.join(REF, "truth_montage.png"), np.vstack(rows_img))


if __name__ == "__main__":
    main()
